//! The tinygrad backend's kernels, held to the proof library's own results.
//!
//! `tests/data/kernels` is a small kernel pack that tinygrad wrote
//! (`python -m tinystark kernels prover/tests/data/kernels --log-sizes
//! 3,5,10,18 --threads 4`); a Python test holds it to what the exporter
//! writes today. Nothing here needs Python: the pack is compiled with the
//! system's C compiler and run.

#![cfg(feature = "tinygrad-backend")]

use std::path::{Path, PathBuf};

use stwo::core::fields::m31::{BaseField, P};
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::core::vcs::blake2_hash::Blake2sHasher;
use stwo::prover::backend::CpuBackend;
use stwo::prover::poly::circle::{CircleCoefficients, PolyOps};
use tinystark_prover::kernels::{KernelPack, Launch};

/// The sizes of the pack in the repository. At 2^18 tinygrad cut each layer
/// into two parts for threads; below, a layer is one call.
const SIZES: [u32; 4] = [3, 5, 10, 18];

fn repository_pack() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/kernels")
}

/// Where libraries are built: cargo's own directory for tests' files, which
/// is this build's and is kept between runs.
fn build_dir() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("kernels-build")
}

fn pack() -> KernelPack {
    KernelPack::open(&repository_pack(), &build_dir()).unwrap()
}

struct Lcg(u64);

impl Lcg {
    fn element(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) % P
    }

    fn column(&mut self, len: usize) -> Vec<u32> {
        (0..len).map(|_| self.element()).collect()
    }
}

fn domain(log_size: u32) -> CircleDomain {
    CanonicCoset::new(log_size).circle_domain()
}

/// The CPU backend's twiddle tree for domains of up to `2^log_size`, and
/// the same as plain numbers.
fn tree(
    log_size: u32,
) -> (
    stwo::prover::poly::twiddles::TwiddleTree<CpuBackend>,
    Vec<u32>,
) {
    let tree = CpuBackend::precompute_twiddles(domain(log_size).half_coset);
    let plain = tree.twiddles.iter().map(|twiddle| twiddle.0).collect();
    (tree, plain)
}

/// The proof library's own `evaluate`, on its CPU backend.
fn stwo_evaluate(
    coefficients: &[u32],
    domain: CircleDomain,
    tree: &stwo::prover::poly::twiddles::TwiddleTree<CpuBackend>,
) -> Vec<u32> {
    let coefficients = coefficients
        .iter()
        .map(|&value| BaseField::from_u32_unchecked(value))
        .collect();
    let poly = CircleCoefficients::<CpuBackend>::new(coefficients);
    let evaluation = CpuBackend::evaluate(&poly, domain, tree);
    evaluation.values.iter().map(|value| value.0).collect()
}

/// Columns that between them reach the arithmetic's edges: the largest
/// element everywhere, where every product and every sum is as large as it
/// gets; zero everywhere; the two in turn; and random ones.
fn columns(len: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = Lcg(seed);
    vec![
        vec![P - 1; len],
        vec![0; len],
        (0..len)
            .map(|i| if i % 2 == 0 { P - 1 } else { 0 })
            .collect(),
        (0..len)
            .map(|i| if i % 3 == 0 { 1 } else { P - 1 })
            .collect(),
        rng.column(len),
        rng.column(len),
    ]
}

#[test]
fn the_pack_in_the_repository_opens() {
    let pack = pack();
    assert_eq!(pack.evaluate_log_sizes(), SIZES);
    assert_eq!(pack.tinygrad(), "0.14.0");
    assert_eq!(pack.source_hash().len(), 64);
    // Opened again, it is the library already built.
    assert_eq!(
        KernelPack::open(&repository_pack(), &build_dir())
            .unwrap()
            .source_hash(),
        pack.source_hash()
    );
}

#[test]
fn evaluate_is_the_proof_librarys_at_every_size() {
    let pack = pack();
    for log_size in SIZES {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        for (which, coefficients) in columns(1 << log_size, 7 + log_size as u64)
            .iter()
            .enumerate()
        {
            let want = stwo_evaluate(coefficients, domain, &tree);
            for launch in [Launch::Threads, Launch::Inline] {
                let got = pack.evaluate(coefficients, domain, &plain, launch).unwrap();
                assert!(
                    got == want,
                    "2^{log_size}, column {which}, {launch:?}: not the proof library's values"
                );
            }
            assert!(want.iter().all(|&value| value < P));
        }
    }
}

#[test]
fn a_sum_of_exactly_p_is_zero_and_a_difference_of_zero_stays_zero() {
    // Random values come to these two edges about once in 2^31 butterflies,
    // so they are made: the top layer has one twiddle `t`, and combines
    // `v0` in the first half of the coefficients with `v1` in the second
    // into `v0 + v1 t` and `v0 - v1 t`. With `v1 = 1`: `v0 = P - t` makes
    // the sum exactly P, and `v0 = t` makes the difference exactly 0.
    let pack = pack();
    for log_size in SIZES {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        let line = stwo::core::poly::utils::domain_line_twiddles_from_tree(domain, &plain);
        let t = line.last().unwrap()[0];
        assert!(line.last().unwrap().len() == 1 && 0 < t && t < P);
        let half = 1usize << (log_size - 1);
        let coefficients: Vec<u32> = (0..half)
            .map(|i| if i % 2 == 0 { P - t } else { t })
            .chain((0..half).map(|_| 1))
            .collect();
        let want = stwo_evaluate(&coefficients, domain, &tree);
        for launch in [Launch::Threads, Launch::Inline] {
            let got = pack
                .evaluate(&coefficients, domain, &plain, launch)
                .unwrap();
            assert!(
                got.iter().all(|&value| value < P),
                "2^{log_size}: a value of P or more"
            );
            assert!(got == want, "2^{log_size}, {launch:?}");
        }
    }
}

#[test]
fn an_evaluation_of_zero_comes_out_as_zero_and_not_as_p() {
    // The edge above, in the last layer, where nothing after it puts it
    // right: a value that is zero is a sum of exactly P or a difference of
    // exactly 0. The evaluations are chosen, half of them zero, and the
    // proof library gives the coefficients they are the evaluations of.
    use stwo::prover::poly::circle::CircleEvaluation;
    use stwo::prover::poly::BitReversedOrder;

    let pack = pack();
    for log_size in SIZES {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        let mut rng = Lcg(40 + log_size as u64);
        // Zeros where the last layer writes its sums, then where it writes
        // its differences, in turn by fours.
        let chosen: Vec<u32> = (0..1usize << log_size)
            .map(|i| match i % 4 {
                0 | 3 => 0,
                _ => rng.element().max(1),
            })
            .collect();
        let values = chosen.iter().map(|&v| BaseField::from_u32_unchecked(v));
        let evaluation = CircleEvaluation::<CpuBackend, BaseField, BitReversedOrder>::new(
            domain,
            values.collect(),
        );
        let coefficients: Vec<u32> = CpuBackend::interpolate(evaluation, &tree)
            .coeffs
            .iter()
            .map(|value| value.0)
            .collect();
        assert!(stwo_evaluate(&coefficients, domain, &tree) == chosen);
        for launch in [Launch::Threads, Launch::Inline] {
            let got = pack
                .evaluate(&coefficients, domain, &plain, launch)
                .unwrap();
            assert!(
                got.iter().all(|&value| value < P),
                "2^{log_size}: a value of P or more"
            );
            assert!(got == chosen, "2^{log_size}, {launch:?}");
        }
    }
}

#[test]
fn the_low_layers_in_blocks_give_the_same_values() {
    // 2^18 is above the size a column is cut at, and the pack's 2^10 is the
    // block `evaluate` then takes: the test above went that way. Here every
    // block the pack has, and none.
    let pack = pack();
    for (log_size, blocks) in [(18, vec![10, 5, 3]), (10, vec![5, 3]), (5, vec![3])] {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        for coefficients in columns(1 << log_size, 900 + log_size as u64) {
            let want = stwo_evaluate(&coefficients, domain, &tree);
            for block in blocks.iter().map(|&block| Some(block)).chain([None]) {
                for launch in [Launch::Threads, Launch::Inline] {
                    let got = pack
                        .evaluate_in_blocks(&coefficients, domain, &plain, launch, block)
                        .unwrap();
                    assert!(
                        got == want,
                        "2^{log_size} in blocks of {block:?}, {launch:?}"
                    );
                }
            }
        }
        // Fewer coefficients than points, in blocks.
        let few = Lcg(1).column(1 << (log_size - 2));
        let want = stwo_evaluate(&few, domain, &tree);
        let got = pack
            .evaluate_in_blocks(&few, domain, &plain, Launch::Threads, Some(blocks[0]))
            .unwrap();
        assert!(got == want);
    }
    // A block as large as the column, or of a size the pack lacks.
    let (_, plain) = tree(10);
    for block in [10, 18, 4, 0] {
        let refused = pack
            .evaluate_in_blocks(&[1; 1024], domain(10), &plain, Launch::Inline, Some(block))
            .unwrap_err();
        assert!(refused.contains("no blocks of"), "{refused}");
    }
}

#[test]
fn a_larger_twiddle_tree_serves_a_smaller_domain() {
    // The prover has one tree, for its largest domain.
    let pack = pack();
    let (tree, plain) = tree(18);
    for log_size in [3, 5, 10] {
        let domain = domain(log_size);
        for coefficients in columns(1 << log_size, 100 + log_size as u64) {
            let want = stwo_evaluate(&coefficients, domain, &tree);
            let got = pack
                .evaluate(&coefficients, domain, &plain, Launch::Threads)
                .unwrap();
            assert!(got == want, "2^{log_size} under a tree for 2^18");
        }
    }
}

#[test]
fn fewer_coefficients_are_a_polynomial_of_lower_degree() {
    // As when a column is evaluated on a domain larger than it: the proof
    // library fills the coefficients with zeros.
    let pack = pack();
    for (log_coefficients, log_size) in [(0, 3), (2, 3), (3, 5), (4, 5), (5, 10), (9, 10), (10, 18)]
    {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        for coefficients in columns(1 << log_coefficients, 31 * log_size as u64) {
            let want = stwo_evaluate(&coefficients, domain, &tree);
            for launch in [Launch::Threads, Launch::Inline] {
                let got = pack
                    .evaluate(&coefficients, domain, &plain, launch)
                    .unwrap();
                assert!(
                    got == want,
                    "2^{log_coefficients} coefficients on 2^{log_size}, {launch:?}"
                );
            }
        }
    }
    // Not a power of two of them, or more than the domain has points.
    let (_, plain) = tree(5);
    for len in [3, 33, 64] {
        let refused = pack
            .evaluate(&vec![1; len], domain(5), &plain, Launch::Inline)
            .unwrap_err();
        assert!(refused.contains("coefficients for a domain"), "{refused}");
    }
}

#[test]
fn many_columns_are_each_evaluated() {
    let pack = pack();
    let log_size = 10;
    let (tree, plain) = tree(log_size);
    let domain = domain(log_size);
    let mut rng = Lcg(5);
    let columns: Vec<Vec<u32>> = (0..7).map(|_| rng.column(1 << log_size)).collect();
    let borrowed: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
    let want: Vec<Vec<u32>> = columns
        .iter()
        .map(|column| stwo_evaluate(column, domain, &tree))
        .collect();
    for threads in [0, 1, 3, 7, 64] {
        let got = pack
            .evaluate_columns(&borrowed, domain, &plain, threads)
            .unwrap();
        assert!(got == want, "{threads} threads");
    }
    assert!(pack
        .evaluate_columns(&[], domain, &plain, 4)
        .unwrap()
        .is_empty());
    // One column that cannot be evaluated is the whole call's error.
    let short = [1u32; 3];
    let mixed = [borrowed[0], &short[..], borrowed[1]];
    assert!(pack.evaluate_columns(&mixed, domain, &plain, 2).is_err());
}

#[test]
fn a_size_the_pack_lacks_is_said_not_guessed() {
    let pack = pack();
    let (_, plain) = tree(4);
    let refused = pack
        .evaluate(&[1; 16], domain(4), &plain, Launch::Threads)
        .unwrap_err();
    assert!(
        refused.contains("no evaluate for columns of 2^4"),
        "{refused}"
    );
    // Nor the two sizes below the smallest a kernel is written for.
    for log_size in [1, 2] {
        let refused = pack
            .evaluate(&[1; 2], domain(log_size), &plain, Launch::Threads)
            .unwrap_err();
        assert!(refused.contains("no evaluate for columns of"), "{refused}");
    }
}

// ---- packs that are refused ------------------------------------------------

/// A copy of the repository's pack with its manifest and source changed.
/// `rehash` says whether the manifest's hash is made the changed source's.
fn changed_pack(
    name: &str,
    manifest: impl FnOnce(String) -> String,
    source: impl FnOnce(String) -> String,
    rehash: bool,
) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("kernels-changed")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let read = |file: &str| std::fs::read_to_string(repository_pack().join(file)).unwrap();
    let old_source = read("kernels.c");
    let new_source = source(old_source.clone());
    let hash = |text: &str| -> String {
        Blake2sHasher::hash(text.as_bytes())
            .0
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let mut new_manifest = read("kernels.json");
    assert!(new_manifest.contains(&hash(&old_source)));
    if rehash {
        new_manifest = new_manifest.replace(&hash(&old_source), &hash(&new_source));
    }
    std::fs::write(dir.join("kernels.c"), new_source).unwrap();
    std::fs::write(dir.join("kernels.json"), manifest(new_manifest)).unwrap();
    dir
}

fn same(text: String) -> String {
    text
}

/// What opening the pack is refused with.
fn refusal(dir: &Path) -> String {
    match KernelPack::open(dir, &build_dir()) {
        Ok(_) => panic!("{} was opened", dir.display()),
        Err(why) => why,
    }
}

fn replaced(old: &'static str, new: &'static str) -> impl FnOnce(String) -> String {
    move |text| {
        assert!(text.contains(old), "{old:?} is not in the file");
        text.replacen(old, new, 1)
    }
}

#[test]
fn a_manifest_that_is_not_this_provers_is_refused() {
    let first = "\"function\": \"tinystark_evaluate_layer_3_0\"";
    let cases: [(&str, &'static str, &'static str, &str); 12] = [
        (
            "format",
            "tinystark-kernels/1",
            "tinystark-kernels/2",
            "format",
        ),
        (
            "device",
            "\"device\": \"CPU\"",
            "\"device\": \"CUDA\"",
            "runs C for the CPU",
        ),
        (
            "language",
            "\"language\": \"C\"",
            "\"language\": \"PTX\"",
            "runs C for the CPU",
        ),
        (
            "operation",
            "\"operation\": \"evaluate_layer\"",
            "\"operation\": \"fold\"",
            "no operation",
        ),
        (
            "size",
            "{\"role\": \"output\", \"dtype\": \"int32\", \"size\": 8}",
            "{\"role\": \"output\", \"dtype\": \"int32\", \"size\": 16}",
            "does not take",
        ),
        (
            "dtype",
            "{\"role\": \"values\", \"dtype\": \"int32\"",
            "{\"role\": \"values\", \"dtype\": \"int64\"",
            "does not take",
        ),
        (
            "role",
            "{\"role\": \"twiddles\"",
            "{\"role\": \"values\"",
            "does not take",
        ),
        (
            "layer",
            "\"log_size\": 3, \"layer\": 0",
            "\"log_size\": 3, \"layer\": 3",
            "no layer 3 of size 2^3",
        ),
        (
            "launches",
            "\"launches\": 1, \"takes_part\": false",
            "\"launches\": 2, \"takes_part\": false",
            "launches",
        ),
        (
            "part",
            "\"launches\": 1, \"takes_part\": false",
            "\"launches\": 1, \"takes_part\": true",
            "launches",
        ),
        (
            "name",
            first,
            "\"function\": \"system(\\\"true\\\")\"",
            "not a function's name",
        ),
        (
            "field",
            "\"language\": \"C\",",
            "\"language\": \"C\", \"note\": 1,",
            "unknown field",
        ),
    ];
    for (name, old, new, says) in cases {
        let dir = changed_pack(name, replaced(old, new), same, false);
        let refused = refusal(&dir);
        assert!(refused.contains(says), "{name}: {refused}");
    }
    // Two kernels for one layer: the second layer's record made a second
    // record of the first's, with a name of its own.
    let dir = changed_pack(
        "twice",
        |text| {
            let old =
                "\"log_size\": 3, \"layer\": 1, \"function\": \"tinystark_evaluate_layer_3_1\"";
            let size = "{\"role\": \"twiddles\", \"dtype\": \"int32\", \"size\": 2}";
            assert!(text.contains(old) && text.contains(size));
            text.replacen(old, &old.replacen("\"layer\": 1", "\"layer\": 0", 1), 1)
                .replacen(size, &size.replacen("2}", "4}", 1), 1)
        },
        same,
        false,
    );
    assert!(refusal(&dir).contains("two kernels for layer 0 of size 2^3"));
    // A source outside the pack's directory, by any spelling.
    for (name, file) in [
        ("up", "../kernels.c"),
        ("path", "a/kernels.c"),
        ("hidden", ".kernels.c"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                text.replacen(
                    "\"file\": \"kernels.c\"",
                    &format!("\"file\": \"{file}\""),
                    1,
                )
            },
            same,
            false,
        );
        assert!(refusal(&dir).contains("not the name of a file in the pack"));
    }
}

#[test]
fn a_source_that_is_not_the_manifests_is_refused() {
    // One character of a comment: nothing a compiler would notice.
    let dir = changed_pack(
        "comment",
        same,
        replaced("Not to be edited", "Not to be edited!"),
        false,
    );
    assert!(refusal(&dir).contains("not the source its manifest was written for"));
    // Cut short.
    let dir = changed_pack(
        "short",
        same,
        |text| text[..text.len() / 2].to_string(),
        false,
    );
    assert!(refusal(&dir).contains("not the source its manifest was written for"));
    // No source at all.
    let dir = changed_pack("gone", same, same, false);
    std::fs::remove_file(dir.join("kernels.c")).unwrap();
    assert!(refusal(&dir).contains("reading"));
    // No manifest.
    let dir = changed_pack("bare", same, same, false);
    std::fs::remove_file(dir.join("kernels.json")).unwrap();
    assert!(refusal(&dir).contains("kernels.json"));
}

#[test]
fn a_function_the_library_lacks_is_refused() {
    // The manifest names a function the source does not define.
    let dir = changed_pack(
        "missing",
        replaced(
            "tinystark_evaluate_layer_5_2\"",
            "tinystark_evaluate_layer_5_22\"",
        ),
        same,
        false,
    );
    assert!(refusal(&dir).contains("no function tinystark_evaluate_layer_5_22"));
}

#[test]
fn a_source_that_does_not_compile_and_a_missing_compiler_are_said() {
    let dir = changed_pack(
        "broken",
        same,
        replaced("void tinystark", "vide tinystark"),
        true,
    );
    let refused = refusal(&dir);
    assert!(refused.contains("did not compile"), "{refused}");
    // No library was kept for it.
    assert!(refusal(&dir).contains("did not compile"));

    // A pack not built yet, and a compiler that is not there.
    let dir = changed_pack(
        "unbuilt",
        same,
        replaced("Not to be edited", "Not built yet"),
        true,
    );
    let refused = match KernelPack::open_with_compiler(&dir, &build_dir(), "no-such-c-compiler") {
        Ok(_) => panic!("opened with no compiler"),
        Err(why) => why,
    };
    assert!(refused.contains("running the C compiler"), "{refused}");
    // Under another compiler's name the library built before is not found
    // either: the name is part of what a library is kept under. It is built
    // first, so that this says something whichever test ran before.
    pack();
    let refused = match KernelPack::open_with_compiler(
        &repository_pack(),
        &build_dir(),
        "no-such-c-compiler",
    ) {
        Ok(_) => panic!("opened with no compiler"),
        Err(why) => why,
    };
    assert!(refused.contains("running the C compiler"), "{refused}");
}

#[test]
fn an_altered_kernel_gives_other_values_and_never_passes_for_the_first() {
    // The same pack with one thing wrong in its arithmetic, in every
    // kernel: the high part of a product is taken one bit too low. Its
    // manifest is made to match, so it opens and runs.
    let dir = changed_pack(
        "altered",
        same,
        |text| {
            assert!(text.contains(">>31l)"));
            text.replace(">>31l)", ">>30l)")
        },
        true,
    );
    let altered = KernelPack::open(&dir, &build_dir()).unwrap();
    let pack = pack();
    assert_ne!(altered.source_hash(), pack.source_hash());
    for log_size in SIZES {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        let coefficients = Lcg(3).column(1 << log_size);
        let want = stwo_evaluate(&coefficients, domain, &tree);
        let wrong = altered
            .evaluate(&coefficients, domain, &plain, Launch::Threads)
            .unwrap();
        assert!(wrong != want, "2^{log_size}: the altered kernels agree");
        // Built into the same directory, the two libraries are two.
        let right = pack
            .evaluate(&coefficients, domain, &plain, Launch::Threads)
            .unwrap();
        assert!(right == want);
    }
}

#[test]
fn a_size_with_a_layer_missing_is_not_a_size_the_pack_has() {
    // The manifest without one layer of 2^5: the pack opens, and has no
    // `evaluate` at that size, as a column or as a block.
    let dir = changed_pack(
        "layerless",
        |text| {
            let without: Vec<&str> = text
                .lines()
                .filter(|line| !line.contains("\"tinystark_evaluate_layer_5_2\""))
                .collect();
            assert_eq!(without.len() + 1, text.lines().count());
            without.join("\n")
        },
        same,
        false,
    );
    let pack = KernelPack::open(&dir, &build_dir()).unwrap();
    assert_eq!(pack.evaluate_log_sizes(), [3, 10, 18]);
    let (_, plain) = tree(10);
    let refused = pack
        .evaluate(&[1; 32], domain(5), &plain, Launch::Inline)
        .unwrap_err();
    assert!(
        refused.contains("no evaluate for columns of 2^5"),
        "{refused}"
    );
    let refused = pack
        .evaluate_in_blocks(&[1; 1024], domain(10), &plain, Launch::Inline, Some(5))
        .unwrap_err();
    assert!(refused.contains("no blocks of 2^5"), "{refused}");
}

// ---- a pack of any sizes, from outside the repository ----------------------------

/// Holds a pack named by `TINYSTARK_KERNEL_PACK` to the proof library at
/// every size it has, and times it against the proof library's two
/// backends. Not run unless asked for: the sizes go up to what the pack
/// has, and a pack of the sizes a proof uses is not kept in the repository.
#[test]
#[ignore = "needs a kernel pack: python -m tinystark kernels <dir> --log-sizes 5-22"]
fn a_pack_from_the_environment_is_the_proof_librarys_at_every_size() {
    use std::time::Instant;
    use stwo::prover::backend::simd::column::BaseColumn;
    use stwo::prover::backend::simd::SimdBackend;

    let dir = std::env::var("TINYSTARK_KERNEL_PACK").expect("TINYSTARK_KERNEL_PACK names a pack");
    let started = Instant::now();
    let pack = KernelPack::open(Path::new(&dir), &build_dir().join("environment")).unwrap();
    println!("opened in {:.2} s", started.elapsed().as_secs_f64());
    let sizes = pack.evaluate_log_sizes();
    assert!(!sizes.is_empty());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let best = |run: &mut dyn FnMut()| {
        (0..3)
            .map(|_| {
                let start = Instant::now();
                run();
                start.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    for log_size in sizes {
        let (tree, plain) = tree(log_size);
        let domain = domain(log_size);
        let mut rng = Lcg(log_size as u64);
        let mut all = vec![vec![P - 1; 1 << log_size], rng.column(1 << log_size)];
        for coefficients in &all {
            let want = stwo_evaluate(coefficients, domain, &tree);
            for launch in [Launch::Threads, Launch::Inline] {
                let got = pack.evaluate(coefficients, domain, &plain, launch).unwrap();
                assert!(got == want, "2^{log_size}, {launch:?}");
            }
        }

        // Times: one column, then sixteen at once.
        while all.len() < 16 {
            all.push(rng.column(1 << log_size));
        }
        let one = &all[1];
        // Every choice of block gives the same values.
        let whole = pack
            .evaluate_in_blocks(one, domain, &plain, Launch::Threads, None)
            .unwrap();
        for block in pack.evaluate_log_sizes() {
            if block < log_size && (block <= 6 || block % 4 == 2) {
                for launch in [Launch::Threads, Launch::Inline] {
                    let got = pack
                        .evaluate_in_blocks(one, domain, &plain, launch, Some(block))
                        .unwrap();
                    assert!(
                        got == whole,
                        "2^{log_size} in blocks of 2^{block}, {launch:?}"
                    );
                }
            }
        }
        let kernel_whole = best(&mut || {
            pack.evaluate_in_blocks(one, domain, &plain, Launch::Threads, None)
                .unwrap();
        });
        let kernel_one = best(&mut || {
            pack.evaluate(one, domain, &plain, Launch::Threads).unwrap();
        });
        let kernel_inline = best(&mut || {
            pack.evaluate(one, domain, &plain, Launch::Inline).unwrap();
        });
        let cpu_one = best(&mut || {
            stwo_evaluate(one, domain, &tree);
        });
        let simd_tree = SimdBackend::precompute_twiddles(domain.half_coset);
        let simd_polys: Vec<_> = all
            .iter()
            .map(|column| {
                let values = column.iter().map(|&v| BaseField::from_u32_unchecked(v));
                CircleCoefficients::<SimdBackend>::new(values.collect::<BaseColumn>())
            })
            .collect();
        let simd_one = best(&mut || {
            SimdBackend::evaluate(&simd_polys[1], domain, &simd_tree);
        });
        let borrowed: Vec<&[u32]> = all.iter().map(Vec::as_slice).collect();
        let kernel_many = best(&mut || {
            pack.evaluate_columns(&borrowed, domain, &plain, threads)
                .unwrap();
        });
        let simd_many = best(&mut || {
            for poly in &simd_polys {
                SimdBackend::evaluate(poly, domain, &simd_tree);
            }
        });
        println!(
            "{{\"log_size\": {log_size}, \"identical\": true, \"kernel_whole_layers_ms\": {:.3}, \
             \"kernel_ms\": {:.3}, \"kernel_one_thread_ms\": {:.3}, \"stwo_cpu_ms\": {:.3}, \"stwo_simd_ms\": {:.3}, \
             \"kernel_16_columns_ms\": {:.3}, \"stwo_simd_16_columns_ms\": {:.3}}}",
            kernel_whole * 1e3,
            kernel_one * 1e3,
            kernel_inline * 1e3,
            cpu_one * 1e3,
            simd_one * 1e3,
            kernel_many * 1e3,
            simd_many * 1e3
        );
    }
}
