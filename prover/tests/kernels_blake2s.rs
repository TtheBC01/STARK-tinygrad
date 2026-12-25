//! The tinygrad backend's hashing, held to the proof library's own hashes.
//!
//! The pack in `tests/data/kernels` has BLAKE2s's compression function as
//! tinygrad wrote it. `KernelPack::blake2s_leaves` and
//! `KernelPack::blake2s_next_layer` make a Merkle tree's leaves and layers
//! with it. Here each is compared with the proof library's two backends: the
//! CPU one, which hashes a leaf at a time with the `blake2` crate, and the
//! SIMD one, which is what a proof is made with.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, pack, refusal, replaced, same, Lcg};
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleHasher;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::CpuBackend;
use stwo::prover::vcs_lifted::ops::MerkleOpsLifted;
use stwo::prover::vcs_lifted::prover::MerkleProverLifted;
use tinystark_prover::kernels::KernelPack;

type Hasher = Blake2sMerkleHasher;

/// The values as the proof library's elements, each held as it is given:
/// nothing here reduces one.
fn elements(column: &[u32]) -> Vec<BaseField> {
    column
        .iter()
        .map(|&value| BaseField::from_u32_unchecked(value))
        .collect()
}

fn cpu_leaves(columns: &[Vec<u32>], lifting_log_size: u32) -> Vec<Blake2sHash> {
    let columns: Vec<Vec<BaseField>> = columns.iter().map(|column| elements(column)).collect();
    let columns: Vec<&Vec<BaseField>> = columns.iter().collect();
    <CpuBackend as MerkleOpsLifted<Hasher>>::build_leaves(&columns, lifting_log_size)
}

fn simd_leaves(columns: &[Vec<u32>], lifting_log_size: u32) -> Vec<Blake2sHash> {
    let columns: Vec<BaseColumn> = columns
        .iter()
        .map(|column| BaseColumn::from_cpu(&elements(column)))
        .collect();
    let columns: Vec<&BaseColumn> = columns.iter().collect();
    <SimdBackend as MerkleOpsLifted<Hasher>>::build_leaves(&columns, lifting_log_size)
}

fn kernel_leaves(
    pack: &KernelPack,
    columns: &[Vec<u32>],
    lifting_log_size: u32,
    threads: usize,
) -> Vec<Blake2sHash> {
    let columns: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
    pack.blake2s_leaves(&columns, lifting_log_size, threads)
        .unwrap()
}

/// The leaves by the kernels, on one thread and on several, and by both of
/// the proof library's backends: all the same.
///
/// Every result is kept until all are made. The kernels write their hashes
/// into memory that is new to them, and memory a right result was just
/// freed from still has the right hashes in it: a kernel that left rows
/// unwritten there would pass.
fn same_leaves(pack: &KernelPack, columns: &[Vec<u32>], lifting_log_size: u32, what: &str) {
    let want = cpu_leaves(columns, lifting_log_size);
    let simd = simd_leaves(columns, lifting_log_size);
    assert!(
        simd == want,
        "{what}: the proof library's two backends differ"
    );
    let mut kept = Vec::new();
    for threads in [5, 1] {
        let got = kernel_leaves(pack, columns, lifting_log_size, threads);
        assert_eq!(got.len(), want.len(), "{what}");
        if let Some(leaf) = (0..want.len()).find(|&leaf| got[leaf] != want[leaf]) {
            panic!(
                "{what}, {threads} threads: leaf {leaf} of {} differs",
                want.len()
            );
        }
        kept.push(got);
    }
}

/// Random columns of the given sizes, as powers of two.
fn columns_of(log_sizes: &[u32], seed: u64) -> Vec<Vec<u32>> {
    let mut rng = Lcg(seed);
    log_sizes
        .iter()
        .map(|&log_size| rng.column(1 << log_size))
        .collect()
}

#[test]
fn the_pack_in_the_repository_hashes() {
    let pack = pack();
    assert!(pack.has_blake2s());
    assert_eq!(pack.blake2s_log_rows(), [0, 3, 10]);
}

#[test]
fn a_pack_counts_the_compressions_it_does() {
    // A row through one block of its hash is one compression, of leaves or
    // of layers. This pack is the test's own, so the counts are exact.
    let pack = pack();
    assert_eq!(pack.blake2s_compressions(), (0, 0));
    // 16 rows of 3 columns: one block each.
    kernel_leaves(&pack, &columns_of(&[4; 3], 1), 4, 1);
    assert_eq!(pack.blake2s_compressions(), (16, 0));
    // 2 columns of 4 values and 31 of 2^11, in three blocks: the first is
    // hashed at 2^11 rows, with the small columns lifted, and so are the
    // other two. Then the tree is larger, which hashes nothing more.
    let log_sizes = [vec![2; 2], vec![11; 31]].concat();
    kernel_leaves(&pack, &columns_of(&log_sizes, 2), 13, 3);
    assert_eq!(pack.blake2s_compressions(), (16 + 3 * 2048, 0));
    // 17 columns of 4 values and 1 of 2^9: a block at 4 rows, then one at
    // 2^9 rows.
    let log_sizes = [vec![2; 17], vec![9; 1]].concat();
    kernel_leaves(&pack, &columns_of(&log_sizes, 3), 9, 1);
    let leaves = 16 + 3 * 2048 + 4 + 512;
    assert_eq!(pack.blake2s_compressions(), (leaves, 0));
    // A layer of 64 hashes: 32 pairs. And of nothing: one block.
    pack.blake2s_next_layer(&layer_of(64, 1), 2).unwrap();
    assert_eq!(pack.blake2s_compressions(), (leaves, 32));
    pack.blake2s_leaves(&[], 3, 1).unwrap();
    assert_eq!(pack.blake2s_compressions(), (leaves + 1, 32));
    // What is refused hashes nothing.
    assert!(pack.blake2s_leaves(&[&[1u32; 3][..]], 3, 1).is_err());
    assert!(pack.blake2s_next_layer(&layer_of(3, 1), 1).is_err());
    assert_eq!(pack.blake2s_compressions(), (leaves + 1, 32));
}

#[test]
fn leaves_of_columns_of_one_size_are_the_proof_librarys() {
    let pack = pack();
    // One compression, exactly one, one and a word, and several: the last
    // block of a hash is full, or has one word, or is anything between.
    let counts = [1, 2, 15, 16, 17, 31, 32, 33, 50];
    for log_size in 1..=13u32 {
        for (index, &count) in counts.iter().enumerate() {
            // Every count at the small sizes; one in turn at the large.
            if log_size > 8 && index != log_size as usize % counts.len() {
                continue;
            }
            let columns = columns_of(&vec![log_size; count], u64::from(log_size) * 100 + 7);
            let what = format!("{count} columns of 2^{log_size}");
            same_leaves(&pack, &columns, log_size, &what);
        }
    }
}

#[test]
fn a_tree_larger_than_its_columns_has_each_hash_for_a_run_of_leaves() {
    let pack = pack();
    for (log_size, lifting) in [(1, 2), (1, 6), (3, 4), (5, 9), (10, 12), (12, 16)] {
        for count in [1, 16, 20] {
            let columns = columns_of(&vec![log_size; count], 11 + u64::from(lifting));
            let what = format!("{count} columns of 2^{log_size} in a tree of 2^{lifting}");
            same_leaves(&pack, &columns, lifting, &what);
        }
    }
}

#[test]
fn leaves_of_columns_of_many_sizes_are_the_proof_librarys() {
    let pack = pack();
    let repeat = |log_size: u32, count: usize| vec![log_size; count];
    let cases: Vec<(Vec<u32>, u32)> = vec![
        // Sizes that change inside the first compression.
        (vec![1, 1, 1, 2, 2, 3], 3),
        (vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 11),
        // A size that changes inside a later compression, twice.
        ([repeat(2, 17), repeat(5, 20), repeat(9, 3)].concat(), 9),
        // Sizes that change exactly where a compression ends.
        ([repeat(3, 32), repeat(12, 1)].concat(), 12),
        ([repeat(4, 16), repeat(6, 16), repeat(8, 16)].concat(), 10),
        // A last compression that is full, after sizes that changed.
        ([repeat(2, 5), repeat(7, 27)].concat(), 7),
        ([repeat(4, 5), repeat(13, 30)].concat(), 13),
        ([repeat(9, 3), repeat(12, 40)].concat(), 14),
        // Large enough for several threads to have rows of their own: in
        // one run of compressions, in two with the states lifted between
        // them, and with the columns of the first sixteen lifted.
        (repeat(14, 20), 14),
        ([repeat(14, 17), repeat(15, 18)].concat(), 15),
        ([repeat(3, 2), repeat(11, 7), repeat(15, 9)].concat(), 16),
        // One small column and a long run of large ones.
        ([repeat(1, 1), repeat(11, 47)].concat(), 11),
    ];
    for (index, (log_sizes, lifting)) in cases.iter().enumerate() {
        let columns = columns_of(log_sizes, 1000 + index as u64);
        same_leaves(&pack, &columns, *lifting, &format!("case {index}"));
    }
    // And sizes at random, in order.
    let mut rng = Lcg(77);
    for round in 0..40 {
        let count = 1 + rng.element() as usize % 60;
        let mut log_sizes: Vec<u32> = (0..count).map(|_| 1 + rng.element() % 10).collect();
        log_sizes.sort_unstable();
        let lifting = log_sizes[count - 1] + rng.element() % 3;
        let columns = columns_of(&log_sizes, 2000 + round);
        let what = format!("round {round}: sizes {log_sizes:?} in a tree of 2^{lifting}");
        same_leaves(&pack, &columns, lifting, &what);
    }
}

#[test]
fn a_value_is_hashed_as_it_is_held() {
    // Zero held as P, which the SIMD backend may do; every bit set, where
    // every addition of the hash wraps; and zero.
    let pack = pack();
    let len = 1 << 10;
    let mut rng = Lcg(5);
    let mut columns: Vec<Vec<u32>> = Vec::new();
    for fill in [P, u32::MAX, 0, P - 1, 0x8000_0000] {
        columns.push(vec![fill; len]);
        columns.push(
            (0..len)
                .map(|row| if row % 3 == 0 { fill } else { rng.element() })
                .collect(),
        );
    }
    columns.extend((0..23).map(|_| rng.column(len)));
    same_leaves(&pack, &columns, 10, "edge values");
    // P and zero are two values to a hash, as they are to the proof library.
    let zeros = kernel_leaves(&pack, &[vec![0; 16]], 4, 1);
    let ps = kernel_leaves(&pack, &[vec![P; 16]], 4, 1);
    assert!(zeros != ps);
    assert!(ps == simd_leaves(&[vec![P; 16]], 4));
    // All ones in every word of every block.
    let ones: Vec<Vec<u32>> = vec![vec![u32::MAX; 64]; 33];
    same_leaves(&pack, &ones, 6, "all ones");
}

#[test]
fn no_columns_are_one_hash_of_nothing() {
    let pack = pack();
    for lifting in [0, 5] {
        let got = pack.blake2s_leaves(&[], lifting, 3).unwrap();
        assert_eq!(got.len(), 1);
        assert!(got == <CpuBackend as MerkleOpsLifted<Hasher>>::build_leaves(&[], lifting));
        assert!(got == <SimdBackend as MerkleOpsLifted<Hasher>>::build_leaves(&[], lifting));
    }
}

/// A layer of hashes that are not hashes of anything: any 32 bytes.
fn layer_of(len: usize, seed: u64) -> Vec<Blake2sHash> {
    let mut rng = Lcg(seed);
    (0..len)
        .map(|index| {
            let mut bytes = [0u8; 32];
            for byte in &mut bytes {
                *byte = match (seed + index as u64) % 5 {
                    0 => 0xff,
                    1 => 0,
                    _ => rng.element() as u8,
                };
            }
            Blake2sHash(bytes)
        })
        .collect()
}

#[test]
fn the_next_layer_is_the_proof_librarys() {
    let pack = pack();
    for log_size in 1..=15u32 {
        let layer = layer_of(1 << log_size, u64::from(log_size));
        let want = <CpuBackend as MerkleOpsLifted<Hasher>>::build_next_layer(&layer);
        let simd = <SimdBackend as MerkleOpsLifted<Hasher>>::build_next_layer(&layer);
        assert!(
            simd == want,
            "2^{log_size}: the proof library's two backends differ"
        );
        // Kept, as `same_leaves` keeps them. A layer of 2^14 hashes and
        // more is made on several threads.
        let mut kept = Vec::new();
        for threads in [7, 1] {
            let got = pack.blake2s_next_layer(&layer, threads).unwrap();
            assert!(got == want, "a layer of 2^{log_size}, {threads} threads");
            kept.push(got);
        }
    }
}

#[test]
fn a_whole_tree_has_the_proof_librarys_root() {
    // Columns of three sizes, given out of order as a caller of the proof
    // library may, in a tree larger than the largest.
    let pack = pack();
    let lifting = 12;
    let columns = columns_of(
        &[
            9, 3, 3, 11, 9, 9, 3, 11, 11, 11, 9, 3, 11, 11, 3, 9, 11, 9, 9,
        ],
        31,
    );
    let cpu: Vec<Vec<BaseField>> = columns.iter().map(|column| elements(column)).collect();
    let tree = MerkleProverLifted::<CpuBackend, Hasher>::commit(cpu.iter().collect(), lifting, 0);

    let mut sorted: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
    sorted.sort_by_key(|column| column.len());
    let mut layers = vec![pack.blake2s_leaves(&sorted, lifting, 4).unwrap()];
    while layers[layers.len() - 1].len() > 1 {
        let next = pack
            .blake2s_next_layer(&layers[layers.len() - 1], 4)
            .unwrap();
        layers.push(next);
    }
    layers.reverse();
    assert_eq!(layers.len(), tree.layers.len());
    for (ours, theirs) in layers.iter().zip(&tree.layers) {
        assert!(ours == theirs, "the layer of {} hashes", theirs.len());
    }
    assert!(layers[0][0] == tree.root());
}

/// The pack without the manifest's records of the compression kernels for
/// these numbers of rows.
fn without_rows(name: &str, log_rows: &[u32]) -> KernelPack {
    let dir = changed_pack(
        name,
        |text| {
            let kept: Vec<&str> = text
                .lines()
                .filter(|line| {
                    !log_rows
                        .iter()
                        .any(|log| line.contains(&format!("\"tinystark_blake2s_compress_{log}\"")))
                })
                .collect();
            assert_eq!(kept.len() + log_rows.len(), text.lines().count());
            kept.join("\n")
        },
        same,
        false,
    );
    KernelPack::open(&dir, &build_dir()).unwrap()
}

#[test]
fn any_kernels_that_include_the_one_for_a_row_give_the_same_hashes() {
    // Enough rows for several threads, in the hashing and in the lift to
    // the tree's size.
    let log_sizes = [vec![2; 3], vec![6; 18], vec![14; 20]].concat();
    let columns = columns_of(&log_sizes, 9);
    let want = cpu_leaves(&columns, 15);
    let layer = layer_of(1 << 15, 3);
    let next = <CpuBackend as MerkleOpsLifted<Hasher>>::build_next_layer(&layer);
    // Kept, as `same_leaves` keeps them.
    let mut kept = Vec::new();
    for (name, missing, has) in [
        ("rows-all", &[][..], &[0, 3, 10][..]),
        ("rows-one", &[3, 10][..], &[0][..]),
        ("rows-eight", &[10][..], &[0, 3][..]),
        ("rows-block", &[3][..], &[0, 10][..]),
    ] {
        let pack = without_rows(name, missing);
        assert_eq!(pack.blake2s_log_rows(), has);
        for threads in [4, 1] {
            let leaves = kernel_leaves(&pack, &columns, 15, threads);
            assert!(leaves == want, "{name}, {threads} threads");
            let layer = pack.blake2s_next_layer(&layer, threads).unwrap();
            assert!(layer == next, "{name}, {threads} threads");
            kept.push((leaves, layer));
        }
    }
    // Without the kernel for one row, some number of rows cannot be done:
    // the pack does not hash at all.
    let pack = without_rows("rows-none", &[0]);
    assert!(!pack.has_blake2s());
    let refused = pack.blake2s_leaves(&[&[1, 2][..]], 1, 1).unwrap_err();
    assert!(refused.contains("single row"), "{refused}");
    let refused = pack.blake2s_next_layer(&layer, 1).unwrap_err();
    assert!(refused.contains("single row"), "{refused}");
}

#[test]
fn columns_that_are_not_a_trees_are_refused() {
    let pack = pack();
    let refused = |columns: &[&[u32]], lifting: u32| -> String {
        pack.blake2s_leaves(columns, lifting, 1).unwrap_err()
    };
    let (two, four, eight) = ([1u32; 2], [1u32; 4], [1u32; 8]);
    // Out of order.
    assert!(refused(&[&four, &two], 3).contains("in order of size"));
    // One value, which the proof library does not take either.
    assert!(refused(&[&two[..1]], 3).contains("at least 2 values"));
    // Not a power of two.
    assert!(refused(&[&eight[..6]], 3).contains("powers of two"));
    // Larger than the tree.
    assert!(refused(&[&two, &eight], 2).contains("for 4 leaves"));
    // And they are taken when they are a tree's.
    assert!(pack.blake2s_leaves(&[&two, &four, &eight], 3, 1).is_ok());

    for len in [0, 1, 3, 6] {
        let refused = pack.blake2s_next_layer(&layer_of(len, 1), 1).unwrap_err();
        assert!(refused.contains("no next layer"), "{refused}");
    }
}

#[test]
fn a_compression_that_is_not_this_provers_is_refused() {
    let one = "\"operation\": \"blake2s_compress\", \"log_size\": 0, ";
    let cases: [(&str, &'static str, &'static str, &str); 9] = [
        (
            "b-rows",
            "\"operation\": \"blake2s_compress\", \"log_size\": 10, ",
            "\"operation\": \"blake2s_compress\", \"log_size\": 13, ",
            "no compression of 2^13 rows",
        ),
        (
            "b-layer",
            one,
            "\"operation\": \"blake2s_compress\", \"log_size\": 0, \"layer\": 0, ",
            "it has no layer",
        ),
        (
            // A record of the format before this one, which said how many
            // times a kernel is launched: every kernel is launched once.
            "b-launches",
            "compress_0\", \"arguments\"",
            "compress_0\", \"launches\": 2, \"takes_part\": true, \"arguments\"",
            "unknown field",
        ),
        (
            "b-output",
            "{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 8}",
            "{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 16}",
            "does not take",
        ),
        (
            "b-parameters",
            "{\"role\": \"parameters\", \"dtype\": \"uint32\", \"size\": 2}",
            "{\"role\": \"parameters\", \"dtype\": \"uint32\", \"size\": 3}",
            "does not take",
        ),
        (
            "b-dtype",
            "{\"role\": \"state\", \"dtype\": \"uint32\"",
            "{\"role\": \"state\", \"dtype\": \"int32\"",
            "does not take",
        ),
        (
            // One word of the message twice, and another not at all.
            "b-twice",
            "{\"role\": \"message_6\", \"dtype\": \"uint32\", \"size\": 1}",
            "{\"role\": \"message_5\", \"dtype\": \"uint32\", \"size\": 1}",
            "does not take",
        ),
        (
            "b-fewer",
            "{\"role\": \"message_7\", \"dtype\": \"uint32\", \"size\": 1}, ",
            "",
            "does not take",
        ),
        (
            // The states of another number of rows.
            "b-state",
            "{\"role\": \"state\", \"dtype\": \"uint32\", \"size\": 64}",
            "{\"role\": \"state\", \"dtype\": \"uint32\", \"size\": 8}",
            "does not take",
        ),
    ];
    for (name, old, new, says) in cases {
        let dir = changed_pack(name, replaced(old, new), same, false);
        let refused = refusal(&dir);
        assert!(refused.contains(says), "{name}: {refused}");
    }
    // Two kernels for one number of rows.
    let dir = changed_pack(
        "b-two",
        |text| {
            let record = text
                .lines()
                .find(|line| line.contains("\"tinystark_blake2s_compress_0\""))
                .unwrap()
                .to_string();
            text.replacen(&record, &format!("{record}\n{record}"), 1)
        },
        same,
        false,
    );
    let refused = refusal(&dir);
    assert!(
        refused.contains("two kernels for the compression of 2^0 rows"),
        "{refused}"
    );
}

#[test]
fn an_altered_compression_gives_other_hashes() {
    // The same pack with one rotation of the hash a bit off, in every
    // kernel. Its manifest is made to match, so it opens and runs.
    let dir = changed_pack(
        "b-altered",
        same,
        |text| {
            assert!(text.contains(">>12u)|"));
            text.replace(">>12u)|", ">>13u)|")
        },
        true,
    );
    let altered = KernelPack::open(&dir, &build_dir()).unwrap();
    let pack = pack();
    for log_size in [1, 4, 11] {
        let columns = columns_of(&[log_size; 3], 4);
        let want = cpu_leaves(&columns, log_size);
        let wrong = kernel_leaves(&altered, &columns, log_size, 1);
        assert!(
            wrong.iter().zip(&want).all(|(wrong, want)| wrong != want),
            "2^{log_size}: a hash of the altered kernels agrees"
        );
        assert!(kernel_leaves(&pack, &columns, log_size, 1) == want);
        let layer = layer_of(2 << log_size, 8);
        let want = <CpuBackend as MerkleOpsLifted<Hasher>>::build_next_layer(&layer);
        let wrong = altered.blake2s_next_layer(&layer, 1).unwrap();
        assert!(wrong.iter().zip(&want).all(|(wrong, want)| wrong != want));
    }
}

// ---- timings ----------------------------------------------------------------

/// Times the kernels' hashing against the SIMD backend's, on one thread and
/// on all, and holds each timed result to the SIMD backend's. Not run
/// unless asked for: it hashes a few hundred megabytes.
///
/// `RAYON_NUM_THREADS=1` makes the SIMD backend's side one thread; the
/// kernels' side is told its threads here.
#[test]
#[ignore = "a timing: cargo test --release --features tinygrad-backend --test kernels_blake2s -- --ignored --nocapture"]
fn hashing_is_timed_against_the_proof_librarys() {
    use std::time::Instant;

    let pack = pack();
    let simd_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|text| text.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let best = |run: &mut dyn FnMut()| -> f64 {
        (0..3)
            .map(|_| {
                let started = Instant::now();
                run();
                started.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    };
    for (log_size, count) in [(14u32, 64usize), (18, 64), (20, 64), (16, 300), (20, 16)] {
        let columns = columns_of(&vec![log_size; count], 1);
        let simd: Vec<BaseColumn> = columns
            .iter()
            .map(|column| BaseColumn::from_cpu(&elements(column)))
            .collect();
        let simd: Vec<&BaseColumn> = simd.iter().collect();
        let slices: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
        let mut want = Vec::new();
        let simd_ms = best(&mut || {
            want = <SimdBackend as MerkleOpsLifted<Hasher>>::build_leaves(&simd, log_size);
        });
        let mut got = Vec::new();
        let kernels_ms = best(&mut || {
            got = pack
                .blake2s_leaves(&slices, log_size, simd_threads)
                .unwrap();
        });
        let identical = got == want;
        println!(
            "{{\"operation\": \"leaves\", \"log_size\": {log_size}, \"columns\": {count}, \
             \"threads\": {simd_threads}, \"identical\": {identical}, \
             \"kernels_ms\": {kernels_ms:.3}, \"simd_ms\": {simd_ms:.3}}}"
        );
        assert!(identical);

        let mut next = Vec::new();
        let simd_ms = best(&mut || {
            next = <SimdBackend as MerkleOpsLifted<Hasher>>::build_next_layer(&want);
        });
        let mut ours = Vec::new();
        let kernels_ms = best(&mut || {
            ours = pack.blake2s_next_layer(&got, simd_threads).unwrap();
        });
        let identical = ours == next;
        println!(
            "{{\"operation\": \"next_layer\", \"log_size\": {}, \"threads\": {simd_threads}, \
             \"identical\": {identical}, \"kernels_ms\": {kernels_ms:.3}, \
             \"simd_ms\": {simd_ms:.3}}}",
            log_size - 1
        );
        assert!(identical);
    }
}
