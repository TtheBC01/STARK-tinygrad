//! The tinygrad backend's FFT kernels, held to the proof library's SIMD
//! backend word for word: `interpolate` and `evaluate` for columns of any
//! size.
//!
//! "Word for word" is more than "value for value". The SIMD backend holds
//! values in `[0, P]`, where P stands for zero, and hashes what it holds: a
//! result that is P where that backend has zero would be another Merkle
//! root. So columns here hold P, and what comes out is compared as held.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, pack, same, Lcg};

use stwo::core::fields::m31::{BaseField, P};
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::core::poly::utils::domain_line_twiddles_from_tree;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::circle::{CircleCoefficients, CircleEvaluation, PolyOps};
use stwo::prover::poly::twiddles::{TwiddleBuffer, TwiddleTree};
use stwo::prover::poly::BitReversedOrder;
use tinystark_prover::kernels::{Evaluation, Interpolation, KernelPack};

type Tree = TwiddleTree<SimdBackend>;

fn domain(log_size: u32) -> CircleDomain {
    CanonicCoset::new(log_size).circle_domain()
}

fn tree(log_size: u32) -> Tree {
    SimdBackend::precompute_twiddles(domain(log_size).half_coset)
}

/// A column of the SIMD backend that holds exactly these words.
fn held(words: &[u32]) -> BaseColumn {
    let values: Vec<BaseField> = words
        .iter()
        .map(|&word| BaseField::from_u32_unchecked(word))
        .collect();
    BaseColumn::from_cpu(&values)
}

/// The words a column of the SIMD backend holds, nothing reduced.
fn words(column: &BaseColumn) -> Vec<u32> {
    column.as_slice().iter().map(|value| value.0).collect()
}

/// The proof library's own `interpolate`, on its SIMD backend.
fn stwo_interpolate(values: &[u32], domain: CircleDomain, tree: &Tree) -> Vec<u32> {
    let evaluation =
        CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(domain, held(values));
    words(&SimdBackend::interpolate(evaluation, tree).coeffs)
}

/// The proof library's own `evaluate`, on its SIMD backend.
fn stwo_evaluate(coefficients: &[u32], domain: CircleDomain, tree: &Tree) -> Vec<u32> {
    let poly = CircleCoefficients::<SimdBackend>::new(held(coefficients));
    words(&SimdBackend::evaluate(&poly, domain, tree).values)
}

fn inverse_size(domain: CircleDomain) -> u32 {
    BaseField::from(domain.size()).inverse().0
}

fn interpolate(
    pack: &KernelPack,
    values: &[u32],
    domain: CircleDomain,
    tree: &Tree,
    threads: usize,
) -> Vec<u32> {
    let mut values = values.to_vec();
    // Not zero to begin with: a place that is left unwritten shows.
    let mut coefficients = vec![0xDEAD_BEEF; values.len()];
    let mut columns = [Interpolation {
        values: &mut values,
        coefficients: &mut coefficients,
        line: domain_line_twiddles_from_tree(domain, &tree.itwiddles),
        inverse_size: inverse_size(domain),
    }];
    pack.interpolate_columns(&mut columns, threads).unwrap();
    coefficients
}

fn evaluate(
    pack: &KernelPack,
    coefficients: &[u32],
    domain: CircleDomain,
    tree: &Tree,
    threads: usize,
) -> Vec<u32> {
    let mut evaluations = vec![0xDEAD_BEEF; domain.size()];
    let mut columns = [Evaluation {
        coefficients,
        evaluations: &mut evaluations,
        line: domain_line_twiddles_from_tree(domain, &tree.twiddles),
    }];
    pack.evaluate_columns(&mut columns, threads).unwrap();
    evaluations
}

/// Columns that between them reach the arithmetic's edges. P is zero as the
/// SIMD backend may hold it; P - 1 is the largest element, where every
/// product and every sum is as large as it gets.
fn columns(len: usize, seed: u64) -> Vec<(&'static str, Vec<u32>)> {
    let mut rng = Lcg(seed);
    // Mostly zero, in both of its forms, with a few values between: the
    // butterflies whose result depends on which zero they are given.
    let sparse = |rng: &mut Lcg| -> Vec<u32> {
        (0..len)
            .map(|_| match rng.element() % 8 {
                0..=2 => 0,
                3..=5 => P,
                6 => 1,
                _ => rng.element(),
            })
            .collect()
    };
    vec![
        ("the largest element", vec![P - 1; len]),
        ("zero", vec![0; len]),
        ("zero held as P", vec![P; len]),
        (
            "P and zero in turn",
            (0..len).map(|i| if i % 2 == 0 { P } else { 0 }).collect(),
        ),
        (
            "zero and P in turn",
            (0..len).map(|i| if i % 2 == 0 { 0 } else { P }).collect(),
        ),
        (
            "one and the largest",
            (0..len)
                .map(|i| if i % 3 == 0 { 1 } else { P - 1 })
                .collect(),
        ),
        ("mostly zeros", sparse(&mut rng)),
        ("mostly zeros again", sparse(&mut rng)),
        ("random", rng.column(len)),
        (
            "random with P",
            rng.column(len)
                .into_iter()
                .enumerate()
                .map(|(i, value)| if i % 5 == 0 { P } else { value })
                .collect(),
        ),
    ]
}

// ---- the two transforms ----------------------------------------------------

/// 2^5 is the smallest column the kernels are for. To 2^14 a column is one
/// piece; above it the low layers are done in blocks and the high ones in a
/// second pass; above 2^16 the coefficients are kept transposed.
const SIZES: std::ops::RangeInclusive<u32> = 5..=19;

#[test]
fn interpolate_is_the_proof_librarys_word_for_word() {
    let pack = pack();
    let tree = tree(*SIZES.end());
    for log_size in SIZES {
        let domain = domain(log_size);
        for (name, values) in columns(1 << log_size, log_size as u64) {
            let want = stwo_interpolate(&values, domain, &tree);
            for threads in [1, 5] {
                let got = interpolate(&pack, &values, domain, &tree, threads);
                assert!(
                    got == want,
                    "2^{log_size}, {name}, {threads} threads: not the proof library's coefficients"
                );
            }
            // The SIMD backend's coefficients are all below P, whatever
            // went in.
            assert!(want.iter().all(|&word| word < P), "2^{log_size}, {name}");
        }
    }
}

#[test]
fn evaluate_is_the_proof_librarys_word_for_word() {
    let pack = pack();
    let tree = tree(*SIZES.end() + 2);
    for log_size in SIZES {
        // On the polynomial's own domain, and on ones two and four times
        // its size, which is how a commitment evaluates.
        for log_blowup in 0..=2 {
            let domain = domain(log_size + log_blowup);
            for (name, coefficients) in columns(1 << log_size, (log_size * 8 + log_blowup) as u64) {
                if log_size + log_blowup > 19 && !name.starts_with("random") {
                    continue;
                }
                let want = stwo_evaluate(&coefficients, domain, &tree);
                for threads in [1, 5] {
                    let got = evaluate(&pack, &coefficients, domain, &tree, threads);
                    assert!(
                        got == want,
                        "2^{log_size} on 2^{}, {name}, {threads} threads: not the proof \
                         library's evaluations",
                        log_size + log_blowup
                    );
                }
            }
        }
    }
}

#[test]
fn an_evaluation_holds_p_where_the_proof_librarys_does() {
    // That the comparison above is of words: with coefficients that hold P
    // the SIMD backend's evaluations hold P somewhere, and zero elsewhere.
    // The kernels agreed with every one of them.
    let pack = pack();
    let tree = tree(12);
    let mut some = 0;
    for log_size in [5, 8, 12] {
        let domain = domain(log_size);
        for (name, coefficients) in columns(1 << log_size, 99) {
            let want = stwo_evaluate(&coefficients, domain, &tree);
            assert!(evaluate(&pack, &coefficients, domain, &tree, 1) == want);
            let (p, zero) = (
                want.iter().filter(|&&word| word == P).count(),
                want.iter().filter(|&&word| word == 0).count(),
            );
            if p > 0 && zero > 0 {
                some += 1;
            }
            // From coefficients below P nothing comes out as P: a column
            // that was interpolated is evaluated to values below P.
            if coefficients.iter().all(|&word| word < P) {
                assert_eq!(p, 0, "2^{log_size}, {name}");
            }
        }
    }
    assert!(some >= 6, "{some} columns with both zeros");
}

#[test]
fn interpolate_and_evaluate_undo_one_another() {
    let pack = pack();
    let tree = tree(18);
    for log_size in [5, 9, 14, 15, 17, 18] {
        let domain = domain(log_size);
        let values = Lcg(log_size as u64).column(1 << log_size);
        let coefficients = interpolate(&pack, &values, domain, &tree, 3);
        assert!(evaluate(&pack, &coefficients, domain, &tree, 3) == values);
    }
}

#[test]
fn a_column_of_three_passes_is_the_proof_librarys() {
    // 2^25 values: the low fourteen layers, ten more, and one more.
    let log_size = 25;
    let pack = pack();
    let tree = tree(log_size);
    let domain = domain(log_size);
    let values = Lcg(25).column(1 << log_size);
    let coefficients = stwo_interpolate(&values, domain, &tree);
    assert!(interpolate(&pack, &values, domain, &tree, 16) == coefficients);
    assert!(evaluate(&pack, &coefficients, domain, &tree, 16) == values);
    assert!(stwo_evaluate(&coefficients, domain, &tree) == values);
}

#[test]
fn a_larger_twiddle_tree_serves_a_smaller_domain() {
    // The prover has one tree, for its largest domain.
    let pack = pack();
    let large = tree(17);
    for log_size in [5, 11, 15] {
        let domain = domain(log_size);
        let own = tree(log_size);
        let values = Lcg(7).column(1 << log_size);
        let coefficients = interpolate(&pack, &values, domain, &own, 1);
        assert!(interpolate(&pack, &values, domain, &large, 1) == coefficients);
        assert!(stwo_interpolate(&values, domain, &large) == coefficients);
        let evaluations = evaluate(&pack, &coefficients, domain, &own, 1);
        assert!(evaluate(&pack, &coefficients, domain, &large, 1) == evaluations);
    }
}

#[test]
fn a_domain_that_is_part_of_a_larger_one_is_interpolated_with_its_share_of_the_twiddles() {
    // As the proof library interpolates the composition polynomial: on the
    // first part of a domain several times larger, with the twiddles taken
    // out of the larger domain's.
    let pack = pack();
    let large = tree(20);
    for (log_size, log_expansion) in [(6, 1), (10, 2), (15, 1), (17, 2)] {
        let committed = domain(log_size + log_expansion);
        let part = committed.split(log_expansion).0;
        let own = Tree {
            root_coset: part.half_coset,
            twiddles: TwiddleBuffer::empty(),
            itwiddles: large
                .itwiddles
                .extract_subdomain_twiddles(committed.log_size(), part.log_size()),
        };
        for (name, values) in columns(1 << log_size, 5) {
            let want = stwo_interpolate(&values, part, &own);
            let got = interpolate(&pack, &values, part, &own, 2);
            assert!(
                got == want,
                "2^{log_size} of 2^{log_expansion} parts, {name}"
            );
        }
    }
}

// ---- many columns ----------------------------------------------------------

#[test]
fn many_columns_of_many_sizes_are_each_done() {
    let pack = pack();
    let tree = tree(19);
    let sizes = [17, 5, 12, 12, 16, 9, 5, 14, 15, 13, 17, 6, 10, 11, 18, 7];
    let mut rng = Lcg(31);
    let all: Vec<Vec<u32>> = sizes.iter().map(|&log| rng.column(1 << log)).collect();
    // More columns than threads, as many, fewer, and one thread.
    for threads in [1, 3, 16, 64] {
        let mut values = all.clone();
        let mut made: Vec<Vec<u32>> = all.iter().map(|column| vec![7; column.len()]).collect();
        let mut columns: Vec<Interpolation<'_>> = values
            .iter_mut()
            .zip(&mut made)
            .zip(sizes)
            .map(|((values, made), log_size)| Interpolation {
                values,
                coefficients: made,
                line: domain_line_twiddles_from_tree(domain(log_size), &tree.itwiddles),
                inverse_size: inverse_size(domain(log_size)),
            })
            .collect();
        pack.interpolate_columns(&mut columns, threads).unwrap();
        drop(columns);
        for ((column, made), log_size) in all.iter().zip(&made).zip(sizes) {
            let want = stwo_interpolate(column, domain(log_size), &tree);
            assert!(*made == want, "2^{log_size} of many, {threads} threads");
        }

        // And back, each on a domain twice its size.
        let mut evaluations: Vec<Vec<u32>> = made
            .iter()
            .map(|column| vec![7; 2 * column.len()])
            .collect();
        let mut columns: Vec<Evaluation<'_>> = made
            .iter()
            .zip(&mut evaluations)
            .zip(sizes)
            .map(|((coefficients, evaluations), log_size)| Evaluation {
                coefficients,
                evaluations,
                line: domain_line_twiddles_from_tree(domain(log_size + 1), &tree.twiddles),
            })
            .collect();
        pack.evaluate_columns(&mut columns, threads).unwrap();
        drop(columns);
        for ((coefficients, evaluations), log_size) in made.iter().zip(&evaluations).zip(sizes) {
            let want = stwo_evaluate(coefficients, domain(log_size + 1), &tree);
            assert!(
                *evaluations == want,
                "2^{log_size} of many, {threads} threads"
            );
        }
    }
    // No columns is no work.
    pack.interpolate_columns(&mut [], 4).unwrap();
    pack.evaluate_columns(&mut [], 4).unwrap();
}

#[test]
fn a_pack_counts_the_values_it_transforms() {
    // A pack of its own, so that no other test's work is counted.
    let dir = changed_pack("counted-fft", same, same, false);
    let pack = KernelPack::open(&dir, &build_dir()).unwrap();
    assert_eq!(pack.transformed(), (0, 0));
    let tree = tree(16);
    let values = Lcg(1).column(1 << 15);
    let coefficients = interpolate(&pack, &values, domain(15), &tree, 2);
    assert_eq!(pack.transformed(), (0, 1 << 15));
    evaluate(&pack, &coefficients, domain(16), &tree, 2);
    assert_eq!(pack.transformed(), (1 << 16, 1 << 15));
    evaluate(&pack, &coefficients[..32], domain(5), &tree, 1);
    assert_eq!(pack.transformed(), ((1 << 16) + 32, 1 << 15));
}

// ---- what is refused -------------------------------------------------------

#[test]
fn what_the_kernels_are_not_for_is_said() {
    let pack = pack();
    let tree = tree(10);
    let line = |log_size: u32| domain_line_twiddles_from_tree(domain(log_size), &tree.itwiddles);
    let interpolating = |len: usize, places: usize, line: Vec<&[u32]>| -> String {
        let (mut values, mut coefficients) = (vec![1u32; len], vec![0u32; places]);
        pack.interpolate_columns(
            &mut [Interpolation {
                values: &mut values,
                coefficients: &mut coefficients,
                line,
                inverse_size: 1,
            }],
            1,
        )
        .unwrap_err()
    };
    // Fewer than 2^5 values, which the proof library does without its FFT;
    // and a number that is no power of two.
    for len in [0, 16, 48] {
        let refused = interpolating(len, len, line(6));
        assert!(
            refused.contains("values to interpolate"),
            "{len}: {refused}"
        );
    }
    assert!(interpolating(64, 32, line(6)).contains("places for the coefficients"));
    // The twiddles of another domain, and one layer's too few.
    assert!(interpolating(64, 64, line(7)).contains("not those of a domain of 2^6"));
    let mut short = line(6);
    short[2] = &short[2][..1];
    assert!(interpolating(64, 64, short).contains("not those of a domain of 2^6"));

    let evaluating = |coefficients: usize, places: usize, line: Vec<&[u32]>| -> String {
        let (coefficients, mut evaluations) = (vec![1u32; coefficients], vec![0u32; places]);
        pack.evaluate_columns(
            &mut [Evaluation {
                coefficients: &coefficients,
                evaluations: &mut evaluations,
                line,
            }],
            1,
        )
        .unwrap_err()
    };
    assert!(evaluating(16, 64, line(6)).contains("coefficients to evaluate"));
    assert!(evaluating(64, 96, line(6)).contains("evaluations"));
    assert!(evaluating(128, 64, line(6)).contains("2^7 coefficients for a domain of 2^6"));
    assert!(evaluating(64, 128, line(6)).contains("not those of a domain of 2^7"));
}

#[test]
fn a_pack_with_a_kernel_missing_says_which() {
    let without = |name: &str, function: &'static str| -> KernelPack {
        let dir = changed_pack(
            name,
            move |text| {
                let kept: Vec<&str> = text
                    .lines()
                    .filter(|line| !line.contains(function))
                    .collect();
                assert_eq!(kept.len() + 1, text.lines().count());
                kept.join("\n")
            },
            same,
            false,
        );
        KernelPack::open(&dir, &build_dir()).unwrap()
    };
    let tree = tree(15);
    let asked = |pack: &KernelPack, log_size: u32| -> (Result<(), String>, Result<(), String>) {
        let (mut values, mut coefficients) = (vec![1u32; 1 << log_size], vec![0u32; 1 << log_size]);
        let interpolated = pack.interpolate_columns(
            &mut [Interpolation {
                values: &mut values,
                coefficients: &mut coefficients,
                line: domain_line_twiddles_from_tree(domain(log_size), &tree.itwiddles),
                inverse_size: 1,
            }],
            1,
        );
        let evaluated = pack.evaluate_columns(
            &mut [Evaluation {
                coefficients: &coefficients,
                evaluations: &mut values,
                line: domain_line_twiddles_from_tree(domain(log_size), &tree.twiddles),
            }],
            1,
        );
        (interpolated, evaluated)
    };

    let pack = without("fft-layerless", "\"tinystark_evaluate_layer_6_2\"");
    let (interpolated, evaluated) = asked(&pack, 6);
    assert!(interpolated.is_ok());
    assert!(evaluated
        .unwrap_err()
        .contains("no layer 2 of evaluate at size 2^6"));
    assert!(asked(&pack, 7).1.is_ok());

    // A large column needs the kernels of 2^14, for its blocks and for the
    // layers above them.
    let pack = without("fft-blockless", "\"tinystark_interpolate_layer_14_13\"");
    let (interpolated, evaluated) = asked(&pack, 15);
    assert!(interpolated
        .unwrap_err()
        .contains("no layer 13 of interpolate at size 2^14"));
    assert!(evaluated.is_ok());

    let pack = without("fft-scaleless", "\"tinystark_scale_6\"");
    let (interpolated, evaluated) = asked(&pack, 6);
    assert!(interpolated.unwrap_err().contains("no scale of size 2^6"));
    assert!(evaluated.is_ok());
}

#[test]
fn an_altered_kernel_gives_other_values_and_never_passes_for_the_first() {
    // The same pack with one thing wrong in its arithmetic, in every kernel
    // of the FFT: the high part of a product is taken one bit too low. Its
    // manifest is made to match, so it opens and runs.
    let dir = changed_pack(
        "altered-fft",
        same,
        |text| {
            assert!(text.contains(">>31ul)"));
            text.replace(">>31ul)", ">>30ul)")
        },
        true,
    );
    let altered = KernelPack::open(&dir, &build_dir()).unwrap();
    let pack = pack();
    assert_ne!(altered.source_hash(), pack.source_hash());
    let tree = tree(15);
    for log_size in [5, 10, 15] {
        let domain = domain(log_size);
        let values = Lcg(3).column(1 << log_size);
        let want = stwo_interpolate(&values, domain, &tree);
        assert!(interpolate(&altered, &values, domain, &tree, 1) != want);
        // Built into the same directory, the two libraries are two.
        assert!(interpolate(&pack, &values, domain, &tree, 1) == want);
        assert!(evaluate(&altered, &want, domain, &tree, 1) != values);
        assert!(evaluate(&pack, &want, domain, &tree, 1) == values);
    }
}

// ---- timings ---------------------------------------------------------------

/// Times the kernels against the proof library's SIMD backend: a column on
/// all the threads, and sixteen columns at once, in both directions.
/// `RAYON_NUM_THREADS=1` makes the SIMD backend's side one thread; the
/// kernels' side is told its threads here.
#[test]
#[ignore = "a timing: cargo test --release --features tinygrad-backend --test kernels_fft -- --ignored --nocapture"]
fn the_fft_is_timed_against_the_proof_librarys() {
    use std::time::Instant;

    let pack = pack();
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|text| text.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let tree = tree(24);
    let best = |run: &mut dyn FnMut()| -> f64 {
        (0..3)
            .map(|_| {
                let started = Instant::now();
                run();
                started.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    };
    let say =
        |operation: &str, log_size: u32, count: usize, kernels: f64, simd: f64, same: bool| {
            println!(
            "{{\"operation\": \"{operation}\", \"log_size\": {log_size}, \"columns\": {count}, \
             \"threads\": {threads}, \"identical\": {same}, \"kernels_ms\": {kernels:.3}, \
             \"simd_ms\": {simd:.3}}}"
        );
            assert!(same);
        };
    // Sizes and numbers of columns, or those `TINYSTARK_FFT_TIMES` names:
    // "21x12,20x44" is twelve columns of 2^21 and then 44 of 2^20.
    let asked: Vec<(u32, usize)> = match std::env::var("TINYSTARK_FFT_TIMES") {
        Ok(text) => text
            .split(',')
            .map(|case| {
                let (log_size, count) = case.split_once('x').expect("a case is SIZExCOLUMNS");
                (log_size.parse().unwrap(), count.parse().unwrap())
            })
            .collect(),
        Err(_) => vec![
            (10, 1),
            (14, 1),
            (16, 1),
            (18, 1),
            (20, 1),
            (22, 1),
            (14, 64),
            (18, 16),
            (20, 16),
            (22, 16),
        ],
    };
    for (log_size, count) in asked {
        let on = domain(log_size);
        let mut rng = Lcg(log_size as u64 + count as u64);
        let all: Vec<Vec<u32>> = (0..count).map(|_| rng.column(1 << log_size)).collect();

        // Interpolate. The columns are made again for each run: the proof
        // library takes them, and the kernels use them as working space.
        let mut want = Vec::new();
        let mut simd_ms = f64::MAX;
        let mut kernels_ms = f64::MAX;
        let mut got: Vec<Vec<u32>> = Vec::new();
        for _ in 0..3 {
            let evaluations: Vec<_> = all
                .iter()
                .map(|values| {
                    CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(
                        on,
                        held(values),
                    )
                })
                .collect();
            let started = Instant::now();
            want = SimdBackend::interpolate_columns(evaluations, &tree);
            simd_ms = simd_ms.min(started.elapsed().as_secs_f64() * 1e3);

            let mut values = all.clone();
            let started = Instant::now();
            // The time includes the new columns, as the backend's does:
            // memory that nothing has touched yet. Every place of them is
            // written, which the tests above hold the driver to.
            #[allow(clippy::uninit_vec)]
            let mut made: Vec<Vec<u32>> = all
                .iter()
                .map(|column| {
                    let mut made = Vec::with_capacity(column.len());
                    // SAFETY: a `u32` is any four bytes, and all of them
                    // are written before any is read.
                    unsafe { made.set_len(column.len()) };
                    made
                })
                .collect();
            let mut columns: Vec<Interpolation<'_>> = values
                .iter_mut()
                .zip(&mut made)
                .map(|(values, made)| Interpolation {
                    values,
                    coefficients: made,
                    line: domain_line_twiddles_from_tree(on, &tree.itwiddles),
                    inverse_size: inverse_size(on),
                })
                .collect();
            pack.interpolate_columns(&mut columns, threads).unwrap();
            drop(columns);
            kernels_ms = kernels_ms.min(started.elapsed().as_secs_f64() * 1e3);
            got = made;
        }
        let same = got
            .iter()
            .zip(&want)
            .all(|(got, want)| *got == words(&want.coeffs));
        say("interpolate", log_size, count, kernels_ms, simd_ms, same);

        // Evaluate on a domain four times the size, into buffers that are
        // there already, as a commitment does.
        let large = domain(log_size + 2);
        if log_size + 2 > 24 {
            continue;
        }
        let pool = stwo::prover::mempool::BaseColumnPool::<SimdBackend>::new();
        let mut simd_evaluations = Vec::new();
        let simd_ms = best(&mut || {
            for evaluation in simd_evaluations.drain(..) {
                let evaluation: stwo::prover::Poly<SimdBackend> = evaluation;
                pool.give_back(log_size + 2, evaluation.evals.values);
            }
            let polys = want
                .iter()
                .map(|poly| CircleCoefficients::new(poly.coeffs.clone()))
                .collect();
            simd_evaluations = SimdBackend::evaluate_polynomials(polys, 2, &tree, false, &pool);
        });
        let mut evaluations: Vec<Vec<u32>> = Vec::new();
        let kernels_ms = best(&mut || {
            // Into memory that nothing has touched, as a commitment's
            // first buffers are.
            #[allow(clippy::uninit_vec)]
            {
                evaluations = all
                    .iter()
                    .map(|_| {
                        let mut made = Vec::with_capacity(large.size());
                        // SAFETY: as above.
                        unsafe { made.set_len(large.size()) };
                        made
                    })
                    .collect();
            }
            let mut columns: Vec<Evaluation<'_>> = got
                .iter()
                .zip(&mut evaluations)
                .map(|(coefficients, evaluations)| Evaluation {
                    coefficients,
                    evaluations,
                    line: domain_line_twiddles_from_tree(large, &tree.twiddles),
                })
                .collect();
            pack.evaluate_columns(&mut columns, threads).unwrap();
        });
        let same = evaluations
            .iter()
            .zip(&simd_evaluations)
            .all(|(got, want)| *got == words(&want.evals.values));
        say("evaluate", log_size, count, kernels_ms, simd_ms, same);
    }
}
