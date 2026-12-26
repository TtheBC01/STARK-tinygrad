//! The tinygrad backend's quotients and folds, each against the SIMD
//! backend's own: the same columns in, the same words out.
//!
//! This holds the kernels of FRI to the proof library, and with them what
//! the backend does around them: which sizes it hands them and which it
//! leaves to the SIMD backend, the groups it takes a sample point's columns
//! in, and the lifting of numerators that are shorter than the quotient.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, Lcg};

use stwo::core::circle::{CirclePoint, Coset, SECURE_FIELD_CIRCLE_GEN};
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::quotients::{ColumnSampleBatch, NumeratorData};
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::core::poly::line::LineDomain;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{Backend, ColumnOps};
use stwo::prover::fri::FriOps;
use stwo::prover::line::LineEvaluation;
use stwo::prover::pcs::quotient_ops::AccumulatedNumerators;
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps, SecureEvaluation};
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::secure_column::SecureColumnByCoords;
use stwo::prover::QuotientOps;
use tinystark_prover::backend::{calls, TinygradBackend};

/// The largest domain of these tests, as a power of two.
const TREE: u32 = 18;

fn domain(log_size: u32) -> CircleDomain {
    CanonicCoset::new(log_size).circle_domain()
}

fn trees<B: Backend + PolyOps>() -> TwiddleTree<B> {
    B::precompute_twiddles(domain(TREE).half_coset)
}

fn held(words: &[u32]) -> BaseColumn {
    let values: Vec<BaseField> = words
        .iter()
        .map(|&word| BaseField::from_u32_unchecked(word))
        .collect();
    BaseColumn::from_cpu(&values)
}

fn words(column: &BaseColumn) -> Vec<u32> {
    column.as_slice().iter().map(|value| value.0).collect()
}

/// Values below P, some of them zero and, if `with_p`, some held as P, two
/// together: a pair that is folded is then both P at times.
fn column(rng: &mut Lcg, len: usize, with_p: bool) -> Vec<u32> {
    (0..len)
        .map(|i| match (rng.element(), i % 7) {
            (_, 3 | 4) if with_p => P,
            (_, 5) => 0,
            (value, _) => value,
        })
        .collect()
}

/// The four coordinates of a column of the extension field.
type Four = [Vec<u32>; 4];

fn four(rng: &mut Lcg, len: usize, with_p: bool) -> Four {
    std::array::from_fn(|_| column(rng, len, with_p))
}

fn secure<B>(coordinates: &Four) -> SecureColumnByCoords<B>
where
    B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
{
    SecureColumnByCoords {
        columns: std::array::from_fn(|c| held(&coordinates[c])),
    }
}

fn four_of<B>(column: &SecureColumnByCoords<B>) -> Four
where
    B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
{
    std::array::from_fn(|c| words(&column.columns[c]))
}

fn element(rng: &mut Lcg) -> SecureField {
    SecureField::from_u32_unchecked(rng.element(), rng.element(), rng.element(), rng.element())
}

/// A point of the circle over the extension field, off every domain.
fn point(index: u128) -> CirclePoint<SecureField> {
    SECURE_FIELD_CIRCLE_GEN.mul(index)
}

fn rows_now() -> (u64, u64, u64) {
    TinygradBackend::kernels().unwrap().secure_rows()
}

/// Every part in turn, in one test: the pack counts what its kernels do,
/// and the counts are held exactly.
#[test]
fn the_quotients_and_the_folds_are_the_simd_backends() {
    TinygradBackend::use_kernels(pack()).unwrap();
    let simd_tree = trees::<SimdBackend>();
    let tree = trees::<TinygradBackend>();
    lines_are_folded(&simd_tree, &tree);
    circles_are_folded(&simd_tree, &tree);
    numerators_are_accumulated();
    quotients_are_combined(&simd_tree, &tree);
}

/// A line of every size from 2^2 to 2^17, folded once, twice and three
/// times. The kernels fold one that leaves 2^4 values or more.
fn lines_are_folded(simd_tree: &TwiddleTree<SimdBackend>, tree: &TwiddleTree<TinygradBackend>) {
    let mut rng = Lcg(505);
    for log_size in 2..=17u32 {
        for fold_step in 1..=3u32.min(log_size) {
            for with_p in [false, true] {
                let values = four(&mut rng, 1 << log_size, with_p);
                let alpha = element(&mut rng);
                let on = LineDomain::new(Coset::half_odds(log_size));
                let want = SimdBackend::fold_line(
                    &LineEvaluation::new(on, secure(&values)),
                    alpha,
                    simd_tree,
                    fold_step,
                );
                let (counted, asked) = (rows_now(), calls::of("FOLD_LINE"));
                let made = TinygradBackend::fold_line(
                    &LineEvaluation::new(on, secure(&values)),
                    alpha,
                    tree,
                    fold_step,
                );
                let what = format!("a line of 2^{log_size} folded {fold_step} times");
                assert!(four_of(&made.values) == four_of(&want.values), "{what}");
                assert_eq!(made.domain().coset(), want.domain().coset(), "{what}");
                assert_eq!(calls::of("FOLD_LINE"), asked + 1);
                // Each step writes half the rows of the one before.
                let by_kernels: u64 = if log_size >= 4 + fold_step {
                    (1..=fold_step).map(|step| 1u64 << (log_size - step)).sum()
                } else {
                    0
                };
                assert_eq!(rows_now().0, counted.0 + by_kernels, "{what}");
            }
        }
    }
}

/// A circle domain of every size from 2^2 to 2^17, folded into its line.
/// The kernels fold one of more than 2^4 values.
fn circles_are_folded(simd_tree: &TwiddleTree<SimdBackend>, tree: &TwiddleTree<TinygradBackend>) {
    let mut rng = Lcg(606);
    for log_size in 2..=17u32 {
        for with_p in [false, true] {
            let values = four(&mut rng, 1 << log_size, with_p);
            let alpha = element(&mut rng);
            let on = domain(log_size);
            let want = SimdBackend::fold_circle_into_line(
                &SecureEvaluation::new(on, secure(&values)),
                alpha,
                simd_tree,
            );
            let counted = rows_now();
            let made = TinygradBackend::fold_circle_into_line(
                &SecureEvaluation::new(on, secure(&values)),
                alpha,
                tree,
            );
            let what = format!("a circle of 2^{log_size} folded into a line");
            assert!(four_of(&made.values) == four_of(&want.values), "{what}");
            assert_eq!(made.domain().coset(), want.domain().coset(), "{what}");
            let by_kernels = if log_size > 4 {
                1u64 << (log_size - 1)
            } else {
                0
            };
            assert_eq!(rows_now().0, counted.0 + by_kernels, "{what}");
        }
    }
}

fn evaluation<B>(log_size: u32, values: &[u32]) -> CircleEvaluation<B, BaseField, BitReversedOrder>
where
    B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
{
    CircleEvaluation::new(domain(log_size), held(values))
}

/// Sample points that each take some of the columns: all of them, a few,
/// one, and numbers that leave a kernel of sixteen, of four and of one
/// something to do. The kernels sum over a first coset of 2^4 rows or more.
fn numerators_are_accumulated() {
    let mut rng = Lcg(707);
    for (log_size, log_blowup, count) in [
        (3u32, 1u32, 5usize),
        (5, 2, 3),
        (5, 1, 1),
        (6, 2, 23),
        (9, 1, 40),
        (10, 2, 16),
        (13, 1, 21),
        (15, 2, 37),
        (17, 1, 9),
    ] {
        let columns: Vec<Vec<u32>> = (0..count)
            .map(|k| column(&mut rng, 1 << log_size, k % 2 == 1))
            .collect();
        // Which columns each point samples.
        let taken: Vec<Vec<usize>> = vec![
            (0..count).collect(),
            (0..count).rev().step_by(2).collect(),
            vec![count / 2],
            (0..count.min(20)).collect(),
            (0..count.min(5)).collect(),
        ];
        let batches: Vec<ColumnSampleBatch> = taken
            .iter()
            .enumerate()
            .map(|(index, columns)| ColumnSampleBatch {
                point: point(1000 + index as u128),
                cols_vals_randpows: columns
                    .iter()
                    .map(|&column_index| NumeratorData {
                        column_index,
                        sample_value: element(&mut rng),
                        random_coeff: element(&mut rng),
                    })
                    .collect(),
            })
            .collect();

        let simd: Vec<_> = columns
            .iter()
            .map(|values| evaluation::<SimdBackend>(log_size, values))
            .collect();
        let mut want = Vec::new();
        SimdBackend::accumulate_numerators(
            &simd.iter().collect::<Vec<_>>(),
            &batches,
            &mut want,
            log_blowup,
        );
        let ours: Vec<_> = columns
            .iter()
            .map(|values| evaluation::<TinygradBackend>(log_size, values))
            .collect();
        let counted = rows_now();
        // What the list held before is kept.
        let before = AccumulatedNumerators {
            sample_point: point(7),
            partial_numerators_acc: secure::<TinygradBackend>(&four(&mut rng, 16, false)),
            first_linear_term_acc: element(&mut rng),
        };
        let mut made = vec![before];
        TinygradBackend::accumulate_numerators(
            &ours.iter().collect::<Vec<_>>(),
            &batches,
            &mut made,
            log_blowup,
        );
        let what = format!("{count} columns of 2^{log_size}, blowup 2^{log_blowup}");
        assert_eq!(made.len(), want.len() + 1, "{what}");
        assert_eq!(made[0].sample_point, point(7), "{what}");
        for (made, want) in made[1..].iter().zip(&want) {
            assert_eq!(made.sample_point, want.sample_point, "{what}");
            assert_eq!(made.first_linear_term_acc, want.first_linear_term_acc);
            assert!(
                four_of(&made.partial_numerators_acc) == four_of(&want.partial_numerators_acc),
                "{what}"
            );
        }
        let rows = 1u64 << (log_size - log_blowup);
        let sampled: u64 = taken.iter().map(|columns| columns.len() as u64).sum();
        let by_kernels = if log_size - log_blowup >= 4 {
            rows * sampled
        } else {
            0
        };
        assert_eq!(rows_now().1, counted.1 + by_kernels, "{what}");
    }
}

/// Quotients over lifting domains of several sizes, from sample points
/// whose numerators are as long as the first coset and shorter, down to two
/// rows. The kernels do a first coset of 2^5 rows or more.
fn quotients_are_combined(
    simd_tree: &TwiddleTree<SimdBackend>,
    tree: &TwiddleTree<TinygradBackend>,
) {
    let mut rng = Lcg(808);
    for (lifting_log_size, log_blowup) in [
        (5u32, 2u32),
        (6, 2),
        (6, 1),
        (7, 2),
        (10, 1),
        (11, 2),
        (14, 2),
        (16, 1),
        (17, 2),
    ] {
        let subdomain_log = lifting_log_size - log_blowup;
        // The numerators' sizes: the first coset's own, twice, and shorter.
        let mut sizes = vec![subdomain_log, subdomain_log];
        sizes.extend((1..subdomain_log).filter(|log| *log <= 5 || log % 3 == 0));
        let numerators: Vec<(Four, SecureField)> = sizes
            .iter()
            .enumerate()
            .map(|(index, &log)| (four(&mut rng, 1 << log, index % 2 == 1), element(&mut rng)))
            .collect();
        fn accumulated<B>(numerators: &[(Four, SecureField)]) -> Vec<AccumulatedNumerators<B>>
        where
            B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
        {
            numerators
                .iter()
                .enumerate()
                .map(|(index, (values, first))| AccumulatedNumerators {
                    sample_point: point(2000 + 13 * index as u128),
                    partial_numerators_acc: secure(values),
                    first_linear_term_acc: *first,
                })
                .collect()
        }
        let want = SimdBackend::compute_quotients_and_combine(
            accumulated(&numerators),
            lifting_log_size,
            log_blowup,
            simd_tree,
        );
        let counted = rows_now();
        let made = TinygradBackend::compute_quotients_and_combine(
            accumulated(&numerators),
            lifting_log_size,
            log_blowup,
            tree,
        );
        let what = format!("a quotient on 2^{lifting_log_size}, blowup 2^{log_blowup}");
        assert_eq!(made.domain, want.domain, "{what}");
        assert_eq!(made.values.len(), 1 << lifting_log_size, "{what}");
        assert!(four_of(&made.values) == four_of(&want.values), "{what}");
        let by_kernels = if subdomain_log >= 5 {
            (numerators.len() as u64) << subdomain_log
        } else {
            0
        };
        assert_eq!(rows_now().2, counted.2 + by_kernels, "{what}");
    }
}

/// Each operation on both backends, on columns of a proof's sizes.
#[test]
#[ignore = "a timing: cargo test --release --features tinygrad-backend --test backend_fri -- --ignored --nocapture"]
fn the_quotients_and_the_folds_are_timed_against_the_simd_backends() {
    use std::time::Instant;

    TinygradBackend::use_kernels(pack()).unwrap();
    let threads = std::env::var("RAYON_NUM_THREADS")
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
    let report = |operation: &str, shape: String, identical: bool, kernels: f64, simd: f64| {
        println!(
            "{{\"operation\": \"{operation}\", {shape}, \"threads\": {threads}, \
             \"identical\": {identical}, \"kernels_ms\": {kernels:.3}, \"simd_ms\": {simd:.3}}}"
        );
        assert!(identical);
    };
    // A line of 2^22 values is on half the points of a circle domain of 2^23.
    const LARGEST: u32 = 23;
    let simd_tree = SimdBackend::precompute_twiddles(domain(LARGEST).half_coset);
    let tree = TinygradBackend::precompute_twiddles(domain(LARGEST).half_coset);
    let mut rng = Lcg(909);

    for log_size in [16u32, 20, 22] {
        let values = four(&mut rng, 1 << log_size, false);
        let alpha = element(&mut rng);
        // A circle folded into its line.
        let (theirs, ours) = (
            SecureEvaluation::<SimdBackend, _>::new(domain(log_size), secure(&values)),
            SecureEvaluation::<TinygradBackend, _>::new(domain(log_size), secure(&values)),
        );
        let (mut want, mut made) = (None, None);
        let simd = best(&mut || {
            want = Some(SimdBackend::fold_circle_into_line(
                &theirs, alpha, &simd_tree,
            ))
        });
        let kernels =
            best(&mut || made = Some(TinygradBackend::fold_circle_into_line(&ours, alpha, &tree)));
        let identical = four_of(&made.unwrap().values) == four_of(&want.unwrap().values);
        let shape = format!("\"log_size\": {log_size}");
        report(
            "fold_circle_into_line",
            shape.clone(),
            identical,
            kernels,
            simd,
        );
        // A line of the same size folded once.
        let on = LineDomain::new(Coset::half_odds(log_size));
        let (theirs, ours) = (
            LineEvaluation::<SimdBackend>::new(on, secure(&values)),
            LineEvaluation::<TinygradBackend>::new(on, secure(&values)),
        );
        let (mut want, mut made) = (None, None);
        let simd = best(&mut || want = Some(SimdBackend::fold_line(&theirs, alpha, &simd_tree, 1)));
        let kernels = best(&mut || made = Some(TinygradBackend::fold_line(&ours, alpha, &tree, 1)));
        let identical = four_of(&made.unwrap().values) == four_of(&want.unwrap().values);
        report("fold_line", shape, identical, kernels, simd);
    }

    // A sample point's numerators over every column, at a blowup of four.
    for (log_size, count) in [(18u32, 256usize), (20, 64), (22, 16)] {
        let columns: Vec<Vec<u32>> = (0..count).map(|_| rng.column(1 << log_size)).collect();
        let batches = vec![ColumnSampleBatch {
            point: point(31),
            cols_vals_randpows: (0..count)
                .map(|column_index| NumeratorData {
                    column_index,
                    sample_value: element(&mut rng),
                    random_coeff: element(&mut rng),
                })
                .collect(),
        }];
        let theirs: Vec<_> = columns
            .iter()
            .map(|values| evaluation::<SimdBackend>(log_size, values))
            .collect();
        let theirs: Vec<_> = theirs.iter().collect();
        let ours: Vec<_> = columns
            .iter()
            .map(|values| evaluation::<TinygradBackend>(log_size, values))
            .collect();
        let ours: Vec<_> = ours.iter().collect();
        let (mut want, mut made) = (Vec::new(), Vec::new());
        let simd = best(&mut || {
            want.clear();
            SimdBackend::accumulate_numerators(&theirs, &batches, &mut want, 2);
        });
        let kernels = best(&mut || {
            made.clear();
            TinygradBackend::accumulate_numerators(&ours, &batches, &mut made, 2);
        });
        let identical =
            four_of(&made[0].partial_numerators_acc) == four_of(&want[0].partial_numerators_acc);
        let shape = format!("\"log_size\": {log_size}, \"columns\": {count}, \"log_blowup\": 2");
        report("accumulate_numerators", shape, identical, kernels, simd);
    }

    // A quotient from four sample points, one with shorter numerators, at a
    // blowup of four. The accumulations are taken by value, so each run is
    // given its own, made outside the time.
    for lifting_log_size in [18u32, 20, 22] {
        let subdomain_log = lifting_log_size - 2;
        let numerators: Vec<(Four, SecureField)> = [0, 0, 0, 3]
            .into_iter()
            .map(|shorter| {
                (
                    four(&mut rng, 1 << (subdomain_log - shorter), false),
                    element(&mut rng),
                )
            })
            .collect();
        fn accumulated<B>(numerators: &[(Four, SecureField)]) -> Vec<AccumulatedNumerators<B>>
        where
            B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
        {
            numerators
                .iter()
                .enumerate()
                .map(|(index, (values, first))| AccumulatedNumerators {
                    sample_point: point(50 + index as u128),
                    partial_numerators_acc: secure(values),
                    first_linear_term_acc: *first,
                })
                .collect()
        }
        let (mut want, mut made) = (None, None);
        let (mut simd, mut kernels) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            let given = accumulated::<SimdBackend>(&numerators);
            let started = Instant::now();
            want = Some(SimdBackend::compute_quotients_and_combine(
                given,
                lifting_log_size,
                2,
                &simd_tree,
            ));
            simd = simd.min(started.elapsed().as_secs_f64() * 1e3);
            let given = accumulated::<TinygradBackend>(&numerators);
            let started = Instant::now();
            made = Some(TinygradBackend::compute_quotients_and_combine(
                given,
                lifting_log_size,
                2,
                &tree,
            ));
            kernels = kernels.min(started.elapsed().as_secs_f64() * 1e3);
        }
        let identical = four_of(&made.unwrap().values) == four_of(&want.unwrap().values);
        let shape =
            format!("\"log_size\": {lifting_log_size}, \"sample_points\": 4, \"log_blowup\": 2");
        report(
            "compute_quotients_and_combine",
            shape,
            identical,
            kernels,
            simd,
        );
    }
}
