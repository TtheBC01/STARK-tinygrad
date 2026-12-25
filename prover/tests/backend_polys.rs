//! The tinygrad backend's polynomial operations, each against the SIMD
//! backend's own: the same columns in, the same words out.
//!
//! The kernels are held to the proof library in the tests of the kernels.
//! This is of what the backend does around them: which columns it hands
//! them and which it leaves to the SIMD backend, the buffers it is given,
//! and a batch of many sizes.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{pack, Lcg};

use stwo::core::circle::SECURE_FIELD_CIRCLE_GEN;
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{Backend, ColumnOps};
use stwo::prover::mempool::BaseColumnPool;
use stwo::prover::poly::circle::{CircleCoefficients, CircleEvaluation, PolyOps};
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo::prover::poly::BitReversedOrder;
use tinystark_prover::backend::{calls, TinygradBackend};

/// The backend given the repository's pack, once for both tests: a pack
/// given by one in the middle of the other's work would take the place of
/// the one whose counts it is reading.
fn ready() {
    static GIVEN: std::sync::Once = std::sync::Once::new();
    GIVEN.call_once(|| TinygradBackend::use_kernels(pack()).unwrap());
}

fn domain(log_size: u32) -> CircleDomain {
    CanonicCoset::new(log_size).circle_domain()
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

fn trees<B: Backend + PolyOps>(log_size: u32) -> TwiddleTree<B> {
    B::precompute_twiddles(domain(log_size).half_coset)
}

/// Columns of every size from two values to 2^17, two of each, the second
/// with zeros held as P.
fn columns() -> Vec<(u32, Vec<u32>)> {
    let mut rng = Lcg(404);
    (1..=17)
        .flat_map(|log_size| {
            let plain = rng.column(1 << log_size);
            let with_p = plain
                .iter()
                .enumerate()
                .map(|(i, &value)| if i % 3 == 1 { P } else { value })
                .collect();
            [(log_size, plain), (log_size, with_p)]
        })
        .collect()
}

fn evaluation<B>(log_size: u32, values: &[u32]) -> CircleEvaluation<B, BaseField, BitReversedOrder>
where
    B: Backend + ColumnOps<BaseField, Column = BaseColumn>,
{
    CircleEvaluation::new(domain(log_size), held(values))
}

#[test]
fn the_polynomial_operations_are_the_simd_backends() {
    ready();
    let simd_tree = trees::<SimdBackend>(19);
    let tree = trees::<TinygradBackend>(19);
    let all = columns();
    // The same words say nothing of what computed them: the pack counts the
    // values its kernels transform. The other test of this file transforms
    // none, so the counts are exactly this test's. A column of 2^5 values or
    // more is the kernels', and a smaller one is not.
    let pack = TinygradBackend::kernels().unwrap();
    let kernels_values = |log_blowup: u32| -> u64 {
        all.iter()
            .filter(|(log_size, _)| *log_size >= 5)
            .map(|(log_size, _)| 1u64 << (log_size + log_blowup))
            .sum()
    };

    // One at a time, and all of them as a batch.
    let want: Vec<Vec<u32>> = all
        .iter()
        .map(|(log_size, values)| {
            let poly = SimdBackend::interpolate(evaluation(*log_size, values), &simd_tree);
            words(&poly.coeffs)
        })
        .collect();
    let counted = pack.transformed();
    for ((log_size, values), want) in all.iter().zip(&want) {
        let poly = TinygradBackend::interpolate(evaluation(*log_size, values), &tree);
        assert!(words(&poly.coeffs) == *want, "interpolate, 2^{log_size}");
    }
    assert_eq!(
        pack.transformed(),
        (counted.0, counted.1 + kernels_values(0))
    );
    let before = calls::of("INTERPOLATE_COLUMNS");
    let batch = TinygradBackend::interpolate_columns(
        all.iter()
            .map(|(log_size, values)| evaluation(*log_size, values))
            .collect(),
        &tree,
    );
    assert!(calls::of("INTERPOLATE_COLUMNS") > before);
    assert_eq!(
        pack.transformed(),
        (counted.0, counted.1 + 2 * kernels_values(0))
    );
    assert_eq!(batch.len(), want.len());
    for ((poly, want), (log_size, _)) in batch.iter().zip(&want).zip(&all) {
        assert!(
            words(&poly.coeffs) == *want,
            "interpolate_columns, 2^{log_size}"
        );
    }

    // Each polynomial evaluated on its own domain and on one four times
    // its size: by `evaluate`, by `evaluate_into` with a buffer that holds
    // other values, and as a batch with buffers from a pool.
    for log_blowup in [0, 2] {
        let evaluated: Vec<Vec<u32>> = all
            .iter()
            .zip(&want)
            .map(|((log_size, _), coefficients)| {
                let poly = CircleCoefficients::<SimdBackend>::new(held(coefficients));
                let on = domain(log_size + log_blowup);
                words(&SimdBackend::evaluate(&poly, on, &simd_tree).values)
            })
            .collect();
        let counted = pack.transformed();
        for (((log_size, _), poly), evaluated) in all.iter().zip(&batch).zip(&evaluated) {
            let on = domain(log_size + log_blowup);
            let made = TinygradBackend::evaluate(poly, on, &tree);
            assert!(words(&made.values) == *evaluated, "evaluate, 2^{log_size}");
            assert_eq!(made.domain, on);
        }
        let each = kernels_values(log_blowup);
        assert_eq!(pack.transformed(), (counted.0 + each, counted.1));
        for (((log_size, _), poly), evaluated) in all.iter().zip(&batch).zip(&evaluated) {
            let on = domain(log_size + log_blowup);
            let buffer = held(&vec![12345; on.size()]);
            let made = TinygradBackend::evaluate_into(poly, on, &tree, buffer);
            assert!(
                words(&made.values) == *evaluated,
                "evaluate_into, 2^{log_size}"
            );
        }
        assert_eq!(pack.transformed(), (counted.0 + 2 * each, counted.1));
        for store in [false, true] {
            let pool = BaseColumnPool::<TinygradBackend>::new();
            // Some buffers of the pool's are used ones.
            for log_size in [3, 9, 16] {
                pool.give_back(log_size, held(&vec![777; 1 << log_size]));
            }
            let polys: Vec<CircleCoefficients<TinygradBackend>> = want
                .iter()
                .map(|coefficients| CircleCoefficients::new(held(coefficients)))
                .collect();
            let counted = pack.transformed();
            let made =
                TinygradBackend::evaluate_polynomials(polys, log_blowup, &tree, store, &pool);
            assert_eq!(pack.transformed(), (counted.0 + each, counted.1));
            assert_eq!(made.len(), evaluated.len());
            for (((log_size, _), poly), (evaluated, coefficients)) in
                all.iter().zip(&made).zip(evaluated.iter().zip(&want))
            {
                assert!(
                    words(&poly.evals.values) == *evaluated,
                    "evaluate_polynomials, 2^{log_size}"
                );
                assert_eq!(poly.evals.domain, domain(log_size + log_blowup));
                assert_eq!(poly.coeffs.is_some(), store);
                if let Some(kept) = &poly.coeffs {
                    assert!(words(&kept.coeffs) == *coefficients);
                }
            }
        }
    }
}

#[test]
fn a_column_is_evaluated_at_a_point_as_the_simd_backend_does() {
    ready();
    let point = SECURE_FIELD_CIRCLE_GEN.mul(987654321);
    let before = calls::of("BARYCENTRIC_EVAL_AT_POINT");
    // Every column is summed by the kernels, a column of fewer than 16
    // values as its one vector of 16: the other test of this file sums
    // none.
    let pack = TinygradBackend::kernels().unwrap();
    let summed = pack.inner_product_rows();
    // From two values: below 16, a column is one vector that is filled out,
    // and the sum is over all of it, as the SIMD backend's is.
    for (log_size, values) in columns() {
        let coset = CanonicCoset::new(log_size);
        let weights = SimdBackend::barycentric_weights(coset, point);
        let want = SimdBackend::barycentric_eval_at_point(&evaluation(log_size, &values), &weights);
        let ours = TinygradBackend::barycentric_weights(coset, point);
        let got = TinygradBackend::barycentric_eval_at_point(&evaluation(log_size, &values), &ours);
        assert_eq!(got, want, "2^{log_size}");
        // What is returned is four values below P.
        assert!(got.to_m31_array().iter().all(|coordinate| coordinate.0 < P));
    }
    assert_eq!(
        calls::of("BARYCENTRIC_EVAL_AT_POINT") - before,
        columns().len() as u64
    );
    let rows: u64 = columns()
        .iter()
        .map(|(log_size, _)| 1u64 << (*log_size).max(4))
        .sum();
    assert_eq!(pack.inner_product_rows() - summed, rows);
}
