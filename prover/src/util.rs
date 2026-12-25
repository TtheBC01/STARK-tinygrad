//! Small helpers shared by the tables and by the milestone 0 probes.

use stwo::core::fields::m31::M31;
use stwo::core::fields::qm31::SecureField;
use stwo::core::fri::FriConfig;
use stwo::core::pcs::PcsConfig;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;

/// Proof parameters for tests only.
///
/// INSECURE: three FRI queries at blowup 2 give about 13 bits by Stwo's own
/// (conjectured) accounting.
pub fn insecure_test_pcs_config() -> PcsConfig {
    PcsConfig {
        pow_bits: 10,
        fri_config: FriConfig::new(0, 1, 3, 1),
        lifting_log_size: None,
    }
}

/// A first draft of real proof parameters. UNREVIEWED: no security level is
/// claimed for it.
///
/// It is sized by arithmetic, in `tools/soundness_model.py`, on a published
/// model of FRI soundness that nobody has checked against the proof library:
/// 22 bits of proof of work and 116 queries at blowup 4 give the query round
/// 100 bits under the proven unique-decoding bound. The other rounds give a
/// proof of a wide or tall model less than that, and no setting here can
/// raise them. See `docs/MEASUREMENTS.md`.
pub fn unreviewed_draft_1_pcs_config() -> PcsConfig {
    PcsConfig {
        pow_bits: 22,
        fri_config: FriConfig::new(0, 2, 116, 1),
        lifting_log_size: None,
    }
}

/// An even weaker variant of [`insecure_test_pcs_config`] with the same blowup
/// factor, so it produces the same Merkle roots. Used to test that the
/// verifier refuses parameters other than the commitment's.
pub fn insecure_weaker_test_pcs_config() -> PcsConfig {
    PcsConfig {
        pow_bits: 0,
        fri_config: FriConfig::new(0, 1, 1, 1),
        lifting_log_size: None,
    }
}

pub fn pp_id(name: &str) -> PreProcessedColumnId {
    PreProcessedColumnId { id: name.into() }
}

/// `1 / x`, or `None` when `x` is zero. Stwo's `inverse` panics on zero, and a
/// verifier must never panic on prover-influenced input.
pub fn checked_inverse(x: SecureField) -> Option<SecureField> {
    use num_traits::Zero;
    use stwo::core::fields::FieldExpOps;
    if x.is_zero() {
        None
    } else {
        Some(x.inverse())
    }
}

pub fn m31(x: u32) -> M31 {
    M31::from(x)
}

/// The field element for a signed integer: a negative `-v` is stored as
/// `p - v`.
///
/// Every value the spec allows is below 2^30 in absolute value, where this is
/// one-to-one. Larger inputs are reduced modulo `p`, which is what a prover
/// committing to an out-of-range value amounts to.
pub fn felt(x: i64) -> M31 {
    const P: i64 = (1 << 31) - 1;
    M31::from_u32_unchecked(x.rem_euclid(P) as u32)
}

#[cfg(feature = "prover")]
pub mod threads {
    //! Running this crate's own column building on several threads.
    //!
    //! The proof library runs its part of a proof on a thread pool. What
    //! this crate builds for it, column by column and table by table, is
    //! independent work too, and these helpers spread it over threads from
    //! the standard library. The results never depend on the number of
    //! threads or on which thread ran what.

    use std::sync::atomic::{AtomicUsize, Ordering};

    /// How many threads this crate's own work may use.
    ///
    /// One when the crate is built without the `parallel` feature. Otherwise
    /// what the proof library's pool uses: `RAYON_NUM_THREADS` when it is
    /// set to a positive number, and the machine's parallelism when not.
    pub fn worker_threads() -> usize {
        if !cfg!(feature = "parallel") {
            return 1;
        }
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|text| text.parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
    }

    /// `job(i)` for every `i` below `n`, in order of `i`, computed on up to
    /// `threads` threads.
    ///
    /// Jobs are handed out heaviest first, by `weight`, so that one large
    /// job does not start last and finish alone. A job that panics makes
    /// this call panic with the same payload, once the other threads have
    /// stopped.
    pub fn in_order<T: Send>(
        n: usize,
        threads: usize,
        weight: impl Fn(usize) -> u64,
        job: impl Fn(usize) -> T + Sync,
    ) -> Vec<T> {
        let threads = threads.clamp(1, n.max(1));
        if threads == 1 {
            return (0..n).map(job).collect();
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(weight(i)));
        let next = AtomicUsize::new(0);
        let finished: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                            mine.push((i, job(i)));
                        }
                        mine
                    })
                })
                .collect();
            let joined: Vec<_> = workers.into_iter().map(|worker| worker.join()).collect();
            joined
                .into_iter()
                .map(|result| result.unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                .collect()
        });
        let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for (i, value) in finished.into_iter().flatten() {
            assert!(slots[i].replace(value).is_none(), "job {i} ran twice");
        }
        slots
            .into_iter()
            .map(|slot| slot.expect("every job ran"))
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn results_come_back_in_order_whatever_the_threads_and_weights() {
            for n in [0usize, 1, 2, 7, 100] {
                let expected: Vec<usize> = (0..n).map(|i| i * i + 1).collect();
                for threads in [0usize, 1, 2, 3, 16, 1000] {
                    for weight in [
                        (|_| 0) as fn(usize) -> u64,
                        |i| i as u64,
                        |i| 1000 - i as u64,
                        |i| (i as u64 * 7919) % 13,
                    ] {
                        let got = in_order(n, threads, weight, |i| i * i + 1);
                        assert_eq!(got, expected, "n {n}, threads {threads}");
                    }
                }
            }
        }

        #[test]
        fn every_job_runs_exactly_once() {
            let counts: Vec<AtomicUsize> = (0..500).map(|_| AtomicUsize::new(0)).collect();
            in_order(
                500,
                8,
                |i| i as u64 % 3,
                |i| counts[i].fetch_add(1, Ordering::Relaxed),
            );
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        }

        #[test]
        fn more_than_one_thread_is_really_used() {
            // Each job waits until two jobs are running at once, so this
            // would never finish on one thread.
            let running = AtomicUsize::new(0);
            let seen_two = std::sync::atomic::AtomicBool::new(false);
            in_order(
                2,
                2,
                |_| 0,
                |_| {
                    running.fetch_add(1, Ordering::SeqCst);
                    let start = std::time::Instant::now();
                    while !seen_two.load(Ordering::SeqCst) {
                        if running.load(Ordering::SeqCst) == 2 {
                            seen_two.store(true, Ordering::SeqCst);
                        }
                        assert!(start.elapsed().as_secs() < 30, "the jobs never overlapped");
                        std::thread::yield_now();
                    }
                },
            );
            assert!(seen_two.load(Ordering::SeqCst));
        }

        #[test]
        fn a_panic_in_a_job_reaches_the_caller_with_its_message() {
            let caught = std::panic::catch_unwind(|| {
                in_order(
                    20,
                    4,
                    |_| 0,
                    |i| {
                        if i == 13 {
                            panic!("job thirteen failed");
                        }
                        i
                    },
                )
            });
            let payload = caught.expect_err("the panic was swallowed");
            let message = payload
                .downcast_ref::<&str>()
                .map(|text| text.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            assert_eq!(message, "job thirteen failed");
        }

        #[test]
        fn the_thread_count_is_at_least_one() {
            assert!(worker_threads() >= 1);
            if !cfg!(feature = "parallel") {
                assert_eq!(worker_threads(), 1);
            }
        }
    }
}

#[cfg(feature = "prover")]
pub mod trace {
    //! Laying values into Stwo trace columns.
    //!
    //! Stwo stores a column in bit-reversed circle-domain order. Constraints
    //! that look at a neighbouring row (`offset -1`) see the previous row in
    //! *coset* order. [`column`] takes values in the order the constraints see
    //! them, row 0 first, and stores each where Stwo expects it. Every column
    //! in these probes goes through it, so "row i" means the same thing in the
    //! preprocessed, main and interaction traces.

    use stwo::core::fields::m31::{BaseField, M31};
    use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
    use stwo::core::poly::circle::CanonicCoset;
    use stwo::core::utils::{bit_reverse_index, coset_index_to_circle_domain_index};
    use stwo::prover::backend::simd::column::BaseColumn;
    use stwo::prover::backend::simd::SimdBackend;
    use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
    use stwo::prover::poly::twiddles::TwiddleTree;
    use stwo::prover::poly::BitReversedOrder;

    pub type Evaluation = CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>;

    /// Where row `row` of a `2^log_size`-row table lives in a stored column.
    pub fn storage_index(row: usize, log_size: u32) -> usize {
        bit_reverse_index(coset_index_to_circle_domain_index(row, log_size), log_size)
    }

    /// Builds a stored column from values given in row order.
    pub fn column(values_by_row: &[M31]) -> BaseColumn {
        assert!(values_by_row.len().is_power_of_two());
        let log_size = values_by_row.len().ilog2();
        let mut stored = vec![M31::from(0u32); values_by_row.len()];
        for (row, value) in values_by_row.iter().enumerate() {
            stored[storage_index(row, log_size)] = *value;
        }
        stored.into_iter().collect()
    }

    /// Four stored columns holding the coordinates of extension-field values
    /// given in row order.
    pub fn extension_columns(
        values_by_row: &[SecureField],
    ) -> [BaseColumn; SECURE_EXTENSION_DEGREE] {
        std::array::from_fn(|coord| {
            let coords: Vec<M31> = values_by_row
                .iter()
                .map(|v| v.to_m31_array()[coord])
                .collect();
            column(&coords)
        })
    }

    pub fn evaluation(col: BaseColumn) -> Evaluation {
        use stwo::prover::backend::Column;
        let log_size = col.len().ilog2();
        CircleEvaluation::new(CanonicCoset::new(log_size).circle_domain(), col)
    }

    /// Twiddles large enough for tables of up to `2^max_log_size` rows with
    /// constraints of degree up to 3, at the given blowup.
    pub fn twiddles(max_log_size: u32, log_blowup_factor: u32) -> TwiddleTree<SimdBackend> {
        twiddles_on(max_log_size, log_blowup_factor)
    }

    /// [`twiddles`] as the backend `B` holds them.
    pub fn twiddles_on<B: PolyOps>(max_log_size: u32, log_blowup_factor: u32) -> TwiddleTree<B> {
        B::precompute_twiddles(
            CanonicCoset::new(max_log_size + log_blowup_factor + 1)
                .circle_domain()
                .half_coset,
        )
    }

    /// An evaluation as the backend `B` holds it. Every backend this prover
    /// takes holds a column as the SIMD backend does, so the column is moved
    /// and nothing is copied.
    pub fn on<B: crate::backend::ProverBackend>(
        eval: Evaluation,
    ) -> CircleEvaluation<B, BaseField, BitReversedOrder> {
        CircleEvaluation::new(eval.domain, eval.values)
    }
}
