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
        SimdBackend::precompute_twiddles(
            CanonicCoset::new(max_log_size + log_blowup_factor + 1)
                .circle_domain()
                .half_coset,
        )
    }
}
