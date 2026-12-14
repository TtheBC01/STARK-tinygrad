//! Witness columns that depend on a challenge drawn mid-proof.
//!
//! The randomized matmul check needs columns the prover can only fill in
//! after it has committed to the main trace: powers of a random `rho` and
//! running inner products against them. This probe builds the smallest such
//! thing and checks that Stwo 2.3.0 can host it in the same component, and
//! the same interaction tree, as a LogUp relation.
//!
//! Statement: the committed column `a` equals a public vector `v`.
//!
//! It is proved two independent ways at once:
//!
//! * **Random evaluation.** After `a` is committed the verifier's challenge
//!   `rho` is drawn. Two extension-field columns in the interaction trace hold
//!   `pw_i = rho^i` and `acc_i = sum_{k <= i} a_k * rho^k`. The last `acc`
//!   must equal `sum_i v_i * rho^i`, which the verifier computes itself. Two
//!   different vectors agree at a random point with probability at most
//!   `n / |QM31|`.
//! * **LogUp.** Each row reads `(i, a_i)` and the verifier produces
//!   `(i, v_i)`.
//!
//! Either mechanism can be switched off, so that tests can show each one is
//! binding by itself while the other's columns are still present.
//!
//! Layout rules this confirms for the real design:
//!
//! * `rho` comes from the same point in the transcript as the LogUp
//!   challenges. There is one draw, after the main trace is committed.
//! * The custom columns sit in the interaction tree (tree 2) next to the
//!   LogUp columns. No fourth tree is used.

use num_traits::{One, Zero};
use serde::{Deserialize, Serialize};
use stwo::core::air::Component;
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::m31::M31;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::{CommitmentSchemeVerifier, PcsConfig, TreeVec};
use stwo::core::proof::StarkProof;
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::core::verifier::{verify, VerificationError};
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{
    relation, EvalAtRow, FrameworkComponent, FrameworkEval, Relation, RelationEntry,
    TraceLocationAllocator, INTERACTION_TRACE_IDX,
};

use super::common::{checked_inverse, pp_id};

const PP_IDX: &str = "spike/idx";
const PP_IS_FIRST: &str = "spike/is_first";
const N_COMMITMENTS: usize = 4;

relation!(VectorRelation, 2);

/// Which of the two mechanisms ties the committed column to the public one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// Random evaluation and LogUp in one component.
    WithLogup,
    /// Random evaluation alone. No LogUp columns.
    EvaluationOnly,
    /// LogUp alone. The power and running-sum columns are still there and
    /// still constrained, but the running sum is not compared with anything.
    LogupOnly,
}

impl Mode {
    const fn has_logup(self) -> bool {
        matches!(self, Mode::WithLogup | Mode::LogupOnly)
    }

    const fn binds_evaluation(self) -> bool {
        matches!(self, Mode::WithLogup | Mode::EvaluationOnly)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpikeCommitment {
    pub log_size: u32,
    pub mode: Mode,
    pub preprocessed_root: Blake2sHash,
    pub config: PcsConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpikeProof {
    pub claimed_sum: SecureField,
    pub stark_proof: StarkProof<Blake2sMerkleHasher>,
}

#[derive(Debug)]
pub enum SpikeVerifyError {
    ConfigMismatch,
    MalformedProof,
    RootMismatch,
    PublicValueShape,
    LogupSumNonZero,
    Stark(VerificationError),
}

fn preprocessed_ids() -> Vec<PreProcessedColumnId> {
    [PP_IDX, PP_IS_FIRST].map(pp_id).to_vec()
}

/// The challenges drawn after the main trace is committed, all from one point
/// in the transcript.
#[derive(Clone)]
pub struct Challenges {
    pub relation: VectorRelation,
    pub rho: SecureField,
}

impl Challenges {
    fn draw(channel: &mut Blake2sChannel) -> Self {
        let relation = VectorRelation::draw(channel);
        let rho = channel.draw_secure_felt();
        Self { relation, rho }
    }

    fn dummy() -> Self {
        Self {
            relation: VectorRelation::dummy(),
            rho: SecureField::one(),
        }
    }
}

/// `sum_i values_i * rho^i`.
pub fn evaluate_at(values: &[M31], rho: SecureField) -> SecureField {
    let mut power = SecureField::one();
    let mut acc = SecureField::zero();
    for &v in values {
        acc += power * v;
        power *= rho;
    }
    acc
}

#[derive(Clone)]
pub struct SpikeEval {
    pub log_size: u32,
    pub mode: Mode,
    pub challenges: Challenges,
    /// `sum_i v_i * rho^i` for the public vector, computed by the verifier.
    pub expected: SecureField,
}

impl FrameworkEval for SpikeEval {
    fn log_size(&self) -> u32 {
        self.log_size
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.log_size + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let idx = eval.get_preprocessed_column(pp_id(PP_IDX));
        let is_first = eval.get_preprocessed_column(pp_id(PP_IS_FIRST));
        let a = eval.next_trace_mask();

        // Challenge-dependent witness columns, read from the interaction tree
        // at this row and the previous one. On row 0 the previous row is the
        // last row, because the trace domain is cyclic.
        let [pw_prev, pw] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
        let [acc_prev, acc] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);

        let not_first = E::F::one() - is_first.clone();

        // pw_0 = 1 and pw_i = rho * pw_{i-1}.
        eval.add_constraint(
            (pw.clone() - E::EF::one()) * is_first.clone()
                + (pw.clone() - pw_prev * self.challenges.rho) * not_first.clone(),
        );
        // acc_0 = a_0 * pw_0 and acc_i = acc_{i-1} + a_i * pw_i.
        eval.add_constraint(acc - pw * a.clone() - acc_prev.clone() * not_first);
        if self.mode.binds_evaluation() {
            // The last acc, seen from row 0, is the public vector's evaluation.
            eval.add_constraint((acc_prev - self.expected) * is_first);
        }

        if self.mode.has_logup() {
            eval.add_to_relation(RelationEntry::new(
                &self.challenges.relation,
                E::EF::one(),
                &[idx, a],
            ));
            eval.finalize_logup();
        }
        eval
    }
}

type SpikeComponent = FrameworkComponent<SpikeEval>;

fn component(
    log_size: u32,
    mode: Mode,
    challenges: &Challenges,
    expected: SecureField,
    claimed_sum: SecureField,
) -> SpikeComponent {
    let mut allocator = TraceLocationAllocator::new_with_preprocessed_columns(&preprocessed_ids());
    FrameworkComponent::new(
        &mut allocator,
        SpikeEval {
            log_size,
            mode,
            challenges: challenges.clone(),
            expected,
        },
        claimed_sum,
    )
}

fn column_log_sizes(log_size: u32, mode: Mode) -> TreeVec<Vec<u32>> {
    let zero = SecureField::zero();
    let mut sizes =
        component(log_size, mode, &Challenges::dummy(), zero, zero).trace_log_degree_bounds();
    sizes[0] = vec![log_size; 2];
    sizes
}

fn mix_statement(channel: &mut Blake2sChannel, log_size: u32, mode: Mode, public: &[M31]) {
    channel.mix_u64(log_size as u64);
    channel.mix_u64(match mode {
        Mode::EvaluationOnly => 0,
        Mode::WithLogup => 1,
        Mode::LogupOnly => 2,
    });
    channel.mix_u32s(&public.iter().map(|v| v.0).collect::<Vec<_>>());
}

/// The verifier's LogUp terms: it produces `(i, v_i)` once for every `i`.
fn public_logup_sum(relation: &VectorRelation, public: &[M31]) -> Option<SecureField> {
    let mut sum = SecureField::zero();
    for (idx, &value) in public.iter().enumerate() {
        let denom = <VectorRelation as Relation<M31, SecureField>>::combine(
            relation,
            &[M31::from(idx), value],
        );
        sum -= checked_inverse(denom)?;
    }
    Some(sum)
}

/// Verifies that the committed column equals `public`.
pub fn verify_spike(
    commitment: &SpikeCommitment,
    public: &[M31],
    proof: SpikeProof,
) -> Result<(), SpikeVerifyError> {
    if proof.stark_proof.config != commitment.config {
        return Err(SpikeVerifyError::ConfigMismatch);
    }
    if proof.stark_proof.commitments.len() != N_COMMITMENTS {
        return Err(SpikeVerifyError::MalformedProof);
    }
    if proof.stark_proof.commitments[0] != commitment.preprocessed_root {
        return Err(SpikeVerifyError::RootMismatch);
    }
    let (log_size, mode, config) = (commitment.log_size, commitment.mode, commitment.config);
    if public.len() != 1 << log_size {
        return Err(SpikeVerifyError::PublicValueShape);
    }

    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let commitment_scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    let sizes = column_log_sizes(log_size, mode);

    commitment_scheme.commit(commitment.preprocessed_root, &sizes[0], channel);
    mix_statement(channel, log_size, mode, public);
    commitment_scheme.commit(proof.stark_proof.commitments[1], &sizes[1], channel);

    // One draw, after the main trace commitment, for every challenge.
    let challenges = Challenges::draw(channel);
    channel.mix_felts(&[proof.claimed_sum]);

    if mode.has_logup() {
        let public_sum = public_logup_sum(&challenges.relation, public)
            .ok_or(SpikeVerifyError::LogupSumNonZero)?;
        if proof.claimed_sum + public_sum != SecureField::zero() {
            return Err(SpikeVerifyError::LogupSumNonZero);
        }
    } else if proof.claimed_sum != SecureField::zero() {
        return Err(SpikeVerifyError::LogupSumNonZero);
    }

    commitment_scheme.commit(proof.stark_proof.commitments[2], &sizes[2], channel);

    // The verifier, not the prover, supplies the value the running sum must
    // reach.
    let expected = evaluate_at(public, challenges.rho);
    let component = component(log_size, mode, &challenges, expected, proof.claimed_sum);
    verify(
        &[&component as &dyn Component],
        channel,
        commitment_scheme,
        proof.stark_proof,
    )
    .map_err(SpikeVerifyError::Stark)
}

#[cfg(feature = "prover")]
pub mod prover {
    use stwo::core::ColumnVec;
    use stwo::prover::backend::simd::column::BaseColumn;
    use stwo::prover::backend::simd::m31::LOG_N_LANES;
    use stwo::prover::backend::simd::qm31::PackedQM31;
    use stwo::prover::backend::simd::SimdBackend;
    use stwo::prover::{prove, CommitmentSchemeProver, ComponentProver, ProvingError};
    use stwo_constraint_framework::LogupTraceGenerator;

    use super::*;
    use crate::orientation::common::trace::{
        column, evaluation, extension_columns, twiddles, Evaluation,
    };

    struct Preprocessed {
        idx: BaseColumn,
        is_first: BaseColumn,
    }

    impl Preprocessed {
        fn new(log_size: u32) -> Self {
            let n = 1usize << log_size;
            let idx: Vec<M31> = (0..n).map(M31::from).collect();
            let mut is_first = vec![M31::zero(); n];
            is_first[0] = M31::one();
            Self {
                idx: column(&idx),
                is_first: column(&is_first),
            }
        }

        fn evaluations(&self) -> Vec<Evaluation> {
            [&self.idx, &self.is_first]
                .map(|c| evaluation(c.clone()))
                .to_vec()
        }
    }

    pub fn setup_spike(log_size: u32, mode: Mode, config: PcsConfig) -> SpikeCommitment {
        let twiddles = twiddles(log_size, config.fri_config.log_blowup_factor);
        let mut commitment_scheme =
            CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(Preprocessed::new(log_size).evaluations());
        tree_builder.commit(&mut Blake2sChannel::default());
        SpikeCommitment {
            log_size,
            mode,
            preprocessed_root: commitment_scheme.roots()[0],
            config,
        }
    }

    /// The challenge-dependent columns, in row order. Tests replace these to
    /// model a prover that fills them in dishonestly.
    #[derive(Clone, Debug)]
    pub struct RandomizedColumns {
        pub pw: Vec<SecureField>,
        pub acc: Vec<SecureField>,
    }

    impl RandomizedColumns {
        pub fn honest(committed: &[M31], rho: SecureField) -> Self {
            let mut pw = Vec::with_capacity(committed.len());
            let mut acc = Vec::with_capacity(committed.len());
            let mut power = SecureField::one();
            let mut running = SecureField::zero();
            for &a in committed {
                running += power * a;
                pw.push(power);
                acc.push(running);
                power *= rho;
            }
            Self { pw, acc }
        }
    }

    fn logup_trace(
        log_size: u32,
        idx: &BaseColumn,
        a: &BaseColumn,
        relation: &VectorRelation,
    ) -> (ColumnVec<Evaluation>, SecureField) {
        let mut logup_gen = LogupTraceGenerator::new(log_size);
        let mut col_gen = logup_gen.new_col();
        for vec_row in 0..(1 << (log_size - LOG_N_LANES)) {
            let denom: PackedQM31 = relation.combine(&[idx.data[vec_row], a.data[vec_row]]);
            col_gen.write_frac(vec_row, PackedQM31::one(), denom);
        }
        col_gen.finalize_col();
        logup_gen.finalize_last()
    }

    /// Proves that `committed` equals `public`.
    ///
    /// `fill` produces the challenge-dependent columns once `rho` is known.
    /// An honest prover passes [`RandomizedColumns::honest`]. It receives the
    /// committed column, `rho`, and the value the verifier will expect.
    pub fn prove_spike(
        log_size: u32,
        mode: Mode,
        config: PcsConfig,
        public: &[M31],
        committed: &[M31],
        fill: impl FnOnce(&[M31], SecureField, SecureField) -> RandomizedColumns,
    ) -> Result<SpikeProof, ProvingError> {
        assert!(log_size >= LOG_N_LANES);
        assert_eq!(committed.len(), 1 << log_size);

        let twiddles = twiddles(log_size, config.fri_config.log_blowup_factor);
        let channel = &mut Blake2sChannel::default();
        config.mix_into(channel);
        let mut commitment_scheme =
            CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);

        // Tree 0: preprocessed.
        let preprocessed = Preprocessed::new(log_size);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(preprocessed.evaluations());
        tree_builder.commit(channel);

        mix_statement(channel, log_size, mode, public);

        // Tree 1: the committed column. Nothing random is known yet.
        let a = column(committed);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(vec![evaluation(a.clone())]);
        tree_builder.commit(channel);

        // The challenges exist only from here on.
        let challenges = Challenges::draw(channel);
        let expected = evaluate_at(public, challenges.rho);

        // Tree 2: custom columns first, then LogUp, matching the order in
        // which `SpikeEval::evaluate` reads the interaction tree.
        let randomized = fill(committed, challenges.rho, expected);
        assert_eq!(randomized.pw.len(), committed.len());
        assert_eq!(randomized.acc.len(), committed.len());
        let mut interaction: Vec<Evaluation> = extension_columns(&randomized.pw)
            .into_iter()
            .chain(extension_columns(&randomized.acc))
            .map(evaluation)
            .collect();
        let claimed_sum = if mode.has_logup() {
            let (logup, sum) = logup_trace(log_size, &preprocessed.idx, &a, &challenges.relation);
            interaction.extend(logup);
            sum
        } else {
            SecureField::zero()
        };
        channel.mix_felts(&[claimed_sum]);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(interaction);
        tree_builder.commit(channel);

        let component = component(log_size, mode, &challenges, expected, claimed_sum);
        let stark_proof = prove(
            &[&component as &dyn ComponentProver<SimdBackend>],
            channel,
            commitment_scheme,
        )?;
        Ok(SpikeProof {
            claimed_sum,
            stark_proof,
        })
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use stwo::prover::ProvingError;

    use super::prover::{prove_spike, setup_spike, RandomizedColumns};
    use super::*;
    use crate::orientation::common::{insecure_test_pcs_config, m31};

    const LOG_SIZE: u32 = 5;

    fn public() -> Vec<M31> {
        (0..1u32 << LOG_SIZE).map(|i| m31(7 * i * i + 11)).collect()
    }

    fn honest_fill(a: &[M31], rho: SecureField, _expected: SecureField) -> RandomizedColumns {
        RandomizedColumns::honest(a, rho)
    }

    fn prove_honest(mode: Mode) -> (SpikeCommitment, Vec<M31>, SpikeProof) {
        let config = insecure_test_pcs_config();
        let commitment = setup_spike(LOG_SIZE, mode, config);
        let public = public();
        let proof = prove_spike(LOG_SIZE, mode, config, &public, &public, honest_fill).unwrap();
        (commitment, public, proof)
    }

    #[test]
    fn honest_proof_verifies_with_logup_in_the_same_component() {
        let (commitment, public, proof) = prove_honest(Mode::WithLogup);
        verify_spike(&commitment, &public, proof).unwrap();
    }

    #[test]
    fn honest_proof_verifies_with_the_evaluation_alone() {
        let (commitment, public, proof) = prove_honest(Mode::EvaluationOnly);
        verify_spike(&commitment, &public, proof).unwrap();
    }

    #[test]
    fn interaction_tree_holds_custom_and_logup_columns_together() {
        // Two extension columns (pw, acc) are 8 base columns; LogUp adds 4.
        assert_eq!(column_log_sizes(LOG_SIZE, Mode::EvaluationOnly)[2].len(), 8);
        assert_eq!(column_log_sizes(LOG_SIZE, Mode::WithLogup)[2].len(), 12);
        assert_eq!(column_log_sizes(LOG_SIZE, Mode::LogupOnly)[2].len(), 12);
        // Exactly three trees: preprocessed, main, interaction.
        assert_eq!(column_log_sizes(LOG_SIZE, Mode::WithLogup).len(), 3);
    }

    #[test]
    fn proof_does_not_verify_against_a_different_public_vector() {
        let (commitment, mut public, proof) = prove_honest(Mode::EvaluationOnly);
        public[13] += M31::one();
        assert!(verify_spike(&commitment, &public, proof).is_err());
    }

    /// With LogUp switched off, the running sum is the only thing tying the
    /// committed column to the public vector. A column that differs in one
    /// place cannot be proved.
    #[test]
    fn column_differing_from_public_vector_cannot_be_proved() {
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let result = prove_spike(
            LOG_SIZE,
            Mode::EvaluationOnly,
            insecure_test_pcs_config(),
            &public,
            &committed,
            honest_fill,
        );
        assert!(matches!(result, Err(ProvingError::ConstraintsNotSatisfied)));
    }

    /// The prover forces the last running sum to the expected value. That
    /// breaks the step constraint on the last row.
    #[test]
    fn forcing_the_final_sum_cannot_be_proved() {
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let result = prove_spike(
            LOG_SIZE,
            Mode::EvaluationOnly,
            insecure_test_pcs_config(),
            &public,
            &committed,
            |a, rho, expected| {
                let mut cols = RandomizedColumns::honest(a, rho);
                *cols.acc.last_mut().unwrap() = expected;
                cols
            },
        );
        assert!(matches!(result, Err(ProvingError::ConstraintsNotSatisfied)));
    }

    /// The prover spreads the correction over every row by shifting the whole
    /// running sum. That breaks the constraint on row 0.
    #[test]
    fn shifting_the_whole_running_sum_cannot_be_proved() {
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let result = prove_spike(
            LOG_SIZE,
            Mode::EvaluationOnly,
            insecure_test_pcs_config(),
            &public,
            &committed,
            |a, rho, expected| {
                let mut cols = RandomizedColumns::honest(a, rho);
                let shift = expected - *cols.acc.last().unwrap();
                cols.acc.iter_mut().for_each(|x| *x += shift);
                cols
            },
        );
        assert!(matches!(result, Err(ProvingError::ConstraintsNotSatisfied)));
    }

    /// The prover rescales the power at the altered row so that the altered
    /// element contributes exactly what the public one would. The running sum
    /// then steps correctly and ends at the expected value. Only the
    /// constraint that the powers are really powers of `rho` is broken.
    #[test]
    fn dishonest_power_column_cannot_be_proved() {
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let scale = public[13] * committed[13].inverse();
        let result = prove_spike(
            LOG_SIZE,
            Mode::EvaluationOnly,
            insecure_test_pcs_config(),
            &public,
            &committed,
            |a, rho, expected| {
                let mut pw = RandomizedColumns::honest(a, rho).pw;
                pw[13] *= scale;
                let mut acc = Vec::with_capacity(a.len());
                let mut running = SecureField::zero();
                for (i, &ai) in a.iter().enumerate() {
                    running += pw[i] * ai;
                    acc.push(running);
                }
                assert_eq!(
                    *acc.last().unwrap(),
                    expected,
                    "the forgery must hit the target"
                );
                RandomizedColumns { pw, acc }
            },
        );
        assert!(matches!(result, Err(ProvingError::ConstraintsNotSatisfied)));
    }

    #[test]
    fn honest_proof_verifies_with_logup_alone() {
        let (commitment, public, proof) = prove_honest(Mode::LogupOnly);
        verify_spike(&commitment, &public, proof).unwrap();
    }

    /// With the running sum not compared with anything, LogUp is the only
    /// thing tying the committed column to the public vector. The custom
    /// columns are still in the interaction tree next to the LogUp columns.
    /// Every per-row constraint holds, so the STARK proves, and the verifier's
    /// sum check is what rejects it.
    #[test]
    fn logup_next_to_custom_columns_is_enforced_by_the_sum_check() {
        let config = insecure_test_pcs_config();
        let commitment = setup_spike(LOG_SIZE, Mode::LogupOnly, config);
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let proof = prove_spike(
            LOG_SIZE,
            Mode::LogupOnly,
            config,
            &public,
            &committed,
            honest_fill,
        )
        .expect("every per-row constraint holds, so the STARK itself proves");
        assert!(matches!(
            verify_spike(&commitment, &public, proof),
            Err(SpikeVerifyError::LogupSumNonZero)
        ));
    }

    /// A proof made for one vector is not a proof for another.
    #[test]
    fn proof_for_another_vector_is_rejected_with_both_mechanisms_active() {
        let config = insecure_test_pcs_config();
        let commitment = setup_spike(LOG_SIZE, Mode::WithLogup, config);
        let public = public();
        let mut committed = public.clone();
        committed[13] += M31::one();
        let proof = prove_spike(
            LOG_SIZE,
            Mode::WithLogup,
            config,
            &committed,
            &committed,
            honest_fill,
        )
        .unwrap();
        verify_spike(&commitment, &committed, proof.clone()).unwrap();
        assert!(verify_spike(&commitment, &public, proof).is_err());
    }

    #[test]
    fn evaluation_helper_matches_a_direct_sum() {
        let rho = SecureField::from_u32_unchecked(3, 1, 4, 1);
        let values = [m31(2), m31(5), m31(9)];
        assert_eq!(
            evaluate_at(&values, rho),
            SecureField::from(m31(2)) + rho * m31(5) + rho * rho * m31(9)
        );
    }
}
