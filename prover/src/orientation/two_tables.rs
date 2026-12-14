//! Two tables of different heights linked by one LogUp relation.
//!
//! This is the project's wiring design in miniature:
//!
//! * The **Input table** (short) holds one public value per row. It takes each
//!   value from the verifier under a reserved tensor id and re-emits it under
//!   the model's input tensor id, as many times as the wiring reads it. The
//!   element index and the read count are preprocessed.
//! * The **Reader table** (tall) reads one input element per row. Which
//!   element it reads is preprocessed. It computes `y = x * x + 1` and emits
//!   `y` under the output tensor id.
//! * The verifier supplies the public input and consumes the public output by
//!   adding LogUp terms it computes itself.
//!
//! Every tuple in the relation is `(tensor id, element index, value)`.
//!
//! Sign convention, which is Stwo's: an entry with multiplicity `m` adds
//! `m / (combine(tuple))` to the table's claimed sum. Reading a tuple is `+1`,
//! producing it `n` times is `-n`. The statement holds only if all claimed
//! sums and the verifier's own terms add to zero.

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
    TraceLocationAllocator,
};

use super::common::{checked_inverse, m31, pp_id};

/// Tensor id the verifier uses when it supplies the public input.
pub const PUBLIC_INPUT_ID: u32 = 0;
/// Tensor id of the input as the model's tables read it.
pub const INPUT_ID: u32 = 1;
/// Tensor id of the output, which the verifier consumes.
pub const OUTPUT_ID: u32 = 2;

const PP_INPUT_IDX: &str = "toy/input/idx";
const PP_INPUT_READ_COUNT: &str = "toy/input/read_count";
const PP_READER_SRC_IDX: &str = "toy/reader/src_idx";
const PP_READER_ROW_IDX: &str = "toy/reader/row_idx";

/// Number of Merkle roots in a proof: preprocessed, main trace, interaction
/// trace, composition polynomial.
const N_COMMITMENTS: usize = 4;

relation!(TensorRelation, 3);

/// The "model": which input element each reader row reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyModel {
    pub log_input: u32,
    pub log_reader: u32,
    /// One entry per reader row, each below `2^log_input`.
    pub src_idx: Vec<u32>,
}

impl ToyModel {
    pub fn new(log_input: u32, log_reader: u32, src_idx: Vec<u32>) -> Self {
        assert_eq!(src_idx.len(), 1 << log_reader);
        assert!(src_idx.iter().all(|&i| i < (1 << log_input)));
        Self {
            log_input,
            log_reader,
            src_idx,
        }
    }

    /// How many reader rows read each input element. Fixed by the wiring, so
    /// it goes into a preprocessed column.
    pub fn read_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; 1 << self.log_input];
        for &i in &self.src_idx {
            counts[i as usize] += 1;
        }
        counts
    }

    /// Reference semantics: what the model outputs for an input.
    pub fn evaluate(&self, input: &[M31]) -> Vec<M31> {
        assert_eq!(input.len(), 1 << self.log_input);
        self.src_idx
            .iter()
            .map(|&i| {
                let x = input[i as usize];
                x * x + M31::one()
            })
            .collect()
    }
}

/// What a verifier holds about the model. Everything verification needs to
/// know about the tables comes from here and never from the proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToyCommitment {
    pub log_input: u32,
    pub log_reader: u32,
    pub preprocessed_root: Blake2sHash,
    pub config: PcsConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToyProof {
    /// Claimed LogUp sums of the Input and Reader tables.
    pub claimed_sums: [SecureField; 2],
    pub stark_proof: StarkProof<Blake2sMerkleHasher>,
}

#[derive(Debug)]
pub enum ToyVerifyError {
    /// The proof was made with proof parameters other than the commitment's.
    ConfigMismatch,
    /// The proof does not have the expected number of commitments.
    MalformedProof,
    /// The proof's preprocessed root is not the commitment's.
    RootMismatch,
    /// The public input or output has the wrong length.
    PublicValueShape,
    /// The claimed sums and the public terms do not add to zero.
    LogupSumNonZero,
    Stark(VerificationError),
}

/// The fixed order of the preprocessed columns in the preprocessed tree.
fn preprocessed_ids() -> Vec<PreProcessedColumnId> {
    [
        PP_INPUT_IDX,
        PP_INPUT_READ_COUNT,
        PP_READER_SRC_IDX,
        PP_READER_ROW_IDX,
    ]
    .map(pp_id)
    .to_vec()
}

fn preprocessed_log_sizes(log_input: u32, log_reader: u32) -> Vec<u32> {
    vec![log_input, log_input, log_reader, log_reader]
}

fn tensor_id<E: EvalAtRow>(id: u32) -> E::F {
    E::F::from(m31(id))
}

#[derive(Clone)]
pub struct InputEval {
    pub log_size: u32,
    pub relation: TensorRelation,
}

impl FrameworkEval for InputEval {
    fn log_size(&self) -> u32 {
        self.log_size
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.log_size + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let idx = eval.get_preprocessed_column(pp_id(PP_INPUT_IDX));
        let read_count = eval.get_preprocessed_column(pp_id(PP_INPUT_READ_COUNT));
        let value = eval.next_trace_mask();

        // Take the value from the verifier, once.
        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            E::EF::one(),
            &[tensor_id::<E>(PUBLIC_INPUT_ID), idx.clone(), value.clone()],
        ));
        // Emit it for the model's tables. The multiplicity is a preprocessed
        // column: the prover does not choose how often a value may be read.
        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            -E::EF::from(read_count),
            &[tensor_id::<E>(INPUT_ID), idx, value],
        ));
        eval.finalize_logup_in_pairs();
        eval
    }
}

#[derive(Clone)]
pub struct ReaderEval {
    pub log_size: u32,
    pub relation: TensorRelation,
}

impl FrameworkEval for ReaderEval {
    fn log_size(&self) -> u32 {
        self.log_size
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.log_size + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let src_idx = eval.get_preprocessed_column(pp_id(PP_READER_SRC_IDX));
        let row_idx = eval.get_preprocessed_column(pp_id(PP_READER_ROW_IDX));
        let x = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        eval.add_constraint(y.clone() - x.clone() * x.clone() - E::F::one());

        // Read one input element. Which one is preprocessed.
        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            E::EF::one(),
            &[tensor_id::<E>(INPUT_ID), src_idx, x],
        ));
        // Emit the output element, read once by the verifier.
        eval.add_to_relation(RelationEntry::new(
            &self.relation,
            -E::EF::one(),
            &[tensor_id::<E>(OUTPUT_ID), row_idx, y],
        ));
        eval.finalize_logup_in_pairs();
        eval
    }
}

type InputComponent = FrameworkComponent<InputEval>;
type ReaderComponent = FrameworkComponent<ReaderEval>;

/// Builds both components. The order here fixes the column order inside the
/// main and interaction trees: Input table first, then Reader table.
fn components(
    log_input: u32,
    log_reader: u32,
    relation: &TensorRelation,
    claimed_sums: [SecureField; 2],
) -> (InputComponent, ReaderComponent) {
    let mut allocator = TraceLocationAllocator::new_with_preprocessed_columns(&preprocessed_ids());
    let input = FrameworkComponent::new(
        &mut allocator,
        InputEval {
            log_size: log_input,
            relation: relation.clone(),
        },
        claimed_sums[0],
    );
    let reader = FrameworkComponent::new(
        &mut allocator,
        ReaderEval {
            log_size: log_reader,
            relation: relation.clone(),
        },
        claimed_sums[1],
    );
    (input, reader)
}

/// Log sizes of every column in the preprocessed, main and interaction trees,
/// derived from the table heights alone.
fn column_log_sizes(log_input: u32, log_reader: u32) -> TreeVec<Vec<u32>> {
    let zero = SecureField::zero();
    let (input, reader) = components(
        log_input,
        log_reader,
        &TensorRelation::dummy(),
        [zero, zero],
    );
    let mut sizes = TreeVec::concat_cols(
        [
            input.trace_log_degree_bounds(),
            reader.trace_log_degree_bounds(),
        ]
        .into_iter(),
    );
    sizes[0] = preprocessed_log_sizes(log_input, log_reader);
    sizes
}

/// Binds the statement to the transcript before any challenge is drawn.
///
/// Without this a prover could look at the lookup challenges first and then
/// search for a public output whose LogUp terms happen to balance.
fn mix_statement(
    channel: &mut Blake2sChannel,
    log_input: u32,
    log_reader: u32,
    public_input: &[M31],
    public_output: &[M31],
) {
    channel.mix_u64(log_input as u64);
    channel.mix_u64(log_reader as u64);
    channel.mix_u32s(&public_input.iter().map(|v| v.0).collect::<Vec<_>>());
    channel.mix_u32s(&public_output.iter().map(|v| v.0).collect::<Vec<_>>());
}

fn combine(relation: &TensorRelation, id: u32, idx: usize, value: M31) -> SecureField {
    <TensorRelation as Relation<M31, SecureField>>::combine(
        relation,
        &[m31(id), M31::from(idx), value],
    )
}

/// The LogUp terms the verifier contributes: it produces every public input
/// element once and reads every public output element once.
///
/// Returns `None` if a denominator is zero, which happens with negligible
/// probability for honest inputs and is treated as a rejection.
fn public_logup_sum(
    relation: &TensorRelation,
    public_input: &[M31],
    public_output: &[M31],
) -> Option<SecureField> {
    let mut sum = SecureField::zero();
    for (idx, &value) in public_input.iter().enumerate() {
        sum -= checked_inverse(combine(relation, PUBLIC_INPUT_ID, idx, value))?;
    }
    for (idx, &value) in public_output.iter().enumerate() {
        sum += checked_inverse(combine(relation, OUTPUT_ID, idx, value))?;
    }
    Some(sum)
}

/// Verifies that `public_output` is the committed model's output on
/// `public_input`.
///
/// Stwo's `verify` checks that some committed columns satisfy the constraints.
/// The checks that turn that into the statement above are made here.
pub fn verify_toy(
    commitment: &ToyCommitment,
    public_input: &[M31],
    public_output: &[M31],
    proof: ToyProof,
) -> Result<(), ToyVerifyError> {
    // The proof carries its own proof parameters and Stwo's examples trust
    // them. The parameters must be the commitment's.
    if proof.stark_proof.config != commitment.config {
        return Err(ToyVerifyError::ConfigMismatch);
    }
    if proof.stark_proof.commitments.len() != N_COMMITMENTS {
        return Err(ToyVerifyError::MalformedProof);
    }
    // Stwo does not compare the preprocessed root with anything. Without this
    // check the prover could prove a different model.
    if proof.stark_proof.commitments[0] != commitment.preprocessed_root {
        return Err(ToyVerifyError::RootMismatch);
    }
    verify_with(
        commitment.log_input,
        commitment.log_reader,
        commitment.config,
        commitment.preprocessed_root,
        public_input,
        public_output,
        proof,
    )
}

/// Verification with the table heights, parameters and preprocessed root
/// supplied by the caller. [`verify_toy`] is the only sound caller: it takes
/// all of them from the commitment.
fn verify_with(
    log_input: u32,
    log_reader: u32,
    config: PcsConfig,
    preprocessed_root: Blake2sHash,
    public_input: &[M31],
    public_output: &[M31],
    proof: ToyProof,
) -> Result<(), ToyVerifyError> {
    if public_input.len() != 1 << log_input || public_output.len() != 1 << log_reader {
        return Err(ToyVerifyError::PublicValueShape);
    }
    if proof.stark_proof.commitments.len() != N_COMMITMENTS {
        return Err(ToyVerifyError::MalformedProof);
    }

    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let commitment_scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    let sizes = column_log_sizes(log_input, log_reader);

    commitment_scheme.commit(preprocessed_root, &sizes[0], channel);
    mix_statement(channel, log_input, log_reader, public_input, public_output);
    commitment_scheme.commit(proof.stark_proof.commitments[1], &sizes[1], channel);

    let relation = TensorRelation::draw(channel);
    channel.mix_felts(&proof.claimed_sums);

    let public_sum = public_logup_sum(&relation, public_input, public_output)
        .ok_or(ToyVerifyError::LogupSumNonZero)?;
    if proof.claimed_sums[0] + proof.claimed_sums[1] + public_sum != SecureField::zero() {
        return Err(ToyVerifyError::LogupSumNonZero);
    }

    commitment_scheme.commit(proof.stark_proof.commitments[2], &sizes[2], channel);

    let (input, reader) = components(log_input, log_reader, &relation, proof.claimed_sums);
    verify(
        &[&input as &dyn Component, &reader as &dyn Component],
        channel,
        commitment_scheme,
        proof.stark_proof,
    )
    .map_err(ToyVerifyError::Stark)
}

#[cfg(feature = "prover")]
pub mod prover {
    use stwo::core::ColumnVec;
    use stwo::prover::backend::simd::column::BaseColumn;
    use stwo::prover::backend::simd::m31::{PackedM31, LOG_N_LANES};
    use stwo::prover::backend::simd::qm31::PackedQM31;
    use stwo::prover::backend::simd::SimdBackend;
    use stwo::prover::{prove, CommitmentSchemeProver, ComponentProver, ProvingError};
    use stwo_constraint_framework::LogupTraceGenerator;

    use super::*;
    use crate::orientation::common::trace::{column, evaluation, twiddles, Evaluation};

    /// The values the prover commits to in the main trace.
    #[derive(Clone, Debug)]
    pub struct ToyWitness {
        /// Input table: one value per row.
        pub input_values: Vec<M31>,
        /// Reader table: the value each row read.
        pub reader_x: Vec<M31>,
        /// Reader table: the value each row computed.
        pub reader_y: Vec<M31>,
    }

    impl ToyWitness {
        pub fn honest(model: &ToyModel, input: &[M31]) -> Self {
            let reader_x: Vec<M31> = model.src_idx.iter().map(|&i| input[i as usize]).collect();
            let reader_y = reader_x.iter().map(|&x| x * x + M31::one()).collect();
            Self {
                input_values: input.to_vec(),
                reader_x,
                reader_y,
            }
        }
    }

    struct Preprocessed {
        input_idx: BaseColumn,
        input_read_count: BaseColumn,
        reader_src_idx: BaseColumn,
        reader_row_idx: BaseColumn,
    }

    impl Preprocessed {
        fn new(model: &ToyModel) -> Self {
            let to_m31 = |v: &[u32]| v.iter().map(|&x| m31(x)).collect::<Vec<_>>();
            let input_rows: Vec<u32> = (0..1u32 << model.log_input).collect();
            let reader_rows: Vec<u32> = (0..1u32 << model.log_reader).collect();
            Self {
                input_idx: column(&to_m31(&input_rows)),
                input_read_count: column(&to_m31(&model.read_counts())),
                reader_src_idx: column(&to_m31(&model.src_idx)),
                reader_row_idx: column(&to_m31(&reader_rows)),
            }
        }

        /// In the order of [`preprocessed_ids`].
        fn evaluations(&self) -> Vec<Evaluation> {
            [
                &self.input_idx,
                &self.input_read_count,
                &self.reader_src_idx,
                &self.reader_row_idx,
            ]
            .map(|c| evaluation(c.clone()))
            .to_vec()
        }
    }

    /// Computes the model commitment. Deterministic and secret-free: anyone
    /// can recompute it from the model.
    ///
    /// The root depends on the blowup factor in `config`, because the Merkle
    /// tree is built over the extended columns.
    pub fn setup_toy(model: &ToyModel, config: PcsConfig) -> ToyCommitment {
        let twiddles = twiddles(
            model.log_input.max(model.log_reader),
            config.fri_config.log_blowup_factor,
        );
        let mut commitment_scheme =
            CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(Preprocessed::new(model).evaluations());
        tree_builder.commit(&mut Blake2sChannel::default());
        ToyCommitment {
            log_input: model.log_input,
            log_reader: model.log_reader,
            preprocessed_root: commitment_scheme.roots()[0],
            config,
        }
    }

    fn input_interaction_trace(
        log_size: u32,
        idx: &BaseColumn,
        read_count: &BaseColumn,
        value: &BaseColumn,
        relation: &TensorRelation,
    ) -> (ColumnVec<Evaluation>, SecureField) {
        let public_id = PackedM31::broadcast(m31(PUBLIC_INPUT_ID));
        let input_id = PackedM31::broadcast(m31(INPUT_ID));
        let mut logup_gen = LogupTraceGenerator::new(log_size);
        let mut col_gen = logup_gen.new_col();
        for vec_row in 0..(1 << (log_size - LOG_N_LANES)) {
            let (i, count, v) = (
                idx.data[vec_row],
                read_count.data[vec_row],
                value.data[vec_row],
            );
            let taken: PackedQM31 = relation.combine(&[public_id, i, v]);
            let emitted: PackedQM31 = relation.combine(&[input_id, i, v]);
            // 1 / taken - count / emitted
            col_gen.write_frac(vec_row, emitted - taken * count, taken * emitted);
        }
        col_gen.finalize_col();
        logup_gen.finalize_last()
    }

    fn reader_interaction_trace(
        log_size: u32,
        src_idx: &BaseColumn,
        row_idx: &BaseColumn,
        x: &BaseColumn,
        y: &BaseColumn,
        relation: &TensorRelation,
    ) -> (ColumnVec<Evaluation>, SecureField) {
        let input_id = PackedM31::broadcast(m31(INPUT_ID));
        let output_id = PackedM31::broadcast(m31(OUTPUT_ID));
        let mut logup_gen = LogupTraceGenerator::new(log_size);
        let mut col_gen = logup_gen.new_col();
        for vec_row in 0..(1 << (log_size - LOG_N_LANES)) {
            let read: PackedQM31 =
                relation.combine(&[input_id, src_idx.data[vec_row], x.data[vec_row]]);
            let emitted: PackedQM31 =
                relation.combine(&[output_id, row_idx.data[vec_row], y.data[vec_row]]);
            // 1 / read - 1 / emitted
            col_gen.write_frac(vec_row, emitted - read, read * emitted);
        }
        col_gen.finalize_col();
        logup_gen.finalize_last()
    }

    /// Proves that `public_output` is `model`'s output on `public_input`.
    ///
    /// The witness is passed separately so that tests can supply one that does
    /// not match the statement.
    pub fn prove_toy(
        model: &ToyModel,
        config: PcsConfig,
        public_input: &[M31],
        public_output: &[M31],
        witness: &ToyWitness,
    ) -> Result<ToyProof, ProvingError> {
        let (log_input, log_reader) = (model.log_input, model.log_reader);
        assert!(log_input >= LOG_N_LANES && log_reader >= LOG_N_LANES);
        assert_eq!(witness.input_values.len(), 1 << log_input);
        assert_eq!(witness.reader_x.len(), 1 << log_reader);
        assert_eq!(witness.reader_y.len(), 1 << log_reader);

        let twiddles = twiddles(
            log_input.max(log_reader),
            config.fri_config.log_blowup_factor,
        );
        let channel = &mut Blake2sChannel::default();
        config.mix_into(channel);
        let mut commitment_scheme =
            CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);

        // Tree 0: preprocessed columns.
        let preprocessed = Preprocessed::new(model);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(preprocessed.evaluations());
        tree_builder.commit(channel);

        mix_statement(channel, log_input, log_reader, public_input, public_output);

        // Tree 1: main trace. Input table columns first, then Reader table.
        let input_value = column(&witness.input_values);
        let reader_x = column(&witness.reader_x);
        let reader_y = column(&witness.reader_y);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(
            [&input_value, &reader_x, &reader_y]
                .map(|c| evaluation(c.clone()))
                .to_vec(),
        );
        tree_builder.commit(channel);

        // Challenges are drawn only now, after the main trace is committed.
        let relation = TensorRelation::draw(channel);

        // Tree 2: interaction trace, same table order.
        let (input_interaction, input_sum) = input_interaction_trace(
            log_input,
            &preprocessed.input_idx,
            &preprocessed.input_read_count,
            &input_value,
            &relation,
        );
        let (reader_interaction, reader_sum) = reader_interaction_trace(
            log_reader,
            &preprocessed.reader_src_idx,
            &preprocessed.reader_row_idx,
            &reader_x,
            &reader_y,
            &relation,
        );
        let claimed_sums = [input_sum, reader_sum];
        channel.mix_felts(&claimed_sums);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(
            input_interaction
                .into_iter()
                .chain(reader_interaction)
                .collect::<Vec<_>>(),
        );
        tree_builder.commit(channel);

        let (input, reader) = components(log_input, log_reader, &relation, claimed_sums);
        let stark_proof = prove(
            &[
                &input as &dyn ComponentProver<SimdBackend>,
                &reader as &dyn ComponentProver<SimdBackend>,
            ],
            channel,
            commitment_scheme,
        )?;
        Ok(ToyProof {
            claimed_sums,
            stark_proof,
        })
    }

    /// Verification that takes the preprocessed root and the proof parameters
    /// from the proof itself, as Stwo's own examples do.
    ///
    /// UNSOUND. It exists so tests can show that a proof for a different model,
    /// or one made with weaker parameters, is internally valid and is turned
    /// away only by the checks in [`verify_toy`].
    pub fn verify_toy_trusting_proof(
        log_input: u32,
        log_reader: u32,
        public_input: &[M31],
        public_output: &[M31],
        proof: ToyProof,
    ) -> Result<(), ToyVerifyError> {
        if proof.stark_proof.commitments.is_empty() {
            return Err(ToyVerifyError::MalformedProof);
        }
        let config = proof.stark_proof.config;
        let root = proof.stark_proof.commitments[0];
        verify_with(
            log_input,
            log_reader,
            config,
            root,
            public_input,
            public_output,
            proof,
        )
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use stwo::prover::ProvingError;

    use super::prover::{prove_toy, setup_toy, verify_toy_trusting_proof, ToyWitness};
    use super::*;
    use crate::orientation::common::{insecure_test_pcs_config, insecure_weaker_test_pcs_config};

    const LOG_INPUT: u32 = 4;
    const LOG_READER: u32 = 6;

    /// A model whose read counts are uneven and include zero.
    fn model() -> ToyModel {
        let src_idx = (0..1u32 << LOG_READER)
            .map(|j| (j * j + 1) % (1 << LOG_INPUT))
            .collect();
        ToyModel::new(LOG_INPUT, LOG_READER, src_idx)
    }

    fn input() -> Vec<M31> {
        (0..1u32 << LOG_INPUT).map(|i| m31(3 * i + 5)).collect()
    }

    struct Honest {
        model: ToyModel,
        commitment: ToyCommitment,
        input: Vec<M31>,
        output: Vec<M31>,
        proof: ToyProof,
    }

    fn honest() -> Honest {
        let model = model();
        let config = insecure_test_pcs_config();
        let commitment = setup_toy(&model, config);
        let input = input();
        let output = model.evaluate(&input);
        let witness = ToyWitness::honest(&model, &input);
        let proof = prove_toy(&model, config, &input, &output, &witness).unwrap();
        Honest {
            model,
            commitment,
            input,
            output,
            proof,
        }
    }

    #[test]
    fn fixture_has_uneven_read_counts() {
        let counts = model().read_counts();
        assert!(counts.contains(&0), "want an element nobody reads");
        assert!(counts.iter().any(|&c| c > 1));
        assert_eq!(counts.iter().sum::<u32>(), 1 << LOG_READER);
    }

    #[test]
    fn honest_proof_verifies() {
        let h = honest();
        assert_ne!(h.commitment.log_input, h.commitment.log_reader);
        verify_toy(&h.commitment, &h.input, &h.output, h.proof).unwrap();
    }

    #[test]
    fn setup_is_deterministic() {
        let config = insecure_test_pcs_config();
        assert_eq!(setup_toy(&model(), config), setup_toy(&model(), config));
    }

    #[test]
    fn prover_root_matches_setup() {
        let h = honest();
        assert_eq!(
            h.proof.stark_proof.commitments[0],
            h.commitment.preprocessed_root
        );
    }

    #[test]
    fn proof_round_trips_through_a_file() {
        let h = honest();
        let path = std::env::temp_dir().join(format!(
            "stark-tinygrad-m0-{}-{:?}.proof.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, serde_json::to_vec(&h.proof).unwrap()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let restored: ToyProof = serde_json::from_slice(&bytes).unwrap();
        verify_toy(&h.commitment, &h.input, &h.output, restored).unwrap();
    }

    #[test]
    fn commitment_round_trips_through_json() {
        let h = honest();
        let json = serde_json::to_string(&h.commitment).unwrap();
        let restored: ToyCommitment = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, h.commitment);
    }

    #[test]
    fn wrong_public_input_is_rejected() {
        let h = honest();
        let mut input = h.input.clone();
        input[3] += M31::one();
        assert!(verify_toy(&h.commitment, &input, &h.output, h.proof).is_err());
    }

    #[test]
    fn wrong_public_output_is_rejected() {
        let h = honest();
        let mut output = h.output.clone();
        output[17] += M31::one();
        assert!(verify_toy(&h.commitment, &h.input, &output, h.proof).is_err());
    }

    #[test]
    fn wrong_length_public_values_are_rejected() {
        let h = honest();
        let short = &h.output[..h.output.len() - 1];
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, short, h.proof),
            Err(ToyVerifyError::PublicValueShape)
        ));
    }

    /// A prover that swaps in different wiring can make an internally valid
    /// proof of an output the real model does not produce. Only the root check
    /// stops it.
    #[test]
    fn proof_for_different_wiring_is_rejected_by_the_root_check() {
        let h = honest();
        let mut other_src = h.model.src_idx.clone();
        other_src[5] = (other_src[5] + 1) % (1 << LOG_INPUT);
        let other_model = ToyModel::new(LOG_INPUT, LOG_READER, other_src);
        let false_output = other_model.evaluate(&h.input);
        assert_ne!(false_output, h.output, "the claim under test must be false");

        let witness = ToyWitness::honest(&other_model, &h.input);
        let forged = prove_toy(
            &other_model,
            h.commitment.config,
            &h.input,
            &false_output,
            &witness,
        )
        .unwrap();

        // Internally valid: Stwo alone accepts it.
        verify_toy_trusting_proof(
            LOG_INPUT,
            LOG_READER,
            &h.input,
            &false_output,
            forged.clone(),
        )
        .unwrap();
        // Rejected against the real model's commitment.
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &false_output, forged),
            Err(ToyVerifyError::RootMismatch)
        ));
    }

    /// A second line of defence, independent of the explicit comparison: the
    /// verifier feeds the commitment's root, not the proof's, into the Merkle
    /// verifier. A proof built on other preprocessed columns then fails its
    /// decommitments even if the comparison were missing.
    #[test]
    fn proof_with_different_preprocessed_root_never_verifies() {
        let h = honest();
        let other_model = ToyModel::new(
            LOG_INPUT,
            LOG_READER,
            h.model.src_idx.iter().rev().copied().collect(),
        );
        let output = other_model.evaluate(&h.input);
        let witness = ToyWitness::honest(&other_model, &h.input);
        let proof = prove_toy(
            &other_model,
            h.commitment.config,
            &h.input,
            &output,
            &witness,
        )
        .unwrap();
        assert!(verify_toy(&h.commitment, &h.input, &output, proof).is_err());
    }

    /// The proof carries its own parameters. A proof made with weaker ones is
    /// internally valid and must be refused.
    #[test]
    fn proof_with_weaker_parameters_is_rejected_by_the_config_check() {
        let h = honest();
        let weak = insecure_weaker_test_pcs_config();
        assert_ne!(weak, h.commitment.config);
        let witness = ToyWitness::honest(&h.model, &h.input);
        let proof = prove_toy(&h.model, weak, &h.input, &h.output, &witness).unwrap();

        // Same blowup, so the same preprocessed root: only the config differs.
        assert_eq!(
            proof.stark_proof.commitments[0],
            h.commitment.preprocessed_root
        );
        verify_toy_trusting_proof(LOG_INPUT, LOG_READER, &h.input, &h.output, proof.clone())
            .unwrap();
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &h.output, proof),
            Err(ToyVerifyError::ConfigMismatch)
        ));
    }

    /// A witness that breaks the arithmetic constraint cannot be proved.
    #[test]
    fn witness_breaking_the_arithmetic_constraint_cannot_be_proved() {
        let h = honest();
        let mut witness = ToyWitness::honest(&h.model, &h.input);
        witness.reader_y[9] += M31::one();
        let result = prove_toy(&h.model, h.commitment.config, &h.input, &h.output, &witness);
        assert!(matches!(result, Err(ProvingError::ConstraintsNotSatisfied)));
    }

    /// A reader row that uses a value the Input table never emitted satisfies
    /// every per-table constraint. Only the cross-table sum catches it.
    #[test]
    fn value_not_in_the_input_table_is_caught_by_the_sum_check() {
        let h = honest();
        let mut witness = ToyWitness::honest(&h.model, &h.input);
        witness.reader_x[9] += M31::one();
        witness.reader_y[9] = witness.reader_x[9] * witness.reader_x[9] + M31::one();
        let mut false_output = h.output.clone();
        false_output[9] = witness.reader_y[9];

        let proof = prove_toy(
            &h.model,
            h.commitment.config,
            &h.input,
            &false_output,
            &witness,
        )
        .expect("each table is self-consistent, so the STARK itself proves");
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &false_output, proof),
            Err(ToyVerifyError::LogupSumNonZero)
        ));
    }

    /// The same for the Input table: committing a value other than the public
    /// one, consistently everywhere downstream.
    #[test]
    fn input_table_value_differing_from_public_input_is_rejected() {
        let h = honest();
        let mut fake_input = h.input.clone();
        fake_input[2] += M31::one();
        // The whole trace is honest for `fake_input`...
        let witness = ToyWitness::honest(&h.model, &fake_input);
        let fake_output = h.model.evaluate(&fake_input);
        // ...but the statement claims it for the real input.
        let proof = prove_toy(
            &h.model,
            h.commitment.config,
            &h.input,
            &fake_output,
            &witness,
        )
        .unwrap();
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &fake_output, proof),
            Err(ToyVerifyError::LogupSumNonZero)
        ));
    }

    #[test]
    fn tampered_claimed_sum_is_rejected() {
        let h = honest();
        let mut proof = h.proof;
        proof.claimed_sums[0] += SecureField::one();
        proof.claimed_sums[1] -= SecureField::one();
        // The two changes cancel in the sum check, so this reaches Stwo.
        assert!(verify_toy(&h.commitment, &h.input, &h.output, proof).is_err());
    }

    #[test]
    fn tampered_sampled_value_is_rejected() {
        let h = honest();
        let mut proof = h.proof;
        proof.stark_proof.0.sampled_values[1][0][0] += SecureField::one();
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &h.output, proof),
            Err(ToyVerifyError::Stark(_))
        ));
    }

    /// Stwo's verifier panics on some malformed proofs instead of returning an
    /// error (it zips the proof's decommitments against its trees with
    /// `zip_eq`). A panic is not an acceptance, but a verifier that must
    /// return a verdict has to catch it. This test records the behaviour so a
    /// library upgrade that changes it is noticed.
    #[test]
    fn proof_with_a_missing_decommitment_is_never_accepted() {
        let h = honest();
        let mut proof = h.proof;
        proof.stark_proof.0.decommitments.0.pop();
        let outcome = std::panic::catch_unwind(|| {
            verify_toy(&h.commitment, &h.input, &h.output, proof).is_ok()
        });
        match outcome {
            Ok(accepted) => assert!(!accepted, "a malformed proof was accepted"),
            Err(_) => {
                // Stwo 2.3.0 takes this branch. See docs/NOTES.md.
            }
        }
    }

    #[test]
    fn truncated_commitments_are_rejected_without_panicking() {
        let h = honest();
        let mut proof = h.proof;
        proof.stark_proof.0.commitments.0.pop();
        assert!(matches!(
            verify_toy(&h.commitment, &h.input, &h.output, proof),
            Err(ToyVerifyError::MalformedProof)
        ));
    }
}
