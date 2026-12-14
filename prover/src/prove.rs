//! Setup and proving. Only built with the `prover` feature.

use num_traits::Zero;
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::m31::M31;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::PcsConfig;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleChannel;
use stwo::core::ColumnVec;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::m31::{PackedM31, LOG_N_LANES};
use stwo::prover::backend::simd::qm31::PackedQM31;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::{prove as stwo_prove, CommitmentSchemeProver, ProvingError};
use stwo_constraint_framework::{LogupTraceGenerator, Relation};

use crate::air::{components, AccumulatorRelation, TableKind, TableSpec};
use crate::commitment::{
    named_parameters, Commitment, OpInfo, HASH, MIN_LOG_TABLE_SIZE, STATEMENT_M2,
};
use crate::model::{
    LinearOp, LinearWitness, Model, ModelError, ARITHMETIZER, FIELD, QUANTIZATION, SCHEMA_VERSION,
};
use crate::util::trace::{column, evaluation, twiddles, Evaluation};
use crate::util::{felt, m31};
use crate::verify::{mix_statement, Proof};

const _: () = assert!(MIN_LOG_TABLE_SIZE == LOG_N_LANES);

fn log_table_size(rows: usize) -> u32 {
    rows.next_power_of_two().ilog2().max(MIN_LOG_TABLE_SIZE)
}

/// The tables a linear layer needs, in the order they are committed.
pub fn table_specs(op: &LinearOp) -> Vec<TableSpec> {
    vec![
        TableSpec {
            op: 0,
            kind: TableKind::Mac,
            log_size: log_table_size(op.wiring.n_rows()),
        },
        TableSpec {
            op: 0,
            kind: TableKind::Rescale,
            log_size: log_table_size(op.n_out),
        },
    ]
}

/// The preprocessed columns of both tables, in row order.
struct Preprocessed {
    mac_w: Vec<M31>,
    mac_init: Vec<M31>,
    mac_keep: Vec<M31>,
    mac_is_last: Vec<M31>,
    mac_out_idx: Vec<M31>,
    rescale_out_idx: Vec<M31>,
    rescale_is_real: Vec<M31>,
    rescale_pow2s: Vec<M31>,
    rescale_half: Vec<M31>,
}

impl Preprocessed {
    fn new(op: &LinearOp, tables: &[TableSpec]) -> Self {
        let mac_len = 1usize << tables[0].log_size;
        let rescale_len = 1usize << tables[1].log_size;
        let zeros = |len| vec![M31::zero(); len];
        let mut p = Self {
            mac_w: zeros(mac_len),
            mac_init: zeros(mac_len),
            mac_keep: zeros(mac_len),
            mac_is_last: zeros(mac_len),
            mac_out_idx: zeros(mac_len),
            rescale_out_idx: zeros(rescale_len),
            rescale_is_real: zeros(rescale_len),
            rescale_pow2s: zeros(rescale_len),
            rescale_half: zeros(rescale_len),
        };

        let rows = op.wiring.n_rows();
        let mut group = 0usize;
        for row in 0..rows {
            let reset = op.wiring.reset[row];
            if reset && row > 0 {
                group += 1;
            }
            let last = row + 1 == rows || op.wiring.reset[row + 1];
            p.mac_w[row] = felt(op.weight[op.wiring.weight_index[row] as usize] as i64);
            p.mac_init[row] = if reset {
                felt(op.bias[group] as i64)
            } else {
                M31::zero()
            };
            p.mac_keep[row] = m31(!reset as u32);
            p.mac_is_last[row] = m31(last as u32);
            p.mac_out_idx[row] = M31::from(group);
        }
        // Rows past `rows` stay zero: padding.

        for j in 0..op.n_out {
            p.rescale_out_idx[j] = M31::from(j);
            p.rescale_is_real[j] = m31(1);
            p.rescale_pow2s[j] = m31(1 << op.shift);
            p.rescale_half[j] = m31(1 << (op.shift - 1));
        }
        p
    }

    /// In the order of [`crate::air::preprocessed_ids`].
    fn row_order_columns(&self) -> [&Vec<M31>; 9] {
        [
            &self.mac_w,
            &self.mac_init,
            &self.mac_keep,
            &self.mac_is_last,
            &self.mac_out_idx,
            &self.rescale_out_idx,
            &self.rescale_is_real,
            &self.rescale_pow2s,
            &self.rescale_half,
        ]
    }

    fn evaluations(&self) -> Vec<Evaluation> {
        self.row_order_columns()
            .map(|c| evaluation(column(c)))
            .to_vec()
    }
}

/// The witness columns of both tables, in row order and padded to the table
/// heights. Tests alter these to model a dishonest prover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traces {
    pub mac_x: Vec<M31>,
    pub mac_acc: Vec<M31>,
    pub rescale_acc: Vec<M31>,
    pub rescale_q: Vec<M31>,
    pub rescale_r: Vec<M31>,
}

/// Lays a witness into table rows.
///
/// The multiply rows' running accumulators are computed here from the weights
/// and the input. The rescale table's `acc`, `q` and `r` are copied from the
/// witness as given, so that a wrong hint is caught by the constraints and
/// not corrected on the way in.
pub fn build_traces(op: &LinearOp, witness: &LinearWitness) -> Result<Traces, ModelError> {
    for (what, len, want) in [
        ("x", witness.x.len(), op.n_in),
        ("acc", witness.acc.len(), op.n_out),
        ("q", witness.q.len(), op.n_out),
        ("r", witness.r.len(), op.n_out),
    ] {
        if len != want {
            return Err(ModelError(format!(
                "witness {what} has {len} elements, expected {want}"
            )));
        }
    }
    let tables = table_specs(op);
    let mac_len = 1usize << tables[0].log_size;
    let rescale_len = 1usize << tables[1].log_size;

    let mut mac_x = vec![M31::zero(); mac_len];
    let mut mac_acc = vec![M31::zero(); mac_len];
    let mut group = 0usize;
    let mut running = M31::zero();
    for row in 0..op.wiring.n_rows() {
        if op.wiring.reset[row] {
            if row > 0 {
                group += 1;
            }
            running = felt(op.bias[group] as i64);
        }
        let w = felt(op.weight[op.wiring.weight_index[row] as usize] as i64);
        let x = felt(witness.x[op.wiring.input_index[row] as usize]);
        running += w * x;
        mac_x[row] = x;
        mac_acc[row] = running;
    }

    let pad = |values: &[i64]| {
        let mut out = vec![M31::zero(); rescale_len];
        for (slot, &v) in out.iter_mut().zip(values) {
            *slot = felt(v);
        }
        out
    };
    Ok(Traces {
        mac_x,
        mac_acc,
        rescale_acc: pad(&witness.acc),
        rescale_q: pad(&witness.q),
        rescale_r: pad(&witness.r),
    })
}

/// Computes the model commitment. Deterministic and secret-free: anyone can
/// recompute it from the model.
pub fn setup(model: &Model, parameters: &str) -> Result<Commitment, String> {
    let config = named_parameters(parameters)
        .ok_or_else(|| format!("unknown proof parameters {parameters:?}"))?;
    let op = &model.op;
    let tables = table_specs(op);
    let max_log = tables.iter().map(|t| t.log_size).max().unwrap();
    let twiddles = twiddles(max_log, config.fri_config.log_blowup_factor);
    let mut commitment_scheme =
        CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(Preprocessed::new(op, &tables).evaluations());
    tree_builder.commit(&mut Blake2sChannel::default());

    let commitment = Commitment {
        schema_version: SCHEMA_VERSION,
        arithmetizer: ARITHMETIZER.into(),
        field: FIELD.into(),
        hash: HASH.into(),
        quantization: QUANTIZATION.into(),
        statement: STATEMENT_M2.into(),
        parameters: parameters.into(),
        config,
        preprocessed_root: commitment_scheme.roots()[0],
        tables,
        info: vec![OpInfo {
            name: op.name.clone(),
            n_in: op.n_in,
            n_out: op.n_out,
            shift: op.shift,
            q_bits: op.bound.q_bits,
        }],
    };
    commitment.validate()?;
    Ok(commitment)
}

/// One LogUp column holding `numerator / combine(op, idx, value)` per row.
fn single_fraction_logup(
    log_size: u32,
    op: u32,
    numerator: &BaseColumn,
    negate: bool,
    idx: &BaseColumn,
    value: &BaseColumn,
    relation: &AccumulatorRelation,
) -> (ColumnVec<Evaluation>, SecureField) {
    let op = PackedM31::broadcast(m31(op));
    let mut logup_gen = LogupTraceGenerator::new(log_size);
    let mut col_gen = logup_gen.new_col();
    for vec_row in 0..(1 << (log_size - LOG_N_LANES)) {
        let denom: PackedQM31 = relation.combine(&[op, idx.data[vec_row], value.data[vec_row]]);
        let n = numerator.data[vec_row];
        col_gen.write_frac(vec_row, if negate { -n } else { n }.into(), denom);
    }
    col_gen.finalize_col();
    logup_gen.finalize_last()
}

/// Proves that the committed layer's accumulate and rescale equations hold
/// for the given trace columns.
pub fn prove(model: &Model, config: PcsConfig, traces: &Traces) -> Result<Proof, ProvingError> {
    let op = &model.op;
    let tables = table_specs(op);
    let (mac, rescale) = (tables[0], tables[1]);
    assert_eq!(traces.mac_x.len(), 1 << mac.log_size);
    assert_eq!(traces.mac_acc.len(), 1 << mac.log_size);
    for col in [&traces.rescale_acc, &traces.rescale_q, &traces.rescale_r] {
        assert_eq!(col.len(), 1 << rescale.log_size);
    }

    let max_log = mac.log_size.max(rescale.log_size);
    let twiddles = twiddles(max_log, config.fri_config.log_blowup_factor);
    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let mut commitment_scheme =
        CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);

    // Tree 0: preprocessed columns.
    let preprocessed = Preprocessed::new(op, &tables);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(preprocessed.evaluations());
    tree_builder.commit(channel);

    mix_statement(channel, &tables);

    // Tree 1: main trace, in the order the components ask for columns.
    let mac_acc = column(&traces.mac_acc);
    let rescale_acc = column(&traces.rescale_acc);
    let main = [
        column(&traces.mac_x),
        mac_acc.clone(),
        rescale_acc.clone(),
        column(&traces.rescale_q),
        column(&traces.rescale_r),
    ];
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(main.map(evaluation).to_vec());
    tree_builder.commit(channel);

    // Challenges exist only from here on.
    let relation = AccumulatorRelation::draw(channel);

    // Tree 2: interaction trace.
    let (mac_logup, mac_sum) = single_fraction_logup(
        mac.log_size,
        mac.op,
        &column(&preprocessed.mac_is_last),
        true,
        &column(&preprocessed.mac_out_idx),
        &mac_acc,
        &relation,
    );
    let (rescale_logup, rescale_sum) = single_fraction_logup(
        rescale.log_size,
        rescale.op,
        &column(&preprocessed.rescale_is_real),
        false,
        &column(&preprocessed.rescale_out_idx),
        &rescale_acc,
        &relation,
    );
    let claimed_sums = vec![mac_sum, rescale_sum];
    channel.mix_felts(&claimed_sums);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(
        mac_logup
            .into_iter()
            .chain(rescale_logup)
            .collect::<Vec<_>>(),
    );
    tree_builder.commit(channel);

    let built = components(&tables, &relation, &claimed_sums);
    let provers: Vec<_> = built.iter().map(|c| c.as_prover()).collect();
    let stark_proof = stwo_prove(&provers, channel, commitment_scheme)?;
    Ok(Proof {
        claimed_sums,
        stark_proof,
    })
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::commitment::PARAMETERS_INSECURE_TEST;
    use crate::verify::{verify, VerifyError};

    /// A small deterministic generator, so tests need no random-number crate.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn int8(&mut self) -> i8 {
            // One value in eight is an extreme.
            match self.next() % 16 {
                0 => -128,
                1 => 127,
                _ => (self.next() % 256) as u8 as i8,
            }
        }
    }

    fn random_model(seed: u64, n_in: usize, n_out: usize, shift: u32) -> (Model, Vec<i8>) {
        let mut rng = Lcg(seed);
        let weight: Vec<i8> = (0..n_in * n_out).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..n_out)
            .map(|_| (rng.next() % 4001) as i32 - 2000)
            .collect();
        let x: Vec<i8> = (0..n_in).map(|_| rng.int8()).collect();
        let op = LinearOp::dense("fc", n_in, n_out, shift, weight, bias).unwrap();
        (Model { op }, x)
    }

    struct Fixture {
        model: Model,
        commitment: Commitment,
        witness: LinearWitness,
        traces: Traces,
    }

    fn fixture(seed: u64, n_in: usize, n_out: usize, shift: u32) -> Fixture {
        let (model, x) = random_model(seed, n_in, n_out, shift);
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = LinearWitness::honest(&model.op, &x);
        let traces = build_traces(&model.op, &witness).unwrap();
        Fixture {
            model,
            commitment,
            witness,
            traces,
        }
    }

    /// The standard fixture: 7 inputs and 5 outputs, so neither table fills
    /// its power-of-two height and both have padding rows.
    fn standard() -> Fixture {
        fixture(1, 7, 5, 4)
    }

    impl Fixture {
        fn prove(&self, traces: &Traces) -> Result<Proof, ProvingError> {
            prove(&self.model, self.commitment.config, traces)
        }

        fn prove_honest(&self) -> Proof {
            self.prove(&self.traces).unwrap()
        }

        fn real_mac_rows(&self) -> usize {
            self.model.op.wiring.n_rows()
        }
    }

    fn refused(result: Result<Proof, ProvingError>) -> bool {
        matches!(result, Err(ProvingError::ConstraintsNotSatisfied))
    }

    // ---- the honest path ------------------------------------------------

    #[test]
    fn honest_proofs_verify_across_shapes() {
        // (n_in, n_out, shift): padded and exactly-full tables, a single
        // output, a single input, and tables of very different heights.
        for (i, &(n_in, n_out, shift)) in [
            (7, 5, 4),
            (8, 4, 3),  // 32 multiply rows: the table is exactly full
            (4, 16, 1), // 16 outputs: the rescale table is exactly full
            (1, 1, 1),
            (1, 20, 2),
            (300, 3, 9),
            (33, 17, 6),
        ]
        .iter()
        .enumerate()
        {
            let f = fixture(100 + i as u64, n_in, n_out, shift);
            verify(&f.commitment, f.prove_honest()).unwrap_or_else(|e| {
                panic!("({n_in}, {n_out}, {shift}) did not verify: {e}");
            });
        }
    }

    #[test]
    fn the_standard_fixture_has_padding_in_both_tables() {
        let f = standard();
        assert_eq!(f.real_mac_rows(), 35);
        assert_eq!(f.traces.mac_x.len(), 64);
        assert_eq!(f.traces.rescale_acc.len(), 16);
        // And it exercises negative accumulators.
        assert!(f.witness.acc.iter().any(|&a| a < 0));
        assert!(f.witness.acc.iter().any(|&a| a > 0));
    }

    #[test]
    fn honest_proof_verifies_with_the_largest_allowed_accumulators() {
        // Worst-case weights, the worst-case input, and a bias near the limit.
        let n_in = 4000;
        let weight = vec![-128i8; n_in];
        let bias = vec![(1 << 28) - 64_000_000];
        let op = LinearOp::dense("fc", n_in, 1, 6, weight, bias).unwrap();
        assert!(
            op.bound.q_bits + op.shift >= 29,
            "fixture should sit near the limit"
        );
        let model = Model { op };
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = LinearWitness::honest(&model.op, &vec![-128i8; n_in]);
        assert!(witness.acc[0] > 1 << 28);
        let traces = build_traces(&model.op, &witness).unwrap();
        verify(
            &commitment,
            prove(&model, commitment.config, &traces).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn setup_is_deterministic_and_matches_the_prover() {
        let f = standard();
        assert_eq!(
            setup(&f.model, PARAMETERS_INSECURE_TEST).unwrap(),
            f.commitment
        );
        assert_eq!(
            f.prove_honest().stark_proof.commitments[0],
            f.commitment.preprocessed_root
        );
        assert!(setup(&f.model, "production").is_err());
    }

    #[test]
    fn proof_round_trips_through_bytes() {
        let f = standard();
        let bytes = f.prove_honest().to_bytes();
        assert_eq!(&bytes[..4], b"STGP");
        assert_eq!(bytes[4], crate::verify::PROOF_FORMAT_VERSION);
        let restored = Proof::from_bytes(&bytes).unwrap();
        assert_eq!(restored.to_bytes(), bytes);
        verify(&f.commitment, restored).unwrap();
    }

    #[test]
    fn undecodable_proof_bytes_are_errors_not_panics() {
        use crate::verify::ProofDecodeError as E;
        let f = standard();
        let good = f.prove_honest().to_bytes();

        assert_eq!(Proof::from_bytes(b"").unwrap_err(), E::TooShort);
        assert_eq!(Proof::from_bytes(b"STGP").unwrap_err(), E::TooShort);
        assert_eq!(Proof::from_bytes(b"NOPE\x01rest").unwrap_err(), E::BadMagic);

        let mut other_version = good.clone();
        other_version[4] = 2;
        assert_eq!(
            Proof::from_bytes(&other_version).unwrap_err(),
            E::UnsupportedVersion(2)
        );

        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(
            Proof::from_bytes(&trailing).unwrap_err(),
            E::TrailingBytes(1)
        );

        // Every proper prefix is an error.
        for len in 0..good.len() {
            assert!(
                Proof::from_bytes(&good[..len]).is_err(),
                "prefix of {len} bytes decoded"
            );
        }
    }

    /// Flips one bit at a time through a whole proof. Whatever decodes must
    /// not be accepted, and nothing may panic out of `verify`.
    #[test]
    fn no_single_bit_flip_of_a_proof_is_accepted() {
        let f = standard();
        let good = f.prove_honest().to_bytes();
        let mut decoded = 0;
        for position in 0..good.len() {
            let mut bytes = good.clone();
            bytes[position] ^= 1 << (position % 8);
            if let Ok(proof) = Proof::from_bytes(&bytes) {
                decoded += 1;
                assert!(
                    verify(&f.commitment, proof).is_err(),
                    "flipping a bit of byte {position} gave an accepted proof"
                );
            }
        }
        assert!(decoded > good.len() / 2, "most flips should still decode");
    }

    // ---- field elements in canonical form -----------------------------------

    const P: u32 = (1 << 31) - 1;

    /// The same field element written as `v + P`. Stwo's field type decodes
    /// it without complaint.
    fn alias(v: &mut M31) {
        v.0 += P;
    }

    #[test]
    fn non_canonical_field_elements_are_refused() {
        let f = standard();
        type Edit = fn(&mut Proof);
        let edits: [(&str, Edit); 5] = [
            ("sampled value", |p| {
                alias(&mut p.stark_proof.0.sampled_values[1][0][0].0 .0)
            }),
            ("queried value", |p| {
                alias(&mut p.stark_proof.0.queried_values[1][0][0])
            }),
            ("claimed sum", |p| alias(&mut p.claimed_sums[0].1 .1)),
            ("fri witness", |p| {
                let layer = &mut p.stark_proof.0.fri_proof.first_layer;
                alias(&mut layer.fri_witness[0].0 .0)
            }),
            ("exactly P, an alias of zero", |p| {
                p.stark_proof.0.sampled_values[1][0][0].0 .0 = M31(P)
            }),
        ];
        for (what, edit) in edits {
            let mut proof = f.prove_honest();
            edit(&mut proof);
            let result = verify(&f.commitment, proof);
            assert!(
                matches!(result, Err(VerifyError::NonCanonicalFieldElement)),
                "{what}: got {result:?}"
            );
        }
        // The check does not reject honest proofs, whose largest elements are P - 1.
        verify(&f.commitment, f.prove_honest()).unwrap();
    }

    /// The proof-of-work nonce is a 64-bit integer, not a field element, and
    /// may exceed P. The canonical-form check must not trip on it.
    #[test]
    fn a_large_proof_of_work_nonce_is_not_mistaken_for_a_field_element() {
        let f = standard();
        let mut proof = f.prove_honest();
        proof.stark_proof.0.proof_of_work = u64::MAX;
        let result = verify(&f.commitment, proof);
        assert!(
            !matches!(result, Err(VerifyError::NonCanonicalFieldElement)),
            "got {result:?}"
        );
        assert!(result.is_err(), "a wrong nonce must still be rejected");
    }

    #[test]
    fn padding_rows_can_hold_anything() {
        // Padding takes part in no constraint that binds it and in no
        // relation, so garbage there changes nothing.
        let f = standard();
        let mut traces = f.traces.clone();
        let rows = f.real_mac_rows();
        for row in rows..traces.mac_x.len() {
            traces.mac_x[row] = m31(1_000_000 + row as u32);
        }
        for j in f.model.op.n_out..traces.rescale_acc.len() {
            // acc + 0 = q * 0 + r must still hold, so acc and r move together.
            traces.rescale_acc[j] = m31(777 + j as u32);
            traces.rescale_r[j] = m31(777 + j as u32);
            traces.rescale_q[j] = m31(123_456);
        }
        verify(&f.commitment, f.prove(&traces).unwrap()).unwrap();
    }

    // ---- one altered witness value ---------------------------------------

    #[test]
    fn altered_running_accumulator_is_refused() {
        let f = standard();
        for row in [0, 3, 6, 7, 20, f.real_mac_rows() - 1] {
            let mut traces = f.traces.clone();
            traces.mac_acc[row] += M31::from(1u32);
            assert!(refused(f.prove(&traces)), "row {row}");
        }
    }

    #[test]
    fn altered_multiply_input_is_refused() {
        let f = standard();
        for row in [0, 5, 6, 7, 34] {
            let mut traces = f.traces.clone();
            traces.mac_x[row] += M31::from(1u32);
            // The weight on this row must be non-zero for the change to matter.
            assert_ne!(f.model.op.weight[row], 0);
            assert!(refused(f.prove(&traces)), "row {row}");
        }
    }

    #[test]
    fn accumulator_on_a_padding_row_must_be_zero() {
        let f = standard();
        let mut traces = f.traces.clone();
        let first_padding = f.real_mac_rows();
        traces.mac_acc[first_padding] = m31(5);
        assert!(refused(f.prove(&traces)));
    }

    #[test]
    fn altered_rescale_accumulator_is_refused() {
        let f = standard();
        for j in [0, 2, 4] {
            let mut traces = f.traces.clone();
            traces.rescale_acc[j] += M31::from(1u32);
            assert!(refused(f.prove(&traces)), "output {j}");
        }
    }

    // ---- one altered hint ---------------------------------------------------

    #[test]
    fn altered_quotient_is_refused() {
        let f = standard();
        for j in [0, 2, 4] {
            let mut traces = f.traces.clone();
            traces.rescale_q[j] += M31::from(1u32);
            assert!(refused(f.prove(&traces)), "output {j}");
        }
    }

    #[test]
    fn altered_remainder_is_refused() {
        let f = standard();
        for j in [0, 2, 4] {
            let mut traces = f.traces.clone();
            traces.rescale_r[j] += M31::from(1u32);
            assert!(refused(f.prove(&traces)), "output {j}");
        }
    }

    // ---- the link between the tables ---------------------------------------

    /// A rescale row that is self-consistent for a different accumulator
    /// satisfies every constraint of its own table. Only the accumulator
    /// relation between the tables catches it.
    #[test]
    fn rescale_of_a_different_accumulator_is_caught_by_the_sum_check() {
        let f = standard();
        let shift = f.model.op.shift;
        let mut traces = f.traces.clone();
        let j = 2;
        // acc + 2^s with q + 1 and the same r still satisfies the equation.
        traces.rescale_acc[j] += m31(1 << shift);
        traces.rescale_q[j] += M31::from(1u32);
        let proof = f
            .prove(&traces)
            .expect("each table is self-consistent, so the STARK itself proves");
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::LogupSumNonZero)
        ));
    }

    /// The same from the other side: the multiply table computes with a
    /// different input, consistently, and the rescale table keeps the honest
    /// accumulator.
    #[test]
    fn accumulating_a_different_input_is_caught_by_the_sum_check() {
        let f = standard();
        let mut x: Vec<i8> = f.witness.x.iter().map(|&v| v as i8).collect();
        x[3] = x[3].wrapping_add(1);
        let other = LinearWitness::honest(&f.model.op, &x);
        assert_ne!(other.acc, f.witness.acc);
        let other_traces = build_traces(&f.model.op, &other).unwrap();

        let mut traces = f.traces.clone();
        traces.mac_x = other_traces.mac_x;
        traces.mac_acc = other_traces.mac_acc;
        let proof = f.prove(&traces).expect("each table is self-consistent");
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::LogupSumNonZero)
        ));
    }

    /// Two output elements' accumulators swapped in the rescale table: the
    /// multiset of accumulators is unchanged, so only the output index in the
    /// relation's tuple catches it.
    #[test]
    fn swapped_outputs_are_caught_by_the_index_in_the_tuple() {
        let f = standard();
        assert_ne!(f.witness.acc[1], f.witness.acc[3]);
        let mut traces = f.traces.clone();
        for col in [
            &mut traces.rescale_acc,
            &mut traces.rescale_q,
            &mut traces.rescale_r,
        ] {
            col.swap(1, 3);
        }
        let proof = f.prove(&traces).expect("each table is self-consistent");
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::LogupSumNonZero)
        ));
    }

    // ---- the description -------------------------------------------------------

    fn proof_for_altered_model(f: &Fixture, edit: impl FnOnce(&mut LinearOp)) -> Proof {
        let mut op = f.model.op.clone();
        edit(&mut op);
        // Re-validate, as loading from disk would.
        let op = LinearOp::new(
            &op.name, &op.input, &op.output, op.n_in, op.n_out, op.shift, op.weight, op.bias,
            op.wiring,
        )
        .unwrap();
        let model = Model { op };
        let x: Vec<i8> = f.witness.x.iter().map(|&v| v as i8).collect();
        let witness = LinearWitness::honest(&model.op, &x);
        let traces = build_traces(&model.op, &witness).unwrap();
        // An honest proof for the altered model, with the original parameters.
        let proof = prove(&model, f.commitment.config, &traces).unwrap();
        // It is a perfectly good proof for the altered model's own commitment.
        verify(
            &setup(&model, PARAMETERS_INSECURE_TEST).unwrap(),
            proof.clone(),
        )
        .unwrap();
        proof
    }

    #[test]
    fn proof_for_an_altered_weight_fails_against_the_original_commitment() {
        let f = standard();
        let proof = proof_for_altered_model(&f, |op| op.weight[11] = op.weight[11].wrapping_add(1));
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::RootMismatch)
        ));
    }

    #[test]
    fn proof_for_an_altered_bias_fails_against_the_original_commitment() {
        let f = standard();
        let proof = proof_for_altered_model(&f, |op| op.bias[2] += 1);
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::RootMismatch)
        ));
    }

    #[test]
    fn proof_for_an_altered_shift_fails_against_the_original_commitment() {
        let f = standard();
        let proof = proof_for_altered_model(&f, |op| op.shift += 1);
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::RootMismatch)
        ));
    }

    #[test]
    fn proof_for_reordered_wiring_fails_against_the_original_commitment() {
        // Still a valid dense layer, computing the same function, but a
        // different table: the commitment is to the table.
        let f = standard();
        let proof = proof_for_altered_model(&f, |op| {
            op.wiring.input_index.swap(0, 1);
            op.wiring.weight_index.swap(0, 1);
        });
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::RootMismatch)
        ));
    }

    // ---- the verifier's own checks ----------------------------------------------

    #[test]
    fn proof_with_other_parameters_is_refused() {
        let f = standard();
        let weak = crate::util::insecure_weaker_test_pcs_config();
        let proof = prove(&f.model, weak, &f.traces).unwrap();
        assert_eq!(
            proof.stark_proof.commitments[0],
            f.commitment.preprocessed_root
        );
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::ConfigMismatch)
        ));
    }

    #[test]
    fn commitment_with_a_different_root_is_refused() {
        let f = standard();
        let mut commitment = f.commitment.clone();
        commitment.preprocessed_root.0[0] ^= 1;
        assert!(matches!(
            verify(&commitment, f.prove_honest()),
            Err(VerifyError::RootMismatch)
        ));
    }

    #[test]
    fn commitment_with_other_table_heights_is_refused() {
        let f = standard();
        for (table, delta) in [(0, 1i32), (0, -1), (1, 1)] {
            let mut commitment = f.commitment.clone();
            commitment.tables[table].log_size =
                (commitment.tables[table].log_size as i32 + delta) as u32;
            assert!(
                verify(&commitment, f.prove_honest()).is_err(),
                "table {table} {delta:+}"
            );
        }
    }

    #[test]
    fn uninterpretable_commitment_is_refused() {
        let f = standard();
        let mut commitment = f.commitment.clone();
        commitment.statement = "full".into();
        assert!(matches!(
            verify(&commitment, f.prove_honest()),
            Err(VerifyError::Commitment(_))
        ));
    }

    #[test]
    fn tampered_claimed_sums_are_refused() {
        let f = standard();
        // Cancelling changes pass the sum check and must fail inside Stwo.
        let mut proof = f.prove_honest();
        proof.claimed_sums[0] += SecureField::from(m31(1));
        proof.claimed_sums[1] -= SecureField::from(m31(1));
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::Stark(_))
        ));
        // A single change fails the sum check.
        let mut proof = f.prove_honest();
        proof.claimed_sums[0] += SecureField::from(m31(1));
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::LogupSumNonZero)
        ));
    }

    #[test]
    fn malformed_proofs_are_refused_without_panicking() {
        let f = standard();

        let mut proof = f.prove_honest();
        proof.claimed_sums.pop();
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::MalformedProof)
        ));

        let mut proof = f.prove_honest();
        proof.stark_proof.0.commitments.0.pop();
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::MalformedProof)
        ));

        let mut proof = f.prove_honest();
        proof.stark_proof.0.sampled_values[1][0][0] += SecureField::from(m31(1));
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::Stark(_))
        ));

        // Stwo itself panics on this one; verify must report a rejection.
        let mut proof = f.prove_honest();
        proof.stark_proof.0.decommitments.0.pop();
        assert!(matches!(
            verify(&f.commitment, proof),
            Err(VerifyError::Panicked)
        ));
    }

    #[test]
    fn witness_of_the_wrong_length_is_an_error_not_a_panic() {
        let f = standard();
        for edit in [
            (|w: &mut LinearWitness| {
                w.x.pop();
            }) as fn(&mut LinearWitness),
            |w| w.acc.push(0),
            |w| {
                w.q.pop();
            },
            |w| w.r.push(0),
        ] {
            let mut witness = f.witness.clone();
            edit(&mut witness);
            assert!(build_traces(&f.model.op, &witness).is_err());
        }
    }

    // ---- known gaps, closed at milestone 3 -----------------------------------
    //
    // Each test below shows a FALSE claim that a milestone 2 proof accepts.
    // They are here so that the gaps are stated in code, not only in prose,
    // and so that milestone 3 has to turn each of them around.

    /// Without range checks, `q + 1` with `r - 2^s` satisfies the rescale
    /// equation. The remainder is then negative, which the spec forbids.
    #[test]
    fn known_gap_m2_quotient_and_remainder_are_not_range_checked() {
        let f = standard();
        let shift = f.model.op.shift;
        let mut traces = f.traces.clone();
        traces.rescale_q[0] += M31::from(1u32);
        traces.rescale_r[0] -= m31(1 << shift);
        let proof = f.prove(&traces).unwrap();
        assert!(
            verify(&f.commitment, proof).is_ok(),
            "milestone 3 has closed this gap: turn this test into a rejection test"
        );
    }

    /// The multiply rows' inputs are free. Two rows that should read the same
    /// input element can use different values, as long as the accumulators
    /// follow.
    #[test]
    fn known_gap_m2_multiply_inputs_are_not_bound() {
        let f = standard();
        let op = &f.model.op;
        let mut traces = f.traces.clone();
        // Output 0 reads input element 2 as something else; output 1 does not.
        let row = 2;
        let w = felt(op.weight[row] as i64);
        assert_ne!(w, M31::zero());
        let delta = m31(9);
        traces.mac_x[row] += delta;
        for later in row..op.n_in {
            traces.mac_acc[later] += w * delta;
        }
        // Make the rescale row follow: add w * 9 to acc, and absorb it in r.
        traces.rescale_acc[0] += w * delta;
        traces.rescale_r[0] += w * delta;
        let proof = f.prove(&traces).unwrap();
        assert!(
            verify(&f.commitment, proof).is_ok(),
            "milestone 3 has closed this gap: turn this test into a rejection test"
        );
    }

    /// The inputs are not range-checked either: a value far outside int8 is
    /// accepted.
    #[test]
    fn known_gap_m2_inputs_are_not_range_checked() {
        let f = standard();
        let op = &f.model.op;
        let mut traces = f.traces.clone();
        let w = felt(op.weight[0] as i64);
        assert_ne!(w, M31::zero());
        // Choose x so that w * x changes acc by exactly 2^s: then q + 1 fixes it.
        let delta = m31(1 << op.shift) * w.inverse();
        traces.mac_x[0] += delta;
        for later in 0..op.n_in {
            traces.mac_acc[later] += m31(1 << op.shift);
        }
        traces.rescale_acc[0] += m31(1 << op.shift);
        traces.rescale_q[0] += M31::from(1u32);
        const P: u32 = (1 << 31) - 1;
        let forged = traces.mac_x[0].0;
        assert!(
            forged > 127 && forged < P - 128,
            "the forged input must be outside int8"
        );
        let proof = f.prove(&traces).unwrap();
        assert!(
            verify(&f.commitment, proof).is_ok(),
            "milestone 3 has closed this gap: turn this test into a rejection test"
        );
    }
}
