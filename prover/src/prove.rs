//! Setup and proving. Only built with the `prover` feature.

use num_traits::{One, Zero};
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

use crate::air::{bus, components, rescale_limb_plans, Bus, LimbPlan, TableSpec, LOG_BYTE_TABLE};
use crate::commitment::{
    named_parameters, Commitment, OpInfo, PublicTensor, HASH, MIN_LOG_TABLE_SIZE, STATEMENT,
};
use crate::model::{
    LinearOp, Model, ModelError, ModelWitness, PublicIo, ARITHMETIZER, FIELD, QUANTIZATION,
    SCHEMA_VERSION,
};
use crate::util::trace::{column, evaluation, twiddles, Evaluation};
use crate::util::{felt, m31};
use crate::verify::{mix_statement, output_tensor_id, Proof};

const _: () = assert!(MIN_LOG_TABLE_SIZE == LOG_N_LANES);

const P: u32 = (1 << 31) - 1;
const BYTE_TABLE_ROWS: usize = 1 << LOG_BYTE_TABLE;

fn log_table_size(rows: usize) -> u32 {
    rows.next_power_of_two().ilog2().max(MIN_LOG_TABLE_SIZE)
}

/// The tables a model needs, in the order they are committed: the Input
/// table; a multiply-accumulate, a rescale and an activation table for each
/// operation; the Range table.
pub fn table_specs(model: &Model) -> Vec<TableSpec> {
    let mut tables = vec![TableSpec::Input {
        log_size: log_table_size(model.n_in()),
    }];
    for (k, op) in model.ops.iter().enumerate() {
        let op_id = k as u32;
        tables.extend([
            TableSpec::Mac {
                op: op_id,
                log_size: log_table_size(op.wiring.n_rows()),
            },
            TableSpec::Rescale {
                op: op_id,
                log_size: log_table_size(op.n_out),
                shift: op.shift,
                q_bits: op.bound.q_bits,
            },
            TableSpec::Activation { op: op_id },
        ]);
    }
    tables.push(TableSpec::Range {});
    tables
}

/// Where operation `k`'s three tables sit in the table list.
const fn mac_table(k: usize) -> usize {
    1 + 3 * k
}
const fn rescale_table(k: usize) -> usize {
    2 + 3 * k
}

fn zeros(len: usize) -> Vec<M31> {
    vec![M31::zero(); len]
}

/// A column that is `values` on the first rows and zero on the rest.
fn padded(values: impl IntoIterator<Item = M31>, len: usize) -> Vec<M31> {
    let mut column = zeros(len);
    for (slot, value) in column.iter_mut().zip(values) {
        *slot = value;
    }
    column
}

/// The preprocessed columns of one operation's tables, in row order.
struct LayerPreprocessed {
    mac_w: Vec<M31>,
    mac_init: Vec<M31>,
    mac_keep: Vec<M31>,
    mac_is_last: Vec<M31>,
    mac_out_idx: Vec<M31>,
    mac_in_idx: Vec<M31>,
    mac_is_real: Vec<M31>,
    rescale_out_idx: Vec<M31>,
    rescale_is_real: Vec<M31>,
    rescale_read_count: Vec<M31>,
    activation_x: Vec<M31>,
    activation_y: Vec<M31>,
}

impl LayerPreprocessed {
    /// `output_read_counts` says how often each element of this operation's
    /// output is read.
    fn new(op: &LinearOp, mac_len: usize, rescale_len: usize, output_read_counts: &[u32]) -> Self {
        let mut p = Self {
            mac_w: zeros(mac_len),
            mac_init: zeros(mac_len),
            mac_keep: zeros(mac_len),
            mac_is_last: zeros(mac_len),
            mac_out_idx: zeros(mac_len),
            mac_in_idx: zeros(mac_len),
            mac_is_real: zeros(mac_len),
            rescale_out_idx: padded((0..op.n_out).map(M31::from), rescale_len),
            rescale_is_real: padded((0..op.n_out).map(|_| m31(1)), rescale_len),
            rescale_read_count: padded(output_read_counts.iter().map(|&c| m31(c)), rescale_len),
            activation_x: (-128i64..128).map(felt).collect(),
            activation_y: op.table.iter().map(|&y| felt(y as i64)).collect(),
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
            p.mac_in_idx[row] = M31::from(op.wiring.input_index[row] as usize);
            p.mac_is_real[row] = m31(1);
        }
        // Rows past `rows` stay zero: padding.
        p
    }

    fn row_order_columns(&self) -> [&Vec<M31>; 12] {
        [
            &self.mac_w,
            &self.mac_init,
            &self.mac_keep,
            &self.mac_is_last,
            &self.mac_out_idx,
            &self.mac_in_idx,
            &self.mac_is_real,
            &self.rescale_out_idx,
            &self.rescale_is_real,
            &self.rescale_read_count,
            &self.activation_x,
            &self.activation_y,
        ]
    }
}

/// The preprocessed columns of every table, in row order.
struct Preprocessed {
    input_idx: Vec<M31>,
    input_is_real: Vec<M31>,
    input_read_count: Vec<M31>,
    layers: Vec<LayerPreprocessed>,
    range_value: Vec<M31>,
}

impl Preprocessed {
    fn new(model: &Model, tables: &[TableSpec]) -> Self {
        let input_len = 1usize << tables[0].log_size();
        let n_in = model.n_in();
        // How often each element of a tensor is read is fixed by the wiring
        // of the operation that reads it.
        let input_counts = model.read_counts(0);
        let layers = model
            .ops
            .iter()
            .enumerate()
            .map(|(k, op)| {
                LayerPreprocessed::new(
                    op,
                    1 << tables[mac_table(k)].log_size(),
                    1 << tables[rescale_table(k)].log_size(),
                    &model.read_counts(k + 1),
                )
            })
            .collect();
        Self {
            input_idx: padded((0..n_in).map(M31::from), input_len),
            input_is_real: padded((0..n_in).map(|_| m31(1)), input_len),
            input_read_count: padded(input_counts.iter().map(|&c| m31(c)), input_len),
            layers,
            range_value: (0..BYTE_TABLE_ROWS as u32).map(m31).collect(),
        }
    }

    /// In the order of [`crate::air::preprocessed_ids`].
    fn row_order_columns(&self) -> Vec<&Vec<M31>> {
        let mut columns = vec![&self.input_idx, &self.input_is_real, &self.input_read_count];
        for layer in &self.layers {
            columns.extend(layer.row_order_columns());
        }
        columns.push(&self.range_value);
        columns
    }

    fn evaluations(&self) -> Vec<Evaluation> {
        self.row_order_columns()
            .into_iter()
            .map(|c| evaluation(column(c)))
            .collect()
    }
}

/// The witness columns of a rescale table, in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RescaleTrace {
    pub acc: Vec<M31>,
    pub r_limbs: Vec<Vec<M31>>,
    pub q_limbs: Vec<Vec<M31>>,
    pub b_lo: Vec<M31>,
    pub b_hi: Vec<M31>,
    pub d_limbs: Vec<Vec<M31>>,
    pub y_sat: Vec<M31>,
    pub y: Vec<M31>,
}

/// The witness columns of one operation's tables, in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerTrace {
    pub mac_x: Vec<M31>,
    pub mac_acc: Vec<M31>,
    pub rescale: RescaleTrace,
    pub activation_mult: Vec<M31>,
}

/// The witness columns of every table, in row order and padded to the table
/// heights. Tests alter these to model a dishonest prover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traces {
    pub input_value: Vec<M31>,
    pub layers: Vec<LayerTrace>,
    pub range_mult: Vec<M31>,
}

/// Splits a value into byte limbs, least significant first.
///
/// A value the plan cannot hold is one an honest prover never has. It is put
/// whole into the first limb, so the limbs still add up to it and every
/// arithmetic constraint holds; what fails is that limb's range lookup. A
/// dishonest hint is thereby carried to the check that exists to catch it.
fn decompose(value: i64, plan: LimbPlan) -> Vec<M31> {
    let mut limbs = zeros(plan.n_limbs);
    if (0..1i64 << (8 * plan.n_limbs)).contains(&value) {
        for (i, limb) in limbs.iter_mut().enumerate() {
            *limb = m31(((value >> (8 * i)) & 0xff) as u32);
        }
    } else {
        limbs[0] = felt(value);
    }
    limbs
}

/// The int8 value a field element stands for, if it stands for one.
fn as_int8(value: M31) -> Option<i8> {
    match value.0 {
        v @ 0..=127 => Some(v as i8),
        v if v >= P - 128 => Some((v as i64 - P as i64) as i8),
        _ => None,
    }
}

impl RescaleTrace {
    /// Every value this table looks up in the Range table, as row-order
    /// columns, in the order the constraints declare the lookups.
    fn range_lookups(&self, r_plan: LimbPlan, q_plan: LimbPlan) -> Vec<Vec<M31>> {
        let mut columns = Vec::new();
        for (limbs, plan) in [
            (&self.r_limbs, r_plan),
            (&self.q_limbs, q_plan),
            (&self.d_limbs, q_plan),
        ] {
            columns.extend(limbs.iter().cloned());
            if plan.needs_scaled_lookup() {
                let scale = m31(plan.top_scale());
                columns.push(limbs[plan.n_limbs - 1].iter().map(|&l| l * scale).collect());
            }
        }
        columns
    }
}

impl Traces {
    /// Recomputes the Range table's multiplicities, and every Activation
    /// table's, from the rescale tables as they stand. A looked-up value that
    /// is not in a table is not counted, which leaves the lookup unbalanced.
    pub fn recount_multiplicities(&mut self, model: &Model) {
        let mut range = vec![0u32; BYTE_TABLE_ROWS];
        for (op, layer) in model.ops.iter().zip(&mut self.layers) {
            let (r_plan, q_plan) = rescale_limb_plans(op.shift, op.bound.q_bits);
            for col in layer.rescale.range_lookups(r_plan, q_plan) {
                for value in col {
                    if let Some(count) = range.get_mut(value.0 as usize) {
                        *count += 1;
                    }
                }
            }
            let mut activation = vec![0u32; BYTE_TABLE_ROWS];
            for (&x, &y) in layer.rescale.y_sat.iter().zip(&layer.rescale.y) {
                if let Some(x) = as_int8(x) {
                    if felt(op.activate(x) as i64) == y {
                        activation[(x as i16 + 128) as usize] += 1;
                    }
                }
            }
            layer.activation_mult = activation.into_iter().map(m31).collect();
        }
        self.range_mult = range.into_iter().map(m31).collect();
    }
}

/// Lays a witness into table rows.
///
/// Each operation's multiply rows read the tensor the witness holds for that
/// operation's input, and their running accumulators are computed here from
/// the weights and those values. Everything in the rescale tables is copied
/// from the witness as given, so that a wrong hint is caught by the
/// constraints and not corrected on the way in.
pub fn build_traces(model: &Model, witness: &ModelWitness) -> Result<Traces, ModelError> {
    let mismatch = |what: String, len: usize, want: usize| {
        ModelError(format!(
            "witness {what} has {len} elements, expected {want}"
        ))
    };
    if witness.x.len() != model.n_in() {
        return Err(mismatch("x".into(), witness.x.len(), model.n_in()));
    }
    if witness.layers.len() != model.ops.len() {
        return Err(mismatch(
            "layer list".into(),
            witness.layers.len(),
            model.ops.len(),
        ));
    }
    for (op, layer) in model.ops.iter().zip(&witness.layers) {
        for (what, values) in [
            ("acc", &layer.acc),
            ("q", &layer.q),
            ("r", &layer.r),
            ("b_lo", &layer.b_lo),
            ("b_hi", &layer.b_hi),
            ("d", &layer.d),
            ("pre", &layer.pre),
            ("y", &layer.y),
        ] {
            if values.len() != op.n_out {
                return Err(mismatch(
                    format!("{}.{what}", op.name),
                    values.len(),
                    op.n_out,
                ));
            }
        }
    }
    let tables = table_specs(model);

    let mut layers = Vec::with_capacity(model.ops.len());
    for (k, (op, hints)) in model.ops.iter().zip(&witness.layers).enumerate() {
        let mac_len = 1usize << tables[mac_table(k)].log_size();
        let rescale_len = 1usize << tables[rescale_table(k)].log_size();
        let (r_plan, q_plan) = rescale_limb_plans(op.shift, op.bound.q_bits);
        let x = witness.input_of(k);

        let mut mac_x = zeros(mac_len);
        let mut mac_acc = zeros(mac_len);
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
            let value = felt(x[op.wiring.input_index[row] as usize]);
            running += w * value;
            mac_x[row] = value;
            mac_acc[row] = running;
        }

        // A padding row of the rescale table is an honest rescale of a zero
        // accumulator. Its range and activation lookups are real ones; only
        // its links to other tables are switched off.
        let half = 1i64 << (op.shift - 1);
        let q_offset = 1i64 << (op.bound.q_bits - 1);
        let padding_y = op.activate(0) as i64;
        let row = |j: usize, real: &[i64], padding: i64| real.get(j).copied().unwrap_or(padding);
        let limb_columns = |plan: LimbPlan, value_at: &dyn Fn(usize) -> i64| -> Vec<Vec<M31>> {
            let rows: Vec<Vec<M31>> = (0..rescale_len)
                .map(|j| decompose(value_at(j), plan))
                .collect();
            (0..plan.n_limbs)
                .map(|i| rows.iter().map(|limbs| limbs[i]).collect())
                .collect()
        };
        let scalar_column = |real: &[i64], padding: i64| -> Vec<M31> {
            (0..rescale_len)
                .map(|j| felt(row(j, real, padding)))
                .collect()
        };
        layers.push(LayerTrace {
            mac_x,
            mac_acc,
            rescale: RescaleTrace {
                acc: scalar_column(&hints.acc, 0),
                r_limbs: limb_columns(r_plan, &|j| row(j, &hints.r, half)),
                q_limbs: limb_columns(q_plan, &|j| row(j, &hints.q, 0) + q_offset),
                b_lo: scalar_column(&hints.b_lo, 0),
                b_hi: scalar_column(&hints.b_hi, 0),
                d_limbs: limb_columns(q_plan, &|j| row(j, &hints.d, 0)),
                y_sat: scalar_column(&hints.pre, 0),
                y: scalar_column(&hints.y, padding_y),
            },
            activation_mult: zeros(BYTE_TABLE_ROWS),
        });
    }

    let mut traces = Traces {
        input_value: padded(
            witness.x.iter().map(|&v| felt(v)),
            1 << tables[0].log_size(),
        ),
        layers,
        range_mult: zeros(BYTE_TABLE_ROWS),
    };
    traces.recount_multiplicities(model);
    Ok(traces)
}

/// Computes the model commitment. Deterministic and secret-free: anyone can
/// recompute it from the model.
pub fn setup(model: &Model, parameters: &str) -> Result<Commitment, String> {
    let config = named_parameters(parameters)
        .ok_or_else(|| format!("unknown proof parameters {parameters:?}"))?;
    let tables = table_specs(model);
    let max_log = tables.iter().map(TableSpec::log_size).max().unwrap();
    let twiddles = twiddles(max_log, config.fri_config.log_blowup_factor);
    let mut commitment_scheme =
        CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(Preprocessed::new(model, &tables).evaluations());
    tree_builder.commit(&mut Blake2sChannel::default());

    let commitment = Commitment {
        schema_version: SCHEMA_VERSION,
        arithmetizer: ARITHMETIZER.into(),
        field: FIELD.into(),
        hash: HASH.into(),
        quantization: QUANTIZATION.into(),
        statement: STATEMENT.into(),
        parameters: parameters.into(),
        config,
        preprocessed_root: commitment_scheme.roots()[0],
        public_input: PublicTensor {
            name: model.input_name().into(),
            len: model.n_in(),
        },
        public_output: PublicTensor {
            name: model.output_name().into(),
            len: model.n_out(),
        },
        tables,
        info: model
            .ops
            .iter()
            .map(|op| OpInfo {
                name: op.name.clone(),
                n_in: op.n_in,
                n_out: op.n_out,
                shift: op.shift,
                q_bits: op.bound.q_bits,
            })
            .collect(),
    };
    commitment.validate()?;
    Ok(commitment)
}

// ---------------------------------------------------------------------------
// LogUp trace generation
// ---------------------------------------------------------------------------

/// A bus entry's multiplicity.
enum Num {
    One,
    Col(BaseColumn),
    NegCol(BaseColumn),
}

/// One element of a bus tuple.
enum Val {
    Const(M31),
    Col(BaseColumn),
}

/// One bus entry of a table: what the constraints declare with
/// `add_to_relation`, over stored columns.
struct Entry {
    num: Num,
    id: u32,
    a: Val,
    b: Val,
}

impl Entry {
    fn new(num: Num, id: u32, a: &[M31], b: &[M31]) -> Self {
        Self {
            num,
            id,
            a: Val::Col(column(a)),
            b: Val::Col(column(b)),
        }
    }

    fn range(value: &[M31]) -> Self {
        Self {
            num: Num::One,
            id: bus::RANGE8,
            a: Val::Col(column(value)),
            b: Val::Const(M31::zero()),
        }
    }

    fn packed(&self, vec_row: usize, relation: &Bus) -> (PackedQM31, PackedQM31) {
        let value = |v: &Val| match v {
            Val::Const(c) => PackedM31::broadcast(*c),
            Val::Col(col) => col.data[vec_row],
        };
        let numerator = match &self.num {
            Num::One => PackedQM31::one(),
            Num::Col(col) => col.data[vec_row].into(),
            Num::NegCol(col) => (-col.data[vec_row]).into(),
        };
        let denominator: PackedQM31 = relation.combine(&[
            PackedM31::broadcast(m31(self.id)),
            value(&self.a),
            value(&self.b),
        ]);
        (numerator, denominator)
    }
}

fn read(multiplicity: &[M31]) -> Num {
    Num::Col(column(multiplicity))
}

fn emit(multiplicity: &[M31]) -> Num {
    Num::NegCol(column(multiplicity))
}

/// The interaction columns for a table's entries, batched two to a column in
/// declaration order. This is the trace-side twin of `finalize_logup_in_pairs`
/// (and of `finalize_logup` when there is a single entry).
fn logup_in_pairs(
    log_size: u32,
    entries: &[Entry],
    relation: &Bus,
) -> (ColumnVec<Evaluation>, SecureField) {
    let mut logup_gen = LogupTraceGenerator::new(log_size);
    for pair in entries.chunks(2) {
        let mut col_gen = logup_gen.new_col();
        for vec_row in 0..(1 << (log_size - LOG_N_LANES)) {
            let (n0, d0) = pair[0].packed(vec_row, relation);
            match pair.get(1) {
                Some(second) => {
                    let (n1, d1) = second.packed(vec_row, relation);
                    col_gen.write_frac(vec_row, n0 * d1 + n1 * d0, d0 * d1);
                }
                None => col_gen.write_frac(vec_row, n0, d0),
            }
        }
        col_gen.finalize_col();
    }
    logup_gen.finalize_last()
}

/// Proves that `io.output` is the committed model's output on `io.input`,
/// for the given trace columns.
///
/// The statement and the trace are separate arguments so that tests can
/// claim something the trace does not support.
pub fn prove(
    model: &Model,
    config: PcsConfig,
    io: &PublicIo,
    traces: &Traces,
) -> Result<Proof, ProvingError> {
    let tables = table_specs(model);
    let n_ops = model.ops.len();
    assert_eq!(traces.layers.len(), n_ops);

    let max_log = tables.iter().map(TableSpec::log_size).max().unwrap();
    let twiddles = twiddles(max_log, config.fri_config.log_blowup_factor);
    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let mut commitment_scheme =
        CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);

    // Tree 0: preprocessed columns.
    let pre = Preprocessed::new(model, &tables);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(pre.evaluations());
    tree_builder.commit(channel);

    mix_statement(channel, &tables, io);

    // Tree 1: main trace, table by table, in the order each table's
    // constraints ask for its columns.
    let mut main: Vec<(&Vec<M31>, usize)> = vec![(&traces.input_value, 0)];
    for (k, (op, layer)) in model.ops.iter().zip(&traces.layers).enumerate() {
        let (r_plan, q_plan) = rescale_limb_plans(op.shift, op.bound.q_bits);
        let rs = &layer.rescale;
        assert_eq!(rs.r_limbs.len(), r_plan.n_limbs);
        assert_eq!(rs.q_limbs.len(), q_plan.n_limbs);
        assert_eq!(rs.d_limbs.len(), q_plan.n_limbs);
        main.push((&layer.mac_x, mac_table(k)));
        main.push((&layer.mac_acc, mac_table(k)));
        let rescale_columns = std::iter::once(&rs.acc)
            .chain(&rs.r_limbs)
            .chain(&rs.q_limbs)
            .chain([&rs.b_lo, &rs.b_hi])
            .chain(&rs.d_limbs)
            .chain([&rs.y_sat, &rs.y]);
        main.extend(rescale_columns.map(|c| (c, rescale_table(k))));
        main.push((&layer.activation_mult, rescale_table(k) + 1));
    }
    main.push((&traces.range_mult, tables.len() - 1));
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(
        main.into_iter()
            .map(|(values, table)| {
                assert_eq!(values.len(), 1 << tables[table].log_size());
                evaluation(column(values))
            })
            .collect::<Vec<_>>(),
    );
    tree_builder.commit(channel);

    // Challenges exist only from here on.
    let relation = Bus::draw(channel);

    // Tree 2: interaction trace. Each list mirrors, entry for entry, what the
    // table's constraints declare.
    let mut per_table: Vec<Vec<Entry>> = vec![vec![
        Entry::new(
            read(&pre.input_is_real),
            bus::PUBLIC_INPUT,
            &pre.input_idx,
            &traces.input_value,
        ),
        Entry::new(
            emit(&pre.input_read_count),
            bus::tensor(0),
            &pre.input_idx,
            &traces.input_value,
        ),
    ]];
    for (k, ((op, layer), lp)) in model
        .ops
        .iter()
        .zip(&traces.layers)
        .zip(&pre.layers)
        .enumerate()
    {
        let op_id = k as u32;
        let (r_plan, q_plan) = rescale_limb_plans(op.shift, op.bound.q_bits);
        let rs = &layer.rescale;
        per_table.push(vec![
            Entry::new(
                read(&lp.mac_is_real),
                bus::tensor(op_id),
                &lp.mac_in_idx,
                &layer.mac_x,
            ),
            Entry::new(
                emit(&lp.mac_is_last),
                bus::accumulator(op_id),
                &lp.mac_out_idx,
                &layer.mac_acc,
            ),
        ]);
        let mut rescale_entries = vec![Entry::new(
            read(&lp.rescale_is_real),
            bus::accumulator(op_id),
            &lp.rescale_out_idx,
            &rs.acc,
        )];
        rescale_entries.extend(
            rs.range_lookups(r_plan, q_plan)
                .iter()
                .map(|values| Entry::range(values)),
        );
        rescale_entries.push(Entry::new(
            Num::One,
            bus::activation(op_id),
            &rs.y_sat,
            &rs.y,
        ));
        rescale_entries.push(Entry::new(
            emit(&lp.rescale_read_count),
            bus::tensor(op_id + 1),
            &lp.rescale_out_idx,
            &rs.y,
        ));
        per_table.push(rescale_entries);
        per_table.push(vec![Entry::new(
            emit(&layer.activation_mult),
            bus::activation(op_id),
            &lp.activation_x,
            &lp.activation_y,
        )]);
    }
    per_table.push(vec![Entry {
        num: emit(&traces.range_mult),
        id: bus::RANGE8,
        a: Val::Col(column(&pre.range_value)),
        b: Val::Const(M31::zero()),
    }]);
    assert_eq!(per_table.len(), tables.len());
    debug_assert_eq!(bus::tensor(n_ops as u32), output_tensor_id(n_ops as u32));

    let mut interaction = Vec::new();
    let mut claimed_sums = Vec::new();
    for (table, entries) in tables.iter().zip(&per_table) {
        let (columns, sum) = logup_in_pairs(table.log_size(), entries, &relation);
        interaction.extend(columns);
        claimed_sums.push(sum);
    }
    channel.mix_felts(&claimed_sums);
    let mut tree_builder = commitment_scheme.tree_builder();
    tree_builder.extend_evals(interaction);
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
    use crate::model::{identity_table, relu_table, LayerWitness};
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

    fn random_table(seed: u64) -> Vec<i8> {
        let mut rng = Lcg(seed);
        (0..256).map(|_| rng.int8()).collect()
    }

    struct Fixture {
        model: Model,
        commitment: Commitment,
        x: Vec<i8>,
        witness: ModelWitness,
        io: PublicIo,
        traces: Traces,
    }

    #[derive(Debug)]
    enum Outcome {
        Accepted,
        /// The prover could not produce a proof: a constraint is violated.
        Refused,
        /// A proof was produced and the verifier turned it down.
        Rejected(VerifyError),
    }
    use Outcome::{Accepted, Refused, Rejected};

    fn sum_check_rejects(outcome: &Outcome) -> bool {
        matches!(outcome, Rejected(VerifyError::LogupSumNonZero))
    }

    fn fixture_with(seed: u64, n_in: usize, n_out: usize, shift: u32, table: Vec<i8>) -> Fixture {
        let mut rng = Lcg(seed);
        let weight: Vec<i8> = (0..n_in * n_out).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..n_out)
            .map(|_| (rng.next() % 4001) as i32 - 2000)
            .collect();
        let x: Vec<i8> = (0..n_in).map(|_| rng.int8()).collect();
        let op = LinearOp::dense("fc", n_in, n_out, shift, weight, bias, table).unwrap();
        let model = Model::single(op);
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = ModelWitness::honest(&model, &x);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        Fixture {
            model,
            commitment,
            x,
            witness,
            io,
            traces,
        }
    }

    fn fixture(seed: u64, n_in: usize, n_out: usize, shift: u32) -> Fixture {
        fixture_with(seed, n_in, n_out, shift, relu_table())
    }

    /// The standard fixture: 7 inputs, 9 outputs, shift 7, ReLU. Every table
    /// has padding rows, and the outputs cover every branch: saturated high
    /// with room to spare, saturated low, in range and negative (so ReLU
    /// zeroes it), and in range and positive.
    fn standard() -> Fixture {
        (1..200)
            .map(|seed| fixture(seed, 7, 9, 7))
            .find(|f| {
                let w = &f.witness.layers[0];
                w.q.iter().any(|&q| q >= 140)
                    && w.q.iter().any(|&q| q <= -140)
                    && w.q.iter().any(|&q| (-100..-1).contains(&q))
                    && w.q.iter().any(|&q| (2..100).contains(&q))
                    && w.r.iter().any(|&r| r < 126)
            })
            .expect("some seed covers every branch")
    }

    impl Fixture {
        fn op(&self) -> &LinearOp {
            &self.model.ops[0]
        }

        fn prove(&self, io: &PublicIo, traces: &Traces) -> Result<Proof, ProvingError> {
            prove(&self.model, self.commitment.config, io, traces)
        }

        fn prove_honest(&self) -> Proof {
            self.prove(&self.io, &self.traces).unwrap()
        }

        /// Proves `traces` for the statement `io` and verifies against the
        /// same statement.
        fn attempt(&self, io: &PublicIo, traces: &Traces) -> Outcome {
            match self.prove(io, traces) {
                Err(ProvingError::ConstraintsNotSatisfied) => Refused,
                Ok(proof) => match verify(&self.commitment, io, proof) {
                    Ok(()) => Accepted,
                    Err(e) => Rejected(e),
                },
            }
        }

        /// Alters the whole witness and the claimed statement, lets the limbs
        /// and multiplicities follow as far as they can, and attempts a proof.
        fn attempt_model_edit(
            &self,
            edit: impl FnOnce(&mut ModelWitness, &mut PublicIo),
        ) -> Outcome {
            let mut witness = self.witness.clone();
            let mut io = self.io.clone();
            edit(&mut witness, &mut io);
            let traces = build_traces(&self.model, &witness).unwrap();
            self.attempt(&io, &traces)
        }

        /// The same, for the first layer's witness.
        fn attempt_edit(&self, edit: impl FnOnce(&mut LayerWitness, &mut PublicIo)) -> Outcome {
            self.attempt_model_edit(|witness, io| edit(&mut witness.layers[0], io))
        }

        fn attempt_traces(&self, edit: impl FnOnce(&mut Traces)) -> Outcome {
            let mut traces = self.traces.clone();
            edit(&mut traces);
            self.attempt(&self.io, &traces)
        }

        /// The first output element whose quotient satisfies `pred`.
        fn row(&self, pred: impl Fn(i64) -> bool) -> usize {
            self.witness.layers[0]
                .q
                .iter()
                .position(|&q| pred(q))
                .expect("the fixture has such a row")
        }

        fn saturated_high(&self) -> usize {
            self.row(|q| q >= 140)
        }

        fn in_range_positive(&self) -> usize {
            self.row(|q| (2..100).contains(&q))
        }

        fn real_mac_rows(&self) -> usize {
            self.op().wiring.n_rows()
        }
    }

    // ---- the honest path ------------------------------------------------

    #[test]
    fn honest_proofs_verify_across_shapes() {
        // (n_in, n_out, shift). Shifts 1, 8, 9, 16 and 17 put the remainder's
        // top limb at 1 bit, a full byte, 1 bit of a second limb, and so on.
        for (i, &(n_in, n_out, shift)) in [
            (7, 9, 7),
            (8, 4, 3),  // 32 multiply rows: the table is exactly full
            (4, 16, 1), // 16 outputs: the rescale table is exactly full
            (16, 3, 8), // 16 inputs: the input table is exactly full
            (1, 1, 1),
            (1, 20, 2),
            (300, 3, 9),
            (33, 17, 6),
            (50, 5, 16),
            (60, 4, 17),
        ]
        .iter()
        .enumerate()
        {
            let f = fixture(100 + i as u64, n_in, n_out, shift);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(
                matches!(outcome, Accepted),
                "({n_in}, {n_out}, {shift}): {outcome:?}"
            );
        }
    }

    #[test]
    fn honest_proofs_verify_with_other_tables() {
        for (name, table) in [
            ("identity", identity_table()),
            ("random", random_table(7)),
            ("constant", vec![-128i8; 256]),
        ] {
            let f = fixture_with(11, 9, 6, 7, table);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{name}: {outcome:?}");
        }
    }

    #[test]
    fn the_standard_fixture_exercises_every_branch() {
        let f = standard();
        let w = &f.witness.layers[0];
        assert_eq!(f.traces.input_value.len(), 16);
        assert_eq!(f.traces.layers[0].mac_x.len(), 64);
        assert_eq!(f.real_mac_rows(), 63);
        assert_eq!(f.traces.layers[0].rescale.acc.len(), 16);
        assert!(w.b_hi.contains(&1) && w.b_lo.contains(&1));
        assert!(w.b_hi.iter().zip(&w.b_lo).any(|(&hi, &lo)| hi + lo == 0));
        // ReLU zeroes a negative value and passes a positive one.
        assert!(w.pre.iter().zip(&w.y).any(|(&pre, &y)| pre < 0 && y == 0));
        assert!(w.pre.iter().zip(&w.y).any(|(&pre, &y)| pre > 0 && y == pre));
        // The public statement is the witness's input and output.
        assert_eq!(f.io.input, f.x);
        assert_eq!(f.io.output.len(), 9);
    }

    #[test]
    fn honest_proof_verifies_with_the_largest_allowed_accumulators() {
        let n_in = 4000;
        let op = LinearOp::dense(
            "fc",
            n_in,
            1,
            6,
            vec![-128i8; n_in],
            vec![(1 << 28) - 64_000_000],
            relu_table(),
        )
        .unwrap();
        assert!(
            op.bound.q_bits + op.shift >= 29,
            "fixture should sit near the limit"
        );
        let model = Model::single(op);
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = ModelWitness::honest(&model, &vec![-128i8; n_in]);
        assert!(witness.layers[0].acc[0] > 1 << 28);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        let proof = prove(&model, commitment.config, &io, &traces).unwrap();
        verify(&commitment, &io, proof).unwrap();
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
        assert_eq!(f.commitment.public_input.len, 7);
        assert_eq!(f.commitment.public_output.len, 9);
    }

    #[test]
    fn proof_round_trips_through_bytes() {
        let f = standard();
        let bytes = f.prove_honest().to_bytes();
        assert_eq!(&bytes[..4], b"STGP");
        assert_eq!(bytes[4], crate::verify::PROOF_FORMAT_VERSION);
        let restored = Proof::from_bytes(&bytes).unwrap();
        assert_eq!(restored.to_bytes(), bytes);
        verify(&f.commitment, &f.io, restored).unwrap();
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

    /// Flips every bit of a whole proof, one at a time. Whatever decodes must
    /// not be accepted, and nothing may panic out of `verify`.
    ///
    /// With the insecure test parameters a tampered proof has a real chance
    /// of surviving the FRI queries, so this is not a test of soundness. It
    /// is a test that no bit of the file is ignored: every flip so far that
    /// was accepted pointed at a field the verifier did not check.
    #[test]
    fn no_single_bit_flip_of_a_proof_is_accepted() {
        let f = fixture(5, 5, 3, 4);
        let good = f.prove_honest().to_bytes();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let positions: Vec<usize> = (0..good.len()).collect();
        let decoded: usize = std::thread::scope(|scope| {
            let workers: Vec<_> = positions
                .chunks(good.len().div_ceil(threads))
                .map(|chunk| {
                    let (f, good) = (&f, &good);
                    scope.spawn(move || {
                        let mut decoded = 0;
                        for &position in chunk {
                            for bit in 0..8 {
                                let mut bytes = good.clone();
                                bytes[position] ^= 1 << bit;
                                if let Ok(proof) = Proof::from_bytes(&bytes) {
                                    decoded += 1;
                                    assert!(
                                        verify(&f.commitment, &f.io, proof).is_err(),
                                        "flipping bit {bit} of byte {position} of {} gave an \
                                         accepted proof",
                                        good.len()
                                    );
                                }
                            }
                        }
                        decoded
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).sum()
        });
        assert!(decoded > good.len() * 4, "most flips should still decode");
    }

    /// The last FRI layer's polynomial is stored with its coefficient count's
    /// log beside it, and Stwo does not check the two agree. In a release
    /// build a stored log of 64 where 0 is right changes nothing; in a debug
    /// build it panics. Either way it is not the proof the prover made.
    #[test]
    fn fri_last_layer_with_a_wrong_stored_size_is_refused() {
        let f = standard();
        let mut bytes = f.prove_honest().to_bytes();
        // The stored log is the proof's last byte, and is 0 for these parameters.
        let last = bytes.len() - 1;
        assert_eq!(bytes[last], 0);
        for wrong in [64u8, 1, 2, 63] {
            bytes[last] = wrong;
            let proof = Proof::from_bytes(&bytes).expect("still decodes");
            let result = verify(&f.commitment, &f.io, proof);
            assert!(
                matches!(result, Err(VerifyError::MalformedProof)),
                "stored log {wrong}: {result:?}"
            );
        }
        bytes[last] = 0;
        verify(&f.commitment, &f.io, Proof::from_bytes(&bytes).unwrap()).unwrap();
    }

    // ---- padding ------------------------------------------------------------

    #[test]
    fn padding_of_the_input_and_multiply_tables_can_hold_anything() {
        let f = standard();
        let outcome = f.attempt_traces(|t| {
            for row in 7..16 {
                t.input_value[row] = m31(1_000_000 + row as u32);
            }
            t.layers[0].mac_x[63] = m31(424_242);
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn multiply_accumulator_on_a_padding_row_must_be_zero() {
        let f = standard();
        assert!(matches!(
            f.attempt_traces(|t| t.layers[0].mac_acc[63] = m31(5)),
            Refused
        ));
    }

    /// A rescale padding row is a real rescale of a zero accumulator, so it
    /// is constrained like any other row.
    #[test]
    fn rescale_padding_rows_are_constrained() {
        let f = standard();
        let padding = 12;
        assert!(matches!(
            f.attempt_traces(|t| t.layers[0].rescale.acc[padding] = m31(64)),
            Refused
        ));
        assert!(matches!(
            f.attempt_traces(|t| t.layers[0].rescale.y_sat[padding] = m31(3)),
            Refused
        ));
        // Its accumulator is not linked to anything, though: a padding row
        // rescaling some other accumulator, consistently, changes nothing.
        let outcome = f.attempt_traces(|t| {
            // acc = 128 with shift 7: acc + 64 = 1 * 128 + 64, so q = 1, r = 64.
            t.layers[0].rescale.acc[padding] = m31(128);
            t.layers[0].rescale.q_limbs[0][padding] += m31(1);
            t.layers[0].rescale.y_sat[padding] = m31(1);
            t.layers[0].rescale.y[padding] = m31(1);
            t.recount_multiplicities(&f.model);
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    // ---- one altered witness value ---------------------------------------

    #[test]
    fn altered_input_value_is_not_accepted() {
        let f = standard();
        for i in [0, 3, 6] {
            // The witness's input changes; nothing derived from it does.
            let outcome = f.attempt_model_edit(|w, _| w.x[i] += 1);
            assert!(sum_check_rejects(&outcome), "input {i}: {outcome:?}");
        }
    }

    #[test]
    fn altered_running_accumulator_is_refused() {
        let f = standard();
        for row in [0, 3, 6, 7, 20, f.real_mac_rows() - 1] {
            let outcome = f.attempt_traces(|t| t.layers[0].mac_acc[row] += M31::from(1u32));
            assert!(matches!(outcome, Refused), "row {row}: {outcome:?}");
        }
    }

    #[test]
    fn altered_accumulator_quotient_or_remainder_is_refused() {
        let f = standard();
        for j in [0, 4, 8] {
            type Edit = fn(&mut LayerWitness, usize);
            let edits: [(&str, Edit); 3] = [
                ("acc", |w, j| w.acc[j] += 1),
                ("q", |w, j| w.q[j] += 1),
                ("r", |w, j| w.r[j] ^= 1),
            ];
            for (what, edit) in edits {
                let outcome = f.attempt_edit(|w, _| edit(w, j));
                assert!(matches!(outcome, Refused), "{what}[{j}]: {outcome:?}");
            }
        }
    }

    #[test]
    fn altered_saturate_hint_or_pre_activation_is_refused() {
        let f = standard();
        let j = f.saturated_high();
        type Edit = fn(&mut LayerWitness, usize);
        let edits: [(&str, Edit); 5] = [
            ("b_hi cleared", |w, j| w.b_hi[j] = 0),
            ("b_hi is 2", |w, j| w.b_hi[j] = 2),
            ("d one more", |w, j| w.d[j] += 1),
            ("d one less", |w, j| w.d[j] -= 1),
            ("pre", |w, j| w.pre[j] -= 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w, j));
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
        }
    }

    // ---- the saturate gadget's three cases ---------------------------------

    /// A selector bit set while q is in range. The prover makes everything
    /// else follow: y_sat = 127, d = q - 128, which is negative. Every
    /// arithmetic constraint holds; d's range check does not.
    #[test]
    fn selector_bit_set_while_in_range_is_rejected() {
        let f = standard();
        let j = f.in_range_positive();
        let relu_127 = f.op().activate(127);
        let outcome = f.attempt_edit(|w, io| {
            w.b_hi[j] = 1;
            w.d[j] = w.q[j] - 128;
            w.pre[j] = 127;
            w.y[j] = relu_127 as i64;
            io.output[j] = relu_127;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // The same on the low side.
        let relu_low = f.op().activate(-128);
        let outcome = f.attempt_edit(|w, io| {
            w.b_lo[j] = 1;
            w.d[j] = -129 - w.q[j];
            w.pre[j] = -128;
            w.y[j] = relu_low as i64;
            io.output[j] = relu_low;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Both selector bits clear while q is out of range. Then y_sat = q,
    /// which is not an int8: the lookup of y_sat + 128 fails, and no entry of
    /// the activation table has that input.
    #[test]
    fn selector_bits_clear_while_out_of_range_is_rejected() {
        let f = standard();
        for j in [f.saturated_high(), f.row(|q| q <= -140)] {
            let outcome = f.attempt_edit(|w, io| {
                w.b_hi[j] = 0;
                w.b_lo[j] = 0;
                w.d[j] = 0;
                w.pre[j] = w.q[j];
                w.y[j] = 0;
                io.output[j] = 0;
            });
            assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
        }
    }

    /// Both selector bits set. The equations then force d = -257 and
    /// y_sat = -q - 1, whatever q is. The prover follows them exactly, so no
    /// arithmetic constraint is violated; d's range check rejects it. That is
    /// why there is no constraint that the bits exclude each other.
    #[test]
    fn both_selector_bits_set_is_rejected() {
        let f = standard();
        for j in [
            f.saturated_high(),
            f.in_range_positive(),
            f.row(|q| q <= -140),
        ] {
            let outcome = f.attempt_edit(|w, io| {
                w.b_lo[j] = 1;
                w.b_hi[j] = 1;
                w.d[j] = -257;
                w.pre[j] = -w.q[j] - 1;
                w.y[j] = 0;
                io.output[j] = 0;
            });
            assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
        }
    }

    /// A fixture whose quotients are wide (about 23 bits), with the identity
    /// table so that a wrong saturated value is a wrong output.
    fn wide_quotient_fixture(seed: u64) -> Fixture {
        let f = fixture_with(seed, 300, 8, 1, identity_table());
        assert!(f.op().bound.q_bits >= 22);
        f
    }

    /// Searches for a forgery that uses one selector as a free field element.
    ///
    /// With the other selector 0, the saturate equations are
    /// `d = b * u` and `y_sat = q + b * v` for known `u`, `v`. Choosing a
    /// small `d` fixes `b = d / u`, and then `y_sat` is some field element;
    /// among the millions of allowed `d` a few make it land on an int8 that
    /// is not the true saturated value. Returns `(output, b, d, y_sat)`.
    fn find_fractional_selector(f: &Fixture, high: bool) -> (usize, M31, i64, i8) {
        let limit = 1i64 << f.op().bound.q_bits;
        for (j, &q) in f.witness.layers[0].q.iter().enumerate() {
            let (u, v) = if high {
                (felt(q - 128), felt(127 - q))
            } else {
                (felt(-129 - q), felt(-128 - q))
            };
            if u == M31::zero() {
                continue;
            }
            let step = v * u.inverse();
            let mut y_sat = felt(q);
            for d in 1..limit {
                y_sat += step;
                let b = felt(d) * u.inverse();
                let Some(t) = as_int8(y_sat) else { continue };
                if t as i64 != f.witness.layers[0].pre[j] && b != M31::zero() && b != m31(1) {
                    return (j, b, d, t);
                }
            }
        }
        panic!("no forgery found; try another seed");
    }

    /// A selector that is not a bit. Every other constraint and every lookup
    /// is satisfied: the distance is in range, the saturated value is an int8
    /// and the output is what the table gives for it. The claimed output is
    /// false. Only the constraint that the selector is 0 or 1 stands in the
    /// way.
    #[test]
    fn a_selector_that_is_not_a_bit_is_refused() {
        for high in [true, false] {
            let f = wide_quotient_fixture(3);
            let (j, b, d, t) = find_fractional_selector(&f, high);
            let outcome = f.attempt_edit(|w, io| {
                let (bit, other) = if high {
                    (&mut w.b_hi, &mut w.b_lo)
                } else {
                    (&mut w.b_lo, &mut w.b_hi)
                };
                bit[j] = b.0 as i64;
                other[j] = 0;
                w.d[j] = d;
                w.pre[j] = t as i64;
                w.y[j] = t as i64;
                assert_ne!(io.output[j], t, "the claim under test must be false");
                io.output[j] = t;
            });
            assert!(matches!(outcome, Refused), "high = {high}: {outcome:?}");
        }
    }

    // ---- range checks -------------------------------------------------------

    /// `q + 1` with `r - 2^s` satisfies the rescale equation. The remainder
    /// is then negative. (At milestone 2 this was accepted.)
    #[test]
    fn quotient_and_remainder_shifted_together_are_rejected() {
        let f = standard();
        let j = f.saturated_high();
        let shift = f.op().shift;
        // On a row saturated high, q + 1 keeps the saturated output, so the
        // statement does not change: only r's range check stands in the way.
        let outcome = f.attempt_edit(|w, _| {
            w.q[j] += 1;
            w.r[j] -= 1 << shift;
            w.d[j] += 1;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// `r + 2^s` with `q - 1`. The shift is 7, so the altered remainder is
    /// between 128 and 255: a perfectly good byte. Every limb lookup passes,
    /// and only the scaled lookup of the top limb shows that the remainder
    /// has one bit too many.
    #[test]
    fn remainder_one_bit_too_wide_is_caught_by_the_scaled_lookup() {
        let f = standard();
        assert_eq!(f.op().shift, 7);
        let j = f.saturated_high();
        let shift = f.op().shift;
        let outcome = f.attempt_edit(|w, _| {
            w.q[j] -= 1;
            w.r[j] += 1 << shift;
            w.d[j] -= 1;
            assert!((128..256).contains(&w.r[j]));
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// With a shift of 8 the remainder has exactly one full byte, so there is
    /// no scaled lookup: a remainder of 256 or more simply does not fit.
    #[test]
    fn remainder_too_wide_for_its_limbs_is_rejected() {
        let f = (1..200)
            .map(|seed| fixture(seed, 7, 9, 8))
            .find(|f| f.witness.layers[0].q.iter().any(|&q| q >= 140))
            .unwrap();
        let j = f.saturated_high();
        let outcome = f.attempt_edit(|w, _| {
            w.q[j] -= 1;
            w.r[j] += 256;
            w.d[j] -= 1;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A remainder in range that is not the true one forces a quotient that
    /// is not an integer in the field sense: a huge element. Its limbs cannot
    /// be bytes.
    #[test]
    fn a_wrong_remainder_in_range_forces_a_quotient_out_of_range() {
        let f = standard();
        let shift = f.op().shift;
        let j = f.witness.layers[0]
            .r
            .iter()
            .position(|&r| r < 126)
            .expect("a row with room to raise r");
        let half = 1i64 << (shift - 1);
        let w0 = &f.witness.layers[0];
        let forced_q = (felt(w0.acc[j] + half - w0.r[j] - 1) * m31(1 << shift).inverse()).0 as i64;
        assert!(
            forced_q > 1 << 20,
            "the forced quotient is nowhere near its range"
        );
        let outcome = f.attempt_edit(|w, io| {
            w.r[j] += 1;
            w.q[j] = forced_q;
            // Claim it is in range, so that y_sat = q and no bit needs justifying.
            w.b_hi[j] = 0;
            w.b_lo[j] = 0;
            w.d[j] = 0;
            w.pre[j] = forced_q;
            w.y[j] = 0;
            io.output[j] = 0;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_limb_that_is_not_a_byte_is_rejected() {
        let f = standard();
        // Move 256 from one remainder limb... there is only one limb at shift
        // 7, so use the quotient, which has two: add 256 to limb 0 and take 1
        // from limb 1. The value is unchanged.
        let j = f.row(|q| q + (1 << (f.op().bound.q_bits - 1)) >= 256);
        assert!(f.traces.layers[0].rescale.q_limbs.len() >= 2);
        let outcome = f.attempt_traces(|t| {
            t.layers[0].rescale.q_limbs[0][j] += m31(256);
            t.layers[0].rescale.q_limbs[1][j] -= m31(1);
            t.recount_multiplicities(&f.model);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn claiming_lookups_that_were_not_made_is_rejected() {
        let f = standard();
        let outcome = f.attempt_traces(|t| t.range_mult[5] += m31(1));
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        let outcome = f.attempt_traces(|t| t.layers[0].activation_mult[200] += m31(1));
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    // ---- the activation -------------------------------------------------------

    /// An output that is not what the table gives for its input. The prover
    /// claims the altered output as the public output too, so only the
    /// activation lookup stands in the way.
    #[test]
    fn altered_activation_output_is_rejected() {
        let f = standard();
        for j in [0, 4, 8] {
            let outcome = f.attempt_edit(|w, io| {
                let altered = if w.y[j] < 127 { w.y[j] + 1 } else { w.y[j] - 1 };
                w.y[j] = altered;
                io.output[j] = altered as i8;
            });
            assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
            // And without touching the statement.
            let outcome = f.attempt_edit(|w, _| w.y[j] += 1);
            assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
        }
    }

    // ---- the public input and output ------------------------------------------

    #[test]
    fn proof_does_not_verify_for_another_input_or_output() {
        let f = standard();
        let proof = f.prove_honest();
        for i in [0, 6] {
            let mut io = f.io.clone();
            io.input[i] = io.input[i].wrapping_add(1);
            assert!(
                verify(&f.commitment, &io, proof.clone()).is_err(),
                "input {i}"
            );
        }
        for j in [0, 8] {
            let mut io = f.io.clone();
            io.output[j] = io.output[j].wrapping_add(1);
            assert!(
                verify(&f.commitment, &io, proof.clone()).is_err(),
                "output {j}"
            );
        }
        verify(&f.commitment, &f.io, proof).unwrap();
    }

    /// The prover claims an output the trace does not produce, and builds the
    /// proof for that claim. Every table is honest; only the verifier's read
    /// of the output tensor finds nothing matching.
    #[test]
    fn claiming_a_false_output_is_rejected() {
        let f = standard();
        for j in [0, 8] {
            let mut io = f.io.clone();
            io.output[j] = io.output[j].wrapping_add(1);
            let outcome = f.attempt(&io, &f.traces);
            assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
        }
    }

    /// The prover runs the model on one input and claims the result for
    /// another.
    #[test]
    fn claiming_the_output_of_a_different_input_is_rejected() {
        let f = standard();
        let mut other_x = f.x.clone();
        other_x[2] = other_x[2].wrapping_add(1);
        let other = ModelWitness::honest(&f.model, &other_x);
        assert_ne!(
            other.layers[0].y, f.witness.layers[0].y,
            "the claim under test must be false"
        );
        let traces = build_traces(&f.model, &other).unwrap();
        // Statement: the real input, with the other input's output.
        let io = PublicIo {
            input: f.x.clone(),
            output: other.public_io().output,
        };
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn public_values_of_the_wrong_length_are_refused() {
        let f = standard();
        let proof = f.prove_honest();
        let mut short = f.io.clone();
        short.output.pop();
        assert!(matches!(
            verify(&f.commitment, &short, proof.clone()),
            Err(VerifyError::PublicValueShape)
        ));
        let mut long = f.io.clone();
        long.input.push(0);
        assert!(matches!(
            verify(&f.commitment, &long, proof),
            Err(VerifyError::PublicValueShape)
        ));
    }

    // ---- the links between tables ----------------------------------------------

    /// The Input table holds a value other than the public one.
    #[test]
    fn input_table_value_differing_from_the_public_input_is_rejected() {
        let f = standard();
        let outcome = f.attempt_traces(|t| t.input_value[2] += m31(1));
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// One output element is computed, honestly and completely, from an input
    /// that differs in one element, and the prover claims the result. Every
    /// constraint of every table holds. Only the read of the input tensor by
    /// that output's multiply rows fails to match what the Input table
    /// emitted. (At milestone 2 this was accepted.)
    #[test]
    fn one_output_computed_from_a_different_input_is_rejected() {
        let f = standard();
        let op = f.op();
        let mut other_x = f.x.clone();
        other_x[2] = other_x[2].wrapping_add(9);
        let other = ModelWitness::honest(&f.model, &other_x);
        let other_traces = build_traces(&f.model, &other).unwrap();
        assert_ne!(other.layers[0].acc[0], f.witness.layers[0].acc[0]);

        let mut traces = f.traces.clone();
        // Output 0's multiply rows.
        for row in 0..op.n_in {
            traces.layers[0].mac_x[row] = other_traces.layers[0].mac_x[row];
            traces.layers[0].mac_acc[row] = other_traces.layers[0].mac_acc[row];
        }
        // Output 0's rescale row.
        let (src, dst) = (
            &other_traces.layers[0].rescale,
            &mut traces.layers[0].rescale,
        );
        dst.acc[0] = src.acc[0];
        dst.b_lo[0] = src.b_lo[0];
        dst.b_hi[0] = src.b_hi[0];
        dst.y_sat[0] = src.y_sat[0];
        dst.y[0] = src.y[0];
        for (d, s) in [
            (&mut dst.r_limbs, &src.r_limbs),
            (&mut dst.q_limbs, &src.q_limbs),
            (&mut dst.d_limbs, &src.d_limbs),
        ] {
            for (dl, sl) in d.iter_mut().zip(s) {
                dl[0] = sl[0];
            }
        }
        traces.recount_multiplicities(&f.model);

        let mut io = f.io.clone();
        io.output[0] = other.layers[0].y[0] as i8;
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A rescale row that is self-consistent for a different accumulator.
    #[test]
    fn rescale_of_a_different_accumulator_is_rejected() {
        let f = standard();
        let j = f.saturated_high();
        let shift = f.op().shift;
        // acc + 2^s with q + 1: the rescale equation holds and the saturated
        // output is unchanged. Only the accumulator relation objects.
        let outcome = f.attempt_edit(|w, _| {
            w.acc[j] += 1 << shift;
            w.q[j] += 1;
            w.d[j] += 1;
        });
        // build_traces computes the multiply table from x, so it still holds
        // the true accumulator.
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Two output elements swapped whole in the rescale table, and swapped in
    /// the claimed output as well. Each rescale row then emits what the
    /// verifier expects at its index; the multiset of accumulators is
    /// unchanged. Only the output index in the accumulator tuple objects.
    #[test]
    fn outputs_swapped_in_the_rescale_table_and_in_the_claim_are_rejected() {
        let f = standard();
        let (a, b) = (f.saturated_high(), f.in_range_positive());
        assert_ne!(f.io.output[a], f.io.output[b]);
        let mut traces = f.traces.clone();
        let rs = &mut traces.layers[0].rescale;
        for col in [
            &mut rs.acc,
            &mut rs.b_lo,
            &mut rs.b_hi,
            &mut rs.y_sat,
            &mut rs.y,
        ] {
            col.swap(a, b);
        }
        for limbs in [&mut rs.r_limbs, &mut rs.q_limbs, &mut rs.d_limbs] {
            for col in limbs.iter_mut() {
                col.swap(a, b);
            }
        }
        let mut io = f.io.clone();
        io.output.swap(a, b);
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The trace is entirely honest; the prover claims its output in a
    /// different order. Only the index in the output tensor's tuple objects.
    #[test]
    fn claiming_the_output_in_another_order_is_rejected() {
        let f = standard();
        let (a, b) = (f.saturated_high(), f.in_range_positive());
        assert_ne!(f.io.output[a], f.io.output[b]);
        let mut io = f.io.clone();
        io.output.swap(a, b);
        let outcome = f.attempt(&io, &f.traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The model is run, honestly and completely, on the input with two
    /// elements exchanged, and the result is claimed for the real input.
    /// The Input table holds the exchanged input, so everything inside the
    /// model's tables agrees. Only the index in the public input's tuple
    /// objects.
    #[test]
    fn running_the_model_on_a_reordered_input_is_rejected() {
        let f = standard();
        let mut other_x = f.x.clone();
        other_x.swap(2, 3);
        assert_ne!(other_x, f.x);
        let other = ModelWitness::honest(&f.model, &other_x);
        assert_ne!(
            other.layers[0].y, f.witness.layers[0].y,
            "the claim under test must be false"
        );
        let traces = build_traces(&f.model, &other).unwrap();
        let io = PublicIo {
            input: f.x.clone(),
            output: other.public_io().output,
        };
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The same, but the Input table holds the real input, so the public
    /// values are read correctly. Every multiply row uses the exchanged
    /// input instead. Each value is still read exactly as often as it is
    /// emitted; only the index in the input tensor's tuple objects.
    #[test]
    fn multiply_rows_reading_a_reordered_input_are_rejected() {
        let f = standard();
        let mut other_x = f.x.clone();
        other_x.swap(2, 3);
        let other = ModelWitness::honest(&f.model, &other_x);
        assert_ne!(
            other.layers[0].y, f.witness.layers[0].y,
            "the claim under test must be false"
        );
        let mut traces = build_traces(&f.model, &other).unwrap();
        traces.input_value = f.traces.input_value.clone();
        let io = PublicIo {
            input: f.x.clone(),
            output: other.public_io().output,
        };
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    // ---- several layers ----------------------------------------------------------

    /// A model of several layers. `widths` has one more entry than there are
    /// layers; layer `k` uses `shifts[k]` and `tables[k]`.
    fn mlp_fixture(seed: u64, widths: &[usize], shifts: &[u32], tables: Vec<Vec<i8>>) -> Fixture {
        let mut rng = Lcg(seed);
        let ops: Vec<LinearOp> = widths
            .windows(2)
            .zip(shifts)
            .zip(tables)
            .enumerate()
            .map(|(k, ((pair, &shift), table))| {
                let (n_in, n_out) = (pair[0], pair[1]);
                let weight: Vec<i8> = (0..n_in * n_out).map(|_| rng.int8()).collect();
                let bias: Vec<i32> = (0..n_out)
                    .map(|_| (rng.next() % 4001) as i32 - 2000)
                    .collect();
                LinearOp::new(
                    &format!("op{k}"),
                    &format!("t{k}"),
                    &format!("t{}", k + 1),
                    n_in,
                    n_out,
                    shift,
                    weight,
                    bias,
                    crate::model::MacWiring::dense(n_in, n_out),
                    table,
                )
                .unwrap()
            })
            .collect();
        let x: Vec<i8> = (0..widths[0]).map(|_| rng.int8()).collect();
        let model = Model::new(ops).unwrap();
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = ModelWitness::honest(&model, &x);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        Fixture {
            model,
            commitment,
            x,
            witness,
            io,
            traces,
        }
    }

    /// Three layers, 12 -> 10 -> 10 -> 5, with a different table on each.
    /// The middle layers have equal widths so that one tensor could be
    /// mistaken for another if nothing told them apart. The seed is chosen so
    /// that the first layer's output has two unequal neighbours to exchange.
    fn mlp() -> Fixture {
        (1..200)
            .map(|seed| {
                mlp_fixture(
                    seed,
                    &[12, 10, 10, 5],
                    &[8, 7, 6],
                    vec![relu_table(), random_table(seed), identity_table()],
                )
            })
            .find(|f| {
                let y0 = &f.witness.layers[0].y;
                y0[2] != y0[3] && f.witness.layers[0].y != f.witness.layers[1].y
            })
            .expect("some seed gives a usable first layer")
    }

    /// The witness with layers `from..` recomputed honestly from a given
    /// value of the tensor that layer `from` reads.
    fn rerun_from(f: &Fixture, from: usize, input: &[i64]) -> ModelWitness {
        let mut witness = f.witness.clone();
        let mut current: Vec<i8> = input.iter().map(|&v| v as i8).collect();
        for k in from..f.model.ops.len() {
            witness.layers[k] = LayerWitness::honest(&f.model.ops[k], &current);
            current = witness.layers[k].y.iter().map(|&v| v as i8).collect();
        }
        witness
    }

    #[test]
    fn multi_layer_models_prove_and_verify() {
        let shapes: [(&[usize], &[u32]); 4] = [
            (&[12, 10, 10, 5], &[8, 7, 6]),
            (&[40, 3], &[9]),
            (&[6, 6, 6, 6, 6, 6], &[7, 6, 6, 6, 6]),
            (&[1, 17, 1], &[3, 9]),
        ];
        for (i, (widths, shifts)) in shapes.into_iter().enumerate() {
            let tables = (0..shifts.len())
                .map(|k| {
                    if k % 2 == 0 {
                        relu_table()
                    } else {
                        random_table(k as u64)
                    }
                })
                .collect();
            let f = mlp_fixture(50 + i as u64, widths, shifts, tables);
            assert_eq!(f.commitment.tables.len(), 2 + 3 * shifts.len());
            assert_eq!(f.commitment.info.len(), shifts.len());
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{widths:?}: {outcome:?}");
        }
    }

    #[test]
    fn the_three_layer_fixture_commits_to_eleven_tables() {
        let f = mlp();
        assert_eq!(crate::commitment::n_ops(&f.commitment.tables), Ok(3));
        assert_eq!(f.commitment.public_input.name, "t0");
        assert_eq!(f.commitment.public_output.name, "t3");
        assert_eq!(f.commitment.public_output.len, 5);
        // Each layer reads the previous layer's output.
        assert_eq!(f.witness.input_of(2), f.witness.layers[1].y.as_slice());
        assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
    }

    #[test]
    fn any_altered_value_in_any_layer_is_not_accepted() {
        let f = mlp();
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 8] = [
            ("acc", |w| w.acc[1] += 1),
            ("q", |w| w.q[1] += 1),
            ("r", |w| w.r[1] ^= 1),
            ("b_lo", |w| w.b_lo[1] ^= 1),
            ("b_hi", |w| w.b_hi[1] ^= 1),
            ("d", |w| w.d[1] += 1),
            ("pre", |w| {
                w.pre[1] = if w.pre[1] < 100 {
                    w.pre[1] + 1
                } else {
                    w.pre[1] - 1
                }
            }),
            ("y", |w| {
                w.y[1] = if w.y[1] < 100 { w.y[1] + 1 } else { w.y[1] - 1 }
            }),
        ];
        for k in 0..3 {
            for (what, edit) in edits {
                let outcome = f.attempt_model_edit(|w, _| edit(&mut w.layers[k]));
                assert!(
                    !matches!(outcome, Accepted),
                    "layer {k}, {what}: {outcome:?}"
                );
            }
        }
    }

    /// The first layer is honest. Every later layer is run, honestly and
    /// completely, on an intermediate tensor that differs in one element, and
    /// the result is claimed. Each table is self-consistent; only the second
    /// layer's read of the first layer's output finds a value that was never
    /// emitted.
    #[test]
    fn later_layers_run_on_a_different_intermediate_tensor_are_rejected() {
        let f = mlp();
        let mut y0 = f.witness.layers[0].y.clone();
        y0[4] = if y0[4] < 100 { y0[4] + 1 } else { y0[4] - 1 };
        let mut forged = rerun_from(&f, 1, &y0);
        assert_ne!(
            forged.public_io().output,
            f.io.output,
            "the claim under test must be false"
        );
        // The second layer's multiply rows must read the altered tensor.
        forged.layers[0].y = y0;
        let mut traces = build_traces(&f.model, &forged).unwrap();
        // ...while the first layer's own tables stay exactly honest.
        traces.layers[0] = f.traces.layers[0].clone();
        traces.recount_multiplicities(&f.model);
        let io = PublicIo {
            input: f.x.clone(),
            output: forged.public_io().output,
        };
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The same with two elements of the intermediate tensor exchanged: every
    /// value the second layer reads was emitted, the right number of times.
    /// Only the element index in the tuple objects.
    #[test]
    fn later_layers_run_on_a_reordered_intermediate_tensor_are_rejected() {
        let f = mlp();
        let mut y0 = f.witness.layers[0].y.clone();
        y0.swap(2, 3);
        let mut forged = rerun_from(&f, 1, &y0);
        assert_ne!(
            forged.public_io().output,
            f.io.output,
            "the claim under test must be false"
        );
        forged.layers[0].y = y0;
        let mut traces = build_traces(&f.model, &forged).unwrap();
        traces.layers[0] = f.traces.layers[0].clone();
        traces.recount_multiplicities(&f.model);
        let io = PublicIo {
            input: f.x.clone(),
            output: forged.public_io().output,
        };
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The prover presents an intermediate tensor as the model's output. The
    /// two have the same length here; the tensor id in the tuple is what
    /// tells them apart.
    #[test]
    fn claiming_an_intermediate_tensor_as_the_output_is_rejected() {
        let f = mlp_fixture(9, &[8, 6, 6], &[7, 6], vec![relu_table(), relu_table()]);
        let intermediate: Vec<i8> = f.witness.layers[0].y.iter().map(|&v| v as i8).collect();
        assert_ne!(intermediate, f.io.output);
        let io = PublicIo {
            input: f.x.clone(),
            output: intermediate,
        };
        let outcome = f.attempt(&io, &f.traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A layer applies another layer's activation table. The prover credits
    /// the lookup to that other table, so the count of lookups made equals
    /// the count claimed. Only the operation in the tuple's id objects.
    #[test]
    fn a_layer_cannot_use_another_layers_activation_table() {
        let f = mlp();
        let (op0, op1) = (&f.model.ops[0], &f.model.ops[1]);
        let j = (0..op0.n_out)
            .find(|&j| {
                let pre = f.witness.layers[0].pre[j] as i8;
                op0.activate(pre) != op1.activate(pre)
            })
            .expect("the two tables differ on some saturated value");
        let pre = f.witness.layers[0].pre[j] as i8;
        let mut y0 = f.witness.layers[0].y.clone();
        y0[j] = op1.activate(pre) as i64;
        let forged = {
            let mut w = rerun_from(&f, 1, &y0);
            w.layers[0].y = y0;
            w
        };
        let mut traces = build_traces(&f.model, &forged).unwrap();
        // Credit the first layer's lookup to the second layer's table.
        traces.layers[1].activation_mult[(pre as i16 + 128) as usize] += m31(1);
        let io = forged.public_io();
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn proof_for_an_altered_later_layer_fails_against_the_original_commitment() {
        let f = mlp();
        type Edit = fn(&mut LinearOp);
        let edits: [(usize, &str, Edit); 3] = [
            (2, "weight", |op| {
                op.weight[7] = op.weight[7].wrapping_add(1)
            }),
            (1, "bias", |op| op.bias[3] += 1),
            (1, "activation table entry", |op| {
                op.table[130] = op.table[130].wrapping_add(1)
            }),
        ];
        for (k, what, edit) in edits {
            let mut ops = f.model.ops.clone();
            edit(&mut ops[k]);
            let model = Model::new(ops).unwrap();
            let witness = ModelWitness::honest(&model, &f.x);
            let io = witness.public_io();
            let traces = build_traces(&model, &witness).unwrap();
            let proof = prove(&model, f.commitment.config, &io, &traces).unwrap();
            verify(
                &setup(&model, PARAMETERS_INSECURE_TEST).unwrap(),
                &io,
                proof.clone(),
            )
            .unwrap();
            let result = verify(&f.commitment, &io, proof);
            assert!(
                matches!(result, Err(VerifyError::RootMismatch)),
                "layer {k}, {what}: {result:?}"
            );
        }
    }

    // ---- the description -------------------------------------------------------

    fn proof_for_altered_model(f: &Fixture, edit: impl FnOnce(&mut LinearOp)) -> (PublicIo, Proof) {
        let mut op = f.model.ops[0].clone();
        edit(&mut op);
        // Re-validate, as loading from disk would.
        let op = LinearOp::new(
            &op.name, &op.input, &op.output, op.n_in, op.n_out, op.shift, op.weight, op.bias,
            op.wiring, op.table,
        )
        .unwrap();
        let model = Model::single(op);
        let witness = ModelWitness::honest(&model, &f.x);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        // An honest proof for the altered model, with the original parameters.
        let proof = prove(&model, f.commitment.config, &io, &traces).unwrap();
        // It is a perfectly good proof for the altered model's own commitment.
        let own = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        verify(&own, &io, proof.clone()).unwrap();
        (io, proof)
    }

    #[test]
    fn proof_for_an_altered_description_fails_against_the_original_commitment() {
        let f = standard();
        type Edit = fn(&mut LinearOp);
        let edits: [(&str, Edit); 4] = [
            ("weight", |op| op.weight[11] = op.weight[11].wrapping_add(1)),
            ("bias", |op| op.bias[2] += 1),
            ("wiring order", |op| {
                op.wiring.input_index.swap(0, 1);
                op.wiring.weight_index.swap(0, 1);
            }),
            ("activation table entry", |op| {
                op.table[200] = op.table[200].wrapping_add(1)
            }),
        ];
        for (what, edit) in edits {
            let (io, proof) = proof_for_altered_model(&f, edit);
            let result = verify(&f.commitment, &io, proof);
            assert!(
                matches!(result, Err(VerifyError::RootMismatch)),
                "{what}: {result:?}"
            );
        }
    }

    /// The shift is not in a preprocessed column: it is a parameter of the
    /// rescale table, held in the commitment's table list. A proof for
    /// another shift therefore has the *same* preprocessed root. It is still
    /// rejected, because the verifier builds the rescale table from the
    /// commitment's shift and binds the table list to the transcript.
    #[test]
    fn proof_for_an_altered_shift_fails_against_the_original_commitment() {
        let f = standard();
        let (io, proof) = proof_for_altered_model(&f, |op| op.shift += 1);
        assert_eq!(
            proof.stark_proof.commitments[0], f.commitment.preprocessed_root,
            "the shift is not under the root"
        );
        assert!(verify(&f.commitment, &io, proof).is_err());
    }

    // ---- the verifier's own checks ----------------------------------------------

    #[test]
    fn proof_with_other_parameters_is_refused() {
        let f = standard();
        let weak = crate::util::insecure_weaker_test_pcs_config();
        let proof = prove(&f.model, weak, &f.io, &f.traces).unwrap();
        assert_eq!(
            proof.stark_proof.commitments[0],
            f.commitment.preprocessed_root
        );
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::ConfigMismatch)
        ));
    }

    #[test]
    fn commitment_with_a_different_root_is_refused() {
        let f = standard();
        let mut commitment = f.commitment.clone();
        commitment.preprocessed_root.0[0] ^= 1;
        assert!(matches!(
            verify(&commitment, &f.io, f.prove_honest()),
            Err(VerifyError::RootMismatch)
        ));
    }

    #[test]
    fn commitment_with_other_table_parameters_is_refused() {
        let f = standard();
        type Edit = fn(&mut TableSpec);
        let edits: [(usize, &str, Edit); 5] = [
            (0, "input height", |t| *t = TableSpec::Input { log_size: 5 }),
            (1, "mac height", |t| {
                *t = TableSpec::Mac { op: 0, log_size: 7 }
            }),
            (2, "rescale height", |t| {
                if let TableSpec::Rescale { log_size, .. } = t {
                    *log_size += 1
                }
            }),
            (2, "rescale shift", |t| {
                if let TableSpec::Rescale { shift, .. } = t {
                    *shift += 1
                }
            }),
            (2, "rescale quotient width", |t| {
                if let TableSpec::Rescale { q_bits, .. } = t {
                    *q_bits += 1
                }
            }),
        ];
        for (table, what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables[table]);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    #[test]
    fn uninterpretable_commitment_is_refused() {
        let f = standard();
        let mut commitment = f.commitment.clone();
        commitment.statement = "partial-m2".into();
        assert!(matches!(
            verify(&commitment, &f.io, f.prove_honest()),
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
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::Stark(_))
        ));
        // A single change fails the sum check.
        let mut proof = f.prove_honest();
        proof.claimed_sums[4] += SecureField::from(m31(1));
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::LogupSumNonZero)
        ));
    }

    #[test]
    fn malformed_proofs_are_refused_without_panicking() {
        let f = standard();
        let check = |edit: fn(&mut Proof)| {
            let mut proof = f.prove_honest();
            edit(&mut proof);
            verify(&f.commitment, &f.io, proof)
        };
        assert!(matches!(
            check(|p| {
                p.claimed_sums.pop();
            }),
            Err(VerifyError::MalformedProof)
        ));
        assert!(matches!(
            check(|p| {
                p.stark_proof.0.commitments.0.pop();
            }),
            Err(VerifyError::MalformedProof)
        ));
        assert!(matches!(
            check(|p| p.stark_proof.0.sampled_values[1][0][0] += SecureField::from(m31(1))),
            Err(VerifyError::Stark(_))
        ));
        // Stwo itself panics on this one; verify must report a rejection.
        assert!(matches!(
            check(|p| {
                p.stark_proof.0.decommitments.0.pop();
            }),
            Err(VerifyError::Panicked)
        ));
    }

    #[test]
    fn witness_of_the_wrong_length_is_an_error_not_a_panic() {
        let f = standard();
        type Edit = fn(&mut ModelWitness);
        let edits: [Edit; 8] = [
            |w| {
                w.x.pop();
            },
            |w| w.layers[0].acc.push(0),
            |w| {
                w.layers[0].q.pop();
            },
            |w| w.layers[0].r.push(0),
            |w| {
                w.layers[0].b_hi.pop();
            },
            |w| w.layers[0].y.push(0),
            |w| {
                w.layers.pop();
            },
            |w| w.layers.push(w.layers[0].clone()),
        ];
        for edit in edits {
            let mut witness = f.witness.clone();
            edit(&mut witness);
            assert!(build_traces(&f.model, &witness).is_err());
        }
    }

    // ---- field elements in canonical form -----------------------------------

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
            let result = verify(&f.commitment, &f.io, proof);
            assert!(
                matches!(result, Err(VerifyError::NonCanonicalFieldElement)),
                "{what}: got {result:?}"
            );
        }
    }

    /// The proof-of-work nonce is a 64-bit integer, not a field element, and
    /// may exceed P. The canonical-form check must not trip on it.
    #[test]
    fn a_large_proof_of_work_nonce_is_not_mistaken_for_a_field_element() {
        let f = standard();
        let mut proof = f.prove_honest();
        proof.stark_proof.0.proof_of_work = u64::MAX;
        let result = verify(&f.commitment, &f.io, proof);
        assert!(
            !matches!(result, Err(VerifyError::NonCanonicalFieldElement)),
            "got {result:?}"
        );
        assert!(result.is_err(), "a wrong nonce must still be rejected");
    }

    #[test]
    fn decompose_and_as_int8() {
        let plan = LimbPlan::new(12);
        assert_eq!(decompose(0x0abc, plan), vec![m31(0xbc), m31(0x0a)]);
        assert_eq!(decompose(0, plan), vec![m31(0), m31(0)]);
        // 2^12 does not fit 12 bits but fits two bytes: the limbs hold it, and
        // the scaled lookup of the top limb is what rejects it.
        assert_eq!(decompose(1 << 12, plan), vec![m31(0), m31(16)]);
        // A value two bytes cannot hold, and a negative one, go whole into limb 0.
        assert_eq!(decompose(1 << 16, plan), vec![m31(1 << 16), m31(0)]);
        assert_eq!(decompose(-1, plan), vec![felt(-1), m31(0)]);

        assert_eq!(as_int8(felt(-128)), Some(-128));
        assert_eq!(as_int8(felt(-1)), Some(-1));
        assert_eq!(as_int8(felt(0)), Some(0));
        assert_eq!(as_int8(felt(127)), Some(127));
        assert_eq!(as_int8(felt(128)), None);
        assert_eq!(as_int8(felt(-129)), None);
    }
}
