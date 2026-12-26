//! Setup and proving. Only built with the `prover` feature.

use std::borrow::Cow;
use std::time::{Duration, Instant};

use num_traits::{One, Zero};
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::m31::M31;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::PcsConfig;
use stwo::core::utils::MaybeOwned;
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleChannel;
use stwo::core::ColumnVec;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::m31::{PackedM31, LOG_N_LANES};
use stwo::prover::backend::simd::qm31::PackedQM31;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::mempool::BaseColumnPool;
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo::prover::{
    prove as stwo_prove, CommitmentSchemeProver, CommitmentTreeProver, ProvingError,
};
use stwo_constraint_framework::{LogupTraceGenerator, Relation};

use crate::air::{
    add_distance_plan, argmax_distance_plan, bus, components, division_limb_plan,
    index_column_name, own_column_name, real_column_name, rescale_limb_plans, weight_column_name,
    Bus, Challenges, CheckPowers, CheckShape, LimbPlan, Side, TableSpec, ENTRIES_LOG_PART,
    LOG_BYTE_TABLE, ROOT_CARRY_OFFSET, ROOT_CARRY_PLAN, ROOT_DISTANCE_PLAN, ROOT_PLAN,
    ROOT_SQUARES_PLAN, ROOT_SUM_OFFSET, ROOT_SUM_PLAN,
};
use crate::backend::{BackendChoice, ProverBackend};
use crate::commitment::{
    named_parameters, op_places, validate_bus_entries, Commitment, OpInfo, OpPlace, PublicTensor,
    HASH, MIN_LOG_TABLE_SIZE, STATEMENT,
};
use crate::model::{
    softmax_limbs, AddOp, ArgmaxOp, CopyKind, DotOp, EmbeddingOp, LinearOp, Matmul, MaxPoolOp,
    Model, ModelError, ModelWitness, NormOp, NormSums, Op, ProductOp, PublicIo, RotaryOp,
    SoftmaxOp, ARITHMETIZER, FIELD, INT8_BITS, MAX_LOG_TABLE_SIZE, SCHEMA_VERSION, SOFTMAX_WEIGHTS,
};
use crate::util::threads::{in_order, worker_threads};
use crate::util::trace::{column, evaluation, extension_columns, on, twiddles_on, Evaluation};
use crate::util::{felt, m31};
use crate::verify::{mix_statement, output_tensor_id, Proof};

const _: () = assert!(MIN_LOG_TABLE_SIZE == LOG_N_LANES);

const P: u32 = (1 << 31) - 1;
const BYTE_TABLE_ROWS: usize = 1 << LOG_BYTE_TABLE;

fn log_table_size(rows: usize) -> u32 {
    rows.next_power_of_two().ilog2().max(MIN_LOG_TABLE_SIZE)
}

/// The shape of a layer's matmul check table.
fn check_shape(op: &LinearOp) -> CheckShape {
    CheckShape {
        // The rows of one block of the weight matrix: a convolution with
        // groups is laid out a group at a time.
        c_out: op.group_outputs(),
        positions: op.positions,
        w_cols: op.layout.w_cols,
        x_cols: op.layout.x_cols,
        by_position: op.by_position,
    }
}

/// The shape of a channel dot's dot check table.
fn dot_shape(op: &DotOp) -> CheckShape {
    CheckShape {
        c_out: op.a_positions,
        positions: op.b_positions,
        w_cols: op.layout.a_cols,
        x_cols: op.layout.b_cols,
        by_position: false,
    }
}

/// An operation whose sums of products a dot check table proves: each output
/// is a sum over `terms` of an element of one side times one of the other.
trait DotChecked {
    fn shape(&self) -> CheckShape;
    /// The terms, over all the groups. Each is a group of table rows.
    fn terms(&self) -> usize;
    fn groups(&self) -> usize;
    /// The element of a side's tensor that term `k` takes at `position`.
    fn element(&self, side: Side, k: usize, position: usize) -> usize;
    /// Whether term `k` reads that element at all. A cell that does not is
    /// left out of the sum, as a weight of zero is.
    fn reads(&self, _side: Side, _k: usize, _position: usize) -> bool {
        true
    }
}

impl DotChecked for DotOp {
    fn shape(&self) -> CheckShape {
        dot_shape(self)
    }

    fn terms(&self) -> usize {
        self.channels
    }

    fn groups(&self) -> usize {
        self.groups
    }

    fn element(&self, side: Side, k: usize, position: usize) -> usize {
        k * match side {
            Side::A => self.a_positions,
            Side::B => self.b_positions,
        } + position
    }
}

/// A softmax's weighted sums: a term for each key of each group. The first
/// side is the values, with a group's channels as its positions, and the
/// second the weights, with the queries.
impl DotChecked for SoftmaxOp {
    fn shape(&self) -> CheckShape {
        CheckShape {
            c_out: self.group_channels(),
            positions: self.queries,
            w_cols: self.layout.a_cols,
            x_cols: self.layout.b_cols,
            by_position: false,
        }
    }

    fn terms(&self) -> usize {
        self.groups * self.keys
    }

    fn groups(&self) -> usize {
        self.groups
    }

    fn element(&self, side: Side, k: usize, position: usize) -> usize {
        let (group, key) = (k / self.keys, k % self.keys);
        let row = match side {
            // A channel of the values.
            Side::A => group * self.group_channels() + position,
            // A row of scores.
            Side::B => group * self.queries + position,
        };
        row * self.keys + key
    }

    /// A weight is not read where the mask drops its key: the softmax table
    /// does not emit it, and the weighted sum leaves it out.
    fn reads(&self, side: Side, k: usize, position: usize) -> bool {
        side == Side::A || self.keeps(position, k % self.keys)
    }
}

/// Which activation table each operation uses, and for each activation
/// table the first operation that uses it. Two operations with the same 256
/// entries use the same table, and so do two wide outputs of one width;
/// tables are numbered in the order they first appear. None for an
/// operation with no activation.
fn activation_tables(model: &Model) -> (Vec<Option<u32>>, Vec<usize>) {
    let mut first: Vec<usize> = Vec::new();
    let of_op = model
        .ops
        .iter()
        .enumerate()
        .map(|(k, op)| {
            let own = op.activation()?;
            let known = first
                .iter()
                .position(|&other| model.ops[other].activation() == Some(own));
            Some(known.unwrap_or_else(|| {
                first.push(k);
                first.len() - 1
            }) as u32)
        })
        .collect();
    (of_op, first)
}

/// The same for the softmaxes' exponential tables. None for any other
/// operation.
fn exponential_tables(model: &Model) -> (Vec<Option<u32>>, Vec<usize>) {
    let weights = |k: usize| match &model.ops[k] {
        Op::Softmax(op) => Some(&op.weights),
        _ => None,
    };
    let mut first: Vec<usize> = Vec::new();
    let of_op = (0..model.ops.len())
        .map(|k| {
            let own = weights(k)?;
            let known = first.iter().position(|&other| weights(other) == Some(own));
            Some(known.unwrap_or_else(|| {
                first.push(k);
                first.len() - 1
            }) as u32)
        })
        .collect();
    (of_op, first)
}

/// How many rows a softmax has in its softmax table.
fn softmax_rows(op: &SoftmaxOp) -> usize {
    op.runs() * op.keys.div_ceil(op.score_cols)
}

/// How many rows an embedding has in its entries tables: one for each entry.
/// The tables are its own, never shared, so they do not set the height that
/// shared tables may grow to. Zero for any other operation.
fn entries_rows(op: &Op) -> usize {
    match op {
        Op::Embedding(op) => op.vocab * op.channels,
        _ => 0,
    }
}

/// How many entries part `part` of an embedding's table holds.
fn entries_part_rows(op: &Op, part: u32) -> usize {
    let first = (part as usize) << ENTRIES_LOG_PART;
    entries_rows(op)
        .saturating_sub(first)
        .min(1 << ENTRIES_LOG_PART)
}

/// How many rows an operation has in its softmax table or its root table. Zero
/// for an operation that has neither.
fn helper_rows(op: &Op) -> usize {
    match op {
        Op::Softmax(op) => softmax_rows(op),
        Op::Norm(op) => op.positions,
        _ => 0,
    }
}

/// How many rows an operation has in the table of its multiplies, its add,
/// its pooling, its copies or its constants, and in its rescale or division table.
fn real_rows(op: &Op) -> (usize, usize) {
    match op {
        Op::Linear(op) => (
            match op.matmul {
                Matmul::Rows => op.wiring.n_rows(),
                Matmul::Check => op.groups * check_shape(op).rows_per_group(),
            },
            op.n_out,
        ),
        // An add that shifts has a row in a rescale table for each element.
        Op::Add(op) if op.is_scaled() => (op.n, op.n),
        Op::Add(op) => (op.n, 0),
        // So have a product and a rotary.
        Op::Product(op) => (op.n, op.n),
        Op::Rotary(op) => (op.n(), op.n()),
        // Its entries are in a table of its own: see `entries_rows`.
        Op::Embedding(op) => (op.n_out(), 0),
        Op::MaxPool(op) => (op.n_out, 0),
        Op::Dot(op) => (op.channels * dot_shape(op).rows_per_group(), op.n_out),
        Op::Softmax(op) => (op.terms() * op.shape().rows_per_group(), op.n_out()),
        Op::Norm(op) => (op.n(), 0),
        Op::Copy(_) | Op::Constant(_) => (op.n_out(), 0),
        // A checked layer's rows, and in its argmax table a row for each
        // output at each position.
        Op::Argmax(op) => (
            op.layer.groups * check_shape(&op.layer).rows_per_group(),
            op.layer.n_out,
        ),
    }
}

/// How much taller than the tallest table of any one operation a shared
/// table may be, as a power of two, where that pays.
///
/// Sharing is not free: several steps of the proof library cost in
/// proportion to the tallest table, whatever the total number of cells, so
/// one very tall table makes every proof slower and larger in memory.
/// Measured at milestone 9:
///
/// * with no table taller than an operation's own would be, the prover is
///   as fast as with a table for every operation, and a deep model's proof
///   is about 40% smaller;
/// * with one doubling, a deep model's proof is about 60% smaller for 10%
///   more memory, and a shallow model's is hardly smaller for 50% more;
/// * with no limit the proof is smaller again, by little, and the prover
///   about 70% slower.
pub const LOG_SHARING_HEADROOM: u32 = 1;

/// The most rows a table shared by several operations may have real rows
/// for: the tallest table any one of the model's operations would have on
/// its own, doubled `headroom` times.
fn shared_rows_cap(model: &Model, headroom: u32) -> usize {
    let tallest = model
        .ops
        .iter()
        .map(|op| {
            let (main, rescale) = real_rows(op);
            log_table_size(main.max(rescale).max(helper_rows(op)))
        })
        .max()
        .expect("a model has an operation");
    1usize << (tallest + headroom).min(MAX_LOG_TABLE_SIZE)
}

/// The tables a model needs, in the order they are committed.
///
/// Operations whose tables would have the same parameters share a table,
/// with their rows one after another in the order of the operations: a
/// matmul check table for layers of one shape, a dot check table for channel
/// dots of one shape, a rescale table for layers
/// of one shift and quotient width proved one way, an add table for adds,
/// a max pooling table for poolings with one size of window, a copy table
/// for joins and parts, a constant table for constants, and an
/// activation table for each different table of entries. A dense
/// layer proved by rows keeps a multiply table of its own.
///
/// A shared table is not allowed to grow without limit. An operation whose
/// rows would not fit starts another table with the same parameters, so a
/// deep model has several tables of a kind, each as full as the order of its
/// operations allows. The limit is the height of the tallest table any one
/// operation would have, or twice that where the taller tables have at most
/// three quarters of the columns: a deep model is given the taller tables
/// and a shallow one, which has little to share, is not.
pub fn table_specs(model: &Model) -> Vec<TableSpec> {
    let columns = |tables: &[TableSpec]| -> usize { crate::air::size(tables).columns.iter().sum() };
    let plain = table_specs_with(model, 0);
    let taller = table_specs_with(model, LOG_SHARING_HEADROOM);
    if 4 * columns(&taller) <= 3 * columns(&plain) {
        taller
    } else {
        plain
    }
}

/// [`table_specs`] for a given limit on shared tables: the tallest table of
/// one operation, doubled `headroom` times.
fn table_specs_with(model: &Model, headroom: u32) -> Vec<TableSpec> {
    let cap = shared_rows_cap(model, headroom);
    /// A table being filled: its parameters, its operations and its rows.
    struct Group<K> {
        key: K,
        ops: Vec<u32>,
        rows: usize,
    }
    // An operation joins the latest table with its parameters that has room.
    fn join<K: PartialEq>(groups: &mut Vec<Group<K>>, key: K, op: u32, rows: usize, cap: usize) {
        let fits = groups
            .iter_mut()
            .rev()
            .find(|group| group.key == key && group.rows + rows <= cap);
        match fits {
            Some(group) => {
                group.ops.push(op);
                group.rows += rows;
            }
            None => groups.push(Group {
                key,
                ops: vec![op],
                rows,
            }),
        }
    }
    let mut mac = Vec::new();
    let mut checks: Vec<Group<CheckShape>> = Vec::new();
    let mut dots: Vec<Group<CheckShape>> = Vec::new();
    let mut softmaxes: Vec<Group<(u32, bool)>> = Vec::new();
    let mut norms: Vec<Group<(u32, bool)>> = Vec::new();
    let mut roots: Vec<Group<bool>> = Vec::new();
    let mut divisions: Vec<Group<u32>> = Vec::new();
    let mut rescales: Vec<Group<(Matmul, u32, u32, u32)>> = Vec::new();
    let mut adds: Vec<Group<[u32; 2]>> = Vec::new();
    let mut scaled_adds: Vec<Group<[u32; 4]>> = Vec::new();
    let mut products: Vec<Group<()>> = Vec::new();
    let mut rotaries: Vec<Group<()>> = Vec::new();
    let mut embeddings: Vec<Group<()>> = Vec::new();
    let mut entries = Vec::new();
    let mut pools: Vec<Group<u32>> = Vec::new();
    let mut copies: Vec<Group<()>> = Vec::new();
    let mut constants: Vec<Group<()>> = Vec::new();
    let mut argmaxes = Vec::new();
    for (k, op) in model.ops.iter().enumerate() {
        let op_id = k as u32;
        let (main_rows, rescale_rows) = real_rows(op);
        match op {
            Op::Linear(op) => {
                match op.matmul {
                    Matmul::Rows => mac.push(TableSpec::Mac {
                        op: op_id,
                        input: model.inputs(k)[0] as u32,
                        log_size: log_table_size(main_rows),
                    }),
                    Matmul::Check => join(&mut checks, check_shape(op), op_id, main_rows, cap),
                }
                let key = (op.matmul, op.shift, op.bound.q_bits, op.bits);
                join(&mut rescales, key, op_id, rescale_rows, cap);
            }
            Op::Add(op) => match op.bound {
                // Its sums go to a rescale table over the bus, as a
                // multiply table's accumulators do.
                Some(bound) => {
                    let [shift_a, shift_b] = op.input_shifts;
                    let [bits_a, bits_b] = op.input_bits;
                    let key = [shift_a, shift_b, bits_a, bits_b];
                    join(&mut scaled_adds, key, op_id, main_rows, cap);
                    let key = (Matmul::Rows, op.shift, bound.q_bits, op.bits);
                    join(&mut rescales, key, op_id, rescale_rows, cap);
                }
                None => {
                    let key = [op.bits, op.distance_bits()];
                    join(&mut adds, key, op_id, main_rows, cap)
                }
            },
            // Its products go to a rescale table as a scaled add's sums do.
            Op::Product(op) => {
                join(&mut products, (), op_id, main_rows, cap);
                let key = (Matmul::Rows, op.shift, op.bound.q_bits, op.bits);
                join(&mut rescales, key, op_id, rescale_rows, cap);
            }
            Op::Embedding(_) => {
                join(&mut embeddings, (), op_id, main_rows, cap);
                let parts = entries_rows(op).div_ceil(1 << ENTRIES_LOG_PART);
                entries.extend((0..parts as u32).map(|part| TableSpec::Entries {
                    op: op_id,
                    part,
                    log_size: log_table_size(entries_part_rows(op, part)),
                }));
            }
            Op::Rotary(op) => {
                join(&mut rotaries, (), op_id, main_rows, cap);
                let key = (Matmul::Rows, op.shift, op.bound.q_bits, INT8_BITS);
                join(&mut rescales, key, op_id, rescale_rows, cap);
            }
            Op::MaxPool(op) => join(&mut pools, op.window as u32, op_id, main_rows, cap),
            Op::Dot(op) => {
                join(&mut dots, dot_shape(op), op_id, main_rows, cap);
                let key = (Matmul::Check, op.shift, op.bound.q_bits, INT8_BITS);
                join(&mut rescales, key, op_id, rescale_rows, cap);
            }
            Op::Softmax(op) => {
                let cols = op.score_cols as u32;
                join(
                    &mut softmaxes,
                    (cols, op.padded),
                    op_id,
                    softmax_rows(op),
                    cap,
                );
                join(&mut dots, op.shape(), op_id, main_rows, cap);
                let limbs = softmax_limbs(op.keys);
                join(&mut divisions, limbs, op_id, rescale_rows, cap);
            }
            Op::Norm(norm) => {
                let wide = norm.is_wide();
                join(&mut norms, (norm.bound.bits, wide), op_id, main_rows, cap);
                join(&mut roots, wide, op_id, helper_rows(op), cap);
            }
            Op::Copy(_) => join(&mut copies, (), op_id, main_rows, cap),
            Op::Constant(_) => join(&mut constants, (), op_id, main_rows, cap),
            // Its check table is in its own order of powers, which is part
            // of the shape: no other layer joins it. Its argmax table is
            // its own.
            Op::Argmax(op) => {
                join(&mut checks, check_shape(&op.layer), op_id, main_rows, cap);
                argmaxes.push(TableSpec::Argmax {
                    ops: vec![op_id],
                    log_size: log_table_size(rescale_rows),
                    d_bits: op.d_bits,
                });
            }
        }
    }

    let mut tables = vec![TableSpec::Input {
        log_size: log_table_size(model.n_in()),
    }];
    // A padded model's positions, for its padded softmaxes.
    if let Some(positions) = model.text_positions() {
        if softmaxes.iter().any(|group| group.key.1) {
            tables.push(TableSpec::Length {
                log_size: log_table_size(positions),
            });
        }
    }
    tables.extend(mac);
    tables.extend(checks.into_iter().map(|group| TableSpec::MatmulCheck {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        c_out: group.key.c_out as u32,
        positions: group.key.positions as u32,
        w_cols: group.key.w_cols as u32,
        x_cols: group.key.x_cols as u32,
        by_position: group.key.by_position,
    }));
    tables.extend(dots.into_iter().map(|group| TableSpec::DotCheck {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        a_positions: group.key.c_out as u32,
        b_positions: group.key.positions as u32,
        a_cols: group.key.w_cols as u32,
        b_cols: group.key.x_cols as u32,
    }));
    tables.extend(scaled_adds.into_iter().map(|group| TableSpec::ScaledAdd {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        shift_a: group.key[0],
        shift_b: group.key[1],
        bits_a: group.key[2],
        bits_b: group.key[3],
    }));
    tables.extend(products.into_iter().map(|group| TableSpec::Product {
        ops: group.ops,
        log_size: log_table_size(group.rows),
    }));
    tables.extend(rotaries.into_iter().map(|group| TableSpec::Rotary {
        ops: group.ops,
        log_size: log_table_size(group.rows),
    }));
    tables.extend(softmaxes.into_iter().map(|group| TableSpec::Softmax {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        cols: group.key.0,
        padded: group.key.1,
    }));
    tables.extend(rescales.into_iter().map(|group| {
        let (matmul, shift, q_bits, bits) = group.key;
        TableSpec::Rescale {
            ops: group.ops,
            log_size: log_table_size(group.rows),
            shift,
            q_bits,
            matmul,
            bits,
        }
    }));
    tables.extend(argmaxes);
    tables.extend(divisions.into_iter().map(|group| TableSpec::Division {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        limbs: group.key,
    }));
    tables.extend(norms.into_iter().map(|group| TableSpec::LayerNorm {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        bits: group.key.0,
        wide: group.key.1,
    }));
    tables.extend(roots.into_iter().map(|group| TableSpec::Root {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        wide: group.key,
    }));
    tables.extend(adds.into_iter().map(|group| TableSpec::Add {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        bits: group.key[0],
        distance_bits: group.key[1],
    }));
    tables.extend(pools.into_iter().map(|group| TableSpec::MaxPool {
        ops: group.ops,
        log_size: log_table_size(group.rows),
        window: group.key,
    }));
    tables.extend(copies.into_iter().map(|group| TableSpec::Copy {
        ops: group.ops,
        log_size: log_table_size(group.rows),
    }));
    tables.extend(constants.into_iter().map(|group| TableSpec::Constant {
        ops: group.ops,
        log_size: log_table_size(group.rows),
    }));
    tables.extend(embeddings.into_iter().map(|group| TableSpec::Embedding {
        ops: group.ops,
        log_size: log_table_size(group.rows),
    }));
    let (_, activation_first) = activation_tables(model);
    tables.extend(activation_first.iter().enumerate().map(|(id, &op)| {
        let activation = model.ops[op].activation();
        TableSpec::Activation {
            id: id as u32,
            bits: activation.expect("an operation with an activation").bits(),
        }
    }));
    let (_, exponential_first) = exponential_tables(model);
    tables.extend((0..exponential_first.len() as u32).map(|id| TableSpec::Exponential { id }));
    tables.extend(entries);
    tables.push(TableSpec::Range {});
    tables
}

/// One operation's run of rows in a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    op: usize,
    /// The table row of the block's first row.
    offset: usize,
    /// How many rows the operation's columns have. For the last operation
    /// of a table this takes in the table's padding rows, which are filled
    /// as that operation's padding.
    len: usize,
    /// How many of those rows are the operation's own.
    real: usize,
}

impl Block {
    fn rows(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.len
    }
}

/// Where every operation's rows are in a model's tables.
struct Layout {
    /// For each table, the blocks of its operations in row order. Empty for
    /// a table that belongs to no operation.
    blocks: Vec<Vec<Block>>,
    /// For each operation, its tables and its position in each.
    places: Vec<OpPlace>,
    /// For each operation, the number of its activation table, if it has one.
    activation: Vec<Option<u32>>,
    /// For each activation table, the first operation that uses it.
    activation_first: Vec<usize>,
    /// The same for the exponential tables of softmaxes.
    exponential: Vec<Option<u32>>,
    exponential_first: Vec<usize>,
}

impl Layout {
    fn new(model: &Model, tables: &[TableSpec]) -> Self {
        let places = op_places(tables).expect("a model's own table list is well formed");
        assert_eq!(places.len(), model.ops.len());
        let blocks = tables
            .iter()
            .map(|table| {
                let len = 1usize << table.log_size();
                let ops = table.ops();
                let mut offset = 0;
                ops.iter()
                    .enumerate()
                    .map(|(position, &op)| {
                        let held = &model.ops[op as usize];
                        let (main, rescale) = real_rows(held);
                        let real = match table {
                            TableSpec::Rescale { .. }
                            | TableSpec::Division { .. }
                            | TableSpec::Argmax { .. } => rescale,
                            TableSpec::Softmax { .. } | TableSpec::Root { .. } => helper_rows(held),
                            TableSpec::Entries { part, .. } => entries_part_rows(held, *part),
                            _ => main,
                        };
                        let block = Block {
                            op: op as usize,
                            offset,
                            len: if position + 1 == ops.len() {
                                len - offset
                            } else {
                                real
                            },
                            real,
                        };
                        offset += real;
                        assert!(offset <= len, "the table holds its operations");
                        block
                    })
                    .collect()
            })
            .collect();
        let (activation, activation_first) = activation_tables(model);
        let (exponential, exponential_first) = exponential_tables(model);
        Self {
            blocks,
            places,
            activation,
            activation_first,
            exponential,
            exponential_first,
        }
    }

    /// An operation's block in the table of its multiplies, its add, its
    /// pooling, its copies or its constants.
    fn main(&self, op: usize) -> Block {
        let (table, position) = self.places[op].main;
        self.blocks[table][position]
    }

    /// A softmax's block in its softmax table, or a layer normalization's in
    /// its root table.
    fn helper(&self, op: usize) -> Block {
        let (table, position) = self.places[op]
            .helper
            .expect("an operation with a helper table");
        self.blocks[table][position]
    }

    /// The block of an operation that has one in its rescale or division
    /// table, or of an argmax in its argmax table.
    fn rescale(&self, op: usize) -> Block {
        let (table, position) = self.places[op].rescale.expect("a layer with a rescale");
        self.blocks[table][position]
    }
}

/// A model this prover can lay out. A convolution has no table with a row
/// per multiply.
fn check_provable(model: &Model) -> Result<(), String> {
    for op in &model.ops {
        if let Op::Linear(op) = op {
            if op.conv.is_some() && op.matmul != Matmul::Check {
                return Err(format!(
                    "operation {:?}: a convolution is proved with the matmul check only",
                    op.name
                ));
            }
        }
    }
    Ok(())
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

// ---------------------------------------------------------------------------
// Preprocessed columns
// ---------------------------------------------------------------------------

/// The preprocessed columns of one table, in row order, by name.
struct TablePre {
    names: Vec<String>,
    columns: Vec<Vec<M31>>,
}

impl TablePre {
    /// Puts named columns in the order the table's spec lists them. Every
    /// column the spec names must be given, and no other.
    fn new(spec: &TableSpec, mut given: Vec<(String, Vec<M31>)>) -> Self {
        let names = spec.preprocessed_names();
        let len = 1usize << spec.log_size();
        let columns = names
            .iter()
            .map(|name| {
                let at = given
                    .iter()
                    .position(|(given_name, _)| given_name == name)
                    .unwrap_or_else(|| panic!("no column {name:?} was built for {spec:?}"));
                let (_, column) = given.swap_remove(at);
                assert_eq!(column.len(), len, "column {name:?} of {spec:?}");
                column
            })
            .collect();
        assert!(
            given.is_empty(),
            "columns {spec:?} does not have were built"
        );
        Self { names, columns }
    }

    fn col(&self, name: &str) -> &Vec<M31> {
        let at = self
            .names
            .iter()
            .position(|known| known == name)
            .unwrap_or_else(|| panic!("no preprocessed column {name:?}"));
        &self.columns[at]
    }
}

fn named(name: &str, column: Vec<M31>) -> (String, Vec<M31>) {
    (name.to_string(), column)
}

fn mac_columns(op: &LinearOp, len: usize) -> Vec<(String, Vec<M31>)> {
    let (mut w, mut init, mut keep, mut is_last) = (zeros(len), zeros(len), zeros(len), zeros(len));
    let (mut out_idx, mut in_idx, mut is_real) = (zeros(len), zeros(len), zeros(len));
    let rows = op.wiring.n_rows();
    let mut group = 0usize;
    for row in 0..rows {
        let reset = op.wiring.reset[row];
        if reset && row > 0 {
            group += 1;
        }
        let last = row + 1 == rows || op.wiring.reset[row + 1];
        w[row] = felt(op.weight[op.wiring.weight_index[row] as usize] as i64);
        init[row] = if reset {
            felt(op.bias[group] as i64)
        } else {
            M31::zero()
        };
        keep[row] = m31(!reset as u32);
        is_last[row] = m31(last as u32);
        out_idx[row] = M31::from(group);
        in_idx[row] = M31::from(op.wiring.input_index[row] as usize);
        is_real[row] = m31(1);
    }
    // Rows past `rows` stay zero: padding.
    vec![
        named("w", w),
        named("init", init),
        named("keep", keep),
        named("is_last", is_last),
        named("out_idx", out_idx),
        named("in_idx", in_idx),
        named("is_real", is_real),
    ]
}

/// One weight column of a matmul check table. Group `k` of the table is
/// column `k` of the weight matrix, on rows `k * rows_per_group ..`, with
/// the weights of the rows of that column's own block. See [`CheckShape`]
/// for where the weights and the input elements sit in a group.
fn check_weight_column(op: &LinearOp, shape: &CheckShape, len: usize, t: usize) -> Vec<M31> {
    let rows = shape.rows_per_group();
    let mut column = zeros(len);
    for k in 0..op.groups {
        for c in 0..rows {
            if let Some(o) = shape.output_of_slot(c * shape.w_cols + t) {
                column[k * rows + c] = felt(op.group_weight(k, o) as i64);
            }
        }
    }
    column
}

/// The wiring of one value column of a matmul check table: the input
/// element each row reads, and whether it reads one at all.
fn check_read_columns(
    op: &LinearOp,
    shape: &CheckShape,
    len: usize,
    t: usize,
) -> (Vec<M31>, Vec<M31>) {
    let rows = shape.rows_per_group();
    let (mut index, mut real) = (zeros(len), zeros(len));
    for k in 0..op.groups {
        for c in 0..rows {
            let read = shape
                .position_of_slot(c * shape.x_cols + t)
                .and_then(|p| op.read_at(k, p));
            if let Some(input) = read {
                index[k * rows + c] = M31::from(input);
                real[k * rows + c] = m31(1);
            }
        }
    }
    (index, real)
}

/// The two columns that mark where each of `groups` groups of rows continues
/// and where it ends.
fn check_flag_columns(groups: usize, shape: &CheckShape, len: usize) -> (Vec<M31>, Vec<M31>) {
    let rows = shape.rows_per_group();
    let (mut keep, mut last) = (zeros(len), zeros(len));
    for k in 0..groups {
        for c in 0..rows {
            keep[k * rows + c] = m31((c > 0) as u32);
            last[k * rows + c] = m31((c + 1 == rows) as u32);
        }
    }
    (keep, last)
}

/// The column that marks where each group of a convolution, or of a channel
/// dot, begins, but the first: the first row of the first of its `window`
/// columns of the weight matrix. All zero for an operation with one group.
fn check_next_column(
    conv_groups: usize,
    window: usize,
    shape: &CheckShape,
    len: usize,
) -> Vec<M31> {
    let mut next = zeros(len);
    for group in 1..conv_groups {
        next[group * window * shape.rows_per_group()] = m31(1);
    }
    next
}

/// For one side of a dot check: the elements its rows hold. Term `k` of the
/// operation is on rows `k * rows_per_group ..`, and its positions are in the
/// slots a matmul check table has its weights or its values in.
struct DotReads<'a, T> {
    op: &'a T,
    side: Side,
    positions: usize,
    cols: usize,
    rows: usize,
}

impl<'a, T: DotChecked> DotReads<'a, T> {
    fn new(op: &'a T, side: Side) -> Self {
        let shape = op.shape();
        let (positions, cols) = match side {
            Side::A => (shape.c_out, shape.w_cols),
            Side::B => (shape.positions, shape.x_cols),
        };
        Self {
            op,
            side,
            positions,
            cols,
            rows: shape.rows_per_group(),
        }
    }

    /// `(row, element)` for every row on which value column `t` reads one.
    fn column(&self, t: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let spare = self.rows * self.cols - self.positions;
        (0..self.op.terms()).flat_map(move |k| {
            (0..self.rows).filter_map(move |c| {
                let position = (c * self.cols + t).checked_sub(spare)?;
                if !self.op.reads(self.side, k, position) {
                    return None;
                }
                let element = self.op.element(self.side, k, position);
                Some((k * self.rows + c, element))
            })
        })
    }

    /// The side's cells, from the tensor it reads. A cell that reads nothing
    /// is left at zero; the constraints ignore it.
    fn cells(&self, tensor: &[i64], len: usize) -> Vec<Vec<M31>> {
        (0..self.cols)
            .map(|t| {
                let mut column = zeros(len);
                for (row, element) in self.column(t) {
                    column[row] = felt(tensor[element]);
                }
                column
            })
            .collect()
    }
}

/// A dot check table's columns for one operation, but for the bus ids.
fn dot_check_columns<T: DotChecked>(
    op: &T,
    real_rows: usize,
    len: usize,
) -> Vec<(String, Vec<M31>)> {
    let mut columns = Vec::new();
    for side in [Side::A, Side::B] {
        let reads = DotReads::new(op, side);
        for t in 0..reads.cols {
            let (mut index, mut real) = (zeros(len), zeros(len));
            for (row, element) in reads.column(t) {
                index[row] = M31::from(element);
                real[row] = m31(1);
            }
            columns.push((side.index_column(t as u32), index));
            columns.push((side.real_column(t as u32), real));
        }
    }
    let shape = op.shape();
    let (keep, last) = check_flag_columns(op.terms(), &shape, len);
    let next = check_next_column(op.groups(), op.terms() / op.groups(), &shape, len);
    columns.extend([
        named("keep", keep),
        named("last", last),
        named("start", flag_column(0, len)),
        named("next", next),
        named("end", flag_column(real_rows - 1, len)),
    ]);
    columns
}

/// A rescale table's columns for an add that shifts its inputs: the ones
/// of a layer whose accumulators come over the bus.
fn add_rescale_columns(n: usize, len: usize, read_counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    vec![
        named("out_idx", padded((0..n).map(M31::from), len)),
        named(
            "read_count",
            padded(read_counts.iter().map(|&c| m31(c)), len),
        ),
        named("is_real", padded((0..n).map(|_| m31(1)), len)),
    ]
}

fn rescale_columns(op: &LinearOp, len: usize, read_counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    let n = op.n_out;
    let mut columns = vec![
        named("out_idx", padded((0..n).map(M31::from), len)),
        named(
            "read_count",
            padded(read_counts.iter().map(|&c| m31(c)), len),
        ),
    ];
    match op.matmul {
        Matmul::Rows => columns.push(named("is_real", padded((0..n).map(|_| m31(1)), len))),
        Matmul::Check => columns.extend(check_sum_columns(n, len, |j| op.bias_of(j))),
    }
    columns
}

/// An argmax table's columns, but for the bus id of what it writes. Row
/// `p * choices + o` is output `o` at position `p`.
fn argmax_columns(op: &ArgmaxOp, len: usize) -> Vec<(String, Vec<M31>)> {
    let (choices, positions) = (op.choices(), op.positions());
    let n = choices * positions;
    let of_row = |value: &dyn Fn(usize, usize) -> M31| -> Vec<M31> {
        padded((0..n).map(|j| value(j / choices, j % choices)), len)
    };
    let mut columns = vec![
        named("id", of_row(&|_, o| M31::from(o))),
        named("first", of_row(&|_, o| m31((o == 0) as u32))),
        named("last", of_row(&|_, o| m31((o + 1 == choices) as u32))),
        named("position", of_row(&|p, _| M31::from(p))),
    ];
    // The running sum of the matmul check, over the rows in their order.
    columns.extend(check_sum_columns(n, len, |j| op.layer.bias[j % choices]));
    columns
}

/// The columns a rescale table's running sum needs, for `n` outputs.
fn check_sum_columns(n: usize, len: usize, bias: impl Fn(usize) -> i32) -> [(String, Vec<M31>); 3] {
    [
        named("bias", padded((0..n).map(|j| felt(bias(j) as i64)), len)),
        // 1 on every real row but the first.
        named("step", padded((0..n).map(|j| m31((j > 0) as u32)), len)),
        // 1 on the last real row.
        named(
            "is_end",
            padded((0..n).map(|j| m31((j + 1 == n) as u32)), len),
        ),
    ]
}

/// A rescale table's columns for a channel dot: those of a checked layer
/// with no bias.
fn dot_rescale_columns(n: usize, len: usize, read_counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    let mut columns = vec![
        named("out_idx", padded((0..n).map(M31::from), len)),
        named(
            "read_count",
            padded(read_counts.iter().map(|&c| m31(c)), len),
        ),
    ];
    columns.extend(check_sum_columns(n, len, |_| 0));
    columns
}

/// A softmax table's columns for one operation, but for the bus ids. Row of
/// scores `run` is on rows `run * rows_per_run ..`, its scores in order and
/// any spare cells last.
fn softmax_columns(op: &SoftmaxOp, len: usize) -> Vec<(String, Vec<M31>)> {
    let rows = op.keys.div_ceil(op.score_cols);
    let (mut idx, mut keep, mut uses, mut run_number) =
        (zeros(len), zeros(len), zeros(len), zeros(len));
    let mut real = vec![zeros(len); op.score_cols];
    // A padded table's: the key of a row's first cell, and where a cell's
    // key is its query's own.
    let mut first_key = zeros(len);
    let mut own = vec![zeros(len); op.score_cols];
    for run in 0..op.runs() {
        for c in 0..rows {
            let row = run * rows + c;
            idx[row] = M31::from(run * op.keys + c * op.score_cols);
            keep[row] = m31((c > 0) as u32);
            run_number[row] = M31::from(run);
            if c + 1 == rows {
                uses[row] = M31::from(op.group_channels());
            }
            // A cell holds a score if the run has one there and the mask
            // keeps it.
            first_key[row] = M31::from(c * op.score_cols);
            for (t, column) in real.iter_mut().enumerate() {
                let key = c * op.score_cols + t;
                let query = run % op.queries;
                let kept = key < op.keys && op.keeps(query, key);
                column[row] = m31(kept as u32);
                own[t][row] = m31((kept && key == query) as u32);
            }
        }
    }
    let mut columns = vec![
        named("idx", idx),
        named("keep", keep),
        named("uses", uses),
        named("run", run_number),
    ];
    columns.extend(
        real.into_iter()
            .enumerate()
            .map(|(t, column)| (real_column_name(t as u32), column)),
    );
    if op.padded {
        columns.push(named("key", first_key));
        columns.extend(
            own.into_iter()
                .enumerate()
                .map(|(t, column)| (own_column_name(t as u32), column)),
        );
    }
    columns
}

/// A layer norm table's columns for one operation, but for the bus ids.
/// Position `p` is on rows `p * channels ..`, its channels in order.
fn layer_norm_columns(op: &NormOp, len: usize, counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    let n = op.channels;
    // A column of a value for each position and channel.
    let each = |of: &dyn Fn(usize, usize) -> i64| -> Vec<M31> {
        let rows = (0..op.n()).map(|row| felt(of(row / n, row % n)));
        padded(rows, len)
    };
    let element = |position: usize, k: usize| k * op.positions + position;
    let scale = |k: usize| op.scale[k] as i64;
    let slope: Vec<M31> = (0..n)
        .map(|k| M31::from(n) * felt(scale(k)) * felt(op.gain[k] as i64))
        .collect();
    vec![
        named("idx", each(&|p, k| element(p, k) as i64)),
        named("is_real", each(&|_, _| 1)),
        named("read_count", each(&|p, k| counts[element(p, k)] as i64)),
        named("keep", each(&|_, k| (k > 0) as i64)),
        named("last", each(&|_, k| (k + 1 == n) as i64)),
        named("run", each(&|p, _| p as i64)),
        named("scale", each(&|_, k| scale(k))),
        named("scale_squared", each(&|_, k| scale(k) * scale(k))),
        named("slope", padded((0..op.n()).map(|row| slope[row % n]), len)),
        named("gain", each(&|_, k| op.gain[k] as i64)),
    ]
}

/// A root table's columns for one operation, but for the bus id.
fn root_columns(op: &NormOp, len: usize) -> Vec<(String, Vec<M31>)> {
    let each = |of: &dyn Fn(usize) -> usize| -> Vec<M31> {
        padded((0..op.positions).map(|p| M31::from(of(p))), len)
    };
    vec![
        named("run", each(&|p| p)),
        named("is_real", each(&|_| 1)),
        named("channels", each(&|_| op.channels)),
        named("channels_low", each(&|_| op.channels % 256)),
        named("power", each(&|_| 1 << op.shift)),
    ]
}

/// A division table's columns for one operation, but for the bus ids.
fn division_columns(op: &SoftmaxOp, len: usize, counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    let n = op.n_out();
    // A checked rescale table's, less the bias: there is none.
    let mut columns = dot_rescale_columns(n, len, counts);
    columns.retain(|(name, _)| name != "bias");
    columns.push(named("is_real", padded((0..n).map(|_| m31(1)), len)));
    let runs = (0..n).map(|out| M31::from(op.run_of(out)));
    columns.push(named("run", padded(runs, len)));
    columns
}

/// The Input table's columns, and some of an add table's and of a max
/// pooling table's: one row per element.
fn element_columns(n: usize, len: usize, read_counts: &[u32]) -> Vec<(String, Vec<M31>)> {
    vec![
        named("idx", padded((0..n).map(M31::from), len)),
        named("is_real", padded((0..n).map(|_| m31(1)), len)),
        named(
            "read_count",
            padded(read_counts.iter().map(|&c| m31(c)), len),
        ),
    ]
}

/// A column that is the same on every row.
fn constant_column(value: u32, len: usize) -> Vec<M31> {
    vec![m31(value); len]
}

/// A column that is 1 on one row and 0 elsewhere.
fn flag_column(row: usize, len: usize) -> Vec<M31> {
    let mut column = zeros(len);
    column[row] = m31(1);
    column
}

/// A piece of one table's preprocessed columns that is built on its own:
/// some of the columns of one operation's rows. A matmul check table is by
/// far the largest, so an operation's rows of it are built a column at a
/// time; any other table's are built whole.
#[derive(Clone, Copy)]
enum PrePiece {
    Whole,
    CheckWeight(usize),
    CheckRead(usize),
    CheckFlags,
    CheckLink,
}

/// The preprocessed columns of every table, in table order.
struct Preprocessed {
    tables: Vec<TablePre>,
}

impl Preprocessed {
    fn new(model: &Model, tables: &[TableSpec], layout: &Layout, threads: usize) -> Self {
        // (table, the operation's block if the table has operations, piece)
        let mut pieces: Vec<(usize, Option<Block>, PrePiece)> = Vec::new();
        for (i, spec) in tables.iter().enumerate() {
            if layout.blocks[i].is_empty() {
                pieces.push((i, None, PrePiece::Whole));
            }
            for &block in &layout.blocks[i] {
                match spec.check_shape() {
                    Some(shape) => {
                        let block = Some(block);
                        pieces.extend(
                            (0..shape.w_cols).map(|t| (i, block, PrePiece::CheckWeight(t))),
                        );
                        pieces
                            .extend((0..shape.x_cols).map(|t| (i, block, PrePiece::CheckRead(t))));
                        if !shape.single_row() {
                            pieces.push((i, block, PrePiece::CheckFlags));
                        }
                        pieces.push((i, block, PrePiece::CheckLink));
                    }
                    None => pieces.push((i, Some(block), PrePiece::Whole)),
                }
            }
        }
        let cells = |j: usize| {
            let (i, block, piece) = pieces[j];
            let columns = match piece {
                PrePiece::Whole => tables[i].preprocessed_names().len(),
                PrePiece::CheckWeight(_) => 1,
                PrePiece::CheckRead(_) | PrePiece::CheckFlags => 2,
                PrePiece::CheckLink => 5,
            };
            let rows = block.map_or(1usize << tables[i].log_size(), |block| block.len);
            (columns * rows) as u64
        };
        let tensor_id = |tensor: usize| bus::tensor(tensor as u32);
        let built = in_order(pieces.len(), threads, cells, |j| {
            let (i, block, piece) = pieces[j];
            let spec = &tables[i];
            let Some(block) = block else {
                // A table that belongs to no operation.
                return match *spec {
                    // How often each element of a tensor is read is fixed by
                    // the operations that read it.
                    TableSpec::Input { log_size } => {
                        element_columns(model.n_in(), 1 << log_size, &model.read_counts(0))
                    }
                    // A position's bit is read once for each padded cell
                    // whose key it is.
                    TableSpec::Length { log_size } => {
                        let n = model
                            .text_positions()
                            .expect("a padded model has positions");
                        let len = 1 << log_size;
                        let reads = model.length_reads();
                        vec![
                            named("position", padded((0..n).map(M31::from), len)),
                            named("is_real", padded((0..n).map(|_| m31(1)), len)),
                            named("reads", padded(reads.iter().map(|&c| m31(c)), len)),
                        ]
                    }
                    TableSpec::Activation { id, .. } => {
                        let first = &model.ops[layout.activation_first[id as usize]];
                        let activation =
                            first.activation().expect("an operation with an activation");
                        let (x, y) = activation
                            .entries()
                            .map(|(x, y)| (felt(x), felt(y)))
                            .unzip();
                        vec![named("x", x), named("y", y)]
                    }
                    TableSpec::Exponential { id } => {
                        let first = &model.ops[layout.exponential_first[id as usize]];
                        let Op::Softmax(softmax) = first else {
                            unreachable!("only a softmax has an exponential table")
                        };
                        let weights = softmax.weights.iter().map(|&w| m31(w as u32)).collect();
                        vec![
                            named("distance", (0..SOFTMAX_WEIGHTS as u32).map(m31).collect()),
                            named("weight", weights),
                        ]
                    }
                    TableSpec::Range {} => {
                        vec![named(
                            "value",
                            (0..BYTE_TABLE_ROWS as u32).map(m31).collect(),
                        )]
                    }
                    _ => unreachable!("a table of operations has a block for each"),
                };
            };
            let (k, len) = (block.op, block.len);
            let inputs = model.inputs(k);
            let output = tensor_id(k + 1);
            // Read only for an operation that has one.
            let act = layout.activation[k].map_or(0, bus::activation);
            match (spec, piece) {
                (TableSpec::MatmulCheck { .. }, piece) => {
                    let linear = model.ops[k]
                        .checked_layer()
                        .expect("a matmul check table holds checked layers");
                    let shape = check_shape(linear);
                    match piece {
                        PrePiece::CheckWeight(t) => vec![(
                            weight_column_name(t as u32),
                            check_weight_column(linear, &shape, len, t),
                        )],
                        PrePiece::CheckRead(t) => {
                            let (index, real) = check_read_columns(linear, &shape, len, t);
                            vec![
                                (index_column_name(t as u32), index),
                                (real_column_name(t as u32), real),
                            ]
                        }
                        PrePiece::CheckFlags => {
                            let (keep, last) = check_flag_columns(linear.groups, &shape, len);
                            vec![named("keep", keep), named("last", last)]
                        }
                        // The tensor the layer reads, where its running sum
                        // starts and ends, and the key its sum goes under.
                        PrePiece::CheckLink => vec![
                            named("src", constant_column(tensor_id(inputs[0]), len)),
                            named("start", flag_column(0, len)),
                            named(
                                "next",
                                check_next_column(linear.conv_groups, linear.window(), &shape, len),
                            ),
                            named("end", flag_column(block.real - 1, len)),
                            named("key", constant_column(output, len)),
                        ],
                        PrePiece::Whole => unreachable!("a check table is built in pieces"),
                    }
                }
                (TableSpec::DotCheck { .. }, _) => {
                    // The bus ids of the two sides: two tensors, or a
                    // softmax's values and its own weights.
                    let (mut columns, a, b) = match &model.ops[k] {
                        Op::Dot(dot) => (
                            dot_check_columns(dot, block.real, len),
                            tensor_id(inputs[0]),
                            tensor_id(inputs[1]),
                        ),
                        Op::Softmax(softmax) => (
                            dot_check_columns(softmax, block.real, len),
                            tensor_id(inputs[1]),
                            bus::weight(k as u32),
                        ),
                        _ => unreachable!("a dot check table holds channel dots and softmaxes"),
                    };
                    columns.extend([
                        named("a_tensor", constant_column(a, len)),
                        named("b_tensor", constant_column(b, len)),
                        named("key", constant_column(output, len)),
                    ]);
                    columns
                }
                (TableSpec::LayerNorm { .. } | TableSpec::Root { .. }, _) => {
                    let Op::Norm(norm) = &model.ops[k] else {
                        unreachable!("a layer norm or root table holds layer normalizations")
                    };
                    let mut columns = match spec {
                        TableSpec::Root { wide: true, .. } => wide_norm::root_columns(norm, len),
                        TableSpec::LayerNorm { wide: true, .. } => {
                            let mut columns =
                                wide_norm::columns(norm, len, &model.read_counts(k + 1));
                            columns.extend([
                                named("src", constant_column(tensor_id(inputs[0]), len)),
                                named("tensor", constant_column(output, len)),
                                named("act", constant_column(act, len)),
                            ]);
                            columns
                        }
                        TableSpec::Root { .. } => root_columns(norm, len),
                        _ => {
                            let mut columns =
                                layer_norm_columns(norm, len, &model.read_counts(k + 1));
                            columns.extend([
                                named("src", constant_column(tensor_id(inputs[0]), len)),
                                named("tensor", constant_column(output, len)),
                                named("act", constant_column(act, len)),
                            ]);
                            columns
                        }
                    };
                    let root_bus = bus::root(k as u32);
                    columns.push(named("root_bus", constant_column(root_bus, len)));
                    if norm.is_wide() {
                        let shift_bus = bus::position_shift(k as u32);
                        columns.push(named("shift_bus", constant_column(shift_bus, len)));
                    }
                    columns
                }
                (TableSpec::Softmax { .. } | TableSpec::Division { .. }, _) => {
                    let Op::Softmax(softmax) = &model.ops[k] else {
                        unreachable!("a softmax or division table holds softmaxes")
                    };
                    let total = named("total_bus", constant_column(bus::total(k as u32), len));
                    if matches!(spec, TableSpec::Division { .. }) {
                        let mut columns = division_columns(softmax, len, &model.read_counts(k + 1));
                        columns.extend([
                            named("tensor", constant_column(output, len)),
                            named("act", constant_column(act, len)),
                            total,
                        ]);
                        return columns;
                    }
                    let table = layout.exponential[k].expect("a softmax has an exponential table");
                    let mut columns = softmax_columns(softmax, len);
                    columns.extend([
                        named("src", constant_column(tensor_id(inputs[0]), len)),
                        named("weight_bus", constant_column(bus::weight(k as u32), len)),
                        total,
                        named("exponential", constant_column(bus::exponential(table), len)),
                    ]);
                    columns
                }
                (TableSpec::Mac { .. }, _) => mac_columns(model.ops[k].linear(), len),
                (TableSpec::Rescale { matmul, .. }, _) => {
                    let counts = model.read_counts(k + 1);
                    let mut columns = match &model.ops[k] {
                        Op::Linear(linear) => rescale_columns(linear, len, &counts),
                        Op::Add(add) => add_rescale_columns(add.n, len, &counts),
                        Op::Product(product) => add_rescale_columns(product.n, len, &counts),
                        Op::Rotary(rotary) => add_rescale_columns(rotary.n(), len, &counts),
                        Op::Dot(dot) => dot_rescale_columns(dot.n_out, len, &counts),
                        _ => unreachable!("an operation with no rescale"),
                    };
                    columns.push(named("tensor", constant_column(output, len)));
                    columns.push(named("act", constant_column(act, len)));
                    if *matmul == Matmul::Rows {
                        let acc_bus = bus::accumulator(k as u32);
                        columns.push(named("acc_bus", constant_column(acc_bus, len)));
                    }
                    columns
                }
                (TableSpec::Argmax { .. }, _) => {
                    let Op::Argmax(argmax) = &model.ops[k] else {
                        unreachable!("an argmax table holds an argmax")
                    };
                    let mut columns = argmax_columns(argmax, len);
                    columns.push(named("tensor", constant_column(output, len)));
                    columns
                }
                (TableSpec::Add { .. }, _) => {
                    let mut columns =
                        element_columns(model.ops[k].n_out(), len, &model.read_counts(k + 1));
                    columns.extend([
                        named("a_tensor", constant_column(tensor_id(inputs[0]), len)),
                        named("b_tensor", constant_column(tensor_id(inputs[1]), len)),
                        named("tensor", constant_column(output, len)),
                        named("act", constant_column(act, len)),
                    ]);
                    columns
                }
                (TableSpec::ScaledAdd { .. } | TableSpec::Product { .. }, _) => {
                    let n = model.ops[k].n_out();
                    vec![
                        named("idx", padded((0..n).map(M31::from), len)),
                        named("is_real", padded((0..n).map(|_| m31(1)), len)),
                        named("a_tensor", constant_column(tensor_id(inputs[0]), len)),
                        named("b_tensor", constant_column(tensor_id(inputs[1]), len)),
                        named("acc_bus", constant_column(bus::accumulator(k as u32), len)),
                    ]
                }
                (TableSpec::Embedding { .. }, _) => {
                    let Op::Embedding(embedding) = &model.ops[k] else {
                        unreachable!("an embedding table holds embeddings")
                    };
                    let (n, tokens) = (embedding.n_out(), embedding.tokens);
                    let mut columns = element_columns(n, len, &model.read_counts(k + 1));
                    columns.extend([
                        named(
                            "token",
                            padded((0..n).map(|at| M31::from(at % tokens)), len),
                        ),
                        named(
                            "base",
                            padded(
                                (0..n).map(|at| M31::from(embedding.key(0, at / tokens))),
                                len,
                            ),
                        ),
                        named("src", constant_column(tensor_id(inputs[0]), len)),
                        named("tensor", constant_column(output, len)),
                        named("entry_bus", constant_column(bus::entry(k as u32), len)),
                    ]);
                    columns
                }
                (&TableSpec::Entries { part, .. }, _) => {
                    let Op::Embedding(embedding) = &model.ops[k] else {
                        unreachable!("an entries table is an embedding's")
                    };
                    let first = (part as usize) << ENTRIES_LOG_PART;
                    let keys = first..first + entries_part_rows(&model.ops[k], part);
                    vec![
                        named("key", padded(keys.clone().map(M31::from), len)),
                        named(
                            "value",
                            padded(
                                keys.clone().map(|key| felt(embedding.entry(key) as i64)),
                                len,
                            ),
                        ),
                        named("is_real", padded(keys.map(|_| m31(1)), len)),
                    ]
                }
                (TableSpec::Rotary { .. }, _) => {
                    let Op::Rotary(rotary) = &model.ops[k] else {
                        unreachable!("a rotary table holds rotaries")
                    };
                    let n = rotary.n();
                    let integers = |of: &[i32]| padded(of.iter().map(|&v| felt(v as i64)), len);
                    vec![
                        named("idx", padded((0..n).map(M31::from), len)),
                        named("is_real", padded((0..n).map(|_| m31(1)), len)),
                        named(
                            "partner",
                            padded((0..n).map(|at| M31::from(rotary.partner(at))), len),
                        ),
                        named("src", constant_column(tensor_id(inputs[0]), len)),
                        named("cos", integers(&rotary.cos)),
                        named("sin", integers(&rotary.sin)),
                        named("acc_bus", constant_column(bus::accumulator(k as u32), len)),
                    ]
                }
                (TableSpec::MaxPool { .. }, _) => {
                    let Op::MaxPool(pool) = &model.ops[k] else {
                        unreachable!("a max pooling table holds max poolings")
                    };
                    let mut columns = element_columns(pool.n_out, len, &model.read_counts(k + 1));
                    columns.extend([
                        named("src", constant_column(tensor_id(inputs[0]), len)),
                        named("tensor", constant_column(output, len)),
                        named("act", constant_column(act, len)),
                    ]);
                    // For each element of the window: the input element it
                    // reads, where it reads one.
                    for t in 0..pool.window {
                        let read = |j: usize| pool.read_at(j, t);
                        columns.push((
                            index_column_name(t as u32),
                            padded(
                                (0..pool.n_out).map(|j| M31::from(read(j).unwrap_or(0))),
                                len,
                            ),
                        ));
                        columns.push((
                            real_column_name(t as u32),
                            padded((0..pool.n_out).map(|j| m31(read(j).is_some() as u32)), len),
                        ));
                    }
                    columns
                }
                (TableSpec::Copy { .. }, _) => {
                    let Op::Copy(copy) = &model.ops[k] else {
                        unreachable!("a copy table holds copies")
                    };
                    let sources = || copy.sources.iter();
                    let mut columns =
                        element_columns(sources().len(), len, &model.read_counts(k + 1));
                    columns.extend([
                        named(
                            "src",
                            padded(sources().map(|&(i, _)| m31(tensor_id(inputs[i]))), len),
                        ),
                        named(
                            "src_idx",
                            padded(sources().map(|&(_, at)| M31::from(at)), len),
                        ),
                        named("tensor", constant_column(output, len)),
                    ]);
                    columns
                }
                (TableSpec::Constant { .. }, _) => {
                    let Op::Constant(constant) = &model.ops[k] else {
                        unreachable!("a constant table holds constants")
                    };
                    let values = &constant.values;
                    let counts = model.read_counts(k + 1);
                    vec![
                        named("idx", padded((0..values.len()).map(M31::from), len)),
                        named("read_count", padded(counts.iter().map(|&c| m31(c)), len)),
                        named("tensor", constant_column(output, len)),
                        named("value", padded(values.iter().map(|&v| felt(v as i64)), len)),
                    ]
                }
                _ => unreachable!("a table with no operations has no block"),
            }
        });

        // An operation's pieces are the columns of its own rows. A table's
        // columns are its operations' one after another.
        let mut parts: Vec<Vec<(String, Vec<Vec<M31>>)>> =
            tables.iter().map(|_| Vec::new()).collect();
        for (&(i, _, _), piece) in pieces.iter().zip(built) {
            for (name, column) in piece {
                match parts[i].iter_mut().find(|(known, _)| *known == name) {
                    Some((_, blocks)) => blocks.push(column),
                    None => parts[i].push((name, vec![column])),
                }
            }
        }
        Self {
            tables: tables
                .iter()
                .zip(parts)
                .map(|(spec, parts)| {
                    let columns = parts
                        .into_iter()
                        .map(|(name, mut blocks)| match blocks.len() {
                            1 => (name, blocks.pop().expect("one block")),
                            _ => (name, blocks.concat()),
                        })
                        .collect();
                    TablePre::new(spec, columns)
                })
                .collect(),
        }
    }

    /// In the order of [`crate::air::preprocessed_ids`].
    fn evaluations(&self, threads: usize) -> Vec<Evaluation> {
        let columns: Vec<&Vec<M31>> = self.tables.iter().flat_map(|t| &t.columns).collect();
        in_order(
            columns.len(),
            threads,
            |i| columns[i].len() as u64,
            |i| evaluation(column(columns[i])),
        )
    }
}

// ---------------------------------------------------------------------------
// Witness columns
// ---------------------------------------------------------------------------

/// The witness columns of a rescale table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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

/// The witness columns of an argmax table, in row order: a position's
/// outputs together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArgmaxTrace {
    pub acc: Vec<M31>,
    /// The position's largest accumulator, on every row of it.
    pub m: Vec<M31>,
    /// 1 on the row picked.
    pub s: Vec<M31>,
    /// The rows picked so far in the position.
    pub c: Vec<M31>,
    /// The index of the row picked, so far in the position.
    pub k: Vec<M31>,
    /// Limbs of `m - acc - (1 - c)`.
    pub d_limbs: Vec<Vec<M31>>,
}

/// The witness columns of an add table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AddTrace {
    pub a: Vec<M31>,
    /// A product table's committed product, or a rotary table's sum. An add
    /// has none.
    pub acc: Vec<M31>,
    pub b: Vec<M31>,
    pub b_lo: Vec<M31>,
    pub b_hi: Vec<M31>,
    /// Limbs of the saturation distance: one byte for an add of two int8
    /// tensors.
    pub d_limbs: Vec<Vec<M31>>,
    pub y_sat: Vec<M31>,
    pub y: Vec<M31>,
}

/// The witness columns of an embedding table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingTrace {
    pub id: Vec<M31>,
    pub value: Vec<M31>,
}

/// The witness columns of a max pooling table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaxPoolTrace {
    /// For each element of the window, the value it reads. Where it falls
    /// on padding the cell holds the row's maximum.
    pub x: Vec<Vec<M31>>,
    /// For each element of the window, 1 where it is the one selected.
    pub selector: Vec<Vec<M31>>,
    pub max: Vec<M31>,
    pub y: Vec<M31>,
}

/// The witness columns of a softmax table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoftmaxTrace {
    /// For each cell of a row: a score, its weight, and 1 where it is the one
    /// selected as the largest.
    pub score: Vec<Vec<M31>>,
    pub weight: Vec<Vec<M31>>,
    pub selector: Vec<Vec<M31>>,
    pub max: Vec<M31>,
    /// The selected scores and the weights of a run so far.
    pub count: Vec<M31>,
    pub total: Vec<M31>,
    /// A padded softmax's, for each cell: its key's bit, and whether it takes
    /// part. Empty for another.
    pub live: Vec<Vec<M31>>,
    pub on: Vec<Vec<M31>>,
}

/// The witness columns of a division table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DivisionTrace {
    pub acc: Vec<M31>,
    pub total: Vec<M31>,
    pub r_limbs: Vec<Vec<M31>>,
    /// Limbs of how far the remainder is from its bound.
    pub gap_limbs: Vec<Vec<M31>>,
    pub y_sat: Vec<M31>,
    pub y: Vec<M31>,
}

/// The witness columns of a layer norm table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NormTrace {
    pub x: Vec<M31>,
    /// The position's scaled channels and their squares, added up so far.
    pub sum_so_far: Vec<M31>,
    pub squares: Vec<M31>,
    /// The whole sum and the divisor, on every row of a position.
    pub sum: Vec<M31>,
    pub divisor: Vec<M31>,
    /// Limbs of how far the quotient's numerator is above its lower bound,
    /// and of how far below its upper one.
    pub above_limbs: Vec<Vec<M31>>,
    pub below_limbs: Vec<Vec<M31>>,
    pub y_sat: Vec<M31>,
    pub y: Vec<M31>,
}

/// The witness columns of a root table, in row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootTrace {
    pub sum_limbs: Vec<Vec<M31>>,
    pub squares_limbs: Vec<Vec<M31>>,
    pub root_limbs: Vec<Vec<M31>>,
    /// Limbs of how far the variance is above the root's square, and of how
    /// far below the next one's.
    pub above_limbs: Vec<Vec<M31>>,
    pub below_limbs: Vec<Vec<M31>>,
    pub carry_limbs: Vec<Vec<M31>>,
    pub divisor: Vec<M31>,
}

/// The witness columns of one operation's tables, in row order.
///
/// Which are filled depends on the operation. A dense layer proved by rows
/// has `mac_x` and `mac_acc`; a layer proved with the matmul check has
/// `check_x`, one column per value column of its table; a channel dot has
/// `dot_a` and `dot_b`, likewise for its two tensors. All have `rescale`.
/// An add has `add`, and a max pooling has `pool`. A softmax has `dot_a` and
/// `dot_b` too, and `softmax`, `division` and `exponential_mult`. A layer
/// normalization has `norm` and `root`, and a join or a part has `copy`. A
/// constant has none. The others are empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerTrace {
    pub mac_x: Vec<M31>,
    pub mac_acc: Vec<M31>,
    pub check_x: Vec<Vec<M31>>,
    pub dot_a: Vec<Vec<M31>>,
    pub dot_b: Vec<Vec<M31>>,
    pub rescale: RescaleTrace,
    /// An argmax's: it has `check_x` too, and no `rescale`.
    pub argmax: ArgmaxTrace,
    pub add: AddTrace,
    pub pool: MaxPoolTrace,
    pub softmax: SoftmaxTrace,
    pub division: DivisionTrace,
    pub norm: NormTrace,
    pub root: RootTrace,
    /// A layer normalization of a wide tensor's: its layer norm table's
    /// columns and its root table's, in the order their constraints read
    /// them. See [`wide_norm`] for where each is.
    pub wide_norm: Vec<Vec<M31>>,
    pub wide_root: Vec<Vec<M31>>,
    pub copy: Vec<M31>,
    pub activation_mult: Vec<M31>,
    pub embedding: EmbeddingTrace,
    /// How often each entry of an embedding's table is looked up, part by
    /// part.
    pub entries_mult: Vec<Vec<M31>>,
    pub exponential_mult: Vec<M31>,
}

/// The witness columns of every table, in row order and padded to the table
/// heights. Tests alter these to model a dishonest prover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traces {
    pub input_value: Vec<M31>,
    /// A padded model's length table: each position's bit. Empty for
    /// another model.
    pub length_bits: Vec<M31>,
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

/// The value of `bits` bits a field element stands for, if it stands for
/// one.
fn as_int(value: M31, bits: u32) -> Option<i64> {
    let half = 1u32 << (bits - 1);
    match value.0 {
        v if v < half => Some(v as i64),
        v if v >= P - half => Some(v as i64 - P as i64),
        _ => None,
    }
}

/// The values of a set of limb columns as the Range table sees them: each
/// limb, and the scaled top limb if the plan calls for it. In the order the
/// constraints declare the lookups.
fn limb_lookups(limbs: &[Vec<M31>], plan: LimbPlan) -> Vec<Vec<M31>> {
    let mut columns: Vec<Vec<M31>> = limbs.to_vec();
    if plan.needs_scaled_lookup() {
        let scale = m31(plan.top_scale());
        columns.push(limbs[plan.n_limbs - 1].iter().map(|&l| l * scale).collect());
    }
    columns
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
            columns.extend(limb_lookups(limbs, plan));
        }
        columns
    }
}

impl AddTrace {
    fn range_lookups(&self, d_plan: LimbPlan) -> Vec<Vec<M31>> {
        limb_lookups(&self.d_limbs, d_plan)
    }
}

impl MaxPoolTrace {
    /// The distance from the maximum down to each element of the window.
    fn range_lookups(&self) -> Vec<Vec<M31>> {
        self.x
            .iter()
            .map(|x| self.max.iter().zip(x).map(|(&max, &x)| max - x).collect())
            .collect()
    }
}

impl DivisionTrace {
    fn range_lookups(&self) -> Vec<Vec<M31>> {
        [&self.r_limbs, &self.gap_limbs]
            .into_iter()
            .flatten()
            .cloned()
            .collect()
    }
}

impl NormTrace {
    fn range_lookups(&self, bits: u32) -> Vec<Vec<M31>> {
        let plan = LimbPlan::new(bits);
        let mut columns = limb_lookups(&self.above_limbs, plan);
        columns.extend(limb_lookups(&self.below_limbs, plan));
        columns
    }
}

impl RootTrace {
    /// The limb columns, in the order of the table's, with their plans.
    fn limbs(&self) -> [(&Vec<Vec<M31>>, LimbPlan); 6] {
        [
            (&self.sum_limbs, ROOT_SUM_PLAN),
            (&self.squares_limbs, ROOT_SQUARES_PLAN),
            (&self.root_limbs, ROOT_PLAN),
            (&self.above_limbs, ROOT_DISTANCE_PLAN),
            (&self.below_limbs, ROOT_DISTANCE_PLAN),
            (&self.carry_limbs, ROOT_CARRY_PLAN),
        ]
    }

    fn range_lookups(&self) -> Vec<Vec<M31>> {
        self.limbs()
            .into_iter()
            .flat_map(|(limbs, plan)| limb_lookups(limbs, plan))
            .collect()
    }
}

impl SoftmaxTrace {
    /// How often each entry of the exponential table is used. `rows` is how
    /// many of the table's rows are the operation's.
    fn exponential_uses(&self, op: &SoftmaxOp, rows: usize) -> Vec<u32> {
        let mut uses = vec![0u32; SOFTMAX_WEIGHTS];
        let run_rows = op.keys.div_ceil(op.score_cols);
        for row in 0..rows {
            for (t, (score, weight)) in self.score.iter().zip(&self.weight).enumerate() {
                // A cell with no score, or one the mask drops, looks nothing
                // up; nor, in a padded softmax, does one that is off.
                let key = row % run_rows * op.score_cols + t;
                if key >= op.keys || !op.keeps(row / run_rows % op.queries, key) {
                    continue;
                }
                if op.padded && self.on[t][row] != m31(1) {
                    continue;
                }
                let distance = (self.max[row] - score[row]).0 as usize;
                if op
                    .weights
                    .get(distance)
                    .is_some_and(|&w| m31(w as u32) == weight[row])
                {
                    uses[distance] += 1;
                }
            }
        }
        uses
    }
}

impl LayerTrace {
    /// How often each entry of an embedding's table is looked up, from its
    /// rows as they stand. A lookup of a key and value that is no entry is
    /// not counted, which leaves the lookup unbalanced.
    fn count_entries(&mut self, op: &EmbeddingOp) {
        let mut uses: Vec<Vec<u32>> = self
            .entries_mult
            .iter()
            .map(|part| vec![0; part.len()])
            .collect();
        for at in 0..op.n_out() {
            let key = op.key(0, at / op.tokens) as u64 + self.embedding.id[at].0 as u64;
            let Some(key) = usize::try_from(key)
                .ok()
                .filter(|&k| k < op.vocab * op.channels)
            else {
                continue;
            };
            if felt(op.entry(key) as i64) == self.embedding.value[at] {
                uses[key >> ENTRIES_LOG_PART][key & ((1 << ENTRIES_LOG_PART) - 1)] += 1;
            }
        }
        self.entries_mult = uses
            .into_iter()
            .map(|part| part.into_iter().map(m31).collect())
            .collect();
    }
}

impl Traces {
    /// Recomputes the Range table's multiplicities, and every Activation
    /// and Exponential table's, from the tables that use them as they stand. A looked-up
    /// value that is not in a table is not counted, which leaves the lookup
    /// unbalanced.
    pub fn recount_multiplicities(&mut self, model: &Model) {
        let mut range = vec![0u32; BYTE_TABLE_ROWS];
        for (op, layer) in model.ops.iter().zip(&mut self.layers) {
            if let Op::Embedding(embedding) = op {
                layer.count_entries(embedding);
                continue;
            }
            if let Op::Argmax(argmax) = op {
                // Its distances' limbs, and no activation.
                let plan = argmax_distance_plan(argmax.d_bits);
                for column in limb_lookups(&layer.argmax.d_limbs, plan) {
                    for value in column {
                        if let Some(count) = range.get_mut(value.0 as usize) {
                            *count += 1;
                        }
                    }
                }
                continue;
            }
            if op.activation().is_none() {
                // It looks nothing up.
                continue;
            }
            let (lookups, y_sat, y) = match (op, op.rescale()) {
                // A layer, or an add that shifts: a rescale table's lookups.
                (_, Some((shift, q_bits))) => {
                    let (r_plan, q_plan) = rescale_limb_plans(shift, q_bits);
                    let rs = &layer.rescale;
                    (rs.range_lookups(r_plan, q_plan), &rs.y_sat, &rs.y)
                }
                (Op::MaxPool(_), None) => {
                    (layer.pool.range_lookups(), &layer.pool.max, &layer.pool.y)
                }
                (Op::Softmax(softmax), None) => {
                    let uses = layer
                        .softmax
                        .exponential_uses(softmax, softmax_rows(softmax));
                    layer.exponential_mult = uses.into_iter().map(m31).collect();
                    let division = &layer.division;
                    (division.range_lookups(), &division.y_sat, &division.y)
                }
                (Op::Norm(norm), None) if norm.is_wide() => {
                    let mut lookups = wide_norm::range_lookups(&layer.wide_norm, norm.bound.bits);
                    lookups.extend(wide_norm::root_range_lookups(&layer.wide_root));
                    let columns = &layer.wide_norm;
                    let n = columns.len();
                    (lookups, &columns[n - 2], &columns[n - 1])
                }
                (Op::Norm(norm), None) => {
                    let mut lookups = layer.norm.range_lookups(norm.bound.bits);
                    lookups.extend(layer.root.range_lookups());
                    (lookups, &layer.norm.y_sat, &layer.norm.y)
                }
                (Op::Add(add), None) => {
                    let d_plan = add_distance_plan(add.distance_bits());
                    (
                        layer.add.range_lookups(d_plan),
                        &layer.add.y_sat,
                        &layer.add.y,
                    )
                }
                _ => unreachable!("every other operation with an activation rescales"),
            };
            for col in lookups {
                for value in col {
                    if let Some(count) = range.get_mut(value.0 as usize) {
                        *count += 1;
                    }
                }
            }
            let bits = op
                .activation()
                .expect("an operation with an activation")
                .bits();
            let mut activation = vec![0u32; 1 << bits];
            for (&x, &y) in y_sat.iter().zip(y) {
                if let Some(x) = as_int(x, bits) {
                    if felt(op.activate(x)) == y {
                        activation[(x + (1 << (bits - 1))) as usize] += 1;
                    }
                }
            }
            layer.activation_mult = activation.into_iter().map(m31).collect();
        }
        self.range_mult = range.into_iter().map(m31).collect();
    }
}

/// A column of `len` rows: `real` on the first rows, `padding` on the rest.
fn scalar_column(real: &[i64], padding: i64, len: usize) -> Vec<M31> {
    (0..len)
        .map(|j| felt(real.get(j).copied().unwrap_or(padding)))
        .collect()
}

/// Limb columns of `len` rows for a value per row.
fn limb_columns(plan: LimbPlan, len: usize, value_at: &dyn Fn(usize) -> i64) -> Vec<Vec<M31>> {
    let rows: Vec<Vec<M31>> = (0..len).map(|j| decompose(value_at(j), plan)).collect();
    (0..plan.n_limbs)
        .map(|i| rows.iter().map(|limbs| limbs[i]).collect())
        .collect()
}

/// The value columns of a checked layer's matmul check table: each holds the
/// input elements its slots read. Where a slot reads nothing the cell is
/// left at zero; the constraints ignore it.
fn check_values(op: &LinearOp, x: &[i64], len: usize) -> Vec<Vec<M31>> {
    let shape = check_shape(op);
    let rows = shape.rows_per_group();
    let mut check_x = vec![zeros(len); shape.x_cols];
    for k in 0..op.groups {
        for c in 0..rows {
            for (t, column) in check_x.iter_mut().enumerate() {
                let read = shape
                    .position_of_slot(c * shape.x_cols + t)
                    .and_then(|p| op.read_at(k, p));
                if let Some(input) = read {
                    column[k * rows + c] = felt(x[input]);
                }
            }
        }
    }
    check_x
}

/// An argmax: the values its layer reads, in its matmul check table, and its
/// argmax table's columns from the accumulators and the ids as given.
///
/// The accumulators come in order of output and then position, as every
/// layer's do, and the table's rows are in order of position and then
/// output. At each position the row picked is the one the witness's id
/// names, and the largest is that row's accumulator: a wrong id gives a
/// distance below zero on some row, which its range lookup refuses.
///
/// A padding row carries the last position's values on, at no distance.
fn argmax_trace(
    op: &ArgmaxOp,
    x: &[i64],
    hints: &crate::model::LayerWitness,
    check_len: usize,
    len: usize,
) -> LayerTrace {
    let (choices, positions) = (op.choices(), op.positions());
    let plan = argmax_distance_plan(op.d_bits);
    let n = choices * positions;
    let (mut acc, mut m, mut s) = (Vec::with_capacity(len), Vec::with_capacity(len), zeros(len));
    let (mut c, mut k, mut d) = (Vec::with_capacity(len), Vec::with_capacity(len), Vec::new());
    for p in 0..positions {
        let pick = hints.y[p] as usize;
        let largest = hints.acc[pick * positions + p];
        let (mut picked, mut index) = (0i64, 0i64);
        for o in 0..choices {
            let own = hints.acc[o * positions + p];
            if o == pick {
                s[p * choices + o] = m31(1);
                (picked, index) = (picked + 1, index + o as i64);
            }
            acc.push(felt(own));
            m.push(felt(largest));
            c.push(felt(picked));
            k.push(felt(index));
            d.push(largest - own - (1 - picked));
        }
    }
    let last = |column: &[M31]| column.last().copied().unwrap_or_else(M31::zero);
    let (m_last, k_last) = (last(&m), last(&k));
    acc.resize(len, m_last);
    m.resize(len, m_last);
    c.resize(len, m31(1));
    k.resize(len, k_last);
    d.resize(len, 0);
    debug_assert_eq!(n.min(len), n);
    LayerTrace {
        check_x: check_values(&op.layer, x, check_len),
        argmax: ArgmaxTrace {
            acc,
            m,
            s,
            c,
            k,
            d_limbs: limb_columns(plan, len, &|j| d[j]),
        },
        ..LayerTrace::default()
    }
}

fn linear_trace(
    op: &LinearOp,
    x: &[i64],
    hints: &crate::model::LayerWitness,
    mac_len: usize,
    rescale_len: usize,
) -> LayerTrace {
    let mut mac_x = Vec::new();
    let mut mac_acc = Vec::new();
    let mut check_x = Vec::new();
    match op.matmul {
        Matmul::Check => check_x = check_values(op, x, mac_len),
        Matmul::Rows => {
            mac_x = zeros(mac_len);
            mac_acc = zeros(mac_len);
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
        }
    }

    let rescale = rescale_trace(
        (op.shift, op.bound.q_bits),
        hints,
        op.activation().apply(0),
        rescale_len,
    );
    LayerTrace {
        mac_x,
        mac_acc,
        check_x,
        rescale,
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// A channel dot: the elements of its two tensors in its own table, and a
/// rescale table's columns from the hints as given.
fn dot_trace(
    op: &DotOp,
    a: &[i64],
    b: &[i64],
    hints: &crate::model::LayerWitness,
    main_len: usize,
    rescale_len: usize,
) -> LayerTrace {
    LayerTrace {
        dot_a: DotReads::new(op, Side::A).cells(a, main_len),
        dot_b: DotReads::new(op, Side::B).cells(b, main_len),
        rescale: rescale_trace(
            (op.shift, op.bound.q_bits),
            hints,
            op.activate(0) as i64,
            rescale_len,
        ),
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// A rescale table's witness columns for one operation, from its hints as
/// given. `at_zero` is the activation's output for 0.
///
/// A padding row of the rescale table is an honest rescale of a zero
/// accumulator. Its range and activation lookups are real ones; only its
/// links to other tables are switched off.
fn rescale_trace(
    (shift, q_bits): (u32, u32),
    hints: &crate::model::LayerWitness,
    at_zero: i64,
    len: usize,
) -> RescaleTrace {
    let (r_plan, q_plan) = rescale_limb_plans(shift, q_bits);
    let half = 1i64 << (shift - 1);
    let q_offset = 1i64 << (q_bits - 1);
    let row = |j: usize, real: &[i64], padding: i64| real.get(j).copied().unwrap_or(padding);
    RescaleTrace {
        acc: scalar_column(&hints.acc, 0, len),
        r_limbs: limb_columns(r_plan, len, &|j| row(j, &hints.r, half)),
        q_limbs: limb_columns(q_plan, len, &|j| row(j, &hints.q, 0) + q_offset),
        b_lo: scalar_column(&hints.b_lo, 0, len),
        b_hi: scalar_column(&hints.b_hi, 0, len),
        d_limbs: limb_columns(q_plan, len, &|j| row(j, &hints.d, 0)),
        y_sat: scalar_column(&hints.pre, 0, len),
        y: scalar_column(&hints.y, at_zero, len),
    }
}

/// An add that shifts its inputs: the two values in its own table, and a
/// rescale table's columns from the hints as given. The sum is in neither:
/// its own table states it as an expression, and the rescale table's
/// accumulator is the hint.
fn scaled_add_trace(
    op: &AddOp,
    a: &[i64],
    b: &[i64],
    hints: &crate::model::LayerWitness,
    main_len: usize,
    rescale_len: usize,
) -> LayerTrace {
    let bound = op.bound.expect("an add that shifts has a rescale");
    LayerTrace {
        rescale: rescale_trace(
            (op.shift, bound.q_bits),
            hints,
            op.activation().apply(0),
            rescale_len,
        ),
        add: AddTrace {
            a: scalar_column(a, 0, main_len),
            b: scalar_column(b, 0, main_len),
            ..AddTrace::default()
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// A product: the two values and the accumulator in its own table, and a
/// rescale table's columns from the hints as given. Both tables' accumulator
/// is the hint, so a hint that is not the product fails the product table's
/// constraint.
fn product_trace(
    op: &ProductOp,
    a: &[i64],
    b: &[i64],
    hints: &crate::model::LayerWitness,
    main_len: usize,
    rescale_len: usize,
) -> LayerTrace {
    LayerTrace {
        rescale: rescale_trace(
            (op.shift, op.bound.q_bits),
            hints,
            op.activation().apply(0),
            rescale_len,
        ),
        add: AddTrace {
            a: scalar_column(a, 0, main_len),
            b: scalar_column(b, 0, main_len),
            acc: scalar_column(&hints.acc, 0, main_len),
            ..AddTrace::default()
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// A rotary: each element and its partner's, and the accumulator, in its
/// own table, and a rescale table's columns from the hints as given. As for
/// a product, both tables' accumulator is the hint.
fn rotary_trace(
    op: &RotaryOp,
    x: &[i64],
    hints: &crate::model::LayerWitness,
    main_len: usize,
    rescale_len: usize,
) -> LayerTrace {
    let partners: Vec<i64> = (0..op.n()).map(|at| x[op.partner(at)]).collect();
    LayerTrace {
        rescale: rescale_trace(
            (op.shift, op.bound.q_bits),
            hints,
            op.activate(0) as i64,
            rescale_len,
        ),
        add: AddTrace {
            a: scalar_column(x, 0, main_len),
            b: scalar_column(&partners, 0, main_len),
            acc: scalar_column(&hints.acc, 0, main_len),
            ..AddTrace::default()
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// An embedding: for each output element its token's id and its value, the
/// value as the witness gives it; and how often each entry is looked up,
/// counted from those. A padding row reads id 0 and holds entry 0's value,
/// and is not read or looked up.
fn embedding_trace(
    op: &EmbeddingOp,
    ids: &[i64],
    hints: &crate::model::LayerWitness,
    main_len: usize,
    entries_lens: &[usize],
) -> LayerTrace {
    let n = op.n_out();
    let id: Vec<i64> = (0..n).map(|at| ids[at % op.tokens]).collect();
    let mut layer = LayerTrace {
        embedding: EmbeddingTrace {
            id: scalar_column(&id, 0, main_len),
            value: scalar_column(&hints.y, 0, main_len),
        },
        entries_mult: entries_lens.iter().map(|&len| zeros(len)).collect(),
        ..LayerTrace::default()
    };
    layer.count_entries(op);
    layer
}

fn add_trace(
    op: &AddOp,
    a: &[i64],
    b: &[i64],
    hints: &crate::model::LayerWitness,
    len: usize,
) -> LayerTrace {
    // A padding row is an honest add of two zeros, with real lookups. A
    // distance its limbs cannot hold goes in whole, and its range lookup is
    // what fails.
    let d_plan = add_distance_plan(op.distance_bits());
    let d = |j: usize| hints.d.get(j).copied().unwrap_or(0);
    LayerTrace {
        add: AddTrace {
            a: scalar_column(a, 0, len),
            b: scalar_column(b, 0, len),
            b_lo: scalar_column(&hints.b_lo, 0, len),
            b_hi: scalar_column(&hints.b_hi, 0, len),
            d_limbs: limb_columns(d_plan, len, &d),
            y_sat: scalar_column(&hints.pre, 0, len),
            y: scalar_column(&hints.y, op.activation().apply(0), len),
            ..AddTrace::default()
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

fn max_pool_trace(
    op: &MaxPoolOp,
    x: &[i64],
    hints: &crate::model::LayerWitness,
    len: usize,
) -> LayerTrace {
    // A padding row is all zeros: a maximum of zero over cells of zero,
    // nothing selected, with real lookups. The maximum and the selection
    // are the witness's as given. A cell that reads padding is given the
    // row's maximum, which its range lookup allows.
    let max = scalar_column(&hints.pre, 0, len);
    let mut cells = vec![zeros(len); op.window];
    let mut selector = vec![zeros(len); op.window];
    for j in 0..op.n_out {
        for (t, column) in cells.iter_mut().enumerate() {
            column[j] = match op.read_at(j, t) {
                Some(input) => felt(x[input]),
                None => max[j],
            };
        }
        selector[hints.arg[j] as usize][j] = m31(1);
    }
    LayerTrace {
        pool: MaxPoolTrace {
            x: cells,
            selector,
            max,
            y: scalar_column(&hints.y, op.activate(0) as i64, len),
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// A softmax: its scores, weights and largest scores in a softmax table, its
/// values and weights in a dot check table, and the division from the hints
/// as given. Only the running count and total of each row of scores are
/// computed here, from the cells they add up.
///
/// `lens` is how many rows the operation has in each, in that order.
fn softmax_trace(
    op: &SoftmaxOp,
    scores: &[i64],
    values: &[i64],
    hints: &crate::model::LayerWitness,
    [softmax_len, dot_len, division_len]: [usize; 3],
    length: Option<usize>,
) -> LayerTrace {
    let rows = op.keys.div_ceil(op.score_cols);
    let blank = || vec![zeros(softmax_len); op.score_cols];
    let padded_blank = || if op.padded { blank() } else { vec![] };
    let mut softmax = SoftmaxTrace {
        score: blank(),
        weight: blank(),
        selector: blank(),
        max: zeros(softmax_len),
        count: zeros(softmax_len),
        total: zeros(softmax_len),
        live: padded_blank(),
        on: padded_blank(),
    };
    for run in 0..op.runs() {
        let (mut count, mut total) = (M31::zero(), M31::zero());
        for c in 0..rows {
            let row = run * rows + c;
            softmax.max[row] = felt(hints.max[run]);
            for t in 0..op.score_cols.min(op.keys - c * op.score_cols) {
                let key = c * op.score_cols + t;
                let (at, selected) = (run * op.keys + key, hints.arg[run] as usize == key);
                softmax.score[t][row] = felt(scores[at]);
                softmax.weight[t][row] = felt(hints.weight[at]);
                softmax.selector[t][row] = m31(selected as u32);
                let query = run % op.queries;
                if op.padded {
                    let length = length.expect("a padded softmax is given the text's length");
                    softmax.live[t][row] = m31((key < length) as u32);
                    softmax.on[t][row] = m31(op.takes(query, key, Some(length)) as u32);
                }
                // Added up as the constraints add them: the count over the
                // keys that take part, the total over those the mask keeps,
                // of which those that do not take part weigh 0.
                if op.takes(query, key, length.or(Some(op.keys))) {
                    count += m31(selected as u32);
                }
                if op.keeps(query, key) {
                    total += felt(hints.weight[at]);
                }
            }
            softmax.count[row] = count;
            softmax.total[row] = total;
        }
    }

    // A padding row of the division table divides zero by one: an average of
    // zero and a remainder of one, with real lookups.
    let plan = division_limb_plan(softmax_limbs(op.keys));
    let n = op.n_out();
    let total = |j: usize| if j < n { hints.total[op.run_of(j)] } else { 1 };
    let r = |j: usize| hints.r.get(j).copied().unwrap_or(1);
    LayerTrace {
        softmax,
        dot_a: DotReads::new(op, Side::A).cells(values, dot_len),
        dot_b: DotReads::new(op, Side::B).cells(&hints.weight, dot_len),
        division: DivisionTrace {
            acc: scalar_column(&hints.acc, 0, division_len),
            total: (0..division_len).map(|j| felt(total(j))).collect(),
            r_limbs: limb_columns(plan, division_len, &r),
            gap_limbs: limb_columns(plan, division_len, &|j| 2 * total(j) - 1 - r(j)),
            y_sat: scalar_column(&hints.pre, 0, division_len),
            y: scalar_column(&hints.y, op.table[128] as i64, division_len),
        },
        activation_mult: zeros(BYTE_TABLE_ROWS),
        exponential_mult: zeros(SOFTMAX_WEIGHTS),
        ..LayerTrace::default()
    }
}

/// A layer normalization: the tensor's values, with a position's sums added
/// up from them, and the division and the root from the hints as given. A
/// quotient that is not the hints' leads to a distance that is negative,
/// which no limbs hold.
fn norm_trace(
    op: &NormOp,
    x: &[i64],
    hints: &crate::model::LayerWitness,
    norm_len: usize,
    root_len: usize,
) -> LayerTrace {
    let n = op.channels;
    let plan = LimbPlan::new(op.bound.bits);
    let mut norm = NormTrace {
        x: zeros(norm_len),
        sum_so_far: zeros(norm_len),
        squares: zeros(norm_len),
        sum: zeros(norm_len),
        // A padding row divides zero by one.
        divisor: vec![m31(1); norm_len],
        above_limbs: Vec::new(),
        below_limbs: Vec::new(),
        y_sat: zeros(norm_len),
        y: vec![felt(op.table[128] as i64); norm_len],
    };
    let (mut above, mut below) = (vec![1i64; norm_len], vec![0i64; norm_len]);
    for position in 0..op.positions {
        let (sum, divisor) = (hints.sum[position], op.divisor(hints.root[position]));
        let (mut so_far, mut squares) = (0i64, 0i64);
        for k in 0..n {
            let (row, at) = (position * n + k, k * op.positions + position);
            let (value, y) = (x[at], hints.pre[at]);
            let scaled = op.scale[k] as i64 * value;
            so_far += scaled;
            squares += scaled * scaled;
            norm.x[row] = felt(value);
            norm.sum_so_far[row] = felt(so_far);
            norm.squares[row] = felt(squares);
            norm.sum[row] = felt(sum);
            norm.divisor[row] = felt(divisor);
            norm.y_sat[row] = felt(y);
            norm.y[row] = felt(hints.y[at]);
            let rest = 2 * op.numerator(k, value, sum) + divisor - 2 * y * divisor;
            // At a bound of int8 the distance on its far side may be
            // anything, and is not constrained: zero will do.
            let free = |distance: i64, at_bound: bool| match at_bound {
                true => distance.max(0),
                false => distance,
            };
            above[row] = free(rest, y == -128);
            below[row] = free(2 * divisor - 1 - rest, y == 127);
        }
    }
    norm.above_limbs = limb_columns(plan, norm_len, &|row| above[row]);
    norm.below_limbs = limb_columns(plan, norm_len, &|row| below[row]);

    // Every row of the root table is an equation between the hints; a
    // padding row's are all zero.
    let sums = |position: usize| match position < op.positions {
        true => NormSums {
            sum: hints.sum[position],
            squares: hints.squares[position],
            root: hints.root[position],
        },
        false => NormSums {
            sum: 0,
            squares: 0,
            root: 0,
        },
    };
    let channels = |position: usize| if position < op.positions { n as i64 } else { 0 };
    let distance = |position: usize| {
        let s = sums(position);
        channels(position) * s.squares - s.sum * s.sum - s.root * s.root
    };
    let carry = |position: usize| {
        let s = sums(position);
        let low = |v: i64| v.rem_euclid(256);
        // A distance that three bytes do not hold goes whole into its lowest
        // limb, and the carry is the one that goes with that: a false root
        // then satisfies both equations and fails the limb's lookup.
        let above = match distance(position) {
            d if (0..1 << 24).contains(&d) => low(d),
            d => d,
        };
        let terms = low(channels(position)) * low(s.squares)
            - low(s.sum).pow(2)
            - low(s.root).pow(2)
            - above;
        terms.div_euclid(256)
    };
    let root = RootTrace {
        sum_limbs: limb_columns(ROOT_SUM_PLAN, root_len, &|p| sums(p).sum + ROOT_SUM_OFFSET),
        squares_limbs: limb_columns(ROOT_SQUARES_PLAN, root_len, &|p| sums(p).squares),
        root_limbs: limb_columns(ROOT_PLAN, root_len, &|p| sums(p).root),
        above_limbs: limb_columns(ROOT_DISTANCE_PLAN, root_len, &distance),
        below_limbs: limb_columns(ROOT_DISTANCE_PLAN, root_len, &|p| {
            2 * sums(p).root - distance(p)
        }),
        carry_limbs: limb_columns(ROOT_CARRY_PLAN, root_len, &|p| carry(p) + ROOT_CARRY_OFFSET),
        divisor: padded(
            hints.root.iter().map(|&root| felt(op.divisor(root))),
            root_len,
        ),
    };
    LayerTrace {
        norm,
        root,
        activation_mult: zeros(BYTE_TABLE_ROWS),
        ..LayerTrace::default()
    }
}

/// Lays a witness into table rows.
///
/// Each operation's rows read the tensors the witness holds for that
/// operation's inputs. A multiply-accumulate table's running accumulators
/// are computed here from the weights and those values; a matmul check
/// table, a dot check table and an add table hold the values and nothing else. Everything in
/// the rescale tables, an add's saturate hints, and a max pooling's maximum
/// and selection are copied from the witness as given, so that a wrong hint
/// is caught by the constraints and not corrected on the way in. The one
/// thing refused here is a selection that names no element of the window:
/// there is no column to put it in.
pub fn build_traces(model: &Model, witness: &ModelWitness) -> Result<Traces, ModelError> {
    build_traces_on(model, witness, worker_threads())
}

/// [`build_traces`] on a given number of threads. The columns do not depend
/// on it.
fn build_traces_on(
    model: &Model,
    witness: &ModelWitness,
    threads: usize,
) -> Result<Traces, ModelError> {
    // A padded model's text: its ids before the padding token. A part of
    // one that does not read the ids is given the length.
    let length = match (model.pad(), model.text_tokens()) {
        (Some(_), _) => Some(model.text_length(&witness.x).ok_or_else(|| {
            ModelError(
                "a padded model's input is a text of at least one token, then its padding \
                 token to the end"
                    .into(),
            )
        })?),
        (None, Some(tokens)) => Some(
            witness
                .length
                .filter(|n| (1..=tokens).contains(n))
                .ok_or_else(|| {
                    ModelError(format!(
                        "a part of a padded model is given the text's length, from 1 to {tokens}"
                    ))
                })?,
        ),
        (None, None) => None,
    };
    build_traces_at(model, witness, threads, length)
}

/// [`build_traces_on`] for a text of `length` tokens, whatever the input's
/// ids say: a test's way to a proof of another length.
fn build_traces_at(
    model: &Model,
    witness: &ModelWitness,
    threads: usize,
    length: Option<usize>,
) -> Result<Traces, ModelError> {
    let mismatch = |what: String, len: usize, want: usize| {
        ModelError(format!(
            "witness {what} has {len} elements, expected {want}"
        ))
    };
    check_provable(model).map_err(ModelError)?;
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
        // An add has no accumulator and no rescale. A max pooling has
        // neither, and nothing to saturate; it has a selection.
        let n = op.n_out();
        // A softmax divides instead, and has three hints of its own.
        let (runs, scores) = match op {
            Op::Softmax(op) => (op.runs(), op.runs() * op.keys),
            _ => (0, 0),
        };
        // A layer normalization has three, for each position.
        let positions = match op {
            Op::Norm(op) => op.positions,
            _ => 0,
        };
        let (rescale, saturate, select) = match op {
            Op::Linear(_) | Op::Dot(_) => (n, n, 0),
            Op::Softmax(_) => (n, 0, runs),
            Op::Norm(_) => (0, 0, 0),
            // An add that shifts rescales, as a layer does.
            Op::Add(add) if add.is_scaled() => (n, n, 0),
            Op::Add(_) => (0, n, 0),
            Op::Product(_) | Op::Rotary(_) => (n, n, 0),
            Op::Embedding(_) => (0, 0, 0),
            Op::MaxPool(_) => (0, 0, n),
            Op::Copy(_) | Op::Constant(_) | Op::Argmax(_) => (0, 0, 0),
        };
        // An argmax has an accumulator for each output at each position,
        // and rescales none of them.
        let accumulators = match op {
            Op::Argmax(argmax) => argmax.layer.n_out,
            _ => rescale,
        };
        let activated = if op.activation().is_some() { n } else { 0 };
        for (what, values, want) in [
            ("acc", &layer.acc, accumulators),
            ("q", &layer.q, if runs > 0 { 0 } else { rescale }),
            ("r", &layer.r, rescale),
            ("b_lo", &layer.b_lo, saturate),
            ("b_hi", &layer.b_hi, saturate),
            ("d", &layer.d, saturate),
            ("arg", &layer.arg, select),
            ("max", &layer.max, runs),
            ("weight", &layer.weight, scores),
            ("total", &layer.total, runs),
            ("sum", &layer.sum, positions),
            ("squares", &layer.squares, positions),
            ("root", &layer.root, positions),
            ("pre", &layer.pre, activated),
            ("y", &layer.y, n),
        ] {
            if values.len() != want {
                return Err(mismatch(
                    format!("{}.{what}", op.name()),
                    values.len(),
                    want,
                ));
            }
        }
        // What a selection is among.
        let (choices, whole) = match op {
            Op::MaxPool(pool) => (pool.window, "window"),
            Op::Softmax(softmax) => (softmax.keys, "row"),
            _ => (0, ""),
        };
        if let Some(arg) = layer.arg.iter().find(|&&a| a < 0 || a >= choices as i64) {
            return Err(ModelError(format!(
                "witness {}.arg has {arg}, which is no element of a {whole} of {choices}",
                op.name(),
            )));
        }
        // An argmax's id names the row picked, and one that names none has
        // no row to be put on.
        if let Op::Argmax(argmax) = op {
            let choices = argmax.choices() as i64;
            if let Some(id) = layer.y.iter().find(|&&id| !(0..choices).contains(&id)) {
                return Err(ModelError(format!(
                    "witness {} has {id}, which is none of the {choices} an argmax chooses among",
                    op.output(),
                )));
            }
        }
    }
    let tables = table_specs(model);
    let layout = Layout::new(model, &tables);

    // Each operation's columns come from its own hints and the tensors it
    // reads, so they are built independently. They are as long as the
    // operation's run of rows in each of its tables.
    let layers = in_order(
        model.ops.len(),
        threads,
        |k| layout.main(k).len as u64,
        |k| {
            let hints = &witness.layers[k];
            let inputs = model.inputs(k);
            match &model.ops[k] {
                Op::Linear(op) => linear_trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::Add(op) if op.is_scaled() => scaled_add_trace(
                    op,
                    witness.tensor(inputs[0]),
                    witness.tensor(inputs[1]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::Add(op) => add_trace(
                    op,
                    witness.tensor(inputs[0]),
                    witness.tensor(inputs[1]),
                    hints,
                    layout.main(k).len,
                ),
                Op::Product(op) => product_trace(
                    op,
                    witness.tensor(inputs[0]),
                    witness.tensor(inputs[1]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::Rotary(op) => rotary_trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::MaxPool(op) => {
                    max_pool_trace(op, witness.tensor(inputs[0]), hints, layout.main(k).len)
                }
                // A copy is its output. A padding row copies a zero, and is
                // neither read nor written.
                Op::Copy(_) => LayerTrace {
                    copy: scalar_column(&hints.y, 0, layout.main(k).len),
                    ..LayerTrace::default()
                },
                Op::Constant(_) => LayerTrace::default(),
                Op::Argmax(op) => argmax_trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::Embedding(op) => embedding_trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    &tables
                        .iter()
                        .filter_map(|table| match *table {
                            TableSpec::Entries { op, log_size, .. } if op as usize == k => {
                                Some(1usize << log_size)
                            }
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
                Op::Dot(op) => dot_trace(
                    op,
                    witness.tensor(inputs[0]),
                    witness.tensor(inputs[1]),
                    hints,
                    layout.main(k).len,
                    layout.rescale(k).len,
                ),
                Op::Norm(op) if op.is_wide() => wide_norm::trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    layout.helper(k).len,
                ),
                Op::Norm(op) => norm_trace(
                    op,
                    witness.tensor(inputs[0]),
                    hints,
                    layout.main(k).len,
                    layout.helper(k).len,
                ),
                Op::Softmax(op) => softmax_trace(
                    op,
                    witness.tensor(inputs[0]),
                    witness.tensor(inputs[1]),
                    hints,
                    [
                        layout.helper(k).len,
                        layout.main(k).len,
                        layout.rescale(k).len,
                    ],
                    length,
                ),
            }
        },
    );

    let length_bits = match (tables.get(1), length) {
        (Some(TableSpec::Length { log_size }), Some(length)) => padded(
            (0..model.text_positions().unwrap_or(0)).map(|p| m31((p < length) as u32)),
            1 << log_size,
        ),
        _ => vec![],
    };
    let mut traces = Traces {
        input_value: padded(
            witness.x.iter().map(|&v| felt(v)),
            1 << tables[0].log_size(),
        ),
        length_bits,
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
    ModelProver::new(model, config)?.commitment(parameters)
}

// ---------------------------------------------------------------------------
// The matmul check's challenge-dependent columns
// ---------------------------------------------------------------------------

/// What a checked operation's challenge-dependent columns are computed from,
/// once the challenge is known. In row order, over the layer's own run of
/// rows in each of its two tables.
pub struct CheckInputs {
    /// The matmul challenge.
    pub challenge: SecureField,
    /// Per row of the check table: the row's weights, or for a channel dot
    /// its elements of the first tensor, folded with powers of the
    /// challenge.
    pub row_weights: Vec<SecureField>,
    /// Per row of the check table: the row's input values, or its elements
    /// of the second tensor, folded.
    pub row_values: Vec<SecureField>,
    /// Whether a group has no running columns because it is a single row. If it is not, `keep`, `last` and the
    /// two steps say how the folded weights and values run over a group.
    pub single_row: bool,
    pub keep: Vec<M31>,
    pub last: Vec<M31>,
    pub w_step: SecureField,
    pub x_step: SecureField,
    /// Where each group of a convolution with groups begins, but the first,
    /// and what the running sum is multiplied by there.
    pub next: Vec<M31>,
    pub group_step: SecureField,
    /// Per row of the matmul check table: the product an honest prover's row
    /// adds to the running sum.
    pub products: Vec<SecureField>,
    /// Per row of the rescale table: `acc_j - bias_j`.
    pub terms: Vec<M31>,
    /// The rescale table's `step` selector.
    pub step: Vec<M31>,
    /// The layer's last row in each table, counted within the layer's own
    /// rows: where the matmul check table puts its sum on the bus and where
    /// the rescale table reads it.
    pub matmul_end: usize,
    pub rescale_end: usize,
}

/// The challenge-dependent columns of one checked layer, in row order over
/// the layer's own rows. Tests alter these to model a dishonest prover.
///
/// Nothing in the proof states the layer's sum. The matmul check table puts
/// its running sum on the bus at the layer's last row and the rescale table
/// reads its own there, so the two must be equal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckTrace {
    /// The running weights and values of each group. Empty when a group is a
    /// single row.
    pub group_weights: Vec<SecureField>,
    pub group_values: Vec<SecureField>,
    /// The matmul check table's running sum.
    pub matmul_sum: Vec<SecureField>,
    /// The rescale table's running sum.
    pub rescale_sum: Vec<SecureField>,
}

/// The matmul check table's running sum over the rows of a layer without
/// groups: each row adds its product, starting from nothing on the layer's
/// first row.
pub fn matmul_sum_column(products: &[SecureField]) -> Vec<SecureField> {
    grouped_matmul_sum_column(products, &[], SecureField::one())
}

/// The same for any layer. Where `next` is 1, a group of a convolution
/// begins, and the sum so far is multiplied by `group_step` before the row
/// adds its product. An empty `next` is all zeros.
pub fn grouped_matmul_sum_column(
    products: &[SecureField],
    next: &[M31],
    group_step: SecureField,
) -> Vec<SecureField> {
    let mut running = SecureField::zero();
    products
        .iter()
        .enumerate()
        .map(|(row, &product)| {
            if next.get(row).is_some_and(|&flag| flag == m31(1)) {
                running *= group_step;
            }
            running += product;
            running
        })
        .collect()
}

/// A running column by Horner's rule: each row multiplies what came before
/// by `step`, where its selector is 1, and adds its own term.
fn horner_column(
    terms: impl IntoIterator<Item = SecureField>,
    selector: &[M31],
    step: SecureField,
) -> Vec<SecureField> {
    let mut running = SecureField::zero();
    terms
        .into_iter()
        .zip(selector)
        .map(|(term, &selector)| {
            running = running * step * selector + term;
            running
        })
        .collect()
}

/// The rescale table's running sum: Horner's rule over the real rows.
pub fn rescale_sum_column(terms: &[M31], step: &[M31], challenge: SecureField) -> Vec<SecureField> {
    horner_column(terms.iter().map(|&t| SecureField::from(t)), step, challenge)
}

/// `sum_t columns[t][row] * powers[t]` for every row.
fn fold_columns(columns: &[&[M31]], powers: &[SecureField], len: usize) -> Vec<SecureField> {
    let mut sums = vec![[M31::zero(); 4]; len];
    for (column, power) in columns.iter().zip(powers) {
        let parts = power.to_m31_array();
        for (sum, &value) in sums.iter_mut().zip(*column) {
            for (coordinate, part) in sum.iter_mut().zip(parts) {
                *coordinate += value * part;
            }
        }
    }
    sums.into_iter().map(SecureField::from_m31_array).collect()
}

impl CheckInputs {
    /// `check` and `rescale` are the layer's two tables, and the blocks say
    /// which rows of them are the layer's.
    fn new(
        op: &Op,
        (check, check_rows): (&TablePre, Block),
        (rescale, rescale_rows): (&TablePre, Block),
        layer: &LayerTrace,
        challenge: SecureField,
    ) -> Self {
        let len = check_rows.len;
        // A softmax's sums are in its division table, and have no bias. An
        // argmax's accumulators are in its argmax table, in its rows' order.
        let acc = match op {
            Op::Softmax(_) => &layer.division.acc,
            Op::Argmax(_) => &layer.argmax.acc,
            _ => &layer.rescale.acc,
        };
        assert_eq!(acc.len(), rescale_rows.len);
        let of_check = |name: &str| &check.col(name)[check_rows.rows()];
        let of_rescale = |name: &str| &rescale.col(name)[rescale_rows.rows()];
        // The cells of one side, folded. A cell counts only where it reads an
        // element.
        let fold_read =
            |cells: &[Vec<M31>], real_name: &dyn Fn(u32) -> String, powers: &[SecureField]| {
                let values: Vec<Vec<M31>> = cells
                    .iter()
                    .enumerate()
                    .map(|(t, x)| {
                        let real = of_check(&real_name(t as u32));
                        assert_eq!(x.len(), len);
                        x.iter().zip(real).map(|(&x, &real)| x * real).collect()
                    })
                    .collect();
                let values: Vec<&[M31]> = values.iter().map(Vec::as_slice).collect();
                fold_columns(&values, powers, len)
            };
        let (powers, row_weights, row_values, single_row) = match op {
            Op::Linear(_) | Op::Argmax(_) => {
                let op = op.checked_layer().expect("a layer proved with the check");
                let shape = check_shape(op);
                let powers = CheckPowers::new(challenge, shape);
                let weights: Vec<&[M31]> = (0..shape.w_cols as u32)
                    .map(|t| of_check(&weight_column_name(t)))
                    .collect();
                let row_weights = fold_columns(&weights, &powers.w, len);
                let row_values = fold_read(&layer.check_x, &real_column_name, &powers.x);
                (powers, row_weights, row_values, shape.single_row())
            }
            Op::Dot(_) | Op::Softmax(_) => {
                let shape = match op {
                    Op::Dot(op) => op.shape(),
                    Op::Softmax(op) => op.shape(),
                    _ => unreachable!("matched above"),
                };
                let powers = CheckPowers::new(challenge, shape);
                let row_a = fold_read(&layer.dot_a, &|t| Side::A.real_column(t), &powers.w);
                let row_b = fold_read(&layer.dot_b, &|t| Side::B.real_column(t), &powers.x);
                // Always with running columns: see `DotCheckEval`.
                (powers, row_a, row_b, false)
            }
            _ => unreachable!("an operation with no check"),
        };
        let selector = |name: &str| match single_row {
            true => Vec::new(),
            false => of_check(name).to_vec(),
        };
        let mut inputs = Self {
            challenge,
            row_weights,
            row_values,
            single_row,
            keep: selector("keep"),
            last: selector("last"),
            w_step: powers.w_step,
            x_step: powers.x_step,
            next: of_check("next").to_vec(),
            group_step: powers.group_step,
            products: Vec::new(),
            terms: match op {
                Op::Softmax(_) => acc.clone(),
                _ => acc
                    .iter()
                    .zip(of_rescale("bias"))
                    .map(|(&acc, &bias)| acc - bias)
                    .collect(),
            },
            step: of_rescale("step").to_vec(),
            matmul_end: check_rows.real - 1,
            rescale_end: rescale_rows.real - 1,
        };
        let (group_weights, group_values) = inputs.group_columns();
        inputs.products = inputs.products_of(&group_weights, &group_values);
        inputs
    }

    /// The running weights and values of each group, as an honest prover
    /// commits to them. Empty when a group is a single row.
    pub fn group_columns(&self) -> (Vec<SecureField>, Vec<SecureField>) {
        if self.single_row {
            return (Vec::new(), Vec::new());
        }
        (
            horner_column(self.row_weights.iter().copied(), &self.keep, self.w_step),
            horner_column(self.row_values.iter().copied(), &self.keep, self.x_step),
        )
    }

    /// The product each row adds to the running sum, for given running
    /// columns: the group's two sides multiplied on its last row.
    pub fn products_of(
        &self,
        group_weights: &[SecureField],
        group_values: &[SecureField],
    ) -> Vec<SecureField> {
        if self.single_row {
            return self
                .row_weights
                .iter()
                .zip(&self.row_values)
                .map(|(&w, &x)| w * x)
                .collect();
        }
        group_weights
            .iter()
            .zip(group_values)
            .zip(&self.last)
            .map(|((&w, &x), &last)| w * x * last)
            .collect()
    }

    /// What an honest prover commits to. If the rescale table's
    /// accumulators are not the products, its sum ends somewhere other than
    /// the matmul check table's, and the bus does not balance.
    pub fn honest(&self) -> CheckTrace {
        let (group_weights, group_values) = self.group_columns();
        CheckTrace {
            group_weights,
            group_values,
            matmul_sum: grouped_matmul_sum_column(&self.products, &self.next, self.group_step),
            rescale_sum: rescale_sum_column(&self.terms, &self.step, self.challenge),
        }
    }
}

fn extension_evaluations(values: &[SecureField]) -> Vec<Evaluation> {
    extension_columns(values)
        .into_iter()
        .map(evaluation)
        .collect()
}

// ---------------------------------------------------------------------------
// LogUp trace generation
// ---------------------------------------------------------------------------

/// A bus entry's multiplicity: one at every row, a stored column's value,
/// or its negative.
pub enum Num {
    One,
    Col(BaseColumn),
    NegCol(BaseColumn),
}

/// One element of a bus tuple: the same at every row, or a stored column's
/// value.
pub enum Val {
    Const(M31),
    Col(BaseColumn),
}

/// A bus id that is a constant of the table.
fn konst(id: u32) -> Val {
    Val::Const(m31(id))
}

/// A column of values in row order.
fn col(values: &[M31]) -> Val {
    Val::Col(column(values))
}

/// The most elements a bus tuple has.
const MAX_TUPLE: usize = 6;

/// One bus entry of a table: what the constraints declare with
/// `add_to_relation`, over stored columns. The first value is the id.
pub struct Entry {
    pub num: Num,
    pub values: Vec<Val>,
}

impl Entry {
    /// A tuple `(id, a, b)`.
    fn new(num: Num, id: Val, a: &[M31], b: &[M31]) -> Self {
        Self {
            num,
            values: vec![id, col(a), col(b)],
        }
    }

    fn range(value: &[M31]) -> Self {
        Self {
            num: Num::One,
            values: vec![konst(bus::RANGE8), col(value), Val::Const(M31::zero())],
        }
    }

    /// A layer's matmul sum under its key: `(CLAIM, key, s0, s1, s2, s3)`.
    fn claim(num: Num, key: &[M31], sum: &[SecureField]) -> Self {
        let mut values = vec![konst(bus::CLAIM), col(key)];
        values.extend(extension_columns(sum).map(Val::Col));
        Self { num, values }
    }

    /// A position's sums and divisor: `(root_bus, run, sum, squares, divisor)`.
    fn root(num: Num, id: &[M31], run: &[M31], values: [&[M31]; 3]) -> Self {
        let mut tuple = vec![col(id), col(run)];
        tuple.extend(values.map(col));
        Self { num, values: tuple }
    }

    fn packed(&self, vec_row: usize, relation: &Bus) -> (PackedQM31, PackedQM31) {
        let numerator = match &self.num {
            Num::One => PackedQM31::one(),
            Num::Col(col) => col.data[vec_row].into(),
            Num::NegCol(col) => (-col.data[vec_row]).into(),
        };
        let mut tuple = [PackedM31::broadcast(M31::zero()); MAX_TUPLE];
        for (slot, value) in tuple.iter_mut().zip(&self.values) {
            *slot = match value {
                Val::Const(c) => PackedM31::broadcast(*c),
                Val::Col(col) => col.data[vec_row],
            };
        }
        let denominator: PackedQM31 = relation.combine(&tuple[..self.values.len()]);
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
pub(crate) fn logup_in_pairs(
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

/// One column of a table from its operations' columns, each as long as the
/// operation's run of rows, one after another.
fn across<'a>(blocks: &[Block], of_op: impl Fn(usize) -> &'a Vec<M31>) -> Cow<'a, [M31]> {
    for block in blocks {
        assert_eq!(of_op(block.op).len(), block.len, "operation {}", block.op);
    }
    match blocks {
        [only] => Cow::Borrowed(of_op(only.op).as_slice()),
        _ => Cow::Owned(
            blocks
                .iter()
                .flat_map(|block| of_op(block.op).iter().copied())
                .collect(),
        ),
    }
}

/// How often each entry of a table of `rows` is used, over its operations.
fn total_uses<'a>(rows: usize, uses: impl Iterator<Item = &'a Vec<M31>>) -> Vec<M31> {
    let mut total = zeros(rows);
    for of_op in uses {
        for (sum, &count) in total.iter_mut().zip(of_op) {
            *sum += count;
        }
    }
    total
}

/// One table's main-trace columns, in the order its constraints ask for
/// them.
fn main_columns<'a>(
    spec: &TableSpec,
    blocks: &[Block],
    layout: &Layout,
    traces: &'a Traces,
) -> Vec<Cow<'a, [M31]>> {
    let layer = |op: usize| &traces.layers[op];
    match *spec {
        TableSpec::Input { .. } => vec![Cow::Borrowed(traces.input_value.as_slice())],
        TableSpec::Length { .. } => vec![Cow::Borrowed(traces.length_bits.as_slice())],
        TableSpec::Mac { .. } => vec![
            across(blocks, |op| &layer(op).mac_x),
            across(blocks, |op| &layer(op).mac_acc),
        ],
        TableSpec::MatmulCheck { x_cols, .. } => (0..x_cols as usize)
            .map(|t| across(blocks, move |op| &layer(op).check_x[t]))
            .collect(),
        TableSpec::DotCheck { a_cols, b_cols, .. } => {
            let a = (0..a_cols as usize).map(|t| across(blocks, move |op| &layer(op).dot_a[t]));
            let b = (0..b_cols as usize).map(|t| across(blocks, move |op| &layer(op).dot_b[t]));
            a.chain(b).collect()
        }
        TableSpec::Softmax { cols, padded, .. } => {
            let cols = cols as usize;
            let mut columns = Vec::with_capacity(5 * cols + 3);
            columns
                .extend((0..cols).map(|t| across(blocks, move |op| &layer(op).softmax.score[t])));
            columns
                .extend((0..cols).map(|t| across(blocks, move |op| &layer(op).softmax.weight[t])));
            columns.extend(
                (0..cols).map(|t| across(blocks, move |op| &layer(op).softmax.selector[t])),
            );
            columns.push(across(blocks, |op| &layer(op).softmax.max));
            columns.push(across(blocks, |op| &layer(op).softmax.count));
            columns.push(across(blocks, |op| &layer(op).softmax.total));
            if padded {
                columns.extend(
                    (0..cols).map(|t| across(blocks, move |op| &layer(op).softmax.live[t])),
                );
                columns
                    .extend((0..cols).map(|t| across(blocks, move |op| &layer(op).softmax.on[t])));
            }
            columns
        }
        TableSpec::LayerNorm {
            wide: true, bits, ..
        } => (0..wide_norm::norm_width(bits))
            .map(|i| across(blocks, move |op| &layer(op).wide_norm[i]))
            .collect(),
        TableSpec::Root { wide: true, .. } => (0..wide_norm::ROOT_WIDTH)
            .map(|i| across(blocks, move |op| &layer(op).wide_root[i]))
            .collect(),
        TableSpec::LayerNorm { bits, .. } => {
            let limbs = LimbPlan::new(bits).n_limbs;
            let mut columns = vec![
                across(blocks, |op| &layer(op).norm.x),
                across(blocks, |op| &layer(op).norm.sum_so_far),
                across(blocks, |op| &layer(op).norm.squares),
                across(blocks, |op| &layer(op).norm.sum),
                across(blocks, |op| &layer(op).norm.divisor),
            ];
            columns.extend(
                (0..limbs).map(|i| across(blocks, move |op| &layer(op).norm.above_limbs[i])),
            );
            columns.extend(
                (0..limbs).map(|i| across(blocks, move |op| &layer(op).norm.below_limbs[i])),
            );
            columns.push(across(blocks, |op| &layer(op).norm.y_sat));
            columns.push(across(blocks, |op| &layer(op).norm.y));
            columns
        }
        TableSpec::Root { .. } => {
            let mut columns = Vec::new();
            for (part, (_, plan)) in RootTrace::default().limbs().into_iter().enumerate() {
                columns.extend(
                    (0..plan.n_limbs)
                        .map(|i| across(blocks, move |op| &layer(op).root.limbs()[part].0[i])),
                );
            }
            columns.push(across(blocks, |op| &layer(op).root.divisor));
            columns
        }
        TableSpec::Division { limbs, .. } => {
            let limbs = limbs as usize;
            let mut columns = vec![
                across(blocks, |op| &layer(op).division.acc),
                across(blocks, |op| &layer(op).division.total),
            ];
            columns.extend(
                (0..limbs).map(|i| across(blocks, move |op| &layer(op).division.r_limbs[i])),
            );
            columns.extend(
                (0..limbs).map(|i| across(blocks, move |op| &layer(op).division.gap_limbs[i])),
            );
            columns.push(across(blocks, |op| &layer(op).division.y_sat));
            columns.push(across(blocks, |op| &layer(op).division.y));
            columns
        }
        TableSpec::Rescale { shift, q_bits, .. } => {
            let (r_plan, q_plan) = rescale_limb_plans(shift, q_bits);
            let mut columns = vec![across(blocks, |op| &layer(op).rescale.acc)];
            columns.extend(
                (0..r_plan.n_limbs)
                    .map(|i| across(blocks, move |op| &layer(op).rescale.r_limbs[i])),
            );
            columns.extend(
                (0..q_plan.n_limbs)
                    .map(|i| across(blocks, move |op| &layer(op).rescale.q_limbs[i])),
            );
            columns.push(across(blocks, |op| &layer(op).rescale.b_lo));
            columns.push(across(blocks, |op| &layer(op).rescale.b_hi));
            columns.extend(
                (0..q_plan.n_limbs)
                    .map(|i| across(blocks, move |op| &layer(op).rescale.d_limbs[i])),
            );
            columns.push(across(blocks, |op| &layer(op).rescale.y_sat));
            columns.push(across(blocks, |op| &layer(op).rescale.y));
            columns
        }
        TableSpec::Argmax { d_bits, .. } => {
            let mut columns = vec![
                across(blocks, |op| &layer(op).argmax.acc),
                across(blocks, |op| &layer(op).argmax.m),
                across(blocks, |op| &layer(op).argmax.s),
                across(blocks, |op| &layer(op).argmax.c),
                across(blocks, |op| &layer(op).argmax.k),
            ];
            columns.extend(
                (0..argmax_distance_plan(d_bits).n_limbs)
                    .map(|i| across(blocks, move |op| &layer(op).argmax.d_limbs[i])),
            );
            columns
        }
        TableSpec::Add { distance_bits, .. } => {
            let mut columns = vec![
                across(blocks, |op| &layer(op).add.a),
                across(blocks, |op| &layer(op).add.b),
                across(blocks, |op| &layer(op).add.b_lo),
                across(blocks, |op| &layer(op).add.b_hi),
            ];
            columns.extend(
                (0..add_distance_plan(distance_bits).n_limbs)
                    .map(|i| across(blocks, move |op| &layer(op).add.d_limbs[i])),
            );
            columns.push(across(blocks, |op| &layer(op).add.y_sat));
            columns.push(across(blocks, |op| &layer(op).add.y));
            columns
        }
        TableSpec::ScaledAdd { .. } => vec![
            across(blocks, |op| &layer(op).add.a),
            across(blocks, |op| &layer(op).add.b),
        ],
        TableSpec::Product { .. } | TableSpec::Rotary { .. } => vec![
            across(blocks, |op| &layer(op).add.a),
            across(blocks, |op| &layer(op).add.b),
            across(blocks, |op| &layer(op).add.acc),
        ],
        TableSpec::MaxPool { window, .. } => {
            let window = window as usize;
            let mut columns: Vec<_> = (0..window)
                .map(|t| across(blocks, move |op| &layer(op).pool.x[t]))
                .collect();
            columns
                .extend((0..window).map(|t| across(blocks, move |op| &layer(op).pool.selector[t])));
            columns.push(across(blocks, |op| &layer(op).pool.max));
            columns.push(across(blocks, |op| &layer(op).pool.y));
            columns
        }
        TableSpec::Copy { .. } => vec![across(blocks, |op| &layer(op).copy)],
        // Its values are preprocessed.
        TableSpec::Constant { .. } => vec![],
        TableSpec::Embedding { .. } => vec![
            across(blocks, |op| &layer(op).embedding.id),
            across(blocks, |op| &layer(op).embedding.value),
        ],
        TableSpec::Entries { part, .. } => vec![across(blocks, move |op| {
            &layer(op).entries_mult[part as usize]
        })],
        // How often each entry is used, over every operation that uses the
        // table.
        TableSpec::Activation { id, bits } => vec![Cow::Owned(total_uses(
            1 << bits,
            traces
                .layers
                .iter()
                .zip(&layout.activation)
                .filter(|(_, &table)| table == Some(id))
                .map(|(layer, _)| &layer.activation_mult),
        ))],
        TableSpec::Exponential { id } => vec![Cow::Owned(total_uses(
            BYTE_TABLE_ROWS,
            traces
                .layers
                .iter()
                .zip(&layout.exponential)
                .filter(|(_, &table)| table == Some(id))
                .map(|(layer, _)| &layer.exponential_mult),
        ))],
        TableSpec::Range {} => vec![Cow::Borrowed(traces.range_mult.as_slice())],
    }
}

/// The values a set of limb columns looks up in the Range table, from the
/// table's own columns: each limb, and the scaled top limb if the plan calls
/// for it.
fn limb_entries(limbs: &[Cow<[M31]>], plan: LimbPlan) -> Vec<Entry> {
    let mut entries: Vec<Entry> = limbs.iter().map(|limb| Entry::range(limb)).collect();
    if plan.needs_scaled_lookup() {
        let scale = m31(plan.top_scale());
        let scaled: Vec<M31> = limbs[plan.n_limbs - 1].iter().map(|&l| l * scale).collect();
        entries.push(Entry::range(&scaled));
    }
    entries
}

/// One table's bus entries, from its preprocessed columns, its main-trace
/// columns as [`main_columns`] gives them, and its running sum if it has one.
/// The list mirrors, entry for entry, what the table's constraints declare.
fn bus_entries(
    spec: &TableSpec,
    pre: &TablePre,
    main: &[Cow<[M31]>],
    running_sum: Option<&[SecureField]>,
) -> Vec<Entry> {
    match *spec {
        TableSpec::Input { .. } => vec![
            Entry::new(
                read(pre.col("is_real")),
                konst(bus::PUBLIC_INPUT),
                pre.col("idx"),
                &main[0],
            ),
            Entry::new(
                emit(pre.col("read_count")),
                konst(bus::tensor(0)),
                pre.col("idx"),
                &main[0],
            ),
        ],
        TableSpec::Mac { op, input, .. } => vec![
            Entry::new(
                read(pre.col("is_real")),
                konst(bus::tensor(input)),
                pre.col("in_idx"),
                &main[0],
            ),
            Entry::new(
                emit(pre.col("is_last")),
                konst(bus::accumulator(op)),
                pre.col("out_idx"),
                &main[1],
            ),
        ],
        TableSpec::MatmulCheck { .. } => {
            let mut entries: Vec<Entry> = main
                .iter()
                .enumerate()
                .map(|(t, x)| {
                    Entry::new(
                        read(pre.col(&real_column_name(t as u32))),
                        col(pre.col("src")),
                        pre.col(&index_column_name(t as u32)),
                        x,
                    )
                })
                .collect();
            entries.push(Entry::claim(
                emit(pre.col("end")),
                pre.col("key"),
                running_sum.expect("a matmul check table has a running sum"),
            ));
            entries
        }
        TableSpec::DotCheck { a_cols, .. } => {
            // The order of `main_columns`.
            let (a, b) = main.split_at(a_cols as usize);
            let mut entries = Vec::with_capacity(main.len() + 1);
            for (side, tensor, cells) in [(Side::A, "a_tensor", a), (Side::B, "b_tensor", b)] {
                entries.extend(cells.iter().enumerate().map(|(t, x)| {
                    Entry::new(
                        read(pre.col(&side.real_column(t as u32))),
                        col(pre.col(tensor)),
                        pre.col(&side.index_column(t as u32)),
                        x,
                    )
                }));
            }
            entries.push(Entry::claim(
                emit(pre.col("end")),
                pre.col("key"),
                running_sum.expect("a dot check table has a running sum"),
            ));
            entries
        }
        TableSpec::Rescale {
            shift,
            q_bits,
            matmul,
            ..
        } => {
            let (r_plan, q_plan) = rescale_limb_plans(shift, q_bits);
            let (nr, nq) = (r_plan.n_limbs, q_plan.n_limbs);
            // The order of `main_columns`.
            let acc = &main[0];
            let r_limbs = &main[1..1 + nr];
            let q_limbs = &main[1 + nr..1 + nr + nq];
            let d_limbs = &main[3 + nr + nq..3 + nr + 2 * nq];
            let y_sat = &main[3 + nr + 2 * nq];
            let y = &main[4 + nr + 2 * nq];
            assert_eq!(main.len(), 5 + nr + 2 * nq);
            let mut entries = Vec::new();
            // By rows the accumulator crosses the bus. With the matmul check
            // it does not: the sums link it.
            if matmul == Matmul::Rows {
                entries.push(Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("acc_bus")),
                    pre.col("out_idx"),
                    acc,
                ));
            }
            entries.extend(limb_entries(r_limbs, r_plan));
            entries.extend(limb_entries(q_limbs, q_plan));
            entries.extend(limb_entries(d_limbs, q_plan));
            entries.push(Entry::new(Num::One, col(pre.col("act")), y_sat, y));
            entries.push(Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("out_idx"),
                y,
            ));
            if matmul == Matmul::Check {
                entries.push(Entry::claim(
                    read(pre.col("is_end")),
                    pre.col("tensor"),
                    running_sum.expect("a checked rescale table has a running sum"),
                ));
            }
            entries
        }
        TableSpec::Argmax { d_bits, .. } => {
            let plan = argmax_distance_plan(d_bits);
            // The order of `main_columns`.
            let (k, d_limbs) = (&main[4], &main[5..]);
            assert_eq!(d_limbs.len(), plan.n_limbs);
            let mut entries = limb_entries(d_limbs, plan);
            entries.push(Entry::new(
                emit(pre.col("last")),
                col(pre.col("tensor")),
                pre.col("position"),
                k,
            ));
            entries.push(Entry::claim(
                read(pre.col("is_end")),
                pre.col("tensor"),
                running_sum.expect("an argmax table has a running sum"),
            ));
            entries
        }
        TableSpec::Add { distance_bits, .. } => {
            let d_plan = add_distance_plan(distance_bits);
            let [a, b, _, _, rest @ ..] = main else {
                unreachable!("an add table has its two values and two bits first")
            };
            let [d_limbs @ .., y_sat, y] = rest else {
                unreachable!("an add table ends with its saturated value and its output")
            };
            assert_eq!(d_limbs.len(), d_plan.n_limbs);
            let mut entries = vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("a_tensor")),
                    pre.col("idx"),
                    a,
                ),
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("b_tensor")),
                    pre.col("idx"),
                    b,
                ),
            ];
            entries.extend(limb_entries(d_limbs, d_plan));
            entries.push(Entry::new(Num::One, col(pre.col("act")), y_sat, y));
            entries.push(Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("idx"),
                y,
            ));
            entries
        }
        TableSpec::ScaledAdd {
            shift_a, shift_b, ..
        } => {
            let [a, b] = main else {
                unreachable!("a scaled add table has two columns")
            };
            // The sum the constraints state as an expression.
            let (scale_a, scale_b) = (m31(1 << shift_a), m31(1 << shift_b));
            let sum: Vec<M31> = a
                .iter()
                .zip(b.iter())
                .map(|(&a, &b)| a * scale_a + b * scale_b)
                .collect();
            vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("a_tensor")),
                    pre.col("idx"),
                    a,
                ),
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("b_tensor")),
                    pre.col("idx"),
                    b,
                ),
                Entry::new(
                    emit(pre.col("is_real")),
                    col(pre.col("acc_bus")),
                    pre.col("idx"),
                    &sum,
                ),
            ]
        }
        TableSpec::Rotary { .. } => {
            let [a, b, acc] = main else {
                unreachable!("a rotary table has three columns")
            };
            vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("src")),
                    pre.col("idx"),
                    a,
                ),
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("src")),
                    pre.col("partner"),
                    b,
                ),
                Entry::new(
                    emit(pre.col("is_real")),
                    col(pre.col("acc_bus")),
                    pre.col("idx"),
                    acc,
                ),
            ]
        }
        TableSpec::Product { .. } => {
            let [a, b, acc] = main else {
                unreachable!("a product table has three columns")
            };
            vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("a_tensor")),
                    pre.col("idx"),
                    a,
                ),
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("b_tensor")),
                    pre.col("idx"),
                    b,
                ),
                Entry::new(
                    emit(pre.col("is_real")),
                    col(pre.col("acc_bus")),
                    pre.col("idx"),
                    acc,
                ),
            ]
        }
        TableSpec::MaxPool { window, .. } => {
            let window = window as usize;
            // The order of `main_columns`.
            let x = &main[..window];
            let max = &main[2 * window];
            let y = &main[2 * window + 1];
            assert_eq!(main.len(), 2 * window + 2);
            let mut entries: Vec<Entry> = x
                .iter()
                .enumerate()
                .map(|(t, x)| {
                    Entry::new(
                        read(pre.col(&real_column_name(t as u32))),
                        col(pre.col("src")),
                        pre.col(&index_column_name(t as u32)),
                        x,
                    )
                })
                .collect();
            for x in x {
                let distance: Vec<M31> = max.iter().zip(x.iter()).map(|(&m, &x)| m - x).collect();
                entries.push(Entry::range(&distance));
            }
            entries.push(Entry::new(Num::One, col(pre.col("act")), max, y));
            entries.push(Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("idx"),
                y,
            ));
            entries
        }
        TableSpec::Length { .. } => vec![
            Entry::new(
                read(pre.col("is_real")),
                konst(bus::LENGTH),
                pre.col("position"),
                &main[0],
            ),
            Entry::new(
                emit(pre.col("reads")),
                konst(bus::LIVE),
                pre.col("position"),
                &main[0],
            ),
        ],
        TableSpec::Softmax { cols, padded, .. } => {
            // The order of `main_columns`.
            let cols = cols as usize;
            let (score, weight) = (&main[..cols], &main[cols..2 * cols]);
            let (max, total) = (&main[3 * cols], &main[3 * cols + 2]);
            let (live, on) = match padded {
                true => (&main[3 * cols + 3..4 * cols + 3], &main[4 * cols + 3..]),
                false => (&main[..0], &main[..0]),
            };
            assert_eq!(main.len(), if padded { 5 * cols + 3 } else { 3 * cols + 3 });
            let mut entries = Vec::with_capacity(4 * cols + 1);
            for t in 0..cols {
                let real = pre.col(&real_column_name(t as u32));
                // A padded cell looks its weight up where it takes part.
                let looks = if padded { &on[t][..] } else { real };
                let index: Vec<M31> = pre.col("idx").iter().map(|&i| i + M31::from(t)).collect();
                let distance: Vec<M31> = max
                    .iter()
                    .zip(score[t].iter())
                    .map(|(&m, &s)| m - s)
                    .collect();
                entries.extend([
                    Entry::new(read(real), col(pre.col("src")), &index, &score[t]),
                    Entry::new(
                        read(looks),
                        col(pre.col("exponential")),
                        &distance,
                        &weight[t],
                    ),
                    Entry::new(emit(real), col(pre.col("weight_bus")), &index, &weight[t]),
                ]);
                if padded {
                    let key: Vec<M31> = pre.col("key").iter().map(|&k| k + M31::from(t)).collect();
                    entries.push(Entry::new(read(real), konst(bus::LIVE), &key, &live[t]));
                }
            }
            entries.push(Entry::new(
                emit(pre.col("uses")),
                col(pre.col("total_bus")),
                pre.col("run"),
                total,
            ));
            entries
        }
        TableSpec::Division { limbs, .. } => {
            let plan = division_limb_plan(limbs);
            let n = plan.n_limbs;
            // The order of `main_columns`.
            let (y_sat, y) = (&main[2 + 2 * n], &main[3 + 2 * n]);
            assert_eq!(main.len(), 4 + 2 * n);
            let mut entries = vec![Entry::new(
                read(pre.col("is_real")),
                col(pre.col("total_bus")),
                pre.col("run"),
                &main[1],
            )];
            entries.extend(limb_entries(&main[2..2 + n], plan));
            entries.extend(limb_entries(&main[2 + n..2 + 2 * n], plan));
            entries.push(Entry::new(Num::One, col(pre.col("act")), y_sat, y));
            entries.push(Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("out_idx"),
                y,
            ));
            entries.push(Entry::claim(
                read(pre.col("is_end")),
                pre.col("tensor"),
                running_sum.expect("a division table has a running sum"),
            ));
            entries
        }
        TableSpec::LayerNorm {
            wide: true, bits, ..
        } => wide_norm::entries(main, pre, bits),
        TableSpec::Root { wide: true, .. } => wide_norm::root_entries(main, pre),
        TableSpec::LayerNorm { bits, .. } => {
            let plan = LimbPlan::new(bits);
            let n = plan.n_limbs;
            // The order of `main_columns`.
            let [x, _, squares, sum, divisor, rest @ ..] = main else {
                unreachable!("a layer norm table has five columns before its limbs")
            };
            let (limbs, outputs) = rest.split_at(2 * n);
            let [y_sat, y] = outputs else {
                unreachable!("a layer norm table ends with its quotient and output")
            };
            let mut entries = vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("src")),
                    pre.col("idx"),
                    x,
                ),
                Entry::root(
                    emit(pre.col("last")),
                    pre.col("root_bus"),
                    pre.col("run"),
                    [sum, squares, divisor],
                ),
            ];
            entries.extend(limb_entries(&limbs[..n], plan));
            entries.extend(limb_entries(&limbs[n..], plan));
            entries.push(Entry::new(Num::One, col(pre.col("act")), y_sat, y));
            entries.push(Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("idx"),
                y,
            ));
            entries
        }
        TableSpec::Root { .. } => {
            // The columns of each set of limbs, in the order of
            // `main_columns`, and the divisor last.
            let mut at = 0;
            let sets = RootTrace::default().limbs().map(|(_, plan)| {
                let set = &main[at..at + plan.n_limbs];
                at += plan.n_limbs;
                (set, plan)
            });
            assert_eq!(main.len(), at + 1);
            let value = |set: &[Cow<[M31]>], offset: i64| -> Vec<M31> {
                (0..set[0].len())
                    .map(|row| {
                        let limbs = set.iter().enumerate();
                        let whole = limbs.fold(M31::zero(), |sum, (i, limb)| {
                            sum + limb[row] * m31(1 << (8 * i))
                        });
                        whole - felt(offset)
                    })
                    .collect()
            };
            let (sum, squares) = (value(sets[0].0, ROOT_SUM_OFFSET), value(sets[1].0, 0));
            let mut entries = vec![Entry::root(
                read(pre.col("is_real")),
                pre.col("root_bus"),
                pre.col("run"),
                [&sum, &squares, &main[at]],
            )];
            for (set, plan) in sets {
                entries.extend(limb_entries(set, plan));
            }
            entries
        }
        TableSpec::Copy { .. } => vec![
            Entry::new(
                read(pre.col("is_real")),
                col(pre.col("src")),
                pre.col("src_idx"),
                &main[0],
            ),
            Entry::new(
                emit(pre.col("read_count")),
                col(pre.col("tensor")),
                pre.col("idx"),
                &main[0],
            ),
        ],
        TableSpec::Constant { .. } => vec![Entry::new(
            emit(pre.col("read_count")),
            col(pre.col("tensor")),
            pre.col("idx"),
            pre.col("value"),
        )],
        TableSpec::Exponential { id } => vec![Entry::new(
            emit(&main[0]),
            konst(bus::exponential(id)),
            pre.col("distance"),
            pre.col("weight"),
        )],
        TableSpec::Activation { id, .. } => vec![Entry::new(
            emit(&main[0]),
            konst(bus::activation(id)),
            pre.col("x"),
            pre.col("y"),
        )],
        TableSpec::Embedding { .. } => {
            let [id, value] = main else {
                unreachable!("an embedding table has two columns")
            };
            let key: Vec<M31> = pre
                .col("base")
                .iter()
                .zip(id.iter())
                .map(|(&base, &id)| base + id)
                .collect();
            vec![
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("src")),
                    pre.col("token"),
                    id,
                ),
                Entry::new(
                    read(pre.col("is_real")),
                    col(pre.col("entry_bus")),
                    &key,
                    value,
                ),
                Entry::new(
                    emit(pre.col("read_count")),
                    col(pre.col("tensor")),
                    pre.col("idx"),
                    value,
                ),
            ]
        }
        TableSpec::Entries { op, .. } => vec![Entry::new(
            emit(&main[0]),
            konst(bus::entry(op)),
            pre.col("key"),
            pre.col("value"),
        )],
        TableSpec::Range {} => vec![Entry {
            num: emit(&main[0]),
            values: vec![
                konst(bus::RANGE8),
                col(pre.col("value")),
                Val::Const(M31::zero()),
            ],
        }],
    }
}

/// Proves that `io.output` is the committed model's output on `io.input`,
/// for the given trace columns.
///
/// The statement and the trace are separate arguments so that tests can
/// claim something the trace does not support.
///
/// This prepares the model and proves once. To prove several inputs of one
/// model, prepare it once with [`ModelProver::new`].
pub fn prove(
    model: &Model,
    config: PcsConfig,
    io: &PublicIo,
    traces: &Traces,
) -> Result<Proof, ProvingError> {
    prove_timed(model, config, io, traces).map(|(proof, _)| proof)
}

/// Where the time of one proof went. The four parts are everything proving
/// does, in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProveTimings {
    /// Building and committing the preprocessed columns, which depend on the
    /// model alone. Next to nothing for a proof from a [`ModelProver`] that
    /// was prepared beforehand.
    pub preprocessed: Duration,
    /// Building and committing the main trace.
    pub main: Duration,
    /// Building and committing the interaction trace: the lookup columns and
    /// the matmul check's running columns.
    pub interaction: Duration,
    /// The proof library's own `prove`: evaluating the constraints, the
    /// out-of-domain openings, FRI, proof of work and the query openings.
    pub stark: Duration,
}

/// [`prove`], also reporting where the time went. For measurement.
pub fn prove_timed(
    model: &Model,
    config: PcsConfig,
    io: &PublicIo,
    traces: &Traces,
) -> Result<(Proof, ProveTimings), ProvingError> {
    let prepared = ModelProver::new(model, config).expect("a model this prover can lay out");
    let (proof, mut timings) = prepared.prove_timed(io, traces)?;
    timings.preprocessed += prepared.prepared_in;
    Ok((proof, timings))
}

/// A model made ready to prove: everything a proof needs that depends on
/// the model and the proof parameters alone.
///
/// That is the preprocessed columns and their committed tree. Building them
/// is work every proof of the model shares, so a caller with several inputs
/// prepares the model once and proves each input from it. A proof made this
/// way is byte for byte the proof [`prove`] makes.
pub struct ModelProver<'a> {
    model: &'a Model,
    config: PcsConfig,
    tables: Vec<TableSpec>,
    layout: Layout,
    pre: Preprocessed,
    committed: Committed,
    /// Threads for this crate's own column building.
    threads: usize,
    /// How long preparing took.
    pub prepared_in: Duration,
}

/// The preprocessed tree as one backend holds it, with the twiddles every
/// tree of a proof is made with.
struct Tree<B: ProverBackend> {
    twiddles: TwiddleTree<B>,
    tree: CommitmentTreeProver<B, Blake2sMerkleChannel>,
}

impl<B: ProverBackend> Tree<B> {
    /// Commits the preprocessed columns: the same steps, with the same
    /// settings, as the library takes when it is handed columns to commit.
    fn new(columns: Vec<Evaluation>, max_log: u32, config: PcsConfig) -> Self {
        let twiddles = twiddles_on::<B>(max_log, config.fri_config.log_blowup_factor);
        let columns = columns.into_iter().map(on::<B>).collect();
        let polynomials = B::interpolate_columns(columns, &twiddles);
        let tree = CommitmentTreeProver::new(
            polynomials,
            config.fri_config.log_blowup_factor,
            &twiddles,
            false,
            config.lifting_log_size,
            &BaseColumnPool::new(),
        );
        Self { twiddles, tree }
    }
}

/// A model's preprocessed tree, on the backend the model was prepared for.
enum Committed {
    Simd(Tree<SimdBackend>),
    #[cfg(feature = "tinygrad-backend")]
    Tinygrad(Tree<crate::backend::TinygradBackend>),
}

impl<'a> ModelProver<'a> {
    /// Builds and commits the model's preprocessed columns. Refuses a model
    /// this prover cannot lay out.
    pub fn new(model: &'a Model, config: PcsConfig) -> Result<Self, String> {
        Self::with_threads(model, config, worker_threads())
    }

    /// [`ModelProver::new`] with a given number of threads for this crate's
    /// own work. The proofs do not depend on it.
    pub fn with_threads(
        model: &'a Model,
        config: PcsConfig,
        threads: usize,
    ) -> Result<Self, String> {
        Self::on_backend(model, config, threads, BackendChoice::from_environment()?)
    }

    /// [`ModelProver::with_threads`] on a given backend of the proof
    /// library. The commitment and the proofs do not depend on it: a backend
    /// is how they are computed, and a test holds each backend's proofs to
    /// the SIMD backend's, byte for byte.
    pub fn on_backend(
        model: &'a Model,
        config: PcsConfig,
        threads: usize,
        backend: BackendChoice,
    ) -> Result<Self, String> {
        let start = Instant::now();
        check_provable(model)?;
        let tables = table_specs(model);
        // Checked again with the commitment. Here it comes before the work.
        let bits = match tables.get(1) {
            Some(TableSpec::Length { .. }) => model.text_positions().unwrap_or(0),
            _ => 0,
        };
        validate_bus_entries(&tables, model.n_in() + model.n_out() + bits)?;
        let max_log = tables.iter().map(TableSpec::log_size).max().unwrap();
        let layout = Layout::new(model, &tables);
        // Before the work, and before anything asks the backend to hash.
        #[cfg(feature = "tinygrad-backend")]
        if backend == BackendChoice::Tinygrad {
            crate::backend::TinygradBackend::ready()?;
        }
        let pre = Preprocessed::new(model, &tables, &layout, threads);
        let columns = pre.evaluations(threads);
        let committed = match backend {
            BackendChoice::Simd => Committed::Simd(Tree::new(columns, max_log, config)),
            #[cfg(feature = "tinygrad-backend")]
            BackendChoice::Tinygrad => Committed::Tinygrad(Tree::new(columns, max_log, config)),
        };
        Ok(Self {
            model,
            config,
            tables,
            layout,
            pre,
            committed,
            threads,
            prepared_in: start.elapsed(),
        })
    }

    /// The backend the model was prepared for, and is proved on.
    pub fn backend(&self) -> BackendChoice {
        match self.committed {
            Committed::Simd(_) => BackendChoice::Simd,
            #[cfg(feature = "tinygrad-backend")]
            Committed::Tinygrad(_) => BackendChoice::Tinygrad,
        }
    }

    /// The root of the preprocessed tree: the model commitment's root.
    pub fn root(&self) -> Blake2sHash {
        match &self.committed {
            Committed::Simd(held) => held.tree.commitment.root(),
            #[cfg(feature = "tinygrad-backend")]
            Committed::Tinygrad(held) => held.tree.commitment.root(),
        }
    }

    /// The model's tables, in the order they are committed.
    pub fn tables(&self) -> &[TableSpec] {
        &self.tables
    }

    /// The model commitment, under the named parameter set. The name must
    /// be the name of the parameters this model was prepared with.
    pub fn commitment(&self, parameters: &str) -> Result<Commitment, String> {
        if named_parameters(parameters) != Some(self.config) {
            return Err(format!(
                "the model was not prepared with the proof parameters {parameters:?}"
            ));
        }
        let commitment = Commitment {
            schema_version: SCHEMA_VERSION,
            arithmetizer: ARITHMETIZER.into(),
            field: FIELD.into(),
            hash: HASH.into(),
            quantization: self.model.quantization().into(),
            statement: STATEMENT.into(),
            parameters: parameters.into(),
            config: self.config,
            preprocessed_root: self.root(),
            public_input: PublicTensor {
                name: self.model.input_name().into(),
                len: self.model.n_in(),
                vocab: self.model.vocab(),
                pad: self.model.pad(),
                tokens: self.model.text_tokens(),
                bits: self.model.input_bits(),
            },
            public_output: PublicTensor {
                name: self.model.output_name().into(),
                len: self.model.n_out(),
                vocab: self.model.choices(),
                pad: None,
                tokens: None,
                bits: self.model.output_bits(),
            },
            tables: self.tables.clone(),
            info: self
                .model
                .ops
                .iter()
                .map(|op| {
                    let rescale = op.rescale();
                    OpInfo {
                        name: op.name().into(),
                        kind: match op {
                            Op::Linear(op) if op.conv.is_some() => "conv2d",
                            Op::Linear(_) => "linear",
                            Op::Add(_) => "add",
                            Op::Product(_) => "product",
                            Op::Rotary(_) => "rotary",
                            Op::Embedding(_) => "embedding",
                            Op::MaxPool(_) => "max_pool2d",
                            Op::Dot(_) => "channel_dot",
                            Op::Softmax(_) => "softmax_average",
                            Op::Norm(_) => "layer_norm",
                            Op::Copy(op) => match op.kind {
                                CopyKind::Concat => "concat",
                                CopyKind::Take => "take",
                            },
                            Op::Constant(_) => "constant",
                            Op::Argmax(_) => "argmax",
                        }
                        .into(),
                        n_in: match op {
                            Op::Copy(op) => op.input_lens.iter().sum(),
                            Op::Constant(_) => 0,
                            _ => op.input_lens()[0],
                        },
                        n_in_b: match op {
                            Op::Dot(_) | Op::Softmax(_) => Some(op.input_lens()[1]),
                            _ => None,
                        },
                        n_out: op.n_out(),
                        shift: rescale.map(|(shift, _)| shift),
                        q_bits: rescale.map(|(_, q_bits)| q_bits),
                    }
                })
                .collect(),
        };
        commitment.validate()?;
        Ok(commitment)
    }

    /// Proves that `io.output` is the model's output on `io.input`, for the
    /// given trace columns.
    pub fn prove(&self, io: &PublicIo, traces: &Traces) -> Result<Proof, ProvingError> {
        self.prove_timed(io, traces).map(|(proof, _)| proof)
    }

    /// [`ModelProver::prove`], also reporting where the time went.
    pub fn prove_timed(
        &self,
        io: &PublicIo,
        traces: &Traces,
    ) -> Result<(Proof, ProveTimings), ProvingError> {
        let mut timings = ProveTimings::default();
        let proof = self.prove_with(io, traces, &mut |_, _, _| {}, &mut timings)?;
        Ok((proof, timings))
    }

    /// [`ModelProver::prove`], with a hook that is handed each checked
    /// layer's challenge-dependent columns before they are committed. Those
    /// columns do not exist until the challenge is drawn, so this is the
    /// only place a test can alter them.
    fn prove_with(
        &self,
        io: &PublicIo,
        traces: &Traces,
        alter_check: &mut dyn FnMut(usize, &CheckInputs, &mut CheckTrace),
        timings: &mut ProveTimings,
    ) -> Result<Proof, ProvingError> {
        match &self.committed {
            Committed::Simd(held) => self.prove_on(held, io, traces, alter_check, timings),
            #[cfg(feature = "tinygrad-backend")]
            Committed::Tinygrad(held) => self.prove_on(held, io, traces, alter_check, timings),
        }
    }

    /// [`ModelProver::prove_with`] on the backend the preprocessed tree is
    /// held by. This crate's own columns are built as they always were, in
    /// host memory, and handed to the backend to commit.
    fn prove_on<B: ProverBackend>(
        &self,
        held: &Tree<B>,
        io: &PublicIo,
        traces: &Traces,
        alter_check: &mut dyn FnMut(usize, &CheckInputs, &mut CheckTrace),
        timings: &mut ProveTimings,
    ) -> Result<Proof, ProvingError> {
        let mut clock = Instant::now();
        // The time since the last call, which becomes the next part's start.
        let mut lap = move || {
            let now = Instant::now();
            let elapsed = now - clock;
            clock = now;
            elapsed
        };
        let (model, tables, pre, threads) = (self.model, &self.tables, &self.pre, self.threads);
        let layout = &self.layout;
        let n_ops = model.ops.len();
        assert_eq!(traces.layers.len(), n_ops);

        let channel = &mut Blake2sChannel::default();
        self.config.mix_into(channel);
        let mut commitment_scheme =
            CommitmentSchemeProver::<B, Blake2sMerkleChannel>::new(self.config, &held.twiddles);

        // Tree 0: preprocessed columns, committed when the model was
        // prepared. Its root goes into the transcript here.
        commitment_scheme.commit_tree(MaybeOwned::Borrowed(&held.tree), channel);
        timings.preprocessed = lap();

        mix_statement(
            channel,
            self.model.quantization(),
            tables,
            io,
            self.model.widths(),
        );

        // Tree 1: main trace, table by table. A table's columns are its
        // operations' columns one after another.
        let main: Vec<Vec<Cow<[M31]>>> = tables
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                let columns = main_columns(spec, &layout.blocks[i], layout, traces);
                for values in &columns {
                    assert_eq!(values.len(), 1 << spec.log_size(), "{spec:?}");
                }
                columns
            })
            .collect();
        let flat: Vec<&[M31]> = main.iter().flatten().map(|column| &**column).collect();
        let committed = in_order(
            flat.len(),
            threads,
            |i| flat[i].len() as u64,
            |i| on::<B>(evaluation(column(flat[i]))),
        );
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(committed);
        tree_builder.commit(channel);
        timings.main = lap();

        // Challenges exist only from here on.
        let challenges = Challenges::draw(channel);
        let relation = &challenges.relation;

        // The running columns of the matmul check and of the dot check, for
        // the operations that have one. Each one's are computed on their own, over its own rows; the
        // hook then sees them one layer at a time, in order.
        let honest: Vec<Option<(CheckInputs, CheckTrace)>> = in_order(
            n_ops,
            threads,
            |k| {
                let layer = &traces.layers[k];
                [&layer.check_x, &layer.dot_a, &layer.dot_b]
                    .into_iter()
                    .flatten()
                    .map(|x| x.len() as u64)
                    .sum()
            },
            |k| {
                let op = &model.ops[k];
                match op {
                    Op::Linear(linear) if linear.matmul == Matmul::Check => {}
                    Op::Dot(_) | Op::Softmax(_) | Op::Argmax(_) => {}
                    _ => return None,
                }
                let place = layout.places[k];
                let rescale = place.rescale.expect("something takes its sums").0;
                let inputs = CheckInputs::new(
                    op,
                    (&pre.tables[place.main.0], layout.main(k)),
                    (&pre.tables[rescale], layout.rescale(k)),
                    &traces.layers[k],
                    challenges.matmul,
                );
                let check = inputs.honest();
                Some((inputs, check))
            },
        );
        let checks: Vec<Option<CheckTrace>> = honest
            .into_iter()
            .enumerate()
            .map(|(k, computed)| {
                let (inputs, mut check) = computed?;
                alter_check(k, &inputs, &mut check);
                assert_eq!(check.matmul_sum.len(), layout.main(k).len);
                assert_eq!(check.rescale_sum.len(), layout.rescale(k).len);
                Some(check)
            })
            .collect();

        // Tree 2: interaction trace. Within a table the running columns come
        // first and the LogUp columns after, which is the order the
        // constraints ask for them. Each table's columns are computed on
        // their own and committed in table order.
        // The tables are shared out between the threads, and a backend that
        // has threads of its own for one table is told how many are left
        // over for each.
        let within_a_table = (threads / tables.len().max(1)).max(1);
        let per_table: Vec<(Vec<Evaluation>, SecureField)> = in_order(
            tables.len(),
            threads,
            |i| 1u64 << tables[i].log_size(),
            |i| {
                let (spec, blocks) = (&tables[i], &layout.blocks[i]);
                // A running column of the table: each layer's own, one after
                // another.
                let running = |of: &dyn Fn(&CheckTrace) -> &Vec<SecureField>| -> Vec<SecureField> {
                    blocks
                        .iter()
                        .flat_map(|block| {
                            let check = checks[block.op].as_ref().expect("a checked layer");
                            assert_eq!(of(check).len(), block.len);
                            of(check).iter().copied()
                        })
                        .collect()
                };
                let mut columns = Vec::new();
                let running_sum = match *spec {
                    TableSpec::MatmulCheck { .. } => {
                        if !spec.check_shape().expect("a check table").single_row() {
                            columns.extend(extension_evaluations(&running(&|c| &c.group_weights)));
                            columns.extend(extension_evaluations(&running(&|c| &c.group_values)));
                        }
                        Some(running(&|c| &c.matmul_sum))
                    }
                    TableSpec::DotCheck { .. } => {
                        columns.extend(extension_evaluations(&running(&|c| &c.group_weights)));
                        columns.extend(extension_evaluations(&running(&|c| &c.group_values)));
                        Some(running(&|c| &c.matmul_sum))
                    }
                    TableSpec::Rescale {
                        matmul: Matmul::Check,
                        ..
                    }
                    | TableSpec::Division { .. }
                    | TableSpec::Argmax { .. } => Some(running(&|c| &c.rescale_sum)),
                    _ => None,
                };
                if let Some(sum) = &running_sum {
                    columns.extend(extension_evaluations(sum));
                }
                let entries = bus_entries(spec, &pre.tables[i], &main[i], running_sum.as_deref());
                let (logup, sum) =
                    B::lookup_columns(spec.log_size(), &entries, relation, within_a_table);
                columns.extend(logup);
                (columns, sum)
            },
        );
        let mut interaction = Vec::new();
        let mut claimed_sums = Vec::new();
        for (columns, sum) in per_table {
            interaction.extend(columns);
            claimed_sums.push(sum);
        }
        debug_assert_eq!(bus::tensor(n_ops as u32), output_tensor_id(n_ops as u32));
        channel.mix_felts(&claimed_sums);
        let mut tree_builder = commitment_scheme.tree_builder();
        tree_builder.extend_evals(interaction.into_iter().map(on::<B>).collect());
        tree_builder.commit(channel);
        timings.interaction = lap();

        let built = components(tables, &challenges, &claimed_sums);
        let provers: Vec<_> = built
            .iter()
            .zip(&claimed_sums)
            .map(|(component, &sum)| component.as_prover::<B>(sum))
            .collect();
        let provers: Vec<&dyn stwo::prover::ComponentProver<B>> =
            provers.iter().map(|prover| &**prover).collect();
        let stark_proof = stwo_prove(&provers, channel, commitment_scheme)?;
        timings.stark = lap();
        Ok(Proof {
            claimed_sums,
            stark_proof,
        })
    }
}

/// The layer normalization of a wide tensor (spec v1): the columns of its
/// layer norm table and its root table, in the order their constraints read
/// them, how they are filled, and their bus entries. See "The wide layer
/// normalization's constraints" in docs/WIDER_NUMBERS.md.
pub mod wide_norm {
    use super::*;
    use crate::air::{
        wide_shift_values, WIDE_CARRY_OFFSET, WIDE_CARRY_PLAN, WIDE_COLUMNS, WIDE_DIVISOR_PLAN,
        WIDE_NUMERATOR_OFFSET, WIDE_NUMERATOR_PLAN, WIDE_OFFSET, WIDE_REMAINDER_PLAN,
        WIDE_ROOT_PLAN, WIDE_SHIFTS, WIDE_SUM_PLAN,
    };

    // The layer norm table's columns, one for each element.
    pub const X: usize = 0;
    pub const Z_LO: usize = 1;
    pub const Z_HI: usize = 2;
    pub const SUM_SO_FAR: usize = 3;
    pub const S0: usize = 4;
    pub const S1: usize = 5;
    pub const S2: usize = 6;
    /// The position's values, on every row of it.
    pub const SUM: usize = 7;
    pub const DIVISOR: usize = 8;
    pub const POWER: usize = 9;
    pub const SCALED: usize = 10;
    pub const HALF: usize = 11;
    pub const COMPLEMENT: usize = 12;
    /// The shifted numerator's limbs, then the limbs of its bound by the
    /// shift, of the remainder and of the remainder times `2^(15 - t)`.
    pub const NUMERATOR: usize = 13;
    pub const BOUNDED: usize = NUMERATOR + WIDE_NUMERATOR_PLAN.n_limbs;
    pub const REMAINDER: usize = BOUNDED + WIDE_NUMERATOR_PLAN.n_limbs;
    pub const SCALED_REMAINDER: usize = REMAINDER + WIDE_REMAINDER_PLAN.n_limbs;
    /// The division's two distances, each of the table's width.
    pub const ABOVE: usize = SCALED_REMAINDER + WIDE_REMAINDER_PLAN.n_limbs;

    /// How many columns a layer norm table of wide tensors has, with
    /// divisions checked to `bits`; the last two are the saturated quotient
    /// and the output.
    pub const fn norm_width(bits: u32) -> usize {
        ABOVE + 2 * LimbPlan::new(bits).n_limbs + 2
    }

    // The root table's columns, one for each position: four bytes of each
    // sum, of the offset sum, the root and the distances a and 2 rho - a;
    // the carries; the shift's selectors; the shifted divisor, its
    // remainder, that scaled, the shifted divisor's distance from its
    // least; the divisor.
    pub const ROOT_S0: usize = 0;
    pub const ROOT_S1: usize = 4;
    pub const ROOT_S2: usize = 8;
    pub const ROOT_SUM: usize = 12;
    pub const ROOT_ROOT: usize = 16;
    pub const ROOT_ABOVE: usize = 20;
    pub const ROOT_BELOW: usize = 24;
    pub const ROOT_CARRIES: usize = 28;
    pub const ROOT_SELECTORS: usize = ROOT_CARRIES + (WIDE_COLUMNS - 1) * WIDE_CARRY_PLAN.n_limbs;
    pub const ROOT_SHIFTED: usize = ROOT_SELECTORS + WIDE_SHIFTS;
    pub const ROOT_REMAINDER: usize = ROOT_SHIFTED + WIDE_DIVISOR_PLAN.n_limbs;
    pub const ROOT_SCALED_REMAINDER: usize = ROOT_REMAINDER + WIDE_REMAINDER_PLAN.n_limbs;
    pub const ROOT_LEAST: usize = ROOT_SCALED_REMAINDER + WIDE_REMAINDER_PLAN.n_limbs;
    pub const ROOT_DIVISOR: usize = ROOT_LEAST + WIDE_DIVISOR_PLAN.n_limbs;
    pub const ROOT_WIDTH: usize = ROOT_DIVISOR + 1;

    /// Every set of limbs of the layer norm table, with its plan, in the
    /// order of the constraints' lookups. The two bytes of the element come
    /// first.
    fn limb_sets(bits: u32) -> Vec<(usize, LimbPlan)> {
        let plan = LimbPlan::new(bits);
        vec![
            (Z_LO, LimbPlan::new(8)),
            (Z_HI, LimbPlan::new(8)),
            (NUMERATOR, WIDE_NUMERATOR_PLAN),
            (BOUNDED, WIDE_NUMERATOR_PLAN),
            (REMAINDER, WIDE_REMAINDER_PLAN),
            (SCALED_REMAINDER, WIDE_REMAINDER_PLAN),
            (ABOVE, plan),
            (ABOVE + plan.n_limbs, plan),
        ]
    }

    /// The same for the root table.
    fn root_limb_sets() -> Vec<(usize, LimbPlan)> {
        let mut sets = vec![
            (ROOT_S0, WIDE_SUM_PLAN),
            (ROOT_S1, WIDE_SUM_PLAN),
            (ROOT_S2, WIDE_SUM_PLAN),
            (ROOT_SUM, WIDE_SUM_PLAN),
            (ROOT_ROOT, WIDE_ROOT_PLAN),
            (ROOT_ABOVE, WIDE_SUM_PLAN),
            (ROOT_BELOW, WIDE_SUM_PLAN),
        ];
        sets.extend(
            (0..WIDE_COLUMNS - 1)
                .map(|c| (ROOT_CARRIES + c * WIDE_CARRY_PLAN.n_limbs, WIDE_CARRY_PLAN)),
        );
        sets.extend([
            (ROOT_SHIFTED, WIDE_DIVISOR_PLAN),
            (ROOT_REMAINDER, WIDE_REMAINDER_PLAN),
            (ROOT_SCALED_REMAINDER, WIDE_REMAINDER_PLAN),
            (ROOT_LEAST, WIDE_DIVISOR_PLAN),
        ]);
        sets
    }

    pub(super) fn range_lookups(columns: &[Vec<M31>], bits: u32) -> Vec<Vec<M31>> {
        limb_sets(bits)
            .into_iter()
            .flat_map(|(at, plan)| limb_lookups(&columns[at..at + plan.n_limbs], plan))
            .collect()
    }

    pub(super) fn root_range_lookups(columns: &[Vec<M31>]) -> Vec<Vec<M31>> {
        root_limb_sets()
            .into_iter()
            .flat_map(|(at, plan)| limb_lookups(&columns[at..at + plan.n_limbs], plan))
            .collect()
    }

    /// A value's limbs as integers, as [`decompose`] lays them: a value the
    /// plan cannot hold goes whole into the lowest.
    fn int_limbs(value: i64, plan: LimbPlan) -> Vec<i64> {
        let mut limbs = vec![0; plan.n_limbs];
        if (0..1i64 << (8 * plan.n_limbs)).contains(&value) {
            for (i, limb) in limbs.iter_mut().enumerate() {
                *limb = (value >> (8 * i)) & 0xff;
            }
        } else {
            limbs[0] = value;
        }
        limbs
    }

    /// The layer norm table's preprocessed columns for one operation, but
    /// for the bus ids.
    pub(super) fn columns(op: &NormOp, len: usize, counts: &[u32]) -> Vec<(String, Vec<M31>)> {
        let n = op.channels;
        let each = |of: &dyn Fn(usize, usize) -> i64| -> Vec<M31> {
            padded((0..op.n()).map(|row| felt(of(row / n, row % n))), len)
        };
        let element = |position: usize, k: usize| k * op.positions + position;
        vec![
            named("idx", each(&|p, k| element(p, k) as i64)),
            named("is_real", each(&|_, _| 1)),
            named("read_count", each(&|p, k| counts[element(p, k)] as i64)),
            named("keep", each(&|_, k| (k > 0) as i64)),
            named("last", each(&|_, k| (k + 1 == n) as i64)),
            named("run", each(&|p, _| p as i64)),
            named("channels", each(&|_, _| n as i64)),
            named("gain", each(&|_, k| op.gain[k] as i64)),
        ]
    }

    /// The root table's preprocessed columns for one operation, but for the
    /// bus ids.
    pub(super) fn root_columns(op: &NormOp, len: usize) -> Vec<(String, Vec<M31>)> {
        let each = |of: &dyn Fn(usize) -> usize| -> Vec<M31> {
            padded((0..op.positions).map(|p| M31::from(of(p))), len)
        };
        vec![
            named("run", each(&|p| p)),
            named("is_real", each(&|_| 1)),
            named("channels", each(&|_| op.channels)),
            named("power", each(&|_| 1 << op.shift)),
        ]
    }

    /// What one element's row holds that is not computed from others.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Element {
        pub x: i64,
        pub z_lo: i64,
        pub z_hi: i64,
        /// The shifted numerator `N'` and the shift's remainder.
        pub numerator: i64,
        pub remainder: i64,
        pub y_sat: i64,
        pub y: i64,
        /// The position's values this row holds, where they are not its
        /// position's. Tests set it.
        pub own: Option<Position>,
    }

    /// What one position holds that is not computed from its elements.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Position {
        /// The sum of the offset elements.
        pub sum: i64,
        pub root: i64,
        pub shift: u32,
        /// The sums of the bytes' products that the root table holds, where
        /// they are not what the elements' bytes add up to. Tests set it.
        pub sums: Option<[i64; 3]>,
        /// The distance of the variance from the root's square, where it is
        /// not that. Tests set it.
        pub distance: Option<i64>,
        /// The shifted divisor, and the divisor, where they are not what the
        /// root and the shift give. Tests set them.
        pub shifted: Option<i64>,
        pub divisor: Option<i64>,
    }

    /// The shifted divisor of a position: `(root + 1) >> t`, or as set.
    pub fn shifted_of(p: &Position) -> i64 {
        let power = wide_shift_values(p.shift.min(WIDE_SHIFTS as u32 - 1))[0];
        p.shifted.unwrap_or((p.root + 1).div_euclid(power))
    }

    /// The divisor of a position: its shifted divisor times `2^s`, or as set.
    pub fn divisor_of(op: &NormOp, p: &Position) -> i64 {
        p.divisor.unwrap_or(shifted_of(p) << op.shift)
    }

    /// The values both tables are laid out from, for the real rows.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Values {
        /// Position by position, a row for each channel.
        pub elements: Vec<Element>,
        pub positions: Vec<Position>,
    }

    /// The values for one operation, from its input and its hints as given:
    /// the sum and the root of each position, and each element's saturated
    /// quotient and output. The sum of squares is not used: the root table
    /// works from the bytes of the elements.
    pub fn values(op: &NormOp, x: &[i64], hints: &crate::model::LayerWitness) -> Values {
        let n = op.channels;
        let mut elements = Vec::with_capacity(op.n());
        let mut positions = Vec::with_capacity(op.positions);
        for position in 0..op.positions {
            let root = hints.root[position];
            let shift = op.position_shift(root);
            let [power, _, half, _] = wide_shift_values(shift.min(WIDE_SHIFTS as u32 - 1));
            let sum = hints.sum[position] + n as i64 * WIDE_OFFSET;
            for k in 0..n {
                let at = k * op.positions + position;
                let z = x[at] + WIDE_OFFSET;
                let whole = n as i64 * z - sum + half;
                elements.push(Element {
                    x: x[at],
                    z_lo: z.rem_euclid(256),
                    z_hi: z.div_euclid(256),
                    numerator: whole.div_euclid(power),
                    remainder: whole.rem_euclid(power),
                    y_sat: hints.pre[at],
                    y: hints.y[at],
                    own: None,
                });
            }
            positions.push(Position {
                sum,
                root,
                shift,
                sums: None,
                distance: None,
                shifted: None,
                divisor: None,
            });
        }
        Values {
            elements,
            positions,
        }
    }

    /// Both tables' witness columns for one operation, from its input and its
    /// hints as given.
    pub(super) fn trace(
        op: &NormOp,
        x: &[i64],
        hints: &crate::model::LayerWitness,
        norm_len: usize,
        root_len: usize,
    ) -> LayerTrace {
        lay_out(op, &values(op, x, hints), norm_len, root_len)
    }

    /// A value as the field holds it, by its least representative in size:
    /// what an honest value already is, and what a prover who breaks a
    /// relation decomposes, to pass every check but the ones that see it.
    fn field(value: i64) -> i64 {
        let p = P as i64;
        match value.rem_euclid(p) {
            v if v > p / 2 => v - p,
            v => v,
        }
    }

    /// Both tables' witness columns from the values: the running sums, the
    /// position's values on each of its rows, every limb, the root table's
    /// carries and its shifted divisor are computed from them, each as the
    /// field holds it.
    pub fn lay_out(op: &NormOp, values: &Values, norm_len: usize, root_len: usize) -> LayerTrace {
        let n = op.channels;
        let plan = LimbPlan::new(op.bound.bits);
        let divisor_of = |p: &Position| -> i64 { divisor_of(op, p) };
        // A padding row is a position of one zero, shifted by nothing,
        // divided by one: every equation holds with real lookups.
        let padding = [
            0,
            0,
            128,
            WIDE_OFFSET,
            0,
            0,
            128 * 128,
            0,
            1,
            1,
            1,
            0,
            1 << 15,
        ];
        let mut rows: Vec<[i64; 13]> = vec![padding; norm_len];
        let mut limbs: Vec<[i64; 6]> =
            vec![[WIDE_NUMERATOR_OFFSET, WIDE_NUMERATOR_OFFSET, 0, 0, 1, 0]; norm_len];
        let mut outputs = vec![(0i64, op.table[128] as i64); norm_len];
        let mut byte_sums: Vec<[i64; 3]> = vec![[0; 3]; root_len];
        for (position, p) in values.positions.iter().enumerate() {
            let mut running = [0i64; 4];
            for k in 0..n {
                let row = position * n + k;
                let e = values.elements[row];
                let own = e.own.unwrap_or(*p);
                let [power, scaled, half, complement] =
                    wide_shift_values(own.shift.min(WIDE_SHIFTS as u32 - 1));
                let divisor = divisor_of(&own);
                // Modulo p: a high byte that is not a byte may be any field
                // element.
                let add = |sum: i64, a: i64, b: i64| -> i64 {
                    field(((sum as i128 + a as i128 * b as i128).rem_euclid(P as i128)) as i64)
                };
                running[0] = add(running[0], e.z_hi, 256) + e.z_lo;
                running[1] = add(running[1], e.z_lo, e.z_lo);
                running[2] = add(running[2], e.z_lo, e.z_hi);
                running[3] = add(running[3], e.z_hi, e.z_hi);
                rows[row] = [
                    e.x, e.z_lo, e.z_hi, running[0], running[1], running[2], running[3], own.sum,
                    divisor, power, scaled, half, complement,
                ];
                let rest = 2 * e.numerator * op.gain[k] as i64 + divisor - 2 * e.y_sat * divisor;
                // At a bound of int8 the distance on its far side may be
                // anything, and is not constrained: zero will do.
                let free = |distance: i64, at_bound: bool| match at_bound {
                    true => distance.max(0),
                    false => distance,
                };
                let rest = field(rest);
                limbs[row] = [
                    field(e.numerator + WIDE_NUMERATOR_OFFSET),
                    field(e.numerator * scaled + WIDE_NUMERATOR_OFFSET),
                    field(e.remainder),
                    field(e.remainder * complement),
                    free(rest, e.y_sat == -128),
                    free(field(2 * divisor - 1 - rest), e.y_sat == 127),
                ];
                outputs[row] = (e.y_sat, e.y);
            }
            byte_sums[position] = p.sums.unwrap_or([running[1], running[2], running[3]]);
        }

        let mut norm: Vec<Vec<M31>> = (0..13)
            .map(|c| rows.iter().map(|row| felt(row[c])).collect())
            .collect();
        for (i, plan) in [
            WIDE_NUMERATOR_PLAN,
            WIDE_NUMERATOR_PLAN,
            WIDE_REMAINDER_PLAN,
            WIDE_REMAINDER_PLAN,
            plan,
            plan,
        ]
        .into_iter()
        .enumerate()
        {
            norm.extend(limb_columns(plan, norm_len, &|row| limbs[row][i]));
        }
        norm.push(outputs.iter().map(|&(y_sat, _)| felt(y_sat)).collect());
        norm.push(outputs.iter().map(|&(_, y)| felt(y)).collect());
        assert_eq!(norm.len(), norm_width(op.bound.bits));

        // The root table: a row for each position. A padding row is the
        // root of zero, shifted by nothing.
        let padding = Position {
            sum: 0,
            root: 0,
            shift: 0,
            sums: None,
            distance: None,
            shifted: None,
            divisor: None,
        };
        let mut root_rows: Vec<Vec<i64>> = Vec::with_capacity(root_len);
        for (position, &[s0, s1, s2]) in byte_sums.iter().enumerate() {
            let real = position < values.positions.len();
            let p = values.positions.get(position).copied().unwrap_or(padding);
            let (rho, sum) = (p.root, p.sum);
            let channels = if real { n as i64 } else { 0 };
            let variance = channels as i128 * (s0 as i128 + 512 * s1 as i128 + 65536 * s2 as i128)
                - (sum as i128).pow(2);
            let above = p.distance.unwrap_or(field(
                (variance - (rho as i128).pow(2)).rem_euclid(P as i128) as i64,
            ));
            let mut row = Vec::with_capacity(ROOT_WIDTH);
            let mut bytes = Vec::new();
            for (value, plan) in [
                (s0, WIDE_SUM_PLAN),
                (s1, WIDE_SUM_PLAN),
                (s2, WIDE_SUM_PLAN),
                (sum, WIDE_SUM_PLAN),
                (rho, WIDE_ROOT_PLAN),
                (above, WIDE_SUM_PLAN),
                (field(2 * rho - above), WIDE_SUM_PLAN),
            ] {
                let limbs = int_limbs(value, plan);
                row.extend(&limbs);
                bytes.push(limbs);
            }
            // The carries that make each column of bytes hold, as far as
            // the bytes allow.
            let byte = |set: usize, i: isize| -> i64 {
                usize::try_from(i)
                    .ok()
                    .and_then(|i| bytes[set].get(i).copied())
                    .unwrap_or(0)
            };
            let mut carry = 0i64;
            for k in 0..WIDE_COLUMNS - 1 {
                let at = k as isize;
                let mut column =
                    channels * (byte(0, at) + 2 * byte(1, at - 1) + byte(2, at - 2)) - byte(5, at);
                for i in 0..=at {
                    column -= byte(3, i) * byte(3, at - i) + byte(4, i) * byte(4, at - i);
                }
                // Modulo p, as the field divides: the integer carry where
                // the column is a multiple of 256.
                let inverse = 1i128 << 23;
                let total = (column as i128 + carry as i128).rem_euclid(P as i128);
                carry = field(((total * inverse).rem_euclid(P as i128)) as i64);
                row.extend(int_limbs(carry + WIDE_CARRY_OFFSET, WIDE_CARRY_PLAN));
            }
            let t = p.shift.min(WIDE_SHIFTS as u32 - 1);
            row.extend((0..WIDE_SHIFTS as u32).map(|i| (i == t) as i64));
            let [power, _, _, complement] = wide_shift_values(t);
            let shifted = shifted_of(&p);
            let remainder = rho + 1 - shifted * power;
            let least = shifted - 1 - if t > 0 { (1 << 11) - 1 } else { 0 };
            for (value, plan) in [
                (shifted, WIDE_DIVISOR_PLAN),
                (remainder, WIDE_REMAINDER_PLAN),
                (field(remainder * complement), WIDE_REMAINDER_PLAN),
                (least, WIDE_DIVISOR_PLAN),
            ] {
                row.extend(int_limbs(value, plan));
            }
            row.push(if real { divisor_of(&p) } else { 0 });
            assert_eq!(row.len(), ROOT_WIDTH);
            root_rows.push(row);
        }
        let root = (0..ROOT_WIDTH)
            .map(|c| root_rows.iter().map(|row| felt(row[c])).collect())
            .collect();
        LayerTrace {
            wide_norm: norm,
            wide_root: root,
            activation_mult: zeros(BYTE_TABLE_ROWS),
            ..LayerTrace::default()
        }
    }

    fn limb_entry_sets(main: &[Cow<[M31]>], sets: Vec<(usize, LimbPlan)>) -> Vec<Entry> {
        sets.into_iter()
            .flat_map(|(at, plan)| limb_entries(&main[at..at + plan.n_limbs], plan))
            .collect()
    }

    /// The layer norm table's bus entries, in the order of its constraints.
    pub(super) fn entries(main: &[Cow<[M31]>], pre: &TablePre, bits: u32) -> Vec<Entry> {
        let width = main.len();
        let (y_sat, y) = (&main[width - 2], &main[width - 1]);
        let mut entries = vec![
            Entry::new(
                read(pre.col("is_real")),
                col(pre.col("src")),
                pre.col("idx"),
                &main[X],
            ),
            Entry {
                num: emit(pre.col("last")),
                values: [pre.col("root_bus").as_slice(), pre.col("run")]
                    .into_iter()
                    .chain([SUM, S0, S1, S2].map(|c| &*main[c]))
                    .map(col)
                    .collect(),
            },
            Entry {
                num: emit(pre.col("last")),
                values: [pre.col("shift_bus").as_slice(), pre.col("run")]
                    .into_iter()
                    .chain([DIVISOR, POWER, SCALED, HALF].map(|c| &*main[c]))
                    .map(col)
                    .collect(),
            },
        ];
        entries.extend(limb_entry_sets(main, limb_sets(bits)));
        entries.push(Entry::new(Num::One, col(pre.col("act")), y_sat, y));
        entries.push(Entry::new(
            emit(pre.col("read_count")),
            col(pre.col("tensor")),
            pre.col("idx"),
            y,
        ));
        entries
    }

    /// The root table's bus entries, in the order of its constraints.
    pub(super) fn root_entries(main: &[Cow<[M31]>], pre: &TablePre) -> Vec<Entry> {
        let rows = main[0].len();
        let whole = |at: usize, plan: LimbPlan| -> Vec<M31> {
            (0..rows)
                .map(|row| {
                    (0..plan.n_limbs).fold(M31::zero(), |sum, i| {
                        sum + main[at + i][row] * m31(1 << (8 * i))
                    })
                })
                .collect()
        };
        let of_shift = |which: usize| -> Vec<M31> {
            (0..rows)
                .map(|row| {
                    (0..WIDE_SHIFTS).fold(M31::zero(), |sum, t| {
                        let value = wide_shift_values(t as u32)[which];
                        sum + main[ROOT_SELECTORS + t][row] * felt(value)
                    })
                })
                .collect()
        };
        let sums = [ROOT_SUM, ROOT_S0, ROOT_S1, ROOT_S2].map(|at| whole(at, WIDE_SUM_PLAN));
        let shift = [0, 1, 2].map(of_shift);
        let mut entries = vec![
            Entry {
                num: read(pre.col("is_real")),
                values: [pre.col("root_bus").as_slice(), pre.col("run")]
                    .into_iter()
                    .chain(sums.iter().map(Vec::as_slice))
                    .map(col)
                    .collect(),
            },
            Entry {
                num: read(pre.col("is_real")),
                values: [
                    pre.col("shift_bus").as_slice(),
                    pre.col("run"),
                    &main[ROOT_DIVISOR],
                ]
                .into_iter()
                .chain(shift.iter().map(Vec::as_slice))
                .map(col)
                .collect(),
            },
        ];
        entries.extend(limb_entry_sets(main, root_limb_sets()));
        entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commitment::{PARAMETERS_INSECURE_TEST, PARAMETERS_UNREVIEWED_DRAFT_1};
    use crate::model::{
        identity_table, relu_table, Axis, ConstantOp, CopyOp, DotLayout, LayerWitness,
    };
    use crate::verify::{verify, VerifyError};

    /// An int8 input as a statement holds it.
    fn wide(x: &[i8]) -> Vec<i32> {
        x.iter().map(|&v| v as i32).collect()
    }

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

    /// The fewest tables a model can have, counted without the code that
    /// builds the list: the Input and Range tables, a multiply table for
    /// each layer proved by rows, and one table for each different shape of
    /// matmul check, each different rescale, the adds, and each different
    /// activation table. A model has more where a table would grow too
    /// tall and is split.
    fn fewest_tables(model: &Model) -> usize {
        use std::collections::BTreeSet;
        let linear = || model.ops.iter().filter_map(|op| op.as_linear());
        let by_rows = linear().filter(|op| op.matmul == Matmul::Rows).count();
        let checks: BTreeSet<_> = linear()
            .filter(|op| op.matmul == Matmul::Check)
            .map(|op| {
                let layout = (op.layout.w_cols, op.layout.x_cols);
                (op.group_outputs(), op.positions, layout.0, layout.1)
            })
            .collect();
        let rescales: BTreeSet<_> = linear()
            .map(|op| (op.matmul == Matmul::Check, op.shift, op.bound.q_bits))
            .collect();
        let plain = |op: &&Op| matches!(op, Op::Add(add) if !add.is_scaled());
        let adds = model.ops.iter().any(|op| plain(&op)) as usize;
        let scaled: BTreeSet<[u32; 2]> = model
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Add(add) if add.is_scaled() => Some(add.input_shifts),
                _ => None,
            })
            .collect();
        let scaled_rescales: BTreeSet<(u32, u32)> = model
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Add(_) | Op::Product(_) | Op::Rotary(_)))
            .filter_map(|op| op.rescale())
            .collect();
        let products = model.ops.iter().any(|op| matches!(op, Op::Product(_))) as usize
            + model.ops.iter().any(|op| matches!(op, Op::Rotary(_))) as usize;
        let pools: BTreeSet<usize> = model
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::MaxPool(pool) => Some(pool.window),
                _ => None,
            })
            .collect();
        let activations: BTreeSet<&[i8]> = model.ops.iter().filter_map(Op::table).collect();
        // An add's or a product's rescale table may also be a dense layer's,
        // so this may count a table twice; it is only ever compared as a
        // lower bound where no model has both.
        let adds = adds + scaled.len() + products + scaled_rescales.len();
        2 + by_rows + checks.len() + rescales.len() + adds + pools.len() + activations.len()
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

    /// The standard fixture, proved each way.
    fn standard_both() -> [Fixture; 2] {
        Matmul::ALL.map(|matmul| standard().with_matmul(&[matmul]))
    }

    impl Fixture {
        /// The same model, input and witness, with each layer's products
        /// proved the given way.
        fn with_matmul(mut self, modes: &[Matmul]) -> Self {
            assert_eq!(modes.len(), self.model.ops.len());
            for (op, &matmul) in self.model.ops.iter_mut().zip(modes) {
                op.linear_mut().matmul = matmul;
            }
            self.commitment = setup(&self.model, PARAMETERS_INSECURE_TEST).unwrap();
            self.traces = build_traces(&self.model, &self.witness).unwrap();
            self
        }

        fn modes(&self) -> Vec<Matmul> {
            self.model
                .ops
                .iter()
                .filter_map(|op| Some(op.as_linear()?.matmul))
                .collect()
        }

        /// Whether an attempt failed the way a wrong accumulator link fails.
        /// By rows the accumulator crosses the bus. With the matmul check
        /// the layer's two running sums cross it. Either way every
        /// constraint holds and the lookup sums do not cancel: the prover
        /// finishes and the verifier's sum check turns the proof down.
        fn accumulator_link_rejects(&self, outcome: &Outcome) -> bool {
            sum_check_rejects(outcome)
        }

        fn op(&self) -> &LinearOp {
            self.model.ops[0].linear()
        }

        fn prove(&self, io: &PublicIo, traces: &Traces) -> Result<Proof, ProvingError> {
            prove(&self.model, self.commitment.config, io, traces)
        }

        /// Proves and verifies with the matmul check's challenge-dependent
        /// columns altered by `alter`, which is called for each checked layer.
        fn attempt_check(
            &self,
            io: &PublicIo,
            traces: &Traces,
            mut alter: impl FnMut(usize, &CheckInputs, &mut CheckTrace),
        ) -> Outcome {
            let prepared = ModelProver::new(&self.model, self.commitment.config)
                .expect("a model this prover can lay out");
            match prepared.prove_with(io, traces, &mut alter, &mut ProveTimings::default()) {
                Err(ProvingError::ConstraintsNotSatisfied) => Refused,
                Ok(proof) => match verify(&self.commitment, io, proof) {
                    Ok(()) => Accepted,
                    Err(e) => Rejected(e),
                },
            }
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
            for matmul in Matmul::ALL {
                let f = fixture(100 + i as u64, n_in, n_out, shift).with_matmul(&[matmul]);
                let outcome = f.attempt(&f.io, &f.traces);
                assert!(
                    matches!(outcome, Accepted),
                    "({n_in}, {n_out}, {shift}), {matmul:?}: {outcome:?}"
                );
            }
        }
    }

    /// The measured entry point is the same prover: it gives the proof
    /// `prove` gives, and its four parts are all of the call.
    #[test]
    fn the_timed_prover_gives_the_same_proof_and_accounts_for_its_time() {
        for f in standard_both() {
            let plain = prove(&f.model, f.commitment.config, &f.io, &f.traces).unwrap();
            // A machine busy with other tests can stall this thread between
            // two clock readings, so the last check gets a few attempts.
            let mut accounted = false;
            for _ in 0..5 {
                let start = Instant::now();
                let (timed, timings) =
                    prove_timed(&f.model, f.commitment.config, &f.io, &f.traces).unwrap();
                let elapsed = start.elapsed();
                assert_eq!(timed.to_bytes(), plain.to_bytes());
                let parts = [
                    timings.preprocessed,
                    timings.main,
                    timings.interaction,
                    timings.stark,
                ];
                assert!(parts.iter().all(|part| !part.is_zero()), "{timings:?}");
                let total: Duration = parts.iter().sum();
                assert!(total <= elapsed, "{timings:?} against {elapsed:?}");
                // Nothing sizeable happens outside the four parts.
                accounted |= total * 10 >= elapsed * 9;
            }
            assert!(accounted, "the four parts never came to 90% of a call");
        }
    }

    #[test]
    fn honest_proofs_verify_with_other_tables() {
        for (name, table) in [
            ("identity", identity_table()),
            ("random", random_table(7)),
            ("constant", vec![-128i8; 256]),
        ] {
            for matmul in Matmul::ALL {
                let f = fixture_with(11, 9, 6, 7, table.clone()).with_matmul(&[matmul]);
                let outcome = f.attempt(&f.io, &f.traces);
                assert!(
                    matches!(outcome, Accepted),
                    "{name}, {matmul:?}: {outcome:?}"
                );
            }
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
        assert_eq!(f.io.input, wide(&f.x));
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
        for matmul in Matmul::ALL {
            let model = Model::single(op.clone()).with_matmul(matmul);
            let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
            let witness = ModelWitness::honest(&model, &vec![-128i8; n_in]);
            assert!(witness.layers[0].acc[0] > 1 << 28);
            let io = witness.public_io();
            let traces = build_traces(&model, &witness).unwrap();
            let proof = prove(&model, commitment.config, &io, &traces).unwrap();
            verify(&commitment, &io, proof).unwrap();
        }
    }

    #[test]
    fn setup_is_deterministic_and_matches_the_prover() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    #[test]
    fn proof_round_trips_through_bytes() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let bytes = f.prove_honest().to_bytes();
            assert_eq!(&bytes[..4], b"STGP");
            assert_eq!(bytes[4], crate::verify::PROOF_FORMAT_VERSION);
            let restored = Proof::from_bytes(&bytes).unwrap();
            assert_eq!(restored.to_bytes(), bytes);
            verify(&f.commitment, &f.io, restored).unwrap();
        }
    }

    #[test]
    fn undecodable_proof_bytes_are_errors_not_panics() {
        use crate::verify::ProofDecodeError as E;
        let f = standard();
        let good = f.prove_honest().to_bytes();

        assert_eq!(Proof::from_bytes(b"").unwrap_err(), E::TooShort);
        assert_eq!(Proof::from_bytes(b"STGP").unwrap_err(), E::TooShort);
        assert_eq!(Proof::from_bytes(b"NOPE\x01rest").unwrap_err(), E::BadMagic);

        // Version 1 was the format before the proof carried matmul claims,
        // and version 2 the format while it carried them.
        for version in [0, 1, 2, 4, 255] {
            let mut other_version = good.clone();
            other_version[4] = version;
            assert_eq!(
                Proof::from_bytes(&other_version).unwrap_err(),
                E::UnsupportedVersion(version)
            );
        }

        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(
            Proof::from_bytes(&trailing).unwrap_err(),
            E::TrailingBytes(1)
        );

        // The same numbers written with padding. `85 00` is 5 to the decoder,
        // as `05` is. The first byte after the header is the number of
        // claimed sums.
        assert!(good[5] < 0x80);
        let mut padded = good.clone();
        padded[5] |= 0x80;
        padded.insert(6, 0);
        assert!(postcard::take_from_bytes::<Proof>(&padded[5..]).is_ok());
        assert_eq!(Proof::from_bytes(&padded).unwrap_err(), E::NotCanonical);
        // The last number in the file, too: nothing about the first is special.
        let last = good.len() - 1;
        assert!(good[last] < 0x80);
        let mut padded = good.clone();
        padded[last] |= 0x80;
        padded.push(0);
        assert_eq!(Proof::from_bytes(&padded).unwrap_err(), E::NotCanonical);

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
        for matmul in Matmul::ALL {
            no_single_bit_flip_is_accepted(fixture(5, 5, 3, 4).with_matmul(&[matmul]));
        }
        // A convolution with several rows to a group, and an add.
        let shape = conv_shape(1, [3, 3], 2, [2, 2], [1, 1], [1, 1]);
        let layout = CheckLayout {
            w_cols: 1,
            x_cols: 8,
        };
        no_single_bit_flip_is_accepted(conv_fixture(9, shape, 7, Some(layout)));
        no_single_bit_flip_is_accepted(doubling());
    }

    fn no_single_bit_flip_is_accepted(f: Fixture) {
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
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    // ---- one altered witness value ---------------------------------------

    #[test]
    fn altered_input_value_is_not_accepted() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            for i in [0, 3, 6] {
                // The witness's input changes; nothing derived from it does.
                // The layer's first table reads the altered input, and the
                // accumulators are still those of the true one.
                let outcome = f.attempt_model_edit(|w, _| w.x[i] += 1);
                assert!(
                    f.accumulator_link_rejects(&outcome),
                    "input {i}: {outcome:?}"
                );
            }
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
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    #[test]
    fn altered_saturate_hint_or_pre_activation_is_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    // ---- the saturate gadget's three cases ---------------------------------

    /// A selector bit set while q is in range. The prover makes everything
    /// else follow: y_sat = 127, d = q - 128, which is negative. Every
    /// arithmetic constraint holds; d's range check does not.
    #[test]
    fn selector_bit_set_while_in_range_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let j = f.in_range_positive();
            let relu_127 = f.op().activate(127);
            let outcome = f.attempt_edit(|w, io| {
                w.b_hi[j] = 1;
                w.d[j] = w.q[j] - 128;
                w.pre[j] = 127;
                w.y[j] = relu_127 as i64;
                io.output[j] = i32::from(relu_127);
            });
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
            // The same on the low side.
            let relu_low = f.op().activate(-128);
            let outcome = f.attempt_edit(|w, io| {
                w.b_lo[j] = 1;
                w.d[j] = -129 - w.q[j];
                w.pre[j] = -128;
                w.y[j] = relu_low as i64;
                io.output[j] = i32::from(relu_low);
            });
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    /// Both selector bits clear while q is out of range. Then y_sat = q,
    /// which is not an int8: the lookup of y_sat + 128 fails, and no entry of
    /// the activation table has that input.
    #[test]
    fn selector_bits_clear_while_out_of_range_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    /// Both selector bits set. The equations then force d = -257 and
    /// y_sat = -q - 1, whatever q is. The prover follows them exactly, so no
    /// arithmetic constraint is violated; d's range check rejects it. That is
    /// why there is no constraint that the bits exclude each other.
    #[test]
    fn both_selector_bits_set_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
                let Some(t) = as_int(y_sat, 8) else { continue };
                if t != f.witness.layers[0].pre[j] && b != M31::zero() && b != m31(1) {
                    return (j, b, d, t as i8);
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
                assert_ne!(
                    io.output[j],
                    i32::from(t),
                    "the claim under test must be false"
                );
                io.output[j] = i32::from(t);
            });
            assert!(matches!(outcome, Refused), "high = {high}: {outcome:?}");
        }
    }

    // ---- range checks -------------------------------------------------------

    /// `q + 1` with `r - 2^s` satisfies the rescale equation. The remainder
    /// is then negative. (At milestone 2 this was accepted.)
    #[test]
    fn quotient_and_remainder_shifted_together_are_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    /// `r + 2^s` with `q - 1`. The shift is 7, so the altered remainder is
    /// between 128 and 255: a perfectly good byte. Every limb lookup passes,
    /// and only the scaled lookup of the top limb shows that the remainder
    /// has one bit too many.
    #[test]
    fn remainder_one_bit_too_wide_is_caught_by_the_scaled_lookup() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let shift = f.op().shift;
            let j = f.witness.layers[0]
                .r
                .iter()
                .position(|&r| r < 126)
                .expect("a row with room to raise r");
            let half = 1i64 << (shift - 1);
            let w0 = &f.witness.layers[0];
            let forced_q =
                (felt(w0.acc[j] + half - w0.r[j] - 1) * m31(1 << shift).inverse()).0 as i64;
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
    }

    #[test]
    fn a_limb_that_is_not_a_byte_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    #[test]
    fn claiming_lookups_that_were_not_made_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let outcome = f.attempt_traces(|t| t.range_mult[5] += m31(1));
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
            let outcome = f.attempt_traces(|t| t.layers[0].activation_mult[200] += m31(1));
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    // ---- the activation -------------------------------------------------------

    /// An output that is not what the table gives for its input. The prover
    /// claims the altered output as the public output too, so only the
    /// activation lookup stands in the way.
    #[test]
    fn altered_activation_output_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            for j in [0, 4, 8] {
                let outcome = f.attempt_edit(|w, io| {
                    let altered = if w.y[j] < 127 { w.y[j] + 1 } else { w.y[j] - 1 };
                    w.y[j] = altered;
                    io.output[j] = altered as i8 as i32;
                });
                assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
                // And without touching the statement.
                let outcome = f.attempt_edit(|w, _| w.y[j] += 1);
                assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
            }
        }
    }

    // ---- the public input and output ------------------------------------------

    #[test]
    fn proof_does_not_verify_for_another_input_or_output() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
                io.output[j] = (io.output[j] as i8).wrapping_add(1) as i32;
                assert!(
                    verify(&f.commitment, &io, proof.clone()).is_err(),
                    "output {j}"
                );
            }
            verify(&f.commitment, &f.io, proof).unwrap();
        }
    }

    /// The prover claims an output the trace does not produce, and builds the
    /// proof for that claim. Every table is honest; only the verifier's read
    /// of the output tensor finds nothing matching.
    #[test]
    fn claiming_a_false_output_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            for j in [0, 8] {
                let mut io = f.io.clone();
                io.output[j] = (io.output[j] as i8).wrapping_add(1) as i32;
                let outcome = f.attempt(&io, &f.traces);
                assert!(sum_check_rejects(&outcome), "output {j}: {outcome:?}");
            }
        }
    }

    /// The prover runs the model on one input and claims the result for
    /// another.
    #[test]
    fn claiming_the_output_of_a_different_input_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
                input: wide(&f.x),
                output: other.public_io().output,
                length: None,
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    #[test]
    fn public_values_of_the_wrong_length_are_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    // ---- the links between tables ----------------------------------------------

    /// The Input table holds a value other than the public one.
    #[test]
    fn input_table_value_differing_from_the_public_input_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let outcome = f.attempt_traces(|t| t.input_value[2] += m31(1));
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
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
        io.output[0] = other.layers[0].y[0] as i8 as i32;
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A rescale row that is self-consistent for a different accumulator.
    #[test]
    fn rescale_of_a_different_accumulator_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
            // the true accumulator. With the matmul check this is the plain
            // false product: a rescale table that is right in itself, for an
            // accumulator the weights and the input do not give.
            assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
        }
    }

    /// Two output elements swapped whole in the rescale table, and swapped in
    /// the claimed output as well. Each rescale row then emits what the
    /// verifier expects at its index; the multiset of accumulators is
    /// unchanged. Only the output index in the accumulator tuple objects.
    #[test]
    fn outputs_swapped_in_the_rescale_table_and_in_the_claim_are_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
            // With the matmul check there is no index in a tuple to object:
            // each accumulator's place in the running sum decides its power
            // of the challenge.
            assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
        }
    }

    /// The trace is entirely honest; the prover claims its output in a
    /// different order. Only the index in the output tensor's tuple objects.
    #[test]
    fn claiming_the_output_in_another_order_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let (a, b) = (f.saturated_high(), f.in_range_positive());
            assert_ne!(f.io.output[a], f.io.output[b]);
            let mut io = f.io.clone();
            io.output.swap(a, b);
            let outcome = f.attempt(&io, &f.traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    /// The model is run, honestly and completely, on the input with two
    /// elements exchanged, and the result is claimed for the real input.
    /// The Input table holds the exchanged input, so everything inside the
    /// model's tables agrees. Only the index in the public input's tuple
    /// objects.
    #[test]
    fn running_the_model_on_a_reordered_input_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
                input: wide(&f.x),
                output: other.public_io().output,
                length: None,
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    /// The same, but the Input table holds the real input, so the public
    /// values are read correctly. Every multiply row uses the exchanged
    /// input instead. Each value is still read exactly as often as it is
    /// emitted; only the index in the input tensor's tuple objects.
    #[test]
    fn multiply_rows_reading_a_reordered_input_are_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
                input: wide(&f.x),
                output: other.public_io().output,
                length: None,
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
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

    /// The three-layer fixture with every layer proved by rows, every layer
    /// by the check, and the two mixed.
    fn mlp_all() -> Vec<Fixture> {
        use Matmul::{Check, Rows};
        [
            [Rows, Rows, Rows],
            [Check, Check, Check],
            [Check, Rows, Check],
        ]
        .iter()
        .map(|modes| mlp().with_matmul(modes))
        .collect()
    }

    /// The witness with layers `from..` recomputed honestly from a given
    /// value of the tensor that layer `from` reads.
    fn rerun_from(f: &Fixture, from: usize, input: &[i64]) -> ModelWitness {
        let mut witness = f.witness.clone();
        let mut current: Vec<i8> = input.iter().map(|&v| v as i8).collect();
        for k in from..f.model.ops.len() {
            witness.layers[k] = LayerWitness::honest(&f.model.ops[k], &[&current]);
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
            let tables: Vec<Vec<i8>> = (0..shifts.len())
                .map(|k| {
                    if k % 2 == 0 {
                        relu_table()
                    } else {
                        random_table(k as u64)
                    }
                })
                .collect();
            // Every layer by rows, every layer by the check, and alternating.
            for pattern in 0..3 {
                let modes: Vec<Matmul> = (0..shifts.len())
                    .map(|k| match pattern {
                        0 => Matmul::Rows,
                        1 => Matmul::Check,
                        _ => Matmul::ALL[k % 2],
                    })
                    .collect();
                let f =
                    mlp_fixture(50 + i as u64, widths, shifts, tables.clone()).with_matmul(&modes);
                // No more tables than three for each layer, and fewer where
                // layers share one.
                assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
                assert!(f.commitment.tables.len() <= 2 + 3 * shifts.len());
                assert_eq!(f.commitment.info.len(), shifts.len());
                let outcome = f.attempt(&f.io, &f.traces);
                assert!(
                    matches!(outcome, Accepted),
                    "{widths:?}, {modes:?}: {outcome:?}"
                );
            }
        }
    }

    #[test]
    fn the_three_layer_fixture_commits_to_eleven_tables() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
            assert_eq!(crate::commitment::n_ops(&f.commitment.tables), Ok(3));
            assert_eq!(f.commitment.public_input.name, "t0");
            assert_eq!(f.commitment.public_output.name, "t3");
            assert_eq!(f.commitment.public_output.len, 5);
            // Each layer reads the previous layer's output.
            assert_eq!(f.witness.tensor(2), f.witness.layers[1].y.as_slice());
            assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
        }
    }

    #[test]
    fn any_altered_value_in_any_layer_is_not_accepted() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    /// The first layer is honest. Every later layer is run, honestly and
    /// completely, on an intermediate tensor that differs in one element, and
    /// the result is claimed. Each table is self-consistent; only the second
    /// layer's read of the first layer's output finds a value that was never
    /// emitted.
    #[test]
    fn later_layers_run_on_a_different_intermediate_tensor_are_rejected() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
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
                input: wide(&f.x),
                output: forged.public_io().output,
                length: None,
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    /// The same with two elements of the intermediate tensor exchanged: every
    /// value the second layer reads was emitted, the right number of times.
    /// Only the element index in the tuple objects.
    #[test]
    fn later_layers_run_on_a_reordered_intermediate_tensor_are_rejected() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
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
                input: wide(&f.x),
                output: forged.public_io().output,
                length: None,
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    /// The prover presents an intermediate tensor as the model's output. The
    /// two have the same length here; the tensor id in the tuple is what
    /// tells them apart.
    #[test]
    fn claiming_an_intermediate_tensor_as_the_output_is_rejected() {
        let f = mlp_fixture(9, &[8, 6, 6], &[7, 6], vec![relu_table(), relu_table()]);
        let intermediate: Vec<i32> = f.witness.layers[0].y.iter().map(|&v| v as i32).collect();
        assert_ne!(intermediate, f.io.output);
        let io = PublicIo {
            input: wide(&f.x),
            output: intermediate,
            length: None,
        };
        let outcome = f.attempt(&io, &f.traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A layer applies another layer's activation table. The prover credits
    /// the lookup to that other table, so the count of lookups made equals
    /// the count claimed. Only the operation in the tuple's id objects.
    #[test]
    fn a_layer_cannot_use_another_layers_activation_table() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
            let (op0, op1) = (f.model.ops[0].linear(), f.model.ops[1].linear());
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
    }

    #[test]
    fn proof_for_an_altered_later_layer_fails_against_the_original_commitment() {
        for f in mlp_all() {
            eprintln!("fixture: {:?}", f.modes());
            type Edit = fn(&mut LinearOp);
            let edits: [(usize, &str, Edit); 3] = [
                (2, "weight", |op| {
                    op.weight[7] = (op.weight[7] as i8).wrapping_add(1) as i16
                }),
                (1, "bias", |op| op.bias[3] += 1),
                (1, "activation table entry", |op| {
                    op.table[130] = op.table[130].wrapping_add(1)
                }),
            ];
            for (k, what, edit) in edits {
                let mut ops = f.model.ops.clone();
                edit(ops[k].linear_mut());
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
    }

    // ---- the randomized matmul check ------------------------------------------

    /// The standard fixture, proved with the matmul check.
    fn checked() -> Fixture {
        standard().with_matmul(&[Matmul::Check])
    }

    /// A false product with everything after it honest: one accumulator is
    /// `2^shift` too large, its rescale row is right for that accumulator,
    /// and the output that follows is claimed. Nothing in the rescale table
    /// is inconsistent, and no lookup is unbalanced. The only thing wrong is
    /// that the accumulator is not what the weights and the input give.
    fn false_product(f: &Fixture) -> (PublicIo, Traces) {
        let j = f.in_range_positive();
        let mut witness = f.witness.clone();
        let w = &mut witness.layers[0];
        w.acc[j] += 1 << f.op().shift;
        w.q[j] += 1;
        w.pre[j] += 1;
        w.y[j] = f.op().activate(w.pre[j] as i8) as i64;
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output, "the claim under test must be false");
        (io, build_traces(&f.model, &witness).unwrap())
    }

    #[test]
    fn the_check_table_has_one_row_per_input_and_one_weight_column_per_output() {
        let [rows, check] = standard_both();
        let (n_in, n_out) = (rows.op().n_in, rows.op().n_out);
        assert_eq!(
            rows.commitment.tables[1],
            TableSpec::Mac {
                op: 0,
                input: 0,
                log_size: log_table_size(n_in * n_out)
            }
        );
        assert_eq!(
            check.commitment.tables[1],
            TableSpec::MatmulCheck {
                ops: vec![0],
                log_size: log_table_size(n_in),
                c_out: n_out as u32,
                positions: 1,
                w_cols: n_out as u32,
                x_cols: 1,
                by_position: false,
            }
        );
        // The weights, an index and a real-row flag, and the five columns
        // that say which tensor is read, where a group of a convolution
        // begins and where the layer's sum goes.
        assert_eq!(
            check.commitment.tables[1].preprocessed_names().len(),
            n_out + 2 + 5
        );
        // By rows every input element is read once per output; the check
        // reads it once.
        assert_eq!(rows.model.read_counts(0), vec![n_out as u32; n_in]);
        assert_eq!(check.model.read_counts(0), vec![1; n_in]);
        // Either way the proof carries one claimed sum for each of the five
        // tables and nothing else: a checked layer's sum is not in it.
        assert_eq!(rows.prove_honest().claimed_sums.len(), 5);
        assert_eq!(check.prove_honest().claimed_sums.len(), 5);
    }

    /// The same layer, input and output, proved both ways. Each proof is
    /// accepted under its own commitment and under no other.
    #[test]
    fn a_layer_proved_both_ways_is_two_commitments_to_one_statement() {
        let [rows, check] = standard_both();
        assert_eq!(rows.io, check.io);
        assert_eq!(rows.witness, check.witness);
        assert_ne!(
            rows.commitment.preprocessed_root,
            check.commitment.preprocessed_root
        );
        for (prover, other) in [(&rows, &check), (&check, &rows)] {
            verify(&prover.commitment, &prover.io, prover.prove_honest()).unwrap();
            assert!(verify(&other.commitment, &prover.io, prover.prove_honest()).is_err());
        }
    }

    #[test]
    fn a_false_product_is_rejected() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let (io, traces) = false_product(&f);
            let outcome = f.attempt(&io, &traces);
            assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
        }
    }

    /// With a false product and both running sums honest, every constraint
    /// holds and the two sums differ where they meet on the bus, so the
    /// verifier's sum check fails. A dishonest prover can try to make them
    /// meet. Each of these forges a running sum so that the two end on the
    /// same value, and each breaks a constraint in doing so.
    #[test]
    fn no_forged_running_sum_rescues_a_false_product() {
        let f = checked();
        let (io, traces) = false_product(&f);
        type Forgery = fn(usize, &CheckInputs, &mut CheckTrace);
        let forgeries: [(&str, Forgery); 6] = [
            // The matmul side's sum is overwritten where it is handed over.
            // That breaks its step into that row and out of it.
            ("matmul sum's end overwritten", |_, inputs, check| {
                check.matmul_sum[inputs.matmul_end] = check.rescale_sum[inputs.rescale_end];
            }),
            // The same from that row to the table's end, so that only the
            // step into the row is wrong.
            (
                "matmul sum overwritten from its end on",
                |_, inputs, check| {
                    let wanted = check.rescale_sum[inputs.rescale_end];
                    for value in &mut check.matmul_sum[inputs.matmul_end..] {
                        *value = wanted;
                    }
                },
            ),
            // The whole deficit is hidden in one step of the matmul side.
            (
                "matmul sum absorbs the difference in one row",
                |_, inputs, check| {
                    let deficit =
                        check.rescale_sum[inputs.rescale_end] - check.matmul_sum[inputs.matmul_end];
                    for value in &mut check.matmul_sum[3..] {
                        *value += deficit;
                    }
                },
            ),
            // The matmul side's whole sum is shifted, so that every step is
            // right. Its first row then does not start from nothing.
            ("matmul sum shifted by a constant", |_, inputs, check| {
                let deficit =
                    check.rescale_sum[inputs.rescale_end] - check.matmul_sum[inputs.matmul_end];
                for value in &mut check.matmul_sum {
                    *value += deficit;
                }
            }),
            // The rescale side's last real row is overwritten to agree,
            // which breaks its last step.
            ("rescale sum's end overwritten", |_, inputs, check| {
                check.rescale_sum[inputs.rescale_end] = check.matmul_sum[inputs.matmul_end];
            }),
            // The rescale side's whole sum is shifted to end on the matmul
            // side's.
            ("rescale sum shifted by a constant", |_, inputs, check| {
                let deficit =
                    check.matmul_sum[inputs.matmul_end] - check.rescale_sum[inputs.rescale_end];
                for value in &mut check.rescale_sum[..=inputs.rescale_end] {
                    *value += deficit;
                }
            }),
        ];
        // Left alone, the sums differ, every constraint holds, and it is the
        // verifier that turns the proof down.
        let mut ends = Vec::new();
        let outcome = f.attempt_check(&io, &traces, |_, inputs, check| {
            assert_eq!((inputs.matmul_end, inputs.rescale_end), (6, 8));
            ends.push((
                check.matmul_sum[inputs.matmul_end],
                check.rescale_sum[inputs.rescale_end],
            ));
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        assert_ne!(ends[0].0, ends[0].1);
        for (what, forgery) in forgeries {
            let outcome = f.attempt_check(&io, &traces, forgery);
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
            // The forgery fails because the product is false, not because of
            // how it is written: on the honest trace the two sides already
            // agree, and it changes nothing.
            let honest = f.attempt_check(&f.io, &f.traces, forgery);
            assert!(
                matches!(honest, Accepted),
                "{what}, honest trace: {honest:?}"
            );
        }
    }

    /// Two accumulators are wrong by amounts that cancel in a plain sum, and
    /// each rescale row is right for its own accumulator. A check that gave
    /// every output the same weight would be satisfied. The outputs are
    /// weighted by different powers of the challenge, so it is not.
    #[test]
    fn errors_that_cancel_in_a_plain_sum_are_refused() {
        let f = checked();
        let (up, down) = (f.in_range_positive(), f.saturated_high());
        let step = 1i64 << f.op().shift;
        let mut witness = f.witness.clone();
        let w = &mut witness.layers[0];
        w.acc[up] += step;
        w.q[up] += 1;
        w.pre[up] += 1;
        w.y[up] = f.op().activate(w.pre[up] as i8) as i64;
        // Still saturated: the output does not move, only the distance.
        w.acc[down] -= step;
        w.q[down] -= 1;
        w.d[down] -= 1;
        assert!(w.q[down] > 127);
        assert_eq!(
            w.acc.iter().sum::<i64>(),
            f.witness.layers[0].acc.iter().sum::<i64>()
        );
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output, "the claim under test must be false");
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&io, &traces);
        assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn an_altered_running_sum_is_refused() {
        let f = checked();
        let one = SecureField::one();
        // Real rows and padding rows of each table. The matmul check table
        // has 7 real rows of 16, the rescale table 9 of 16.
        for row in [0, 3, 6, 7, 15] {
            let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
                check.matmul_sum[row] += one;
            });
            assert!(
                matches!(outcome, Refused),
                "matmul sum row {row}: {outcome:?}"
            );
        }
        for row in [0, 4, 8, 9, 15] {
            let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
                check.rescale_sum[row] += one;
            });
            assert!(
                matches!(outcome, Refused),
                "rescale sum row {row}: {outcome:?}"
            );
        }
        // Neither sum is free up to a constant: each starts from nothing on
        // the layer's first row.
        let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
            for value in &mut check.matmul_sum {
                *value += one;
            }
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
        let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
            for value in &mut check.rescale_sum {
                *value += one;
            }
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// Nothing in the proof states a layer's sum, so there is no claim to
    /// tamper with. What links a layer's two tables is that the sums they
    /// put on the bus and read from it are the same. With a false product
    /// they are not: the proof is made, every constraint holding, and the
    /// verifier's sum check turns it down.
    #[test]
    fn a_layers_two_sums_must_meet_on_the_bus() {
        let f = checked();
        let (io, traces) = false_product(&f);
        let proof = f.prove(&io, &traces).expect("every constraint holds");
        assert!(matches!(
            verify(&f.commitment, &io, proof.clone()),
            Err(VerifyError::LogupSumNonZero)
        ));
        // The claimed sums of the two tables are where the difference shows.
        // Copying the honest proof's over the false one's does not help:
        // each is a constant in its table's constraints.
        let honest = f.prove_honest();
        for table in [1, 2] {
            assert_ne!(proof.claimed_sums[table], honest.claimed_sums[table]);
        }
        let mut patched = proof;
        patched.claimed_sums[1] = honest.claimed_sums[1];
        patched.claimed_sums[2] = honest.claimed_sums[2];
        assert!(verify(&f.commitment, &io, patched).is_err());
        // The number of claimed sums is fixed by the commitment's tables.
        let mut proof = f.prove_honest();
        proof.claimed_sums.push(SecureField::zero());
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::MalformedProof)
        ));
        let mut proof = f.prove_honest();
        proof.claimed_sums.pop();
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::MalformedProof)
        ));
    }

    /// Each checked layer's sum goes on the bus under the layer's own key.
    /// Two layers that share a table cannot exchange their sums: a layer's
    /// running sum is constrained row by row over its own rows.
    #[test]
    fn sums_of_different_layers_cannot_be_exchanged() {
        // Operations 0 and 2 are the layers, and share both their tables.
        let f = two_blocks(Matmul::Check);
        assert_eq!(table_of(&f, |t| t.check_shape().is_some()).ops(), [0, 2]);
        let mut honest: Vec<(usize, CheckTrace)> = Vec::new();
        let mut ends = Vec::new();
        let outcome = f.attempt_check(&f.io, &f.traces, |k, inputs, check| {
            honest.push((k, check.clone()));
            ends.push((inputs.matmul_end, inputs.rescale_end));
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        assert_eq!(honest.len(), 2);
        assert_eq!((honest[0].0, honest[1].0), (0, 2));
        // The sum of the layer that is not operation `k`.
        let other_sum = |k: usize| {
            let other = (k == 0) as usize;
            honest[other].1.matmul_sum[ends[other].0]
        };
        assert_ne!(other_sum(0), other_sum(2));
        // Each layer hands over the other's sum, in one table or in both.
        for (what, matmul, rescale) in [
            ("in the matmul check table", true, false),
            ("in the rescale table", false, true),
            ("in both tables", true, true),
        ] {
            let outcome = f.attempt_check(&f.io, &f.traces, |k, inputs, check| {
                if matmul {
                    check.matmul_sum[inputs.matmul_end] = other_sum(k);
                }
                if rescale {
                    check.rescale_sum[inputs.rescale_end] = other_sum(k);
                }
            });
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
        }
    }

    #[test]
    fn padding_of_the_check_table_can_hold_anything() {
        let f = checked();
        let outcome = f.attempt_traces(|t| {
            for row in f.op().n_in..t.layers[0].check_x[0].len() {
                t.layers[0].check_x[0][row] = m31(1000 + row as u32);
            }
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    /// One row of the check table holds a value other than the tensor's,
    /// and nothing else changes. The value is not one the tensor put on the
    /// bus, and the products no longer add up to what the rescale table
    /// has: the bus is out of balance twice over.
    #[test]
    fn an_altered_value_in_the_check_table_is_rejected() {
        let f = checked();
        for row in [0, 3, 6] {
            let outcome = f.attempt_traces(|t| t.layers[0].check_x[0][row] += m31(1));
            assert!(sum_check_rejects(&outcome), "row {row}: {outcome:?}");
        }
    }

    /// The layer is run, honestly and completely, on an input that differs
    /// from the public one, while the Input table holds the public one. The
    /// matmul check is satisfied: the accumulators are exactly the products
    /// of the weights and what the check table holds. Only the check table's
    /// read of the tensor finds a value that was never emitted.
    #[test]
    fn a_checked_layer_run_on_a_different_input_is_rejected() {
        let f = checked();
        type Edit = fn(&mut Vec<i8>);
        let edits: [(&str, Edit); 2] = [
            ("one element altered", |x| x[2] = x[2].wrapping_add(1)),
            // Every value read was emitted, once. Only the index objects.
            ("two elements exchanged", |x| x.swap(0, 1)),
        ];
        for (what, edit) in edits {
            let mut other = f.x.clone();
            edit(&mut other);
            assert_ne!(other, f.x, "{what}");
            let forged = ModelWitness::honest(&f.model, &other);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            traces.input_value = f.traces.input_value.clone();
            let io = PublicIo {
                input: wide(&f.x),
                output: forged.public_io().output,
                length: None,
            };
            assert_ne!(io.output, f.io.output, "{what}: the claim must be false");
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    #[test]
    fn proof_for_an_altered_checked_layer_fails_against_the_original_commitment() {
        let f = checked();
        type Edit = fn(&mut LinearOp);
        let edits: [(&str, Edit); 3] = [
            ("weight", |op| {
                op.weight[11] = (op.weight[11] as i8).wrapping_add(1) as i16
            }),
            ("bias", |op| op.bias[2] += 1),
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
        // The order of the multiply rows is not part of a checked layer: the
        // check table is built from the weights alone. The same reordering
        // that changes a commitment by rows leaves this one as it is.
        let mut model = f.model.clone();
        model.ops[0].linear_mut().wiring.input_index.swap(0, 1);
        model.ops[0].linear_mut().wiring.weight_index.swap(0, 1);
        assert_eq!(
            setup(&model, PARAMETERS_INSECURE_TEST).unwrap(),
            f.commitment
        );
    }

    #[test]
    fn commitment_with_other_check_table_parameters_is_refused() {
        let f = checked();
        type Edit = fn(&mut Commitment);
        let edits: [(&str, Edit); 10] = [
            ("check table height", |c| {
                if let TableSpec::MatmulCheck { log_size, .. } = &mut c.tables[1] {
                    *log_size += 1
                }
            }),
            ("one output fewer", |c| {
                if let TableSpec::MatmulCheck { c_out, w_cols, .. } = &mut c.tables[1] {
                    *c_out -= 1;
                    *w_cols -= 1;
                }
            }),
            ("one output more", |c| {
                if let TableSpec::MatmulCheck { c_out, w_cols, .. } = &mut c.tables[1] {
                    *c_out += 1;
                    *w_cols += 1;
                }
            }),
            ("one weight column fewer", |c| {
                if let TableSpec::MatmulCheck { w_cols, .. } = &mut c.tables[1] {
                    *w_cols -= 1
                }
            }),
            // Which tensor the layer reads is in the table's preprocessed
            // columns now, under the root. What the list says is which
            // operations the table holds.
            ("another operation in the check table", |c| {
                if let TableSpec::MatmulCheck { ops, .. } = &mut c.tables[1] {
                    *ops = vec![1]
                }
            }),
            ("a second operation in the check table", |c| {
                if let TableSpec::MatmulCheck { ops, .. } = &mut c.tables[1] {
                    ops.push(1)
                }
            }),
            ("a second operation in both tables", |c| {
                for table in &mut c.tables[1..3] {
                    if let TableSpec::MatmulCheck { ops, .. } | TableSpec::Rescale { ops, .. } =
                        table
                    {
                        ops.push(1)
                    }
                }
            }),
            ("a multiply table in the check table's place", |c| {
                c.tables[1] = TableSpec::Mac {
                    op: 0,
                    input: 0,
                    log_size: 6,
                }
            }),
            ("a rescale table that reads the bus", |c| {
                if let TableSpec::Rescale { matmul, .. } = &mut c.tables[2] {
                    *matmul = Matmul::Rows
                }
            }),
            ("both tables by rows", |c| {
                c.tables[1] = TableSpec::Mac {
                    op: 0,
                    input: 0,
                    log_size: 6,
                };
                if let TableSpec::Rescale { matmul, .. } = &mut c.tables[2] {
                    *matmul = Matmul::Rows
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    #[test]
    fn running_sum_columns() {
        let r = SecureField::from_m31_array([m31(3), m31(1), m31(4), m31(1)]);
        // Horner over three real rows of four: a, a r + b, (a r + b) r + c,
        // and a padding row that restarts.
        let terms = [m31(5), m31(7), m31(11), m31(13)];
        let step = [m31(0), m31(1), m31(1), m31(0)];
        let sums = rescale_sum_column(&terms, &step, r);
        let (a, b, c) = (terms[0], terms[1], terms[2]);
        assert_eq!(sums[0], SecureField::from(a));
        assert_eq!(sums[2], (SecureField::from(a) * r + b) * r + c);
        assert_eq!(sums[3], SecureField::from(terms[3]));
        // ...which is the powers of `matmul_powers`, in its order.
        let powers = crate::air::matmul_powers(r, 3);
        assert_eq!(powers[2], SecureField::one());
        assert_eq!(powers[0], r * r);
        assert_eq!(sums[2], powers[0] * a + powers[1] * b + powers[2] * c);

        // The matmul side adds its products up from nothing: its last real
        // row holds their total, and a padding row after it holds it still.
        let products = [r, r * r, SecureField::one(), SecureField::zero()];
        let total = r + r * r + SecureField::one();
        let sums = matmul_sum_column(&products);
        assert_eq!(sums[0], r);
        assert_eq!(sums[1], r + r * r);
        assert_eq!(sums[2], total);
        assert_eq!(sums[3], total);
    }

    // ---- convolution -------------------------------------------------------

    use crate::air::ENTRIES_LOG_PART;
    use crate::model::{AddOp, CheckLayout, ConvShape, EmbeddingOp, Op, ProductOp, ROTARY_MAX};

    /// One convolution, with random weights and input.
    fn conv_fixture(
        seed: u64,
        shape: ConvShape,
        shift: u32,
        layout: Option<CheckLayout>,
    ) -> Fixture {
        let mut rng = Lcg(seed);
        let weight: Vec<i8> = (0..shape.c_out * shape.groups())
            .map(|_| rng.int8())
            .collect();
        let bias: Vec<i32> = (0..shape.c_out)
            .map(|_| (rng.next() % 4001) as i32 - 2000)
            .collect();
        let x: Vec<i8> = (0..shape.c_in * shape.h * shape.w)
            .map(|_| rng.int8())
            .collect();
        let mut op =
            LinearOp::conv("conv", "x", "y", shape, shift, weight, bias, relu_table()).unwrap();
        if let Some(layout) = layout {
            op.layout = layout;
        }
        fixture_of(Model::single(op), x)
    }

    fn fixture_of(model: Model, x: Vec<i8>) -> Fixture {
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

    const fn conv_shape(
        c_in: usize,
        hw: [usize; 2],
        c_out: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ConvShape {
        ConvShape {
            c_in,
            h: hw[0],
            w: hw[1],
            c_out,
            kernel,
            stride,
            padding,
        }
    }

    /// 2 channels of 6 by 6, to 3 channels, 3 by 3 kernel, padding 1: 36
    /// positions, so the default layout has 3 rows to a group, and every
    /// border window reads padding.
    fn conv() -> Fixture {
        (1..200)
            .map(|seed| {
                conv_fixture(
                    seed,
                    conv_shape(2, [6, 6], 3, [3, 3], [1, 1], [1, 1]),
                    9,
                    None,
                )
            })
            .find(|f| {
                let w = &f.witness.layers[0];
                w.q.iter().any(|&q| q >= 140)
                    && w.q.iter().any(|&q| q <= -140)
                    && w.q.iter().any(|&q| (2..100).contains(&q))
            })
            .expect("some seed covers every branch")
    }

    #[test]
    fn honest_convolutions_verify_across_shapes() {
        // (shape, shift, layout). The layouts cover one row to a group and
        // several, with and without spare slots in each kind of column.
        let layout = |w_cols, x_cols| Some(CheckLayout { w_cols, x_cols });
        let cases = [
            (conv_shape(2, [6, 6], 3, [3, 3], [1, 1], [1, 1]), 9, None),
            (conv_shape(1, [5, 5], 2, [3, 3], [1, 1], [0, 0]), 8, None),
            (conv_shape(3, [7, 6], 4, [3, 2], [2, 1], [0, 1]), 9, None),
            (conv_shape(2, [8, 8], 3, [3, 3], [2, 2], [1, 1]), 9, None),
            (conv_shape(2, [4, 4], 1, [1, 1], [1, 1], [0, 0]), 6, None),
            (conv_shape(1, [3, 3], 2, [3, 3], [1, 1], [2, 2]), 8, None),
            (conv_shape(1, [9, 9], 5, [3, 3], [1, 1], [1, 1]), 8, None),
            // 9 positions: every position in one row, a weight per row.
            (
                conv_shape(2, [3, 3], 4, [3, 3], [1, 1], [1, 1]),
                9,
                layout(1, 9),
            ),
            // Spare weight slots: 3 outputs in 2 rows of 2.
            (
                conv_shape(2, [3, 3], 3, [3, 3], [1, 1], [1, 1]),
                9,
                layout(2, 5),
            ),
            // Spare value slots: 16 positions in 3 rows of 7.
            (
                conv_shape(2, [4, 4], 3, [3, 3], [1, 1], [1, 1]),
                9,
                layout(1, 7),
            ),
            // More rows than either side needs alone would be refused; the
            // widest and the narrowest that fit.
            (
                conv_shape(2, [4, 4], 3, [3, 3], [1, 1], [1, 1]),
                9,
                layout(3, 16),
            ),
            (
                conv_shape(2, [4, 4], 3, [3, 3], [1, 1], [1, 1]),
                9,
                layout(1, 1),
            ),
        ];
        for (i, (shape, shift, layout)) in cases.into_iter().enumerate() {
            let f = conv_fixture(300 + i as u64, shape, shift, layout);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(
                matches!(outcome, Accepted),
                "{shape:?}, {layout:?}: {outcome:?}"
            );
            // A convolution is always checked.
            assert_eq!(f.modes(), vec![Matmul::Check]);
        }
    }

    #[test]
    fn a_convolution_is_laid_out_in_groups_of_rows() {
        let f = conv();
        let op = f.op();
        assert_eq!((op.c_out, op.groups, op.positions), (3, 18, 36));
        assert_eq!((op.n_in, op.n_out), (72, 108));
        // 36 positions at 16 to a row is 3 rows to a group, 12 values each;
        // the 3 weights then take one column.
        assert_eq!(
            f.commitment.tables[1],
            TableSpec::MatmulCheck {
                ops: vec![0],
                log_size: log_table_size(18 * 3),
                c_out: 3,
                positions: 36,
                w_cols: 1,
                x_cols: 12,
                by_position: false,
            }
        );
        // Each input element is read once for every window it is in: 9 in
        // the interior, 4 in a corner.
        let counts = f.model.read_counts(0);
        assert_eq!(counts[0], 4);
        assert_eq!(counts[7], 9);
        assert_eq!(counts.iter().sum::<u32>(), 2 * (16 * 9 + 16 * 6 + 4 * 4));
        // Rows are not an option for a convolution.
        let mut by_rows = f.model.clone();
        by_rows.ops[0].linear_mut().matmul = Matmul::Rows;
        assert!(setup(&by_rows, PARAMETERS_INSECURE_TEST).is_err());
        assert!(build_traces(&by_rows, &f.witness).is_err());
        assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
    }

    #[test]
    fn a_false_product_in_a_convolution_is_rejected() {
        let f = conv();
        let (io, traces) = false_product(&f);
        let outcome = f.attempt(&io, &traces);
        assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
    }

    /// The forgeries of the dense case, for a table with several rows to a
    /// group, and two more that work on the running columns a group has.
    #[test]
    fn no_forged_running_column_rescues_a_false_convolution() {
        let f = conv();
        let (io, traces) = false_product(&f);
        type Forgery = fn(usize, &CheckInputs, &mut CheckTrace);
        let forgeries: [(&str, Forgery); 7] = [
            ("matmul sum's end overwritten", |_, inputs, check| {
                check.matmul_sum[inputs.matmul_end] = check.rescale_sum[inputs.rescale_end];
            }),
            (
                "matmul sum overwritten from its end on",
                |_, inputs, check| {
                    let wanted = check.rescale_sum[inputs.rescale_end];
                    for value in &mut check.matmul_sum[inputs.matmul_end..] {
                        *value = wanted;
                    }
                },
            ),
            ("matmul sum shifted by a constant", |_, inputs, check| {
                let deficit =
                    check.rescale_sum[inputs.rescale_end] - check.matmul_sum[inputs.matmul_end];
                for value in &mut check.matmul_sum {
                    *value += deficit;
                }
            }),
            ("rescale sum's end overwritten", |_, inputs, check| {
                check.rescale_sum[inputs.rescale_end] = check.matmul_sum[inputs.matmul_end];
            }),
            ("rescale sum shifted by a constant", |_, inputs, check| {
                let deficit =
                    check.matmul_sum[inputs.matmul_end] - check.rescale_sum[inputs.rescale_end];
                for value in &mut check.rescale_sum[..=inputs.rescale_end] {
                    *value += deficit;
                }
            }),
            // The first group's running weights are altered on its last row
            // by just enough for the products to add up to the rescale
            // side's sum. Everything after follows honestly from that.
            ("a group's running weights forged", |_, inputs, check| {
                use stwo::core::fields::FieldExpOps;
                let last = inputs.last.iter().position(|&l| l == m31(1)).unwrap();
                let deficit =
                    check.rescale_sum[inputs.rescale_end] - check.matmul_sum[inputs.matmul_end];
                check.group_weights[last] += deficit * check.group_values[last].inverse();
                let products = inputs.products_of(&check.group_weights, &check.group_values);
                check.matmul_sum = matmul_sum_column(&products);
            }),
            ("a group's running values forged", |_, inputs, check| {
                use stwo::core::fields::FieldExpOps;
                let last = inputs.last.iter().position(|&l| l == m31(1)).unwrap();
                let deficit =
                    check.rescale_sum[inputs.rescale_end] - check.matmul_sum[inputs.matmul_end];
                check.group_values[last] += deficit * check.group_weights[last].inverse();
                let products = inputs.products_of(&check.group_weights, &check.group_values);
                check.matmul_sum = matmul_sum_column(&products);
            }),
        ];
        // The last two really do make the two sums meet.
        for forgery in &forgeries[5..] {
            let mut met = false;
            let _ = f.attempt_check(&io, &traces, |k, inputs, check| {
                forgery.1(k, inputs, check);
                met = check.matmul_sum[inputs.matmul_end] == check.rescale_sum[inputs.rescale_end];
            });
            assert!(met, "{}", forgery.0);
        }
        for (what, forgery) in forgeries {
            let outcome = f.attempt_check(&io, &traces, forgery);
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
            let honest = f.attempt_check(&f.io, &f.traces, forgery);
            assert!(
                matches!(honest, Accepted),
                "{what}, honest trace: {honest:?}"
            );
        }
    }

    #[test]
    fn an_altered_running_column_of_a_group_is_refused() {
        let f = conv();
        let one = SecureField::one();
        // A group is rows 3k to 3k + 2; the table has 54 real rows of 64.
        for row in [0, 1, 2, 3, 53, 54, 63] {
            let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
                check.group_weights[row] += one;
            });
            assert!(
                matches!(outcome, Refused),
                "weights, row {row}: {outcome:?}"
            );
            let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
                check.group_values[row] += one;
            });
            assert!(matches!(outcome, Refused), "values, row {row}: {outcome:?}");
            let outcome = f.attempt_check(&f.io, &f.traces, |_, _, check| {
                check.matmul_sum[row] += one;
            });
            assert!(matches!(outcome, Refused), "sum, row {row}: {outcome:?}");
        }
    }

    /// Where a value column reads nothing, for padding or because the slot
    /// is spare, what the prover writes there is ignored: padding reads as
    /// zero because it is not read at all.
    #[test]
    fn cells_that_read_nothing_do_not_count() {
        let f = conv();
        let op = f.op();
        let shape = check_shape(op);
        let rows = shape.rows_per_group();
        let mut ignored = 0;
        let outcome = f.attempt_traces(|t| {
            for (column, values) in t.layers[0].check_x.iter_mut().enumerate() {
                for (row, value) in values.iter_mut().enumerate() {
                    let (k, c) = (row / rows, row % rows);
                    let read = (k < op.groups)
                        .then(|| shape.position_of_slot(c * shape.x_cols + column))
                        .flatten()
                        .and_then(|p| op.read_at(k, p));
                    if read.is_none() {
                        *value = m31(77 + row as u32);
                        ignored += 1;
                    }
                }
            }
        });
        assert!(ignored > 100, "the fixture has padding and spare rows");
        assert!(matches!(outcome, Accepted), "{outcome:?}");

        // A cell that does read an element is another matter.
        let reading: Vec<(usize, usize)> = (0..op.groups * rows)
            .flat_map(|row| (0..shape.x_cols).map(move |column| (column, row)))
            .filter(|&(column, row)| {
                shape
                    .position_of_slot((row % rows) * shape.x_cols + column)
                    .and_then(|p| op.read_at(row / rows, p))
                    .is_some()
            })
            .collect();
        assert_eq!(
            reading.len() as u32,
            f.model.read_counts(0).iter().sum::<u32>()
        );
        for &(column, row) in [0, reading.len() / 3, reading.len() / 2, reading.len() - 1]
            .iter()
            .map(|&i| &reading[i])
        {
            let outcome = f.attempt_traces(|t| t.layers[0].check_x[column][row] += m31(1));
            assert!(
                sum_check_rejects(&outcome),
                "column {column}, row {row}: {outcome:?}"
            );
        }
    }

    /// The accumulators are those the convolution would have if its padding
    /// were 3 instead of 0, the rescale rows are right for them, the false
    /// output is claimed, and the prover writes 3 into every cell of the
    /// check table that stands for padding. If those cells counted, the
    /// check would be satisfied.
    #[test]
    fn padding_cannot_be_given_a_value() {
        let f = conv();
        let op = f.op().clone();
        let shape = op.conv.unwrap();
        // The same weights over the input with a border of 3s and no
        // padding: exactly the convolution with its padding set to 3.
        let (h, w) = (shape.h + 2, shape.w + 2);
        let bordered_shape = ConvShape {
            h,
            w,
            padding: [0, 0],
            ..shape
        };
        let mut bordered_x = vec![3i8; shape.c_in * h * w];
        for c in 0..shape.c_in {
            for y in 0..shape.h {
                for x in 0..shape.w {
                    bordered_x[c * h * w + (y + 1) * w + x + 1] =
                        f.x[c * shape.h * shape.w + y * shape.w + x];
                }
            }
        }
        let bordered = LinearOp::conv(
            "conv",
            "x",
            "y",
            bordered_shape,
            op.shift,
            op.weight.iter().map(|&w| w as i8).collect(),
            op.bias.clone(),
            op.table.clone(),
        )
        .unwrap();
        assert_eq!(bordered.n_out, op.n_out);
        let forged_layer = LayerWitness::honest(&bordered.into(), &[&bordered_x]);
        assert_ne!(forged_layer.acc, f.witness.layers[0].acc);
        let mut witness = f.witness.clone();
        witness.layers[0] = forged_layer;
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output, "the claim under test must be false");

        let mut traces = build_traces(&f.model, &witness).unwrap();
        let check = check_shape(&op);
        let rows = check.rows_per_group();
        for (column, values) in traces.layers[0].check_x.iter_mut().enumerate() {
            for (row, value) in values.iter_mut().enumerate().take(op.groups * rows) {
                let position = check.position_of_slot((row % rows) * check.x_cols + column);
                if position.is_some_and(|p| op.read_at(row / rows, p).is_none()) {
                    *value = m31(3);
                }
            }
        }
        let outcome = f.attempt(&io, &traces);
        assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
    }

    /// The convolution is run, honestly and completely, on an input other
    /// than the public one. Its matmul check is satisfied. Only its reads of
    /// the tensor find values that were never emitted.
    #[test]
    fn a_convolution_run_on_a_different_input_is_rejected() {
        let f = conv();
        type Edit = fn(&mut Vec<i8>);
        let edits: [(&str, Edit); 2] = [
            ("one element altered", |x| x[8] = x[8].wrapping_add(1)),
            ("two elements exchanged", |x| x.swap(7, 8)),
        ];
        for (what, edit) in edits {
            let mut other = f.x.clone();
            edit(&mut other);
            assert_ne!(other, f.x, "{what}");
            let forged = ModelWitness::honest(&f.model, &other);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            traces.input_value = f.traces.input_value.clone();
            let io = PublicIo {
                input: wide(&f.x),
                output: forged.public_io().output,
                length: None,
            };
            assert_ne!(io.output, f.io.output, "{what}: the claim must be false");
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    /// Two accumulators of one output channel, at different positions, are
    /// wrong by amounts that cancel. Positions, like channels, are weighted
    /// by different powers of the challenge.
    #[test]
    fn errors_that_cancel_across_positions_are_refused() {
        let f = conv();
        let w0 = &f.witness.layers[0];
        let positions = f.op().positions;
        // An in-range positive output and a saturated one in one channel.
        let (up, down) = (0..f.op().n_out)
            .flat_map(|a| (0..f.op().n_out).map(move |b| (a, b)))
            .find(|&(a, b)| {
                a / positions == b / positions && (2..100).contains(&w0.q[a]) && w0.q[b] >= 140
            })
            .expect("the fixture has such a pair");
        let step = 1i64 << f.op().shift;
        let mut witness = f.witness.clone();
        let w = &mut witness.layers[0];
        w.acc[up] += step;
        w.q[up] += 1;
        w.pre[up] += 1;
        w.y[up] = f.op().activate(w.pre[up] as i8) as i64;
        w.acc[down] -= step;
        w.q[down] -= 1;
        w.d[down] -= 1;
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output, "the claim under test must be false");
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&io, &traces);
        assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn proof_for_an_altered_convolution_fails_against_the_original_commitment() {
        let f = conv();
        type Edit = fn(&mut LinearOp);
        let edits: [(&str, Edit); 3] = [
            ("weight", |op| {
                op.weight[11] = (op.weight[11] as i8).wrapping_add(1) as i16
            }),
            ("bias", |op| op.bias[2] += 1),
            ("activation table entry", |op| {
                op.table[200] = op.table[200].wrapping_add(1)
            }),
        ];
        for (what, edit) in edits {
            let mut op = f.op().clone();
            edit(&mut op);
            let other = fixture_of(Model::single(op), f.x.clone());
            let proof = other.prove_honest();
            verify(&other.commitment, &other.io, proof.clone()).unwrap();
            let result = verify(&f.commitment, &other.io, proof);
            assert!(
                matches!(result, Err(VerifyError::RootMismatch)),
                "{what}: {result:?}"
            );
        }
        // Another stride or padding is another wiring, under the same root
        // or not: the proof is for other tables.
        for (what, shape) in [
            ("padding", conv_shape(2, [6, 6], 3, [3, 3], [1, 1], [0, 0])),
            ("stride", conv_shape(2, [6, 6], 3, [3, 3], [2, 2], [1, 1])),
            ("kernel", conv_shape(2, [6, 6], 3, [1, 1], [1, 1], [0, 0])),
        ] {
            let k = shape.groups();
            let op = LinearOp::conv(
                "conv",
                "x",
                "y",
                shape,
                9,
                f.op().weight[..3 * k].iter().map(|&w| w as i8).collect(),
                f.op().bias.clone(),
                relu_table(),
            )
            .unwrap();
            let other = fixture_of(Model::single(op), f.x.clone());
            let proof = other.prove_honest();
            verify(&other.commitment, &other.io, proof.clone()).unwrap();
            assert!(
                verify(&f.commitment, &other.io, proof).is_err() || other.io.output.len() != 108,
                "{what}"
            );
        }
    }

    #[test]
    fn commitment_with_other_convolution_parameters_is_refused() {
        let f = conv();
        type Edit = fn(&mut TableSpec);
        let edits: [(&str, Edit); 6] = [
            ("positions", |t| {
                if let TableSpec::MatmulCheck { positions, .. } = t {
                    *positions -= 1
                }
            }),
            ("values per row", |t| {
                if let TableSpec::MatmulCheck { x_cols, .. } = t {
                    *x_cols += 1
                }
            }),
            ("fewer values per row", |t| {
                if let TableSpec::MatmulCheck { x_cols, .. } = t {
                    *x_cols -= 1
                }
            }),
            ("outputs", |t| {
                if let TableSpec::MatmulCheck { c_out, .. } = t {
                    *c_out -= 1
                }
            }),
            ("weights per row", |t| {
                if let TableSpec::MatmulCheck { w_cols, .. } = t {
                    *w_cols += 1
                }
            }),
            ("height", |t| {
                if let TableSpec::MatmulCheck { log_size, .. } = t {
                    *log_size += 1
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables[1]);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    // ---- add ---------------------------------------------------------------------

    /// One add of the input to itself, with the identity table, on an input
    /// chosen to cover every branch: sums in range, past each bound, at each
    /// bound, and one equal to 126, which is where a selector that is not a
    /// bit could do the most.
    fn doubling_with(table: Vec<i8>) -> Fixture {
        let x: Vec<i8> = vec![63, 100, -100, 5, -7, 127, -128, 0, 64, -65, 1, 50, -64];
        let add = AddOp::new("add", "x", "x", "y", x.len(), table).unwrap();
        fixture_of(Model::new(vec![add]).unwrap(), x)
    }

    fn doubling() -> Fixture {
        doubling_with(identity_table())
    }

    /// A dense layer, then its output added to its input: the smallest model
    /// in which an add reads two different tensors and a tensor has two
    /// readers.
    fn residual(matmul: Matmul) -> Fixture {
        (1..400)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let n = 9;
                let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
                let bias: Vec<i32> = (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
                let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
                let wiring = crate::model::MacWiring::dense(n, n);
                let mut dense = LinearOp::new(
                    "fc",
                    "t0",
                    "t1",
                    n,
                    n,
                    8,
                    weight,
                    bias,
                    wiring,
                    identity_table(),
                )
                .unwrap();
                dense.matmul = matmul;
                let add = AddOp::new("add", "t1", "t0", "t2", n, relu_table()).unwrap();
                let ops: Vec<Op> = vec![dense.into(), add.into()];
                fixture_of(Model::new(ops).unwrap(), x)
            })
            .find(|f| {
                let (t0, t1) = (f.witness.tensor(0), f.witness.tensor(1));
                let sums: Vec<i64> = t0.iter().zip(t1).map(|(a, b)| a + b).collect();
                sums.iter().any(|&q| q > 127)
                    && sums.iter().any(|&q| q < -128)
                    && sums.iter().any(|&q| (2..100).contains(&q))
                    && t0 != t1
                    && t0[0] != t0[1]
                    && t1[0] != t1[1]
            })
            .expect("some seed covers every branch")
    }

    #[test]
    fn honest_adds_verify() {
        let f = doubling();
        let w = &f.witness.layers[0];
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
        assert_eq!(
            w.pre,
            vec![126, 127, -128, 10, -14, 127, -128, 0, 127, -128, 2, 100, -128]
        );
        assert_eq!(w.b_hi, vec![0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(w.b_lo, vec![0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]);
        assert_eq!(w.d, vec![0, 72, 71, 0, 0, 126, 127, 0, 0, 1, 0, 0, 0]);
        assert_eq!(
            f.commitment.tables,
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::Add {
                    ops: vec![0],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        );
        // The input is read twice by the add, element by element.
        assert_eq!(f.model.read_counts(0), vec![2; 13]);
        for table in [identity_table(), relu_table(), random_table(5)] {
            let f = doubling_with(table);
            assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
            assert_eq!(f.prove_honest().claimed_sums.len(), 4);
        }
        for matmul in Matmul::ALL {
            let f = residual(matmul);
            assert_eq!(
                f.model.read_counts(0).iter().max(),
                Some(&match matmul {
                    Matmul::Rows => 10,
                    Matmul::Check => 2,
                })
            );
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
        }
    }

    #[test]
    fn padding_rows_of_an_add_are_constrained_only_within_themselves() {
        let f = doubling();
        // Two other addends on a padding row, with everything following: the
        // row reads nothing and emits nothing, so this is accepted.
        let outcome = f.attempt_traces(|t| {
            let add = &mut t.layers[0].add;
            add.a[14] = m31(3);
            add.b[14] = m31(4);
            add.y_sat[14] = m31(7);
            add.y[14] = m31(7);
            t.recount_multiplicities(&f.model);
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // A padding row whose output is not its sum is still refused.
        let outcome = f.attempt_traces(|t| {
            t.layers[0].add.y_sat[14] = m31(7);
            t.layers[0].add.y[14] = m31(7);
            t.recount_multiplicities(&f.model);
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    #[test]
    fn any_altered_value_of_an_add_is_not_accepted() {
        let f = doubling();
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 5] = [
            ("b_lo", |w| w.b_lo[3] ^= 1),
            ("b_hi", |w| w.b_hi[3] ^= 1),
            ("d", |w| w.d[3] += 1),
            ("pre", |w| w.pre[3] += 1),
            ("y", |w| w.y[3] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w));
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // An altered addend in the table, with the sum left as it was.
        for column in 0..2 {
            let outcome = f.attempt_traces(|t| {
                let add = &mut t.layers[0].add;
                [&mut add.a, &mut add.b][column][3] += m31(1);
            });
            assert!(!matches!(outcome, Accepted), "addend {column}: {outcome:?}");
        }
    }

    /// A sum that is not what the addends give, with everything after it
    /// consistent and the false output claimed.
    #[test]
    fn a_false_sum_is_rejected() {
        let f = doubling();
        // Row 3 is 5 + 5 = 10. Claim 11, with both addends as they are.
        let outcome = f.attempt_edit(|w, io| {
            w.pre[3] = 11;
            w.y[3] = 11;
            io.output[3] = 11;
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // The same with one addend altered to make the sum come out: the
        // table is right in itself, and its read of the tensor is not.
        let mut witness = f.witness.clone();
        witness.layers[0].pre[3] = 11;
        witness.layers[0].y[3] = 11;
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[0].add.b[3] = m31(6);
        let io = witness.public_io();
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn an_add_must_saturate_as_the_spec_says() {
        let f = doubling();
        // Row 3 is in range (10). Row 1 is past the upper bound (200).
        type Edit = fn(&mut LayerWitness, &mut PublicIo);
        let edits: [(&str, Edit); 5] = [
            // Claiming saturation that did not happen: the distance would
            // be negative.
            ("high bit set while in range", |w, io| {
                w.b_hi[3] = 1;
                w.d[3] = 10 - 128;
                w.pre[3] = 127;
                w.y[3] = 127;
                io.output[3] = 127;
            }),
            ("low bit set while in range", |w, io| {
                w.b_lo[3] = 1;
                w.d[3] = -129 - 10;
                w.pre[3] = -128;
                w.y[3] = -128;
                io.output[3] = -128;
            }),
            // Not saturating a sum that is out of range: 200 is not an
            // input of any activation table.
            ("bits clear while out of range", |w, _| {
                w.b_hi[1] = 0;
                w.d[1] = 0;
                w.pre[1] = 200;
            }),
            ("both bits set", |w, _| {
                w.b_lo[1] = 1;
                w.d[1] = -257;
                w.pre[1] = 200 - 2 * 200 + 127 - 128;
            }),
            ("distance one too large", |w, _| w.d[1] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(edit);
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // The first three leave every constraint satisfied; a lookup is
        // what fails.
        for (what, edit) in &edits[..3] {
            let outcome = f.attempt_edit(*edit);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    /// Row 0 is 63 + 63 = 126. With the upper selector set to -26 instead of
    /// a bit, the saturated value comes out as 100 and the distance as 52,
    /// which is a byte. Every lookup is satisfied and the output 100 is
    /// claimed. Only the constraint that the selector is a bit objects.
    #[test]
    fn an_adds_selector_that_is_not_a_bit_is_refused() {
        let f = doubling();
        assert_eq!(f.witness.tensor(0)[0] * 2, 126);
        let outcome = f.attempt_edit(|w, io| {
            w.b_hi[0] = -26;
            w.d[0] = -26 * (126 - 128);
            // q + b_hi * (127 - q), with q = 126.
            w.pre[0] = 126 - 26;
            w.y[0] = 100;
            io.output[0] = 100;
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // The forgery is otherwise sound: with the selector's square in
        // place of the selector it would be a bit, and nothing else in it
        // is out of place.
        let mut witness = f.witness.clone();
        witness.layers[0].d[0] = 52;
        let traces = build_traces(&f.model, &witness).unwrap();
        assert_eq!(traces.layers[0].add.d_limbs[0][0], m31(52));
        assert!(traces.range_mult[52] != m31(0));
    }

    #[test]
    fn an_add_reads_each_of_its_tensors_where_it_says() {
        for matmul in Matmul::ALL {
            let f = residual(matmul);
            // The two addends exchanged between the columns. The sum, and
            // so the output, is the same and true; each column reads the
            // wrong tensor.
            let outcome = f.attempt_traces(|t| {
                let add = &mut t.layers[1].add;
                std::mem::swap(&mut add.a, &mut add.b);
            });
            assert!(
                sum_check_rejects(&outcome),
                "{matmul:?}, exchanged: {outcome:?}"
            );
            // Two elements exchanged within one addend, and the add run on
            // that: every value was emitted, at another index.
            let outcome = f.attempt_traces(|t| t.layers[1].add.a.swap(0, 1));
            assert!(
                !matches!(outcome, Accepted),
                "{matmul:?}, reordered: {outcome:?}"
            );
        }
    }

    /// The dense layer is honest. The add is run, honestly and completely,
    /// on a tensor that differs from the dense layer's output in one
    /// element, and its output is claimed.
    #[test]
    fn an_add_run_on_a_different_tensor_is_rejected() {
        for matmul in Matmul::ALL {
            let f = residual(matmul);
            let mut first = f.witness.layers[0].clone();
            // An element whose sum is in range and positive, so that the
            // change reaches the output.
            let j = (0..first.y.len())
                .find(|&j| (2..100).contains(&(first.y[j] + f.witness.x[j])))
                .expect("the fixture has such an element");
            first.y[j] += 1;
            let forged = ModelWitness::honest_from(&f.model, &f.x, 1, &[first]);
            assert_ne!(forged.public_io().output, f.io.output);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            traces.layers[0] = f.traces.layers[0].clone();
            traces.recount_multiplicities(&f.model);
            let io = forged.public_io();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
        }
    }

    // ---- add with shifts ----------------------------------------------------

    /// One add of the input to itself with input shifts of 1 and 3 and a
    /// rescale by 2: 10 x / 4, rounded half up. The input covers a quotient
    /// in range, halves of both signs, saturation both ways and the values
    /// next to each bound.
    fn scaling_with(table: Vec<i8>) -> Fixture {
        let x: Vec<i8> = vec![63, 100, -100, 5, -7, 127, -128, 0, 1, 50, -51, 3, -3];
        let add = AddOp::scaled("add", "x", "x", "y", x.len(), [1, 3], 2, table).unwrap();
        fixture_of(Model::new(vec![add]).unwrap(), x)
    }

    fn scaling() -> Fixture {
        scaling_with(identity_table())
    }

    /// A dense layer, then its output and its input added with different
    /// shifts: `t2 = relu(round((t1 + 4 t0) / 4))`. The add reads two
    /// different tensors, so which column reads which, and which shift goes
    /// with which, can be told apart.
    fn scaled_residual_with(matmul: Matmul, input_shifts: [u32; 2]) -> Fixture {
        (1..400)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let n = 9;
                let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
                let bias: Vec<i32> = (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
                let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
                let mut dense =
                    LinearOp::dense("fc", n, n, 8, weight, bias, identity_table()).unwrap();
                (dense.input, dense.output) = ("t0".into(), "t1".into());
                dense.matmul = matmul;
                let add = AddOp::scaled("add", "t1", "t0", "t2", n, input_shifts, 2, relu_table())
                    .unwrap();
                let ops: Vec<Op> = vec![dense.into(), add.into()];
                fixture_of(Model::new(ops).unwrap(), x)
            })
            .find(|f| {
                let q = &f.witness.layers[1].q;
                q.iter().any(|&q| q > 127)
                    && q.iter().any(|&q| q < -128)
                    && q.iter().any(|&q| (2..100).contains(&q))
                    && f.witness.tensor(0) != f.witness.tensor(1)
            })
            .expect("some seed covers every branch")
    }

    fn scaled_residual(matmul: Matmul) -> Fixture {
        scaled_residual_with(matmul, [0, 2])
    }

    #[test]
    fn honest_scaled_adds_verify() {
        let f = scaling();
        let w = &f.witness.layers[0];
        // 10 x, and a rounded quarter of it, worked by hand.
        assert_eq!(
            w.acc,
            vec![630, 1000, -1000, 50, -70, 1270, -1280, 0, 10, 500, -510, 30, -30]
        );
        assert_eq!(
            w.q,
            vec![158, 250, -250, 13, -17, 318, -320, 0, 3, 125, -127, 8, -7]
        );
        assert_eq!(
            w.pre,
            vec![127, 127, -128, 13, -17, 127, -128, 0, 3, 125, -127, 8, -7]
        );
        // The remainders of 10 x + 2 by 4.
        assert_eq!(w.r, vec![0, 2, 2, 0, 0, 0, 2, 2, 0, 2, 0, 0, 0]);
        for (j, &acc) in w.acc.iter().enumerate() {
            assert_eq!(acc + 2, 4 * w.q[j] + w.r[j]);
        }
        assert_eq!(
            f.commitment.tables,
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::ScaledAdd {
                    ops: vec![0],
                    log_size: 4,
                    shift_a: 1,
                    shift_b: 3,
                    bits_a: 8,
                    bits_b: 8,
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 2,
                    q_bits: 10,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        );
        let info = &f.commitment.info[0];
        assert_eq!(
            (info.kind.as_str(), info.shift, info.q_bits),
            ("add", Some(2), Some(10))
        );
        assert_eq!(f.model.read_counts(0), vec![2; 13]);
        for table in [identity_table(), relu_table(), random_table(5)] {
            let f = scaling_with(table);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            assert_eq!(f.prove_honest().claimed_sums.len(), 5);
        }
        for matmul in Matmul::ALL {
            let f = scaled_residual(matmul);
            // The add's rescale table takes accumulators over the bus
            // however the dense layer is proved.
            let rows_mode: Vec<&[u32]> = f
                .commitment
                .tables
                .iter()
                .filter_map(|table| match table {
                    TableSpec::Rescale {
                        ops,
                        matmul: Matmul::Rows,
                        ..
                    } => Some(ops.as_slice()),
                    _ => None,
                })
                .collect();
            assert!(rows_mode.iter().any(|ops| ops.contains(&1)), "{matmul:?}");
            assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // What was proved is the spec: t1 + 4 t0, a rounded quarter of
            // it, saturated, through the ReLU.
            let (t0, t1) = (f.witness.tensor(0), f.witness.tensor(1));
            let want: Vec<i64> = t0
                .iter()
                .zip(t1)
                .map(|(&x, &y)| (y + 4 * x + 2).div_euclid(4).clamp(-128, 127).max(0))
                .collect();
            assert_eq!(f.witness.tensor(2), want);
        }
    }

    #[test]
    fn any_altered_value_of_a_scaled_add_is_not_accepted() {
        let f = scaling();
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 8] = [
            ("acc", |w| w.acc[3] += 1),
            ("q", |w| w.q[3] += 1),
            ("r", |w| w.r[3] += 1),
            ("b_lo", |w| w.b_lo[3] ^= 1),
            ("b_hi", |w| w.b_hi[3] ^= 1),
            ("d", |w| w.d[3] += 1),
            ("pre", |w| w.pre[3] += 1),
            ("y", |w| w.y[3] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w));
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // An altered addend in the add's own table, with everything else as
        // it was: neither its read of the tensor nor the sum it hands on is
        // right.
        for column in 0..2 {
            let outcome = f.attempt_traces(|t| {
                let add = &mut t.layers[0].add;
                [&mut add.a, &mut add.b][column][3] += m31(1);
            });
            assert!(sum_check_rejects(&outcome), "addend {column}: {outcome:?}");
        }
    }

    /// An accumulator that is not the sum of the shifted addends, with the
    /// rescale that follows from it and the false output claimed. Every
    /// constraint holds; the sum the add's table puts on the bus is not the
    /// one the rescale table reads.
    #[test]
    fn a_false_scaled_sum_is_rejected() {
        let f = scaling();
        // Row 3 is 10 * 5 = 50, a quarter of which rounds to 13. Claim 14.
        let outcome = f.attempt_edit(|w, io| {
            w.acc[3] += 4;
            w.q[3] += 1;
            w.pre[3] += 1;
            w.y[3] += 1;
            io.output[3] += 1;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // The same with an addend altered in the add's table to make the
        // sum come out: 2 a + 8 b = 54 with b = 5.5 has no solution, so a
        // is altered: 2 * 7 + 8 * 5 = 54.
        let mut witness = f.witness.clone();
        let w = &mut witness.layers[0];
        (w.acc[3], w.q[3], w.pre[3], w.y[3]) = (54, 14, 14, 14);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[0].add.a[3] = m31(7);
        let io = witness.public_io();
        assert_eq!(io.output[3], 14);
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_scaled_add_must_rescale_and_saturate_as_the_spec_says() {
        let f = scaling();
        // Row 3: acc 50, q 13, r 0, in range. Row 0: q 158, saturated.
        type Edit = fn(&mut LayerWitness, &mut PublicIo);
        let edits: [(&str, Edit); 5] = [
            // 50 + 2 = 12 * 4 + 4: a remainder that is not below the divisor.
            ("quotient one less, remainder a whole step more", |w, io| {
                w.q[3] = 12;
                w.r[3] = 4;
                w.pre[3] = 12;
                w.y[3] = 12;
                io.output[3] = 12;
            }),
            ("quotient one more, remainder negative", |w, io| {
                w.q[3] = 14;
                w.r[3] = -4;
                w.pre[3] = 14;
                w.y[3] = 14;
                io.output[3] = 14;
            }),
            ("not saturating a quotient out of range", |w, _| {
                w.b_hi[0] = 0;
                w.d[0] = 0;
                w.pre[0] = 158;
            }),
            ("saturating a quotient in range", |w, io| {
                w.b_hi[3] = 1;
                w.d[3] = 13 - 128;
                w.pre[3] = 127;
                w.y[3] = 127;
                io.output[3] = 127;
            }),
            ("distance one too large", |w, _| w.d[0] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(edit);
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
    }

    #[test]
    fn a_scaled_add_reads_each_tensor_with_its_own_shift() {
        for matmul in Matmul::ALL {
            let f = scaled_residual(matmul);
            // The two addends exchanged between the columns: each column
            // reads the wrong tensor, and the sum is 4 t1 + t0.
            let outcome = f.attempt_traces(|t| {
                let add = &mut t.layers[1].add;
                std::mem::swap(&mut add.a, &mut add.b);
            });
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
            // The add computed, honestly and completely, with the two
            // shifts exchanged, and its output claimed: 4 t1 + t0 in place
            // of t1 + 4 t0. The reads are right; the sum handed on is not
            // the one the rescale table was given.
            let other = scaled_residual_with(matmul, [2, 0]);
            assert_eq!(other.x, f.x);
            assert_ne!(other.witness.layers[1].acc, f.witness.layers[1].acc);
            assert_ne!(other.io.output, f.io.output);
            let traces = build_traces(&f.model, &other.witness).unwrap();
            let outcome = f.attempt(&other.io, &traces);
            assert!(
                sum_check_rejects(&outcome),
                "{matmul:?}, shifts: {outcome:?}"
            );
            // And the other model's own proof is not accepted under this
            // model's commitment, whose table list has other shifts.
            assert_ne!(other.commitment.tables, f.commitment.tables);
            assert!(verify(&f.commitment, &other.io, other.prove_honest()).is_err());
        }
    }

    /// The dense layer is honest. The add is run, honestly and completely,
    /// on a tensor that differs from the dense layer's output in one
    /// element, and its output is claimed.
    #[test]
    fn a_scaled_add_run_on_a_different_tensor_is_rejected() {
        for matmul in Matmul::ALL {
            let f = scaled_residual(matmul);
            let forged = (0..9)
                .map(|j| {
                    let mut first = f.witness.layers[0].clone();
                    first.y[j] += if first.y[j] < 100 { 8 } else { -8 };
                    ModelWitness::honest_from(&f.model, &f.x, 1, &[first])
                })
                .find(|forged| forged.public_io().output != f.io.output)
                .expect("some element reaches the output");
            let mut traces = build_traces(&f.model, &forged).unwrap();
            traces.layers[0] = f.traces.layers[0].clone();
            traces.recount_multiplicities(&f.model);
            let io = forged.public_io();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
        }
    }

    /// Three adds, all rescaled alike: the first and the third with one pair
    /// of input shifts and the second with the pair the other way round.
    /// The first and the third share a scaled add table. A rescale table
    /// does not ask about input shifts: the first two share one, which is
    /// then as tall as a shared table may be, and the third has another.
    fn three_scaled_adds() -> Fixture {
        let x: Vec<i8> = vec![63, 100, -100, 5, -7, 127, -128, 0, 1, 50, -51, 3, -3];
        let n = x.len();
        let add = |name: &str, tensors: [&str; 3], shifts: [u32; 2], table: Vec<i8>| -> Op {
            AddOp::scaled(
                name, tensors[0], tensors[1], tensors[2], n, shifts, 2, table,
            )
            .unwrap()
            .into()
        };
        let ops = vec![
            add("first", ["t0", "t0", "t1"], [1, 3], identity_table()),
            add("second", ["t1", "t0", "t2"], [3, 1], relu_table()),
            add("third", ["t2", "t1", "t3"], [1, 3], identity_table()),
        ];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    #[test]
    fn scaled_adds_share_tables_by_their_shifts() {
        let f = three_scaled_adds();
        assert_eq!(
            f.commitment.tables[1..5],
            [
                TableSpec::ScaledAdd {
                    ops: vec![0, 2],
                    log_size: 5,
                    shift_a: 1,
                    shift_b: 3,
                    bits_a: 8,
                    bits_b: 8,
                },
                TableSpec::ScaledAdd {
                    ops: vec![1],
                    log_size: 4,
                    shift_a: 3,
                    shift_b: 1,
                    bits_a: 8,
                    bits_b: 8,
                },
                TableSpec::Rescale {
                    ops: vec![0, 1],
                    log_size: 5,
                    shift: 2,
                    q_bits: 10,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
                TableSpec::Rescale {
                    ops: vec![2],
                    log_size: 4,
                    shift: 2,
                    q_bits: 10,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
            ]
        );
        assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // The second add's rows of the rescale table given the first add's
        // accumulators, with everything that follows from them. Each is a
        // true sum of the model, under another operation's number.
        let honest = &f.witness.layers;
        assert_ne!(honest[0].acc, honest[1].acc);
        let mut second = honest[0].clone();
        second.y = second
            .pre
            .iter()
            .map(|&v| f.model.ops[1].activate(v))
            .collect();
        let forged = ModelWitness::honest_from(&f.model, &f.x, 2, &[honest[0].clone(), second]);
        assert_ne!(forged.public_io().output, f.io.output);
        let traces = build_traces(&f.model, &forged).unwrap();
        let outcome = f.attempt(&forged.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_commitment_with_other_shifts_for_a_scaled_add_is_refused() {
        let f = scaling();
        type Edit = fn(&mut Vec<TableSpec>);
        let edits: [(&str, Edit); 6] = [
            ("the input shifts exchanged", |t| {
                t[1] = TableSpec::ScaledAdd {
                    ops: vec![0],
                    log_size: 4,
                    shift_a: 3,
                    shift_b: 1,
                    bits_a: 8,
                    bits_b: 8,
                }
            }),
            ("another input shift", |t| {
                t[1] = TableSpec::ScaledAdd {
                    ops: vec![0],
                    log_size: 4,
                    shift_a: 1,
                    shift_b: 2,
                    bits_a: 8,
                    bits_b: 8,
                }
            }),
            ("another rescale shift", |t| {
                t[2] = TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 3,
                    q_bits: 10,
                    matmul: Matmul::Rows,
                    bits: 8,
                }
            }),
            ("a rescale that waits for a matmul sum", |t| {
                t[2] = TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 2,
                    q_bits: 10,
                    matmul: Matmul::Check,
                    bits: 8,
                }
            }),
            ("no rescale", |t| {
                t.remove(2);
            }),
            ("an input shift outside the spec", |t| {
                t[1] = TableSpec::ScaledAdd {
                    ops: vec![0],
                    log_size: 4,
                    shift_a: 1,
                    shift_b: 22,
                    bits_a: 8,
                    bits_b: 8,
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    // ---- product -------------------------------------------------------------

    /// The input squared, element by element: `y = round(x * x / 2^7)`,
    /// saturated, through `table`.
    fn squaring_with(table: Vec<i8>) -> Fixture {
        let x: Vec<i8> = vec![100, -128, 127, -3, 8, -8, 0, 1, 50, -51, 90, 11, -127];
        let product = ProductOp::new("square", "x", "x", "y", x.len(), 7, table).unwrap();
        fixture_of(Model::new(vec![product]).unwrap(), x)
    }

    /// A gated layer: two dense layers from one input, one through a table
    /// and one not, and the product of their outputs,
    /// `t3 = round(t1 * t2 / 2^6)`. The product reads two different tensors,
    /// so which column reads which can be told apart.
    fn gated(matmul: Matmul) -> Fixture {
        (1..400)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let n = 9;
                let mut dense = |name: &str, output: &str, table: Vec<i8>| {
                    let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
                    let bias: Vec<i32> =
                        (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
                    let mut op = LinearOp::dense(name, n, n, 8, weight, bias, table).unwrap();
                    (op.input, op.output) = ("t0".into(), output.into());
                    op.matmul = matmul;
                    op
                };
                let gate = dense("gate", "t1", random_table(seed));
                let up = dense("up", "t2", identity_table());
                let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
                let product =
                    ProductOp::new("product", "t1", "t2", "t3", n, 6, identity_table()).unwrap();
                let ops: Vec<Op> = vec![gate.into(), up.into(), product.into()];
                fixture_of(Model::new(ops).unwrap(), x)
            })
            .find(|f| {
                let q = &f.witness.layers[2].q;
                q.iter().any(|&q| !(-128..=127).contains(&q))
                    && q.iter().any(|&q| (2..100).contains(&q))
                    && f.witness.tensor(1) != f.witness.tensor(2)
            })
            .expect("some seed covers every branch")
    }

    #[test]
    fn honest_products_verify() {
        let f = squaring_with(identity_table());
        let w = &f.witness.layers[0];
        assert_eq!(
            w.acc,
            vec![10000, 16384, 16129, 9, 64, 64, 0, 1, 2500, 2601, 8100, 121, 16129]
        );
        // Rounded, with halves up, and the square of -128 saturated.
        assert_eq!(w.q, vec![78, 128, 126, 0, 1, 1, 0, 0, 20, 20, 63, 1, 126]);
        assert_eq!(w.pre, vec![78, 127, 126, 0, 1, 1, 0, 0, 20, 20, 63, 1, 126]);
        for (j, &acc) in w.acc.iter().enumerate() {
            assert_eq!(acc + 64, 128 * w.q[j] + w.r[j]);
        }
        assert_eq!(
            f.commitment.tables,
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::Product {
                    ops: vec![0],
                    log_size: 4,
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 7,
                    q_bits: 9,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        );
        let info = &f.commitment.info[0];
        assert_eq!(
            (info.kind.as_str(), info.shift, info.q_bits),
            ("product", Some(7), Some(9))
        );
        assert_eq!(f.model.read_counts(0), vec![2; 13]);
        for table in [identity_table(), relu_table(), random_table(5)] {
            let f = squaring_with(table);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            assert_eq!(f.prove_honest().claimed_sums.len(), 5);
        }
        for matmul in Matmul::ALL {
            let f = gated(matmul);
            assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // What was proved is the spec: t1 t2, a rounded 64th of it,
            // saturated.
            let (t1, t2) = (f.witness.tensor(1), f.witness.tensor(2));
            let want: Vec<i64> = t1
                .iter()
                .zip(t2)
                .map(|(&a, &b)| (a * b + 32).div_euclid(64).clamp(-128, 127))
                .collect();
            assert_eq!(f.witness.tensor(3), want);
        }
    }

    #[test]
    fn any_altered_value_of_a_product_is_not_accepted() {
        let f = squaring_with(identity_table());
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 8] = [
            ("acc", |w| w.acc[8] += 1),
            ("q", |w| w.q[8] += 1),
            ("r", |w| w.r[8] += 1),
            ("b_lo", |w| w.b_lo[8] ^= 1),
            ("b_hi", |w| w.b_hi[8] ^= 1),
            ("d", |w| w.d[8] += 1),
            ("pre", |w| w.pre[8] += 1),
            ("y", |w| w.y[8] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w));
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // Any one of the product table's three columns altered alone: the
        // product no longer holds.
        for column in 0..3 {
            let outcome = f.attempt_traces(|t| {
                let product = &mut t.layers[0].add;
                [&mut product.a, &mut product.b, &mut product.acc][column][8] += m31(1);
            });
            assert!(matches!(outcome, Refused), "column {column}: {outcome:?}");
        }
    }

    /// An accumulator that is not the product of the two values read, with
    /// the rescale that follows from it and the false output claimed.
    #[test]
    fn a_product_that_is_not_the_product_is_not_accepted() {
        let f = squaring_with(identity_table());
        // Row 8 is 50 * 50 = 2500, which rescales to 20. Claim 21.
        let edit = |w: &mut LayerWitness, io: &mut PublicIo| {
            w.acc[8] += 128;
            w.q[8] += 1;
            w.pre[8] += 1;
            w.y[8] += 1;
            io.output[8] += 1;
        };
        // The product table's constraint is what refuses it.
        let outcome = f.attempt_edit(edit);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // Were that constraint missing, the product table could hand on the
        // true product: then the bus is what fails.
        let mut witness = f.witness.clone();
        let mut io = f.io.clone();
        edit(&mut witness.layers[0], &mut io);
        assert_eq!(io, witness.public_io());
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[0].add.acc[8] = m31(2500);
        assert!(sum_check_rejects(&f.attempt(&io, &traces)));
        // An operand altered to make the product come out, 50 * 53 = 2650,
        // which rescales to 21: the constraint holds, and the read of the
        // operand does not.
        let mut acc = f.witness.layers[0].acc.clone();
        acc[8] = 2650;
        let layer = LayerWitness::from_accumulators(&f.model.ops[0], acc);
        let witness = ModelWitness::honest_from(&f.model, &f.x, 1, &[layer]);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[0].add.b[8] = m31(53);
        let io = witness.public_io();
        assert_eq!(io.output[8], 21);
        assert!(sum_check_rejects(&f.attempt(&io, &traces)));
    }

    /// Every element's first operand taken from the next element, the
    /// products of those pairs rescaled honestly, and the output claimed.
    /// Every constraint holds; the product table reads values at indices
    /// that do not hold them.
    #[test]
    fn a_product_with_an_operand_from_another_element_is_rejected() {
        for matmul in Matmul::ALL {
            let f = gated(matmul);
            let (t1, t2) = (f.witness.tensor(1).to_vec(), f.witness.tensor(2).to_vec());
            let n = t1.len();
            let next = |j: usize| t1[(j + 1) % n];
            let acc: Vec<i64> = (0..n).map(|j| next(j) * t2[j]).collect();
            assert_ne!(acc, f.witness.layers[2].acc);
            let layers = [
                f.witness.layers[0].clone(),
                f.witness.layers[1].clone(),
                LayerWitness::from_accumulators(&f.model.ops[2], acc),
            ];
            let forged = ModelWitness::honest_from(&f.model, &f.x, 3, &layers);
            let io = forged.public_io();
            assert_ne!(io.output, f.io.output);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            for j in 0..n {
                traces.layers[2].add.a[j] = felt(next(j));
            }
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
            // The two operands exchanged between the columns: the product is
            // the same, and each column reads the other tensor's values.
            let outcome = f.attempt_traces(|t| {
                let product = &mut t.layers[2].add;
                std::mem::swap(&mut product.a, &mut product.b);
            });
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
        }
    }

    #[test]
    fn a_commitment_with_other_tables_for_a_product_is_refused() {
        let f = squaring_with(identity_table());
        let rescale = |shift, q_bits, matmul| TableSpec::Rescale {
            ops: vec![0],
            log_size: 4,
            shift,
            q_bits,
            matmul,
            bits: 8,
        };
        type Edit = Box<dyn Fn(&mut Vec<TableSpec>)>;
        let edits: [(&str, Edit); 6] = [
            (
                "another rescale shift",
                Box::new(move |t| t[2] = rescale(8, 9, Matmul::Rows)),
            ),
            (
                "a narrower quotient",
                Box::new(move |t| t[2] = rescale(7, 8, Matmul::Rows)),
            ),
            (
                "a rescale that waits for a matmul sum",
                Box::new(move |t| t[2] = rescale(7, 9, Matmul::Check)),
            ),
            ("no rescale", Box::new(|t| drop(t.remove(2)))),
            ("no product table", Box::new(|t| drop(t.remove(1)))),
            (
                "a scaled add in its place",
                Box::new(|t| {
                    t[1] = TableSpec::ScaledAdd {
                        ops: vec![0],
                        log_size: 4,
                        shift_a: 0,
                        shift_b: 0,
                        bits_a: 8,
                        bits_b: 8,
                    }
                }),
            ),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    // ---- rotary --------------------------------------------------------------

    const ONE: i32 = 1 << 14;

    /// A quarter turn of each pair of channels, by hand: four channels in
    /// pairs (0, 1) and (2, 3), at three positions. The first of a pair takes
    /// minus its partner and the second its partner, so -(-128) saturates.
    fn quarter_turn_with(table: Vec<i8>) -> Fixture {
        let x: Vec<i8> = vec![10, -20, 30, 40, 50, 60, 127, 5, 0, -128, -6, 1];
        let sin: Vec<i32> = (0..12)
            .map(|at| if at / 3 % 2 == 0 { -ONE } else { ONE })
            .collect();
        let rotary =
            RotaryOp::new("turn", "x", "y", [4, 3], 1, 14, [vec![0; 12], sin], table).unwrap();
        fixture_of(Model::new(vec![rotary]).unwrap(), x)
    }

    /// Random integers for a rotary of `n` elements.
    fn rotary_integers(rng: &mut Lcg, n: usize) -> [Vec<i32>; 2] {
        let mut integer = || (rng.next() % (2 * ROTARY_MAX as u64 + 1)) as i32 - ROTARY_MAX;
        [
            (0..n).map(|_| integer()).collect(),
            (0..n).map(|_| integer()).collect(),
        ]
    }

    /// A dense layer, then a rotary of its 12 outputs as 6 channels at two
    /// positions, in runs of 6 channels with half 3, and random integers.
    /// The rotary reads a computed tensor, and every partner is another
    /// element.
    fn rotated_with(matmul: Matmul, seed: u64) -> Fixture {
        let mut rng = Lcg(seed);
        let n = 12;
        let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
        let mut dense = LinearOp::dense("fc", n, n, 8, weight, bias, identity_table()).unwrap();
        (dense.input, dense.output) = ("t0".into(), "t1".into());
        dense.matmul = matmul;
        let integers = rotary_integers(&mut rng, n);
        let rotary =
            RotaryOp::new("rotary", "t1", "t2", [6, 2], 3, 15, integers, relu_table()).unwrap();
        let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![dense.into(), rotary.into()];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    fn rotated(matmul: Matmul) -> Fixture {
        (1..400)
            .map(|seed| rotated_with(matmul, seed))
            .find(|f| {
                let w = &f.witness.layers[1];
                w.q.iter().any(|&q| !(-128..=127).contains(&q))
                    && w.q.iter().any(|&q| (2..100).contains(&q))
            })
            .expect("some seed covers every branch")
    }

    fn rotary_of(f: &Fixture, k: usize) -> &RotaryOp {
        match &f.model.ops[k] {
            Op::Rotary(rotary) => rotary,
            other => panic!("{other:?} is not a rotary"),
        }
    }

    #[test]
    fn honest_rotaries_verify() {
        let f = quarter_turn_with(identity_table());
        let w = &f.witness.layers[0];
        assert_eq!(w.q[6], 128);
        assert_eq!(
            w.pre,
            vec![-40, -50, -60, 10, -20, 30, 127, 6, -1, 127, 5, 0]
        );
        assert_eq!(
            f.commitment.tables,
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::Rotary {
                    ops: vec![0],
                    log_size: 4,
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 14,
                    q_bits: 9,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        );
        let info = &f.commitment.info[0];
        assert_eq!(
            (info.kind.as_str(), info.shift, info.q_bits),
            ("rotary", Some(14), Some(9))
        );
        // Each element is read at its own row and at its partner's.
        assert_eq!(f.model.read_counts(0), vec![2; 12]);
        for table in [identity_table(), relu_table(), random_table(6)] {
            let f = quarter_turn_with(table);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            assert_eq!(f.prove_honest().claimed_sums.len(), 5);
        }
        for matmul in Matmul::ALL {
            let f = rotated(matmul);
            assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // What was proved is the spec, element by element: channel c
            // with channel c + 3 or c - 3, at the same position.
            let (op, t1) = (rotary_of(&f, 1), f.witness.tensor(1));
            let want: Vec<i64> = (0..12)
                .map(|at| {
                    let (channel, position) = (at / 2, at % 2);
                    let partner = if channel % 6 < 3 {
                        channel + 3
                    } else {
                        channel - 3
                    };
                    let acc =
                        op.cos[at] as i64 * t1[at] + op.sin[at] as i64 * t1[partner * 2 + position];
                    ((acc + (1 << 14)).div_euclid(1 << 15))
                        .clamp(-128, 127)
                        .max(0)
                })
                .collect();
            assert_eq!(f.witness.tensor(2), want);
        }
    }

    #[test]
    fn any_altered_value_of_a_rotary_is_not_accepted() {
        let f = quarter_turn_with(identity_table());
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 8] = [
            ("acc", |w| w.acc[4] += 1),
            ("q", |w| w.q[4] += 1),
            ("r", |w| w.r[4] += 1),
            ("b_lo", |w| w.b_lo[4] ^= 1),
            ("b_hi", |w| w.b_hi[4] ^= 1),
            ("d", |w| w.d[4] += 1),
            ("pre", |w| w.pre[4] += 1),
            ("y", |w| w.y[4] += 1),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w));
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // Any one of the rotary table's three columns altered alone. Where
        // both integers are not zero the sum no longer holds.
        let g = rotated(Matmul::Check);
        assert!(rotary_of(&g, 1).cos[4] != 0 && rotary_of(&g, 1).sin[4] != 0);
        for column in 0..3 {
            let outcome = g.attempt_traces(|t| {
                let rotary = &mut t.layers[1].add;
                [&mut rotary.a, &mut rotary.b, &mut rotary.acc][column][4] += m31(1);
            });
            assert!(matches!(outcome, Refused), "column {column}: {outcome:?}");
        }
        // In the quarter turn an element's own value is multiplied by zero:
        // altered, the sum still holds, and its read does not.
        let outcome = f.attempt_traces(|t| t.layers[0].add.a[4] += m31(1));
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// An accumulator that is not the sum, with the rescale and output that
    /// follow; and one made to come out by altering a value the row reads.
    #[test]
    fn a_rotary_sum_that_is_not_the_sum_is_not_accepted() {
        let f = quarter_turn_with(identity_table());
        // Element 4 is channel 1 at position 1: its partner's -20, turned to
        // -20. Claim -19.
        let mut acc = f.witness.layers[0].acc.clone();
        assert_eq!(acc[4], -20 * ONE as i64);
        acc[4] += ONE as i64;
        let layer = LayerWitness::from_accumulators(&f.model.ops[0], acc);
        let witness = ModelWitness::honest_from(&f.model, &f.x, 1, &[layer]);
        let io = witness.public_io();
        assert_eq!(io.output[4], -19);
        // The rotary table's constraint is what refuses it.
        let traces = build_traces(&f.model, &witness).unwrap();
        assert!(matches!(f.attempt(&io, &traces), Refused));
        // With the partner's value altered to make the sum come out, the
        // constraint holds and the partner's read does not.
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[0].add.b[4] = m31((-19i32).rem_euclid(P as i32) as u32);
        assert!(sum_check_rejects(&f.attempt(&io, &traces)));
        // Or its own value, which the quarter turn multiplies by zero, and the
        // partner's read alone stays wrong: the same.
        traces.layers[0].add.a[4] += m31(1);
        assert!(!matches!(f.attempt(&io, &traces), Accepted));
    }

    /// Every element rotated with the element of another channel than its
    /// partner, honestly and completely, and the output claimed.
    #[test]
    fn a_rotary_with_a_partner_from_another_channel_is_rejected() {
        for matmul in Matmul::ALL {
            let f = rotated(matmul);
            let op = rotary_of(&f, 1);
            let t1 = f.witness.tensor(1).to_vec();
            // Channel c with channel c + 1 in place of c + 3 or c - 3.
            let wrong = |at: usize| (at / 2 + 1) % 6 * 2 + at % 2;
            let acc: Vec<i64> = (0..12)
                .map(|at| op.cos[at] as i64 * t1[at] + op.sin[at] as i64 * t1[wrong(at)])
                .collect();
            assert_ne!(acc, f.witness.layers[1].acc);
            let layers = [
                f.witness.layers[0].clone(),
                LayerWitness::from_accumulators(&f.model.ops[1], acc),
            ];
            let forged = ModelWitness::honest_from(&f.model, &f.x, 2, &layers);
            let io = forged.public_io();
            assert_ne!(io.output, f.io.output);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            for at in 0..12 {
                traces.layers[1].add.b[at] = felt(t1[wrong(at)]);
            }
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
        }
    }

    /// The rotary computed with other integers than the committed ones,
    /// honestly and completely: refused under this model's commitment, and
    /// the other model's own proof rejected under it.
    #[test]
    fn a_rotary_with_other_integers_is_not_accepted() {
        let f = quarter_turn_with(identity_table());
        let op = rotary_of(&f, 0).clone();
        let mut sin = op.sin.clone();
        sin[4] = -sin[4];
        let other = RotaryOp::new(
            "turn",
            "x",
            "y",
            [4, 3],
            1,
            14,
            [op.cos.clone(), sin],
            identity_table(),
        )
        .unwrap();
        let g = fixture_of(Model::new(vec![other]).unwrap(), f.x.clone());
        assert_ne!(g.io.output, f.io.output);
        let traces = build_traces(&f.model, &g.witness).unwrap();
        assert!(matches!(f.attempt(&g.io, &traces), Refused));
        assert_eq!(g.commitment.tables, f.commitment.tables);
        assert_ne!(
            g.commitment.preprocessed_root,
            f.commitment.preprocessed_root
        );
        assert!(verify(&f.commitment, &g.io, g.prove_honest()).is_err());
        // Another pairing is another model too.
        let half2 = RotaryOp::new(
            "turn",
            "x",
            "y",
            [4, 3],
            2,
            14,
            [op.cos.clone(), op.sin.clone()],
            identity_table(),
        )
        .unwrap();
        let h = fixture_of(Model::new(vec![half2]).unwrap(), f.x.clone());
        assert_ne!(h.io.output, f.io.output);
        assert!(verify(&f.commitment, &h.io, h.prove_honest()).is_err());
    }

    #[test]
    fn a_commitment_with_other_tables_for_a_rotary_is_refused() {
        let f = quarter_turn_with(identity_table());
        let rescale = |shift, q_bits, matmul| TableSpec::Rescale {
            ops: vec![0],
            log_size: 4,
            shift,
            q_bits,
            matmul,
            bits: 8,
        };
        type Edit = Box<dyn Fn(&mut Vec<TableSpec>)>;
        let edits: [(&str, Edit); 5] = [
            (
                "another rescale shift",
                Box::new(move |t| t[2] = rescale(13, 9, Matmul::Rows)),
            ),
            (
                "a narrower quotient",
                Box::new(move |t| t[2] = rescale(14, 8, Matmul::Rows)),
            ),
            (
                "a rescale that waits for a matmul sum",
                Box::new(move |t| t[2] = rescale(14, 9, Matmul::Check)),
            ),
            ("no rescale", Box::new(|t| drop(t.remove(2)))),
            (
                "a product table in its place",
                Box::new(|t| {
                    t[1] = TableSpec::Product {
                        ops: vec![0],
                        log_size: 4,
                    }
                }),
            ),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    // ---- embedding -----------------------------------------------------------

    const VOCAB: usize = 300;

    /// A fixture for a model whose input is token ids. `x` is left empty:
    /// the input is `witness.x`.
    fn fixture_of_ids(model: Model, ids: Vec<i64>) -> Fixture {
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let witness = ModelWitness::honest_ids(&model, &ids);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        Fixture {
            model,
            commitment,
            x: vec![],
            witness,
            io,
            traces,
        }
    }

    /// Random rows for a vocabulary of `vocab` by `channels`.
    fn embedding_rows(rng: &mut Lcg, vocab: usize, channels: usize) -> Vec<i8> {
        (0..vocab * channels).map(|_| rng.int8()).collect()
    }

    /// Five tokens of a vocabulary of 300, ids past int8 among them, read
    /// by an embedding of three channels, and a dense layer after it.
    fn embedded() -> Fixture {
        let mut rng = Lcg(24);
        let rows = embedding_rows(&mut rng, VOCAB, 3);
        let embedding = EmbeddingOp::new("embed", "ids", "e", [VOCAB, 3], 5, rows).unwrap();
        let weight: Vec<i8> = (0..4 * 15).map(|_| rng.int8()).collect();
        let mut dense =
            LinearOp::dense("fc", 15, 4, 9, weight, vec![0; 4], identity_table()).unwrap();
        (dense.input, dense.output) = ("e".into(), "y".into());
        let ops: Vec<Op> = vec![embedding.into(), dense.into()];
        fixture_of_ids(Model::new(ops).unwrap(), vec![0, 299, 7, 7, 150])
    }

    fn embedding_of(f: &Fixture) -> &EmbeddingOp {
        match &f.model.ops[0] {
            Op::Embedding(embedding) => embedding,
            other => panic!("{other:?} is not an embedding"),
        }
    }

    #[test]
    fn honest_embeddings_verify() {
        let f = embedded();
        let op = embedding_of(&f);
        assert_eq!(f.model.vocab(), Some(VOCAB));
        assert_eq!(f.commitment.public_input.vocab, Some(VOCAB));
        assert_eq!(f.io.input, vec![0, 299, 7, 7, 150]);
        // Element (c, t) is entry (ids[t], c).
        let want: Vec<i64> = (0..15)
            .map(|at| op.rows[f.io.input[at % 5] as usize * 3 + at / 5] as i64)
            .collect();
        assert_eq!(f.witness.tensor(1), want);
        // Each id is read once for each channel.
        assert_eq!(f.model.read_counts(0), vec![3; 5]);
        assert!(f.commitment.tables.contains(&TableSpec::Embedding {
            ops: vec![0],
            log_size: 4,
        }));
        // The 900 entries in parts of 64, the last of 4 in a table of 16:
        // in these tests a part is 2^6 rows.
        assert_eq!(ENTRIES_LOG_PART, 6);
        let parts: Vec<(u32, u32)> = f
            .commitment
            .tables
            .iter()
            .filter_map(|t| match *t {
                TableSpec::Entries { op, part, log_size } => {
                    assert_eq!(op, 0);
                    Some((part, log_size))
                }
                _ => None,
            })
            .collect();
        let want: Vec<(u32, u32)> = (0..15).map(|p| (p, if p < 14 { 6 } else { 4 })).collect();
        assert_eq!(parts, want);
        assert_eq!(f.commitment.info[0].kind, "embedding");
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // Entry 7 of each channel is looked up twice, in the part its key is
        // in, and entries no id names not at all.
        let mult = &f.traces.layers[0].entries_mult;
        assert_eq!(mult.len(), 15);
        let at = |key: usize| mult[key >> 6][key & 63];
        assert!((0..3).all(|c| at(c * VOCAB + 7) == m31(2)));
        assert_eq!(
            mult.iter().flatten().filter(|&&m| m != M31::zero()).count(),
            12
        );

        // Two embeddings of one vocabulary read the ids: one embedding table
        // for both, and an entries table for each.
        let mut rng = Lcg(5);
        let first = EmbeddingOp::new(
            "a",
            "ids",
            "ea",
            [VOCAB, 2],
            4,
            embedding_rows(&mut rng, VOCAB, 2),
        );
        let second = EmbeddingOp::new(
            "b",
            "ids",
            "eb",
            [VOCAB, 2],
            4,
            embedding_rows(&mut rng, VOCAB, 2),
        );
        let product = ProductOp::new("p", "ea", "eb", "y", 8, 6, identity_table()).unwrap();
        let ops: Vec<Op> = vec![
            first.unwrap().into(),
            second.unwrap().into(),
            product.into(),
        ];
        let f = fixture_of_ids(Model::new(ops).unwrap(), vec![3, 255, 128, 0]);
        let tables = &f.commitment.tables;
        assert!(tables.contains(&TableSpec::Embedding {
            ops: vec![0, 1],
            log_size: 4,
        }));
        let entries: Vec<_> = tables
            .iter()
            .filter_map(|t| match *t {
                TableSpec::Entries { op, part, .. } => Some((op, part)),
                _ => None,
            })
            .collect();
        let want: Vec<_> = [0, 1]
            .iter()
            .flat_map(|&op| (0..10).map(move |p| (op, p)))
            .collect();
        assert_eq!(entries, want);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    /// The embedding's output altered at one element, with the rest of the
    /// model consistent and the output that follows claimed: the value
    /// looked up is no entry.
    #[test]
    fn an_output_that_is_not_the_ids_row_is_rejected() {
        let f = embedded();
        let forged = (0..15)
            .map(|at| {
                let mut first = f.witness.layers[0].clone();
                first.y[at] += if first.y[at] < 100 { 9 } else { -9 };
                ModelWitness::honest_from_input(&f.model, f.witness.x.clone(), 1, &[first])
            })
            .find(|w| w.public_io().output != f.io.output)
            .expect("some element reaches the output");
        let traces = build_traces(&f.model, &forged).unwrap();
        let outcome = f.attempt(&forged.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Token 2's elements are the row of token 1's id, and the id each row
    /// reads is altered to match: every lookup into the entries holds, and
    /// the reads of the ids do not.
    #[test]
    fn the_row_of_another_token_is_rejected() {
        let f = embedded();
        let op = embedding_of(&f);
        let ids = f.witness.x.clone();
        assert_ne!(ids[1], ids[2]);
        let mut first = f.witness.layers[0].clone();
        for c in 0..3 {
            first.y[c * 5 + 2] = op.rows[ids[1] as usize * 3 + c] as i64;
        }
        assert_ne!(first.y, f.witness.layers[0].y);
        let forged = ModelWitness::honest_from_input(&f.model, ids.clone(), 1, &[first]);
        let mut traces = build_traces(&f.model, &forged).unwrap();
        for c in 0..3 {
            traces.layers[0].embedding.id[c * 5 + 2] = felt(ids[1]);
        }
        traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&forged.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // The same claim made honestly, as if token 2 were token 1's id: a
        // proof for other ids, not for these.
        let mut other = ids;
        other[2] = other[1];
        let g = ModelWitness::honest_ids(&f.model, &other);
        let traces = build_traces(&f.model, &g).unwrap();
        let proof = f.prove(&g.public_io(), &traces).unwrap();
        assert!(verify(&f.commitment, &g.public_io(), proof.clone()).is_ok());
        let mut io = g.public_io();
        io.input = f.io.input.clone();
        assert!(verify(&f.commitment, &io, proof).is_err());
    }

    /// Ids outside the vocabulary: the verifier refuses the statement
    /// before it looks at the proof. With this layout of keys no such id has
    /// an entry in every channel either.
    #[test]
    fn an_id_outside_the_vocabulary_is_refused() {
        let f = embedded();
        let proof = f.prove_honest();
        for bad in [VOCAB as i32, VOCAB as i32 + 7, -1, i32::MIN, i32::MAX] {
            let mut io = f.io.clone();
            io.input[2] = bad;
            let outcome = verify(&f.commitment, &io, proof.clone());
            assert!(
                matches!(outcome, Err(VerifyError::PublicValueRange)),
                "{bad}: {outcome:?}"
            );
        }
        // A witness for id 300 in place of 7: channel c looks up key
        // c * 300 + 300, entry (0, c + 1), and the last channel's key is past
        // the table.
        let op = embedding_of(&f);
        let mut first = f.witness.layers[0].clone();
        for c in 0..2 {
            first.y[c * 5 + 2] = op.rows[c + 1] as i64;
        }
        let mut ids = f.witness.x.clone();
        ids[2] = VOCAB as i64;
        let forged = ModelWitness::honest_from_input(&f.model, ids, 1, &[first]);
        let traces = build_traces(&f.model, &forged).unwrap();
        let outcome = f.attempt(&forged.public_io(), &traces);
        assert!(
            matches!(outcome, Rejected(VerifyError::PublicValueRange)),
            "{outcome:?}"
        );
    }

    /// An honest proof, with the ids of the statement changed after it was
    /// made, to other ids in the vocabulary.
    #[test]
    fn ids_changed_after_proving_are_rejected() {
        let f = embedded();
        let proof = f.prove_honest();
        assert!(verify(&f.commitment, &f.io, proof.clone()).is_ok());
        for (at, id) in [(0, 1), (1, 0), (4, 299)] {
            let mut io = f.io.clone();
            io.input[at] = id;
            assert_ne!(io, f.io);
            assert!(verify(&f.commitment, &io, proof.clone()).is_err(), "{at}");
        }
    }

    /// How often each entry is looked up is the prover's to say, as for an
    /// activation table: a count moved from one entry to another, and a
    /// padding row of the entries table, which holds key 0 and value 0,
    /// used as an entry.
    #[test]
    fn counts_of_entries_that_are_not_the_lookups_are_not_accepted() {
        let f = embedded();
        let outcome = f.attempt_traces(|t| {
            let mult = &mut t.layers[0].entries_mult;
            mult[0][7] -= m31(1);
            mult[0][8] += m31(1);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // Entry (0, 0) is not 0, so a value of 0 for it is no entry; a
        // padding row says (0, 0).
        let op = embedding_of(&f);
        assert_ne!(op.rows[0], 0);
        let mut first = f.witness.layers[0].clone();
        first.y[0] = 0;
        let forged = ModelWitness::honest_from_input(&f.model, f.witness.x.clone(), 1, &[first]);
        let mut traces = build_traces(&f.model, &forged).unwrap();
        // The last part holds keys 896 to 899 in a table of 16 rows.
        let mult = &mut traces.layers[0].entries_mult;
        assert_eq!(mult[14].len(), 16);
        mult[14][4] = m31(1);
        let outcome = f.attempt(&forged.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    #[test]
    fn only_an_embedding_reads_token_ids() {
        let mut rng = Lcg(1);
        let embed = |name: &str, input: &str, output: &str, vocab: usize| {
            EmbeddingOp::new(name, input, output, [vocab, 3], 5, vec![1; vocab * 3]).unwrap()
        };
        let dense = |input: &str, output: &str, n_in: usize, n_out: usize| {
            let weight: Vec<i8> = (0..n_out * n_in).map(|_| 1).collect();
            let bias = vec![0; n_out];
            let mut op =
                LinearOp::dense("fc", n_in, n_out, 9, weight, bias, identity_table()).unwrap();
            (op.input, op.output) = (input.into(), output.into());
            op
        };
        let _ = rng.next();
        // A dense layer reading the ids beside an embedding, both read by a
        // product.
        let ops: Vec<Op> = vec![
            embed("embed", "ids", "e", VOCAB).into(),
            dense("ids", "h", 5, 15).into(),
            ProductOp::new("p", "e", "h", "y", 15, 6, identity_table())
                .unwrap()
                .into(),
        ];
        let refused = Model::new(ops).unwrap_err().to_string();
        assert!(refused.contains("cannot read token ids"), "{refused}");
        // An embedding reading something else than the model's input.
        let ops: Vec<Op> = vec![
            dense("x", "h", 5, 5).into(),
            embed("embed", "h", "y", VOCAB).into(),
        ];
        let refused = Model::new(ops).unwrap_err().to_string();
        assert!(refused.contains("must read the model's input"), "{refused}");
        // Two embeddings of different vocabularies.
        let ops: Vec<Op> = vec![
            embed("a", "ids", "ea", VOCAB).into(),
            embed("b", "ids", "eb", VOCAB + 1).into(),
            ProductOp::new("p", "ea", "eb", "y", 15, 6, identity_table())
                .unwrap()
                .into(),
        ];
        let refused = Model::new(ops).unwrap_err().to_string();
        assert!(refused.contains("same vocabulary"), "{refused}");
        // An embedding's shape.
        assert!(EmbeddingOp::new("e", "ids", "y", [0, 3], 5, vec![]).is_err());
        assert!(EmbeddingOp::new("e", "ids", "y", [4, 3], 5, vec![0; 11]).is_err());
        assert!(EmbeddingOp::new("e", "ids", "y", [4, 3], 0, vec![0; 12]).is_err());
        assert!(EmbeddingOp::new("e", "ids", "y", [1 << 24, 5], 1, vec![]).is_err());
    }

    /// The statement says which kind of input it has: ids given to a model of
    /// int8, and int8 values out of range given to a model of ids.
    #[test]
    fn ids_and_int8_are_not_each_other() {
        let f = embedded();
        let g = fixture_with(3, 5, 4, 9, identity_table());
        let proof = g.prove_honest();
        let mut io = g.io.clone();
        io.input[0] = 200;
        let outcome = verify(&g.commitment, &io, proof);
        assert!(
            matches!(outcome, Err(VerifyError::PublicValueRange)),
            "{outcome:?}"
        );
        // The ids model's proof, checked as if its ids were int8.
        let mut commitment = f.commitment.clone();
        commitment.public_input.vocab = None;
        let outcome = verify(&commitment, &f.io, f.prove_honest());
        assert!(
            matches!(outcome, Err(VerifyError::PublicValueRange)),
            "{outcome:?}"
        );
        // With ids that are all int8, it is still not the statement the proof
        // was made for: the transcript says ids.
        let small = ModelWitness::honest_ids(&f.model, &[0, 1, 2, 3, 4]);
        let traces = build_traces(&f.model, &small).unwrap();
        let proof = f.prove(&small.public_io(), &traces).unwrap();
        assert!(verify(&f.commitment, &small.public_io(), proof.clone()).is_ok());
        assert!(verify(&commitment, &small.public_io(), proof).is_err());
        // A vocabulary on the output, or of no tokens, is no commitment.
        let mut commitment = f.commitment.clone();
        commitment.public_output.vocab = Some(3);
        assert!(commitment.validate().is_err());
        let mut commitment = f.commitment.clone();
        commitment.public_input.vocab = Some(0);
        assert!(commitment.validate().is_err());
    }

    // ---- convolution with groups --------------------------------------------

    /// One convolution with groups, with random weights and input.
    fn grouped_fixture(
        seed: u64,
        shape: ConvShape,
        conv_groups: usize,
        shift: u32,
        layout: Option<CheckLayout>,
    ) -> Fixture {
        let mut rng = Lcg(seed);
        let window = shape.groups() / conv_groups;
        let weight: Vec<i8> = (0..shape.c_out * window).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..shape.c_out)
            .map(|_| (rng.next() % 2001) as i32 - 1000)
            .collect();
        let x: Vec<i8> = (0..shape.c_in * shape.h * shape.w)
            .map(|_| rng.int8())
            .collect();
        let mut op = LinearOp::grouped_conv(
            "conv",
            "x",
            "y",
            shape,
            conv_groups,
            shift,
            weight,
            bias,
            relu_table(),
        )
        .unwrap();
        if let Some(layout) = layout {
            op.layout = layout;
        }
        fixture_of(Model::single(op), x)
    }

    /// The same convolution without groups: the whole weight matrix, with a
    /// zero wherever a row would read a column of another group.
    fn ungrouped(op: &LinearOp) -> LinearOp {
        let weight = (0..op.c_out)
            .flat_map(|o| (0..op.groups).map(move |k| op.weight_at(o, k) as i8))
            .collect();
        let (shape, bias, table) = (op.conv.unwrap(), op.bias.clone(), op.table.clone());
        LinearOp::conv(
            &op.name, &op.input, &op.output, shape, op.shift, weight, bias, table,
        )
        .unwrap()
    }

    /// Three groups of two input and two output channels each, on a 4 x 4
    /// image with a 3 x 3 kernel: 16 positions. With a weight and eight
    /// values to a row, a column of the weight matrix is two rows, so a
    /// group begins on a row that adds no product. The default layout has
    /// one row to a column.
    fn three_groups_laid_out(layout: Option<CheckLayout>) -> Fixture {
        let shape = conv_shape(6, [4, 4], 6, [3, 3], [1, 1], [1, 1]);
        grouped_fixture(41, shape, 3, 10, layout)
    }

    fn three_groups() -> Fixture {
        three_groups_laid_out(Some(CheckLayout {
            w_cols: 1,
            x_cols: 8,
        }))
    }

    #[test]
    fn honest_grouped_convolutions_verify_across_shapes() {
        let layout = |w_cols, x_cols| Some(CheckLayout { w_cols, x_cols });
        // (shape, groups, shift, layout)
        let cases = [
            // Depthwise: a group for each channel.
            (conv_shape(4, [5, 5], 4, [3, 3], [1, 1], [1, 1]), 4, 9, None),
            // Depthwise with two output channels to a group.
            (conv_shape(3, [4, 4], 6, [3, 3], [2, 2], [1, 1]), 3, 9, None),
            // Two groups of several channels each.
            (conv_shape(4, [6, 5], 6, [2, 3], [1, 2], [0, 1]), 2, 9, None),
            // One position, so a group of rows is one row: the pooled head.
            (conv_shape(5, [4, 4], 5, [4, 4], [1, 1], [0, 0]), 5, 9, None),
            // One group is a convolution without groups.
            (conv_shape(2, [4, 4], 3, [3, 3], [1, 1], [1, 1]), 1, 9, None),
            // Several rows to a group of rows, with spare slots of each kind.
            (
                conv_shape(4, [3, 3], 6, [3, 3], [1, 1], [1, 1]),
                2,
                9,
                layout(2, 5),
            ),
            (
                conv_shape(4, [4, 4], 8, [3, 3], [1, 1], [1, 1]),
                4,
                9,
                layout(1, 7),
            ),
            (
                conv_shape(6, [3, 3], 6, [1, 1], [1, 1], [0, 0]),
                3,
                7,
                layout(1, 1),
            ),
        ];
        for (i, (shape, groups, shift, layout)) in cases.into_iter().enumerate() {
            let f = grouped_fixture(500 + i as u64, shape, groups, shift, layout);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(
                matches!(outcome, Accepted),
                "{shape:?}, {groups} groups, {layout:?}: {outcome:?}"
            );
            // What was proved is what the convolution with the whole
            // weight matrix computes.
            let op = f.op();
            let whole: Op = ungrouped(op).into();
            let x: &[i8] = &f.x;
            assert_eq!(f.witness.layers[0], LayerWitness::honest(&whole, &[x]));
            // The table has the shape of one group, and a group of rows for
            // each column of the whole matrix: the same rows as without
            // groups, with fewer weights in each.
            let table = f.commitment.tables[1].check_shape().unwrap();
            assert_eq!(table.c_out, shape.c_out / groups);
            assert_eq!(table.positions, op.positions);
            let rows = shape.groups() * table.rows_per_group();
            assert_eq!(real_rows(&f.model.ops[0]).0, rows);
            // Every weight is in the table once, and nothing else is.
            let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
            let pre = &prepared.pre.tables[1];
            let mut in_table: Vec<M31> = (0..table.w_cols as u32)
                .flat_map(|t| pre.col(&weight_column_name(t))[..rows].to_vec())
                .filter(|&w| w != m31(0))
                .collect();
            let mut in_model: Vec<M31> = op
                .weight
                .iter()
                .filter(|&&w| w != 0)
                .map(|&w| felt(w as i64))
                .collect();
            in_table.sort_by_key(|w| w.0);
            in_model.sort_by_key(|w| w.0);
            assert_eq!(in_table, in_model);
        }
    }

    #[test]
    fn a_grouped_convolutions_table_marks_where_each_group_begins() {
        let f = three_groups();
        let op = f.op();
        let shape = check_shape(op);
        assert_eq!((op.window(), shape.rows_per_group()), (18, 2));
        let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
        let pre = &prepared.pre.tables[1];
        let marked = |name: &str| -> Vec<usize> {
            let column = pre.col(name);
            assert!(column.iter().all(|&v| v == m31(0) || v == m31(1)));
            (0..column.len()).filter(|&r| column[r] == m31(1)).collect()
        };
        // 54 columns of the weight matrix, two rows each. The second group
        // begins at column 18 and the third at column 36.
        assert_eq!(marked("start"), [0]);
        assert_eq!(marked("next"), [36, 72]);
        assert_eq!(marked("end"), [107]);
        // With one row to a column, at rows 18 and 36.
        let single = three_groups_laid_out(None);
        assert!(check_shape(single.op()).single_row());
        let prepared = ModelProver::new(&single.model, single.commitment.config).unwrap();
        let next = prepared.pre.tables[1].col("next");
        let marked: Vec<usize> = (0..next.len()).filter(|&r| next[r] == m31(1)).collect();
        assert_eq!(marked, [18, 36]);
        // A convolution without groups marks nothing.
        let plain = conv();
        let prepared = ModelProver::new(&plain.model, plain.commitment.config).unwrap();
        assert!(prepared.pre.tables[1]
            .col("next")
            .iter()
            .all(|&v| v == m31(0)));
    }

    #[test]
    fn a_false_product_in_any_group_is_rejected() {
        let f = three_groups();
        let op = f.op();
        let per_group = op.group_outputs() * op.positions;
        assert_eq!(per_group * 3, op.n_out);
        for group in 0..3 {
            // An output of this group that is in range and positive, so
            // that a quotient one larger reaches the output.
            let j = (group * per_group..(group + 1) * per_group)
                .find(|&j| (2..100).contains(&f.witness.layers[0].q[j]))
                .expect("the fixture has such an output in every group");
            let mut witness = f.witness.clone();
            let w = &mut witness.layers[0];
            w.acc[j] += 1 << op.shift;
            w.q[j] += 1;
            w.pre[j] += 1;
            w.y[j] = op.activate(w.pre[j] as i8) as i64;
            let io = witness.public_io();
            assert_ne!(io.output, f.io.output);
            let traces = build_traces(&f.model, &witness).unwrap();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "group {group}: {outcome:?}");
        }
    }

    /// Each group's accumulators hold another group's products, with its
    /// own biases, and everything after follows honestly. Every product in
    /// the rescale table is a true product of the layer, of the wrong
    /// group: only the powers of the challenge a group's outputs are
    /// weighted with tell them apart.
    #[test]
    fn groups_cannot_exchange_their_products() {
        let f = three_groups();
        let op = f.op();
        let per_group = op.group_outputs() * op.positions;
        let honest = &f.witness.layers[0];
        let product = |j: usize| honest.acc[j] - op.bias_of(j) as i64;
        for (what, from) in [("two exchanged", [1, 0, 2]), ("all three moved", [2, 0, 1])] {
            let acc: Vec<i64> = (0..op.n_out)
                .map(|j| {
                    let source = from[j / per_group] * per_group + j % per_group;
                    product(source) + op.bias_of(j) as i64
                })
                .collect();
            assert_ne!(acc, honest.acc);
            let mut witness = f.witness.clone();
            witness.layers[0] = rescaled(&f.model.ops[0], acc);
            let io = witness.public_io();
            assert_ne!(io.output, f.io.output);
            let traces = build_traces(&f.model, &witness).unwrap();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
        // The helper is the spec: on the layer's own accumulators it gives
        // the layer's own witness.
        assert_eq!(rescaled(&f.model.ops[0], honest.acc.clone()), *honest);
    }

    /// The matmul check table's running sum must be multiplied by the
    /// group's step where a group begins, and nowhere else.
    #[test]
    fn a_running_sum_that_mistreats_a_groups_step_is_refused() {
        for f in [three_groups(), three_groups_laid_out(None)] {
            let per_group = f.op().group_outputs() * f.op().positions;
            running_sums_that_mistreat_a_step_are_refused(&f, 0, per_group);
        }
    }

    fn running_sums_that_mistreat_a_step_are_refused(f: &Fixture, op: usize, per_group: usize) {
        let honest = f.attempt_check(&f.io, &f.traces, |_, _, _| {});
        assert!(matches!(honest, Accepted), "{honest:?}");
        type Forgery = fn(&CheckInputs, &mut CheckTrace);
        let forgeries: [(&str, Forgery); 5] = [
            // The sum a table without groups would have.
            ("no step", |inputs, check| {
                check.matmul_sum = matmul_sum_column(&inputs.products);
            }),
            // The same, with the sum the rescale table expects written over
            // its end, so that the bus balances.
            ("no step, and the end overwritten", |inputs, check| {
                let wanted = check.rescale_sum[inputs.rescale_end];
                check.matmul_sum = matmul_sum_column(&inputs.products);
                for value in &mut check.matmul_sum[inputs.matmul_end..] {
                    *value = wanted;
                }
            }),
            ("a step taken one row late", |inputs, check| {
                let mut next = inputs.next.clone();
                next.rotate_right(1);
                check.matmul_sum =
                    grouped_matmul_sum_column(&inputs.products, &next, inputs.group_step);
            }),
            ("only the first step taken", |inputs, check| {
                let mut next = inputs.next.clone();
                let second = next.iter().rposition(|&flag| flag == m31(1)).unwrap();
                next[second] = m31(0);
                check.matmul_sum =
                    grouped_matmul_sum_column(&inputs.products, &next, inputs.group_step);
            }),
            ("another step", |inputs, check| {
                let step = inputs.group_step * inputs.challenge;
                check.matmul_sum = grouped_matmul_sum_column(&inputs.products, &inputs.next, step);
            }),
        ];
        for (what, forge) in forgeries {
            let before = f.attempt_check(&f.io, &f.traces, |k, inputs, check| {
                if k != op {
                    return;
                }
                let honest = check.clone();
                forge(inputs, check);
                assert_ne!(*check, honest, "{what} changes nothing");
            });
            assert!(matches!(before, Refused), "{what}: {before:?}");
        }
        // The fixture has two steps to take, and its step is the power of
        // the challenge that a group's outputs take up.
        let _ = f.attempt_check(&f.io, &f.traces, |k, inputs, _| {
            if k != op {
                return;
            }
            use stwo::core::fields::FieldExpOps;
            assert_eq!(inputs.next.iter().filter(|&&n| n == m31(1)).count(), 2);
            assert_eq!(inputs.group_step, inputs.challenge.pow(per_group as u128));
        });
    }

    /// A convolution without groups, then one with two groups, each group
    /// with the first one's shape, then a dense layer: the two convolutions
    /// share a matmul check table.
    fn grouped_and_plain() -> Fixture {
        let mut rng = Lcg(77);
        let first = conv_shape(2, [4, 4], 2, [3, 3], [1, 1], [1, 1]);
        let second = conv_shape(2, [4, 4], 4, [3, 3], [1, 1], [1, 1]);
        let plain = random_conv(&mut rng, "plain", ("t0", "t1"), first, 9, relu_table());
        let weight: Vec<i8> = (0..4 * 9).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..4).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
        let grouped = LinearOp::grouped_conv(
            "grouped",
            "t1",
            "t2",
            second,
            2,
            8,
            weight,
            bias,
            relu_table(),
        )
        .unwrap();
        let x: Vec<i8> = (0..32).map(|_| rng.int8()).collect();
        fixture_of(Model::new(vec![plain, grouped]).unwrap(), x)
    }

    #[test]
    fn a_grouped_convolution_shares_a_table_with_layers_of_its_groups_shape() {
        let f = grouped_and_plain();
        let checks: Vec<&TableSpec> = f
            .commitment
            .tables
            .iter()
            .filter(|table| matches!(table, TableSpec::MatmulCheck { .. }))
            .collect();
        // 18 columns of the weight matrix for each, a row to a column: 36
        // rows.
        assert_eq!(
            checks,
            [&TableSpec::MatmulCheck {
                ops: vec![0, 1],
                log_size: 6,
                c_out: 2,
                positions: 16,
                w_cols: 2,
                x_cols: 16,
                by_position: false,
            }]
        );
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // The second layer's rows begin with `start`, and its second group
        // with `next`.
        let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
        let pre = &prepared.pre.tables[1];
        let marked = |name: &str| -> Vec<usize> {
            let column = pre.col(name);
            (0..column.len()).filter(|&r| column[r] == m31(1)).collect()
        };
        assert_eq!(marked("start"), [0, 18]);
        assert_eq!(marked("next"), [27]);
        assert_eq!(marked("end"), [17, 35]);
        // A false product in the second group of the second layer.
        let op = f.model.ops[1].linear();
        let j = (32..64)
            .find(|&j| (2..100).contains(&f.witness.layers[1].q[j]))
            .expect("the second group has such an output");
        let outcome = f.attempt_model_edit(|witness, io| {
            let w = &mut witness.layers[1];
            w.acc[j] += 1 << op.shift;
            w.q[j] += 1;
            w.pre[j] += 1;
            w.y[j] = op.activate(w.pre[j] as i8) as i64;
            io.output[j] = w.y[j] as i8 as i32;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    // ---- max pooling -------------------------------------------------------

    /// The largest element of each window, from the definition: loops over
    /// coordinates, with no wiring.
    fn max_pool_by_definition(x: &[i8], s: &ConvShape) -> Vec<i64> {
        let oh = (s.h + 2 * s.padding[0] - s.kernel[0]) / s.stride[0] + 1;
        let ow = (s.w + 2 * s.padding[1] - s.kernel[1]) / s.stride[1] + 1;
        let mut out = Vec::new();
        for c in 0..s.c_in {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut best = i64::MIN;
                    for ky in 0..s.kernel[0] {
                        for kx in 0..s.kernel[1] {
                            let y = (oy * s.stride[0] + ky) as i64 - s.padding[0] as i64;
                            let col = (ox * s.stride[1] + kx) as i64 - s.padding[1] as i64;
                            if (0..s.h as i64).contains(&y) && (0..s.w as i64).contains(&col) {
                                let at = c * s.h * s.w + y as usize * s.w + col as usize;
                                best = best.max(x[at] as i64);
                            }
                        }
                    }
                    out.push(best);
                }
            }
        }
        out
    }

    const POOLING_SHAPE: ConvShape = conv_shape(2, [4, 5], 2, [2, 3], [2, 2], [1, 1]);

    /// One max pooling of a 2 x 4 x 5 tensor, with a 2 x 3 kernel, a stride
    /// of 2 and padding of 1: 18 output elements, so the table has padding
    /// rows, and windows that are whole and windows with one, three and
    /// four elements on padding. The second channel is all negative.
    ///
    /// ```text
    ///   10   -3   50   50    7
    ///  -20   33   -8   12  127
    ///    5   34   -9   11 -128
    ///    0   -1   60   61   62
    /// ```
    fn pooling_with(table: Vec<i8>) -> Fixture {
        let mut x: Vec<i8> = vec![
            10, -3, 50, 50, 7, -20, 33, -8, 12, 127, 5, 34, -9, 11, -128, 0, -1, 60, 61, 62,
        ];
        x.extend((1..=20).map(|i| -3 * i as i8));
        let pool = MaxPoolOp::new("pool", "x", "y", POOLING_SHAPE, table).unwrap();
        fixture_of(Model::new(vec![pool]).unwrap(), x)
    }

    fn pooling() -> Fixture {
        pooling_with(identity_table())
    }

    /// The pooling fixture's whole window: row 4, whose elements are
    /// 33, -8, 12, 34, -9, 11 and whose maximum is 34, element 3.
    const WHOLE: usize = 4;
    /// A row with elements 0 and 3 of its window on padding: row 3, which
    /// reads -20, 33, 5, 34 at elements 1, 2, 4 and 5.
    const EDGE: usize = 3;

    #[test]
    fn honest_max_poolings_verify() {
        let f = pooling();
        let w = &f.witness.layers[0];
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
        assert!(w.b_lo.is_empty() && w.b_hi.is_empty() && w.d.is_empty());
        // Worked by hand from the tensor above.
        let by_hand = vec![
            10, 50, 50, 34, 34, 127, 0, 61, 62, -3, -6, -12, -18, -21, -27, -48, -51, -57,
        ];
        assert_eq!(w.pre, by_hand);
        assert_eq!(w.pre, max_pool_by_definition(&f.x, &POOLING_SHAPE));
        assert_eq!(w.y, by_hand);
        assert_eq!(w.arg[..9], [4, 4, 3, 5, 3, 1, 1, 2, 1]);
        assert_eq!(
            f.commitment.tables,
            vec![
                TableSpec::Input { log_size: 6 },
                TableSpec::MaxPool {
                    ops: vec![0],
                    log_size: 5,
                    window: 6
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        );
        assert_eq!(f.commitment.info[0].kind, "max_pool2d");
        assert_eq!(f.commitment.info[0].shift, None);
        // A row of the input is in one row of windows; its columns are in
        // one window or two.
        assert_eq!(f.model.read_counts(0), [1, 2, 1, 2, 1].repeat(8));
        // The fixture is what the tests below take it to be.
        let pool = &f.traces.layers[0].pool;
        let cells = |row: usize| -> Vec<M31> { pool.x.iter().map(|x| x[row]).collect() };
        assert_eq!(cells(WHOLE), [33, -8, 12, 34, -9, 11].map(felt));
        // A cell on padding holds the row's maximum.
        assert_eq!(cells(EDGE), [34, -20, 33, 34, 5, 34].map(felt));
        assert_eq!(cells(20), [0; 6].map(felt));
        for table in [identity_table(), relu_table(), random_table(5)] {
            let f = pooling_with(table);
            let w = &f.witness.layers[0];
            let activated: Vec<i64> = by_hand
                .iter()
                .map(|&v| f.model.ops[0].activate(v))
                .collect();
            assert_eq!((&w.pre, &w.y), (&by_hand, &activated));
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            assert_eq!(f.prove_honest().claimed_sums.len(), 4);
        }
    }

    #[test]
    fn any_altered_value_of_a_max_pooling_is_not_accepted() {
        let f = pooling();
        type Edit = fn(&mut LayerWitness);
        let edits: [(&str, Edit); 5] = [
            ("maximum one more", |w| w.pre[WHOLE] += 1),
            ("maximum one less", |w| w.pre[WHOLE] -= 1),
            ("output", |w| w.y[WHOLE] += 1),
            // Element 0 holds 33, not the maximum.
            ("another element selected", |w| w.arg[WHOLE] = 0),
            ("an element on padding selected", |w| w.arg[EDGE] = 0),
        ];
        for (what, edit) in edits {
            let outcome = f.attempt_edit(|w, _| edit(w));
            assert!(!matches!(outcome, Accepted), "{what}: {outcome:?}");
        }
        // An element other than the maximum altered in the table, by one,
        // with the maximum left as it was. The row is right in itself; its
        // read of the tensor is not.
        for element in [1, 2, 5] {
            let outcome = f.attempt_traces(|t| {
                t.layers[0].pool.x[element][WHOLE] += m31(1);
                t.recount_multiplicities(&f.model);
            });
            assert!(sum_check_rejects(&outcome), "{element}: {outcome:?}");
        }
    }

    /// A maximum larger than every element of the window, with the output
    /// that follows from it claimed. The three ways to select for it.
    #[test]
    fn a_maximum_that_is_no_element_of_the_window_is_refused() {
        let f = pooling();
        let claim = |row: usize, arg: Option<i64>| -> (PublicIo, Traces) {
            let mut witness = f.witness.clone();
            let layer = &mut witness.layers[0];
            layer.pre[row] += 1;
            layer.y[row] += 1;
            if let Some(arg) = arg {
                layer.arg[row] = arg;
            }
            let traces = build_traces(&f.model, &witness).unwrap();
            (witness.public_io(), traces)
        };
        // 35 for the whole window, whose largest element is 34.
        //
        // With the largest element selected: the maximum is not it.
        let (io, traces) = claim(WHOLE, None);
        assert_eq!(traces.layers[0].pool.max[WHOLE], m31(35));
        assert_eq!(io.output[WHOLE], 35);
        let outcome = f.attempt(&io, &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // With nothing selected: every lookup is satisfied, and the sum
        // over the selected elements is zero because it is empty.
        let (io, mut traces) = claim(WHOLE, None);
        traces.layers[0].pool.selector[3][WHOLE] = m31(0);
        let outcome = f.attempt(&io, &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // 35 for the window at the edge, with an element on padding
        // selected. Its cell is the prover's to fill, and holds 35.
        let (io, traces) = claim(EDGE, Some(0));
        let pool = &traces.layers[0].pool;
        assert_eq!((pool.x[0][EDGE], pool.max[EDGE]), (m31(35), m31(35)));
        assert_eq!(pool.selector[0][EDGE], m31(1));
        let outcome = f.attempt(&io, &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // The same with the largest element selected as well: now one
        // element that is read is selected, and it is not the maximum.
        let (io, mut traces) = claim(EDGE, Some(0));
        traces.layers[0].pool.selector[5][EDGE] = m31(1);
        let outcome = f.attempt(&io, &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// An element of the window that is not the largest, selected and
    /// claimed as the maximum. Every constraint holds; the distance up to
    /// a larger element is negative, and that is not in the Range table.
    #[test]
    fn a_maximum_smaller_than_an_element_is_rejected() {
        let f = pooling();
        // Element 0 is 33, one less than the largest. Element 4 is -9, the
        // smallest.
        for (arg, value) in [(0, 33), (4, -9)] {
            let mut witness = f.witness.clone();
            let layer = &mut witness.layers[0];
            layer.arg[WHOLE] = arg;
            layer.pre[WHOLE] = value;
            layer.y[WHOLE] = value;
            let traces = build_traces(&f.model, &witness).unwrap();
            let io = witness.public_io();
            assert_eq!(io.output[WHOLE] as i64, value);
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{value}: {outcome:?}");
        }
    }

    /// 35 for the whole window, whose elements 0 and 3 are 33 and 34. With
    /// selectors of -1 and 2 on them, one element is selected by count and
    /// the sum over the selected is -1 * 2 + 2 * 1 = 0. Every lookup is
    /// satisfied and the output 35 is claimed. Only the constraints that a
    /// selector is a bit object.
    #[test]
    fn a_max_poolings_selector_that_is_not_a_bit_is_refused() {
        let f = pooling();
        let mut witness = f.witness.clone();
        witness.layers[0].pre[WHOLE] = 35;
        witness.layers[0].y[WHOLE] = 35;
        let mut traces = build_traces(&f.model, &witness).unwrap();
        let pool = &mut traces.layers[0].pool;
        assert_eq!((pool.x[0][WHOLE], pool.x[3][WHOLE]), (m31(33), m31(34)));
        pool.selector[0][WHOLE] = felt(-1);
        pool.selector[3][WHOLE] = m31(2);
        // The two sums the other constraints take, over the row.
        let (mut count, mut distance) = (M31::zero(), M31::zero());
        for t in 0..6 {
            count += pool.selector[t][WHOLE];
            distance += pool.selector[t][WHOLE] * (pool.max[WHOLE] - pool.x[t][WHOLE]);
        }
        assert_eq!((count, distance), (m31(1), m31(0)));
        let io = witness.public_io();
        let outcome = f.attempt(&io, &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    #[test]
    fn a_cell_on_padding_is_the_provers_to_fill_up_to_the_maximum() {
        let f = pooling();
        // Anything from 255 below the maximum up to it is accepted: the
        // cell is read from no tensor.
        for below in [5, 255] {
            let outcome = f.attempt_traces(|t| {
                let pool = &mut t.layers[0].pool;
                pool.x[0][EDGE] = pool.max[EDGE] - m31(below);
                t.recount_multiplicities(&f.model);
            });
            assert!(matches!(outcome, Accepted), "{below}: {outcome:?}");
        }
        // Above it, or further below, the distance is no byte.
        for cell in [35, 34 - 256] {
            let outcome = f.attempt_traces(|t| {
                t.layers[0].pool.x[0][EDGE] = felt(cell);
                t.recount_multiplicities(&f.model);
            });
            assert!(sum_check_rejects(&outcome), "{cell}: {outcome:?}");
        }
        // A selector set on it as well as on the largest element, with the
        // cell at the maximum, changes nothing.
        let outcome = f.attempt_traces(|t| t.layers[0].pool.selector[0][EDGE] = m31(1));
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn a_max_pooling_reads_each_element_where_it_says() {
        let f = pooling();
        // Two elements of the whole window exchanged, neither the largest:
        // the row has the same values and the same maximum, and each cell
        // reads the wrong element of the tensor.
        let outcome = f.attempt_traces(|t| {
            let pool = &mut t.layers[0].pool;
            let (a, b) = (pool.x[1][WHOLE], pool.x[2][WHOLE]);
            assert_ne!(a, b);
            pool.x[1][WHOLE] = b;
            pool.x[2][WHOLE] = a;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // Two rows exchanged whole, and the outputs with them: every row
        // is a true pooling of some window, at the wrong place.
        let outcome = f.attempt_traces(|t| {
            let pool = &mut t.layers[0].pool;
            for column in pool.x.iter_mut().chain(pool.selector.iter_mut()) {
                column.swap(WHOLE, 13);
            }
            pool.max.swap(WHOLE, 13);
            pool.y.swap(WHOLE, 13);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn padding_rows_of_a_max_pooling_are_constrained_only_within_themselves() {
        let f = pooling();
        // Another window on a padding row, with a maximum and an output
        // that follow: the row reads nothing and emits nothing.
        let outcome = f.attempt_traces(|t| {
            let pool = &mut t.layers[0].pool;
            for (cell, value) in pool.x.iter_mut().zip([3, 9, -4, 9, 0, 1]) {
                cell[20] = felt(value);
            }
            pool.selector[1][20] = m31(1);
            pool.max[20] = m31(9);
            pool.y[20] = m31(9);
            t.recount_multiplicities(&f.model);
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // A padding row whose output is not the activation of its maximum.
        let outcome = f.attempt_traces(|t| {
            t.layers[0].pool.y[20] = m31(9);
            t.recount_multiplicities(&f.model);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // A padding row whose selected cell is not its maximum.
        let outcome = f.attempt_traces(|t| {
            let pool = &mut t.layers[0].pool;
            pool.selector[1][20] = m31(1);
            pool.max[20] = m31(9);
            pool.y[20] = m31(9);
            t.recount_multiplicities(&f.model);
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    #[test]
    fn a_selection_outside_the_window_is_no_witness() {
        let f = pooling();
        for arg in [6, -1, 1 << 40] {
            let mut witness = f.witness.clone();
            witness.layers[0].arg[WHOLE] = arg;
            let refusal = build_traces(&f.model, &witness).unwrap_err();
            assert!(refusal.0.contains("no element of a window"), "{refusal}");
        }
        // A pooling's witness has a selection for each output element, and
        // no saturation hints.
        let mut witness = f.witness.clone();
        witness.layers[0].arg.pop();
        assert!(build_traces(&f.model, &witness).is_err());
        let mut witness = f.witness.clone();
        witness.layers[0].d = vec![0; 18];
        assert!(build_traces(&f.model, &witness).is_err());
        // Not even a whole set of them, as an add would have.
        let mut witness = f.witness.clone();
        let layer = &mut witness.layers[0];
        (layer.b_lo, layer.b_hi, layer.d) = (vec![0; 18], vec![0; 18], vec![0; 18]);
        assert!(build_traces(&f.model, &witness).is_err());
    }

    /// An add, two max poolings of its output with windows of one size, an
    /// add of the two, and a max pooling with another size of window:
    ///
    /// ```text
    /// t0 --add--> t1 --pool a--> t2 --add--> t4 --pool c--> t5
    ///              \---pool b--> t3 --/
    /// ```
    ///
    /// The first two poolings share a table, and the tensor they read has
    /// two readers.
    fn pooled_with(b_stride: usize, b_padding: usize) -> Fixture {
        let mut rng = Lcg(7);
        let x: Vec<i8> = (0..32).map(|_| (rng.next() % 101) as i8 - 50).collect();
        let pool = |name: &str, tensors: (&str, &str), shape: ConvShape, table: Vec<i8>| -> Op {
            MaxPoolOp::new(name, tensors.0, tensors.1, shape, table)
                .unwrap()
                .into()
        };
        let a = conv_shape(2, [4, 4], 2, [2, 2], [2, 2], [0, 0]);
        let b = conv_shape(2, [4, 4], 2, [2, 2], [b_stride; 2], [b_padding; 2]);
        let c = conv_shape(2, [2, 2], 2, [1, 2], [1, 1], [0, 0]);
        let ops: Vec<Op> = vec![
            AddOp::new("double", "t0", "t0", "t1", 32, identity_table())
                .unwrap()
                .into(),
            pool("a", ("t1", "t2"), a, relu_table()),
            pool("b", ("t1", "t3"), b, relu_table()),
            AddOp::new("sum", "t2", "t3", "t4", 8, identity_table())
                .unwrap()
                .into(),
            pool("c", ("t4", "t5"), c, identity_table()),
        ];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    fn pooled() -> Fixture {
        pooled_with(3, 1)
    }

    #[test]
    fn max_poolings_with_one_size_of_window_share_a_table() {
        let f = pooled();
        let pools: Vec<&TableSpec> = f
            .commitment
            .tables
            .iter()
            .filter(|table| matches!(table, TableSpec::MaxPool { .. }))
            .collect();
        assert_eq!(
            pools,
            [
                &TableSpec::MaxPool {
                    ops: vec![1, 2],
                    log_size: 4,
                    window: 4
                },
                &TableSpec::MaxPool {
                    ops: vec![4],
                    log_size: 4,
                    window: 2
                },
            ]
        );
        assert!(f.commitment.tables.len() >= fewest_tables(&f.model));
        // The poolings come after the adds and before the activations.
        let kinds: Vec<u32> = f
            .commitment
            .tables
            .iter()
            .map(|table| match table {
                TableSpec::Input { .. } => 0,
                TableSpec::Add { .. } => 1,
                TableSpec::MaxPool { .. } => 2,
                TableSpec::Activation { .. } => 3,
                TableSpec::Range {} => 4,
                _ => unreachable!("the model has no layer with weights"),
            })
            .collect();
        assert!(kinds.windows(2).all(|pair| pair[0] <= pair[1]), "{kinds:?}");
        // Every tensor is what the definition says.
        let a = conv_shape(2, [4, 4], 2, [2, 2], [2, 2], [0, 0]);
        let b = conv_shape(2, [4, 4], 2, [2, 2], [3, 3], [1, 1]);
        let int8 = |t: usize| -> Vec<i8> { f.witness.tensor(t).iter().map(|&v| v as i8).collect() };
        let relu = |values: Vec<i64>| -> Vec<i64> { values.iter().map(|&v| v.max(0)).collect() };
        assert_eq!(
            f.witness.tensor(2),
            relu(max_pool_by_definition(&int8(1), &a))
        );
        assert_eq!(
            f.witness.tensor(3),
            relu(max_pool_by_definition(&int8(1), &b))
        );
        assert_ne!(f.witness.tensor(2), f.witness.tensor(3));
        // The first pooling reads each element once. The second reads nine
        // of a channel's sixteen: its windows start a row and a column
        // before the tensor and then three further on.
        let counts = f.model.read_counts(1);
        assert_eq!(
            counts[..16],
            [2, 1, 2, 2, 1, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 2]
        );
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    /// The two poolings that share a table have their rows exchanged. Each
    /// run of rows is a true pooling, of the other's windows.
    #[test]
    fn poolings_that_share_a_table_cannot_exchange_their_rows() {
        let f = pooled();
        assert_ne!(f.traces.layers[1].pool, f.traces.layers[2].pool);
        let exchange = |t: &mut Traces| {
            let (first, second) = t.layers.split_at_mut(2);
            // The second pooling's columns take in the table's padding
            // rows, so only the real rows change places.
            for (a, b) in first[1]
                .pool
                .x
                .iter_mut()
                .chain(first[1].pool.selector.iter_mut())
                .chain([&mut first[1].pool.max, &mut first[1].pool.y])
                .zip(
                    second[0]
                        .pool
                        .x
                        .iter_mut()
                        .chain(second[0].pool.selector.iter_mut())
                        .chain([&mut second[0].pool.max, &mut second[0].pool.y]),
                )
            {
                a[..8].swap_with_slice(&mut b[..8]);
            }
        };
        let outcome = f.attempt_traces(|t| {
            exchange(t);
            t.recount_multiplicities(&f.model);
        });
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
        // With a second pooling that has the windows of the first, the
        // exchange changes nothing: the test above rests on the windows.
        let same = pooled_with(2, 0);
        assert_eq!(same.traces.layers[1].pool.max, {
            let mut max = same.traces.layers[2].pool.max.clone();
            max.truncate(8);
            max
        });
        let outcome = same.attempt_traces(exchange);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    /// The first add is honest. Everything after it is run, honestly and
    /// completely, on a tensor that differs from the add's output in one
    /// element, and its output is claimed.
    #[test]
    fn a_max_pooling_run_on_a_different_tensor_is_rejected() {
        let f = pooled();
        let forged = (0..32)
            .map(|j| {
                let mut first = f.witness.layers[0].clone();
                first.y[j] += 1;
                ModelWitness::honest_from(&f.model, &f.x, 1, &[first])
            })
            .find(|forged| forged.public_io().output != f.io.output)
            .expect("some element reaches the output");
        let io = forged.public_io();
        let mut traces = build_traces(&f.model, &forged).unwrap();
        traces.layers[0] = f.traces.layers[0].clone();
        traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // The same with only the first pooling on the other tensor, and
        // the second on the true one: two readers of one tensor.
        let honest = &f.witness.layers;
        let given = [
            honest[0].clone(),
            forged.layers[1].clone(),
            honest[2].clone(),
        ];
        assert_ne!(given[1], honest[1]);
        let mixed = ModelWitness::honest_from(&f.model, &f.x, 3, &given);
        let io = mixed.public_io();
        assert_ne!(io.output, f.io.output);
        let mut mixed_traces = build_traces(&f.model, &mixed).unwrap();
        mixed_traces.layers[1] = traces.layers[1].clone();
        mixed_traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&io, &mixed_traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_proof_for_another_pooling_fails_against_the_original_commitment() {
        let f = pooled();
        fn rebuilt(op: &MaxPoolOp, shape: ConvShape, table: Vec<i8>) -> MaxPoolOp {
            MaxPoolOp::new(&op.name, &op.input, &op.output, shape, table).unwrap()
        }
        const OTHER_WINDOWS: ConvShape = conv_shape(2, [4, 4], 2, [2, 2], [3, 3], [1, 1]);
        type Edit = fn(&MaxPoolOp) -> MaxPoolOp;
        let edits: [(&str, Edit); 2] = [
            ("other windows", |op| {
                rebuilt(op, OTHER_WINDOWS, op.table.clone())
            }),
            ("another activation", |op| {
                rebuilt(op, op.shape, identity_table())
            }),
        ];
        for (what, edit) in edits {
            let mut ops = f.model.ops.clone();
            let Op::MaxPool(pool) = &ops[1] else {
                unreachable!("operation 1 is a pooling")
            };
            ops[1] = edit(pool).into();
            let other = fixture_of(Model::new(ops).unwrap(), f.x.clone());
            assert_ne!(
                other.commitment.preprocessed_root, f.commitment.preprocessed_root,
                "{what}"
            );
            let proof = other.prove_honest();
            assert!(verify(&other.commitment, &other.io, proof.clone()).is_ok());
            assert!(
                verify(&f.commitment, &other.io, proof).is_err(),
                "{what} was accepted"
            );
        }
        // A table list that gives the pooling table another window, or
        // moves a pooling out of its table.
        type TableEdit = fn(&mut Vec<TableSpec>);
        let edits: [(&str, TableEdit); 3] = [
            ("another window", |tables| {
                for table in tables {
                    if let TableSpec::MaxPool { window: 4, .. } = table {
                        *table = TableSpec::MaxPool {
                            ops: vec![1, 2],
                            log_size: 4,
                            window: 5,
                        };
                    }
                }
            }),
            ("a pooling in the other table", |tables| {
                for table in tables {
                    if let TableSpec::MaxPool { ops, .. } = table {
                        *ops = if ops.len() == 2 { vec![1] } else { vec![2, 4] };
                    }
                }
            }),
            ("a pooling listed as an add", |tables| {
                for table in tables {
                    match table {
                        TableSpec::MaxPool { ops, window: 4, .. } => *ops = vec![1],
                        TableSpec::Add { ops, .. } => *ops = vec![0, 2, 3],
                        _ => {}
                    }
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            assert!(
                verify(&commitment, &f.io, f.prove_honest()).is_err(),
                "{what} was accepted"
            );
        }
    }

    // ---- a small network with a residual connection --------------------------

    fn random_conv(
        rng: &mut Lcg,
        name: &str,
        tensors: (&str, &str),
        shape: ConvShape,
        shift: u32,
        table: Vec<i8>,
    ) -> LinearOp {
        let weight: Vec<i8> = (0..shape.c_out * shape.groups())
            .map(|_| rng.int8())
            .collect();
        let bias: Vec<i32> = (0..shape.c_out)
            .map(|_| (rng.next() % 2001) as i32 - 1000)
            .collect();
        LinearOp::conv(
            name, tensors.0, tensors.1, shape, shift, weight, bias, table,
        )
        .unwrap()
    }

    /// Five operations on a 1 by 6 by 6 input: a convolution; a second
    /// convolution whose output is added to the first one's (the residual);
    /// a strided convolution; and a dense layer. The first convolution's
    /// output is read twice.
    fn cnn(dense: Matmul) -> Fixture {
        let mut rng = Lcg(2026);
        let same = |c_in, c_out| conv_shape(c_in, [6, 6], c_out, [3, 3], [1, 1], [1, 1]);
        let down = conv_shape(3, [6, 6], 4, [3, 3], [2, 2], [1, 1]);
        let conv0 = random_conv(&mut rng, "op0", ("t0", "t1"), same(1, 3), 8, relu_table());
        let conv1 = random_conv(
            &mut rng,
            "op1",
            ("t1", "t2"),
            same(3, 3),
            10,
            identity_table(),
        );
        let add = AddOp::new("op2", "t2", "t1", "t3", 108, relu_table()).unwrap();
        let conv3 = random_conv(&mut rng, "op3", ("t3", "t4"), down, 10, relu_table());
        let weight: Vec<i8> = (0..36 * 5).map(|_| rng.int8()).collect();
        let bias: Vec<i32> = (0..5).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
        let mut fc = LinearOp::new(
            "op4",
            "t4",
            "t5",
            36,
            5,
            10,
            weight,
            bias,
            crate::model::MacWiring::dense(36, 5),
            identity_table(),
        )
        .unwrap();
        fc.matmul = dense;
        let x: Vec<i8> = (0..36).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![
            conv0.into(),
            conv1.into(),
            add.into(),
            conv3.into(),
            fc.into(),
        ];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    #[test]
    fn a_small_cnn_with_a_residual_connection_proves_and_verifies() {
        for dense in Matmul::ALL {
            let f = cnn(dense);
            // Fewer tables than three for each layer and two for the add:
            // the first two convolutions have one shape and share a matmul
            // check table, and the model has two activation tables, ReLU and
            // the identity, for five operations.
            let tables = &f.commitment.tables;
            assert!(tables.len() >= fewest_tables(&f.model));
            assert!(tables.len() < 2 + 3 * 4 + 2);
            let ops_of = |wanted: fn(&TableSpec) -> bool| -> Vec<Vec<u32>> {
                tables
                    .iter()
                    .filter(|t| wanted(t))
                    .map(|t| t.ops().to_vec())
                    .collect()
            };
            let mut checked = vec![vec![0, 1], vec![3]];
            if dense == Matmul::Check {
                checked.push(vec![4]);
            }
            assert_eq!(ops_of(|t| t.check_shape().is_some()), checked);
            assert_eq!(ops_of(|t| matches!(t, TableSpec::Add { .. })), [[2]]);
            let mut rescaled: Vec<u32> =
                ops_of(|t| matches!(t, TableSpec::Rescale { .. })).concat();
            rescaled.sort();
            assert_eq!(rescaled, [0, 1, 3, 4]);
            let activations = tables
                .iter()
                .filter(|t| matches!(t, TableSpec::Activation { .. }))
                .count();
            assert_eq!(activations, 2);
            assert_eq!(crate::commitment::n_ops(&f.commitment.tables), Ok(5));
            assert_eq!(f.model.inputs(2), &[2, 1]);
            // The first convolution's output is read by the second
            // convolution, up to nine times an element, and once by the add.
            assert_eq!(f.model.read_counts(1).iter().max(), Some(&10));
            assert_eq!(f.model.read_counts(1).iter().min(), Some(&5));
            // The fixture is worth proving: the add saturates and passes
            // values through, and the strided convolution has one row to a
            // group while the two that share a table have several.
            let add = &f.witness.layers[2];
            assert!(add.b_hi.contains(&1) && add.pre.iter().any(|&v| (1..127).contains(&v)));
            let single: Vec<bool> = f
                .commitment
                .tables
                .iter()
                .filter_map(|t| Some(t.check_shape()?.single_row()))
                .collect();
            assert_eq!(single[..2], [false, true]);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{dense:?}: {outcome:?}");
            // One claimed sum for each table, and the tables are fewer than
            // the operations' own would be.
            assert_eq!(
                f.prove_honest().claimed_sums.len(),
                f.commitment.tables.len()
            );
        }
    }

    #[test]
    fn any_altered_value_in_any_operation_of_the_cnn_is_not_accepted() {
        let f = cnn(Matmul::Check);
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
        for k in 0..5 {
            for (what, edit) in edits {
                // An add has no accumulator, quotient or remainder.
                if f.witness.layers[k].acc.is_empty() && matches!(what, "acc" | "q" | "r") {
                    continue;
                }
                let outcome = f.attempt_model_edit(|w, _| edit(&mut w.layers[k]));
                assert!(
                    !matches!(outcome, Accepted),
                    "operation {k}, {what}: {outcome:?}"
                );
            }
        }
    }

    /// Everything from one operation on is run, honestly and completely, on
    /// a tensor that differs in one element from the one before it, and the
    /// result is claimed. The operations before stay exactly honest.
    #[test]
    fn the_rest_of_the_cnn_run_on_a_different_tensor_is_rejected() {
        let f = cnn(Matmul::Check);
        for from in 1..5 {
            let mut given = f.witness.layers[..from].to_vec();
            let y = &mut given[from - 1].y;
            let j = (0..y.len())
                .find(|&j| y[j] != 0)
                .expect("a nonzero element");
            y[j] = if y[j] < 100 { y[j] + 1 } else { y[j] - 1 };
            let forged = ModelWitness::honest_from(&f.model, &f.x, from, &given);
            let mut traces = build_traces(&f.model, &forged).unwrap();
            for k in 0..from {
                traces.layers[k] = f.traces.layers[k].clone();
            }
            traces.recount_multiplicities(&f.model);
            let io = forged.public_io();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "from {from}: {outcome:?}");
        }
    }

    /// The first convolution's output has two readers. The second
    /// convolution is run on an altered copy of it while the add reads the
    /// true one, and everything after follows.
    #[test]
    fn two_readers_of_a_tensor_must_read_the_same_tensor() {
        let f = cnn(Matmul::Check);
        let int8 = |values: &[i64]| -> Vec<i8> { values.iter().map(|&v| v as i8).collect() };
        let t1 = int8(f.witness.tensor(1));
        let mut other = t1.clone();
        let j = (0..other.len()).find(|&j| other[j] != 0).unwrap();
        other[j] = if other[j] < 100 {
            other[j] + 1
        } else {
            other[j] - 1
        };

        let mut forged = f.witness.clone();
        forged.layers[1] = LayerWitness::honest(&f.model.ops[1], &[&other]);
        let t2 = int8(&forged.layers[1].y);
        forged.layers[2] = LayerWitness::honest(&f.model.ops[2], &[&t2, &t1]);
        let given = forged.layers[..3].to_vec();
        let forged = ModelWitness::honest_from(&f.model, &f.x, 3, &given);

        // The second convolution's table must hold the altered copy, which
        // the witness's own first layer does not: lay it out by hand.
        let mut second = forged.clone();
        second.layers[0].y = other.iter().map(|&v| v as i64).collect();
        let altered = build_traces(&f.model, &second).unwrap();
        let mut traces = build_traces(&f.model, &forged).unwrap();
        traces.layers[1].check_x = altered.layers[1].check_x.clone();
        traces.recount_multiplicities(&f.model);
        let io = forged.public_io();
        let outcome = f.attempt(&io, &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn proof_for_an_altered_operation_of_the_cnn_fails_against_the_original_commitment() {
        let f = cnn(Matmul::Check);
        type Edit = fn(&mut Op);
        let edits: [(usize, &str, Edit); 5] = [
            (0, "convolution weight", |op| {
                let op = op.linear_mut();
                op.weight[5] = (op.weight[5] as i8).wrapping_add(1) as i16
            }),
            (1, "convolution bias", |op| op.linear_mut().bias[1] += 1),
            (2, "the add's table", |op| {
                if let Op::Add(add) = op {
                    add.table[140] = add.table[140].wrapping_add(1)
                }
            }),
            (3, "strided convolution weight", |op| {
                let op = op.linear_mut();
                op.weight[70] = (op.weight[70] as i8).wrapping_add(1) as i16
            }),
            (4, "dense bias", |op| op.linear_mut().bias[3] += 1),
        ];
        for (k, what, edit) in edits {
            let mut ops = f.model.ops.clone();
            edit(&mut ops[k]);
            assert_ne!(ops, f.model.ops, "{what}");
            let other = fixture_of(Model::new(ops).unwrap(), f.x.clone());
            let proof = other.prove_honest();
            verify(&other.commitment, &other.io, proof.clone()).unwrap();
            let result = verify(&f.commitment, &other.io, proof);
            // Another entry in an activation table is another activation
            // table, and so another list of tables: the proof does not even
            // have the shape this commitment's proofs have. Any other edit
            // leaves the list as it was and changes the root.
            if other.commitment.tables == f.commitment.tables {
                assert!(
                    matches!(result, Err(VerifyError::RootMismatch)),
                    "{what}: {result:?}"
                );
            } else {
                assert_eq!(what, "the add's table");
                assert!(
                    matches!(result, Err(VerifyError::MalformedProof)),
                    "{what}: {result:?}"
                );
            }
        }
        // The same operations wired differently: the add reading the first
        // convolution's output twice. The weights are the same, the read
        // counts and the table list are not.
        let mut ops = f.model.ops.clone();
        if let Op::Add(add) = &mut ops[2] {
            add.a = "t1".into();
        }
        // The second convolution's output is then read by nothing.
        assert!(Model::new(ops).is_err());
    }

    /// Which tensors an operation reads is in preprocessed columns, under
    /// the root. So another wiring of the same operations is another root,
    /// and a proof made for it is not accepted under this commitment.
    #[test]
    fn a_proof_for_another_wiring_of_the_graph_is_refused() {
        let f = cnn(Matmul::Check);
        // The add reading its two tensors the other way round. The sum is
        // the same, the output is the same, and the wiring is not.
        let mut ops = f.model.ops.clone();
        if let Op::Add(add) = &mut ops[2] {
            std::mem::swap(&mut add.a, &mut add.b);
        }
        let rewired = Model::new(ops).unwrap();
        let other = setup(&rewired, PARAMETERS_INSECURE_TEST).unwrap();
        assert_eq!(other.tables, f.commitment.tables);
        assert_ne!(other.preprocessed_root, f.commitment.preprocessed_root);
        let witness = ModelWitness::honest(&rewired, &f.x);
        assert_eq!(witness.public_io(), f.io);
        let traces = build_traces(&rewired, &witness).unwrap();
        let proof = prove(&rewired, other.config, &f.io, &traces).unwrap();
        verify(&other, &f.io, proof.clone()).unwrap();
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::RootMismatch)
        ));
        // And the honest proof is not one for the other wiring.
        assert!(matches!(
            verify(&other, &f.io, f.prove_honest()),
            Err(VerifyError::RootMismatch)
        ));
    }

    /// What the table list says about the graph is which operations each
    /// table holds. A list that says otherwise is not this commitment.
    #[test]
    fn commitment_with_other_operations_in_its_tables_is_refused() {
        let f = cnn(Matmul::Check);
        let position = |wanted: fn(&TableSpec) -> bool| {
            f.commitment
                .tables
                .iter()
                .position(wanted)
                .expect("the model has such a table")
        };
        let add = position(|t| matches!(t, TableSpec::Add { .. }));
        // The three convolutions are two shapes: the first two share a
        // table, and so do their rescales if their widths agree.
        let shared = position(|t| t.check_shape().is_some() && t.ops().len() == 2);
        assert_eq!(f.commitment.tables[shared].ops(), [0, 1]);
        type Edit = fn(&mut TableSpec);
        let edits: [(usize, &str, Edit); 7] = [
            (add, "the add under another number", |t| {
                if let TableSpec::Add { ops, .. } = t {
                    *ops = vec![1]
                }
            }),
            (add, "a second add", |t| {
                if let TableSpec::Add { ops, .. } = t {
                    ops.push(5)
                }
            }),
            (add, "the add's height", |t| {
                if let TableSpec::Add { log_size, .. } = t {
                    *log_size += 1
                }
            }),
            (shared, "one convolution fewer in the shared table", |t| {
                if let TableSpec::MatmulCheck { ops, .. } = t {
                    ops.pop();
                }
            }),
            (
                shared,
                "the shared table's convolutions in the other order",
                |t| {
                    if let TableSpec::MatmulCheck { ops, .. } = t {
                        ops.reverse()
                    }
                },
            ),
            (shared, "another convolution in the shared table", |t| {
                if let TableSpec::MatmulCheck { ops, .. } = t {
                    *ops = vec![0, 3]
                }
            }),
            (shared, "the shared table's height", |t| {
                if let TableSpec::MatmulCheck { log_size, .. } = t {
                    *log_size += 1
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

    // ---- the description -------------------------------------------------------

    fn proof_for_altered_model(f: &Fixture, edit: impl FnOnce(&mut LinearOp)) -> (PublicIo, Proof) {
        let mut op = f.model.ops[0].linear().clone();
        edit(&mut op);
        // Re-validate, as loading from disk would.
        let weight = crate::model::Weights::wide(op.weight, op.weight_bits);
        let op = LinearOp::new_wide(
            &op.name, &op.input, &op.output, op.n_in, op.n_out, op.shift, weight, op.bias,
            op.wiring, op.table,
        )
        .unwrap();
        let model = Model::single(op).with_matmul(f.op().matmul);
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
            ("weight", |op| {
                op.weight[11] = (op.weight[11] as i8).wrapping_add(1) as i16
            }),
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
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let (io, proof) = proof_for_altered_model(&f, |op| op.shift += 1);
            assert_eq!(
                proof.stark_proof.commitments[0], f.commitment.preprocessed_root,
                "the shift is not under the root"
            );
            assert!(verify(&f.commitment, &io, proof).is_err());
        }
    }

    // ---- the verifier's own checks ----------------------------------------------

    #[test]
    fn proof_with_other_parameters_is_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    // ---- shared tables ---------------------------------------------------

    /// Two residual blocks: a dense layer, its output added to its input,
    /// and the same again. The two dense layers have one shape, shift and
    /// quotient width, so they share a matmul check table (or, by rows, have
    /// a multiply table each) and a rescale table; the two adds share the
    /// add table. Within each pair the two operations read different
    /// tensors, write different tensors and use different activation
    /// tables: the first layer ReLU and the second the identity, the first
    /// add the identity and the second ReLU.
    fn two_blocks(matmul: Matmul) -> Fixture {
        (1..2000)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let n = 9;
                let mut dense = |name: &str, from: &str, to: &str, table: Vec<i8>| {
                    let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
                    let bias: Vec<i32> =
                        (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
                    let wiring = crate::model::MacWiring::dense(n, n);
                    let mut op =
                        LinearOp::new(name, from, to, n, n, 8, weight, bias, wiring, table)
                            .unwrap();
                    op.matmul = matmul;
                    op
                };
                let first = dense("fc0", "t0", "t1", relu_table());
                let second = dense("fc1", "t2", "t3", identity_table());
                let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
                let ops: Vec<Op> = vec![
                    first.into(),
                    AddOp::new("add0", "t1", "t0", "t2", n, identity_table())
                        .unwrap()
                        .into(),
                    second.into(),
                    AddOp::new("add1", "t3", "t2", "t4", n, relu_table())
                        .unwrap()
                        .into(),
                ];
                (Model::new(ops).unwrap(), x)
            })
            .filter(|(model, _)| {
                model.ops[0].linear().bound.q_bits == model.ops[2].linear().bound.q_bits
            })
            .map(|(model, x)| fixture_of(model, x))
            .find(|f| {
                let w = &f.witness;
                let tensors: Vec<&[i64]> = (0..5).map(|t| w.tensor(t)).collect();
                let all_differ = (0..5).all(|a| (a + 1..5).all(|b| tensors[a] != tensors[b]));
                // Each layer has an output in range and positive, so that an
                // accumulator can move by one step either way, and one in
                // range and negative, where ReLU and the identity differ.
                // Each add has a sum below zero and in range, likewise.
                let moves = |k: usize| (0..9).any(|j| (2..100).contains(&w.layers[k].q[j]));
                let negative = |k: usize| w.layers[k].pre.iter().any(|&v| (-100..-1).contains(&v));
                let same_place = (0..9).any(|j| {
                    (2..100).contains(&w.layers[0].q[j]) && (2..100).contains(&w.layers[2].q[j])
                });
                all_differ && (0..4).all(negative) && moves(0) && moves(2) && same_place
            })
            .expect("some seed covers every branch")
    }

    fn table_of(f: &Fixture, wanted: fn(&TableSpec) -> bool) -> &TableSpec {
        let mut found = f.commitment.tables.iter().filter(|t| wanted(t));
        let table = found.next().expect("the model has such a table");
        assert!(found.next().is_none(), "the model has one such table");
        table
    }

    #[test]
    fn layers_and_adds_that_share_tables_prove_and_verify() {
        for matmul in Matmul::ALL {
            let f = two_blocks(matmul);
            let tables = &f.commitment.tables;
            assert_eq!(tables.len(), fewest_tables(&f.model));
            // The two layers share a rescale table and the two adds the add
            // table, and there are two activation tables for four
            // operations.
            assert_eq!(
                table_of(&f, |t| matches!(t, TableSpec::Rescale { .. })).ops(),
                [0, 2]
            );
            assert_eq!(
                table_of(&f, |t| matches!(t, TableSpec::Add { .. })).ops(),
                [1, 3]
            );
            match matmul {
                // With the check they share the matmul check table too:
                // seven tables in all, where their own would be twelve.
                Matmul::Check => {
                    assert_eq!(table_of(&f, |t| t.check_shape().is_some()).ops(), [0, 2]);
                    assert_eq!(tables.len(), 7);
                }
                // By rows each has its multiply table.
                Matmul::Rows => assert_eq!(tables.len(), 8),
            }
            // 18 rows of 32 in each shared table: the rest is padding.
            for table in tables {
                if !table.ops().is_empty() && table.check_shape().is_some()
                    || matches!(table, TableSpec::Rescale { .. } | TableSpec::Add { .. })
                {
                    assert_eq!(table.log_size(), 5, "{table:?}");
                }
            }
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // The first operation of a shared table has its own rows and no
            // more; the last has the table's padding as well.
            let t = &f.traces;
            assert_eq!(t.layers[0].rescale.acc.len(), 9);
            assert_eq!(t.layers[2].rescale.acc.len(), 32 - 9);
            assert_eq!(t.layers[1].add.a.len(), 9);
            assert_eq!(t.layers[3].add.a.len(), 32 - 9);
            if matmul == Matmul::Check {
                assert_eq!(t.layers[0].check_x[0].len(), 9);
                assert_eq!(t.layers[2].check_x[0].len(), 32 - 9);
            }
        }
    }

    /// The forged witness for [`two_blocks`]: `layers` for operations
    /// `0..layers.len()`, and the rest honest from what those say.
    fn with_layers(f: &Fixture, layers: &[LayerWitness]) -> ModelWitness {
        let x: Vec<i8> = f.x.clone();
        ModelWitness::honest_from(&f.model, &x, layers.len(), layers)
    }

    /// An accumulator one step up or down, with its own rescale row right
    /// for it and its output following.
    fn nudge(f: &Fixture, layer: &mut LayerWitness, op: usize, j: usize, up: bool) {
        let linear = f.model.ops[op].linear();
        let sign = if up { 1 } else { -1 };
        layer.acc[j] += sign << linear.shift;
        layer.q[j] += sign;
        layer.pre[j] += sign;
        assert!((-128..=127).contains(&layer.pre[j]));
        layer.y[j] = linear.activate(layer.pre[j] as i8) as i64;
    }

    /// Two layers of one shape share their tables. One accumulator of the
    /// first is a step too large and the accumulator in the same place of
    /// the second is a step too small, each with its rescale row right and
    /// everything after following honestly. In one sum over the table the
    /// two errors would have the same weight and cancel. Each layer has its
    /// own sum, so they do not.
    #[test]
    fn errors_that_cancel_between_two_layers_of_a_table_are_rejected() {
        for matmul in Matmul::ALL {
            let f = two_blocks(matmul);
            let honest = &f.witness.layers;
            let j = (0..9)
                .find(|&j| (2..100).contains(&honest[0].q[j]) && (2..100).contains(&honest[2].q[j]))
                .unwrap();
            let mut first = honest[0].clone();
            nudge(&f, &mut first, 0, j, true);
            // Everything after the first layer follows from its new output.
            let follows = with_layers(&f, &[first]);
            let mut layers = follows.layers[..3].to_vec();
            if !(2..100).contains(&layers[2].q[j]) {
                // The second layer's own accumulator moved out of the range
                // the test needs; the fixture has other places.
                continue;
            }
            nudge(&f, &mut layers[2], 2, j, false);
            let forged = with_layers(&f, &layers);
            let io = forged.public_io();
            assert_ne!(io.output, f.io.output, "the claim under test must be false");
            let traces = build_traces(&f.model, &forged).unwrap();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");

            // Each error alone is rejected as well.
            for (op, up) in [(0, true), (2, false)] {
                let mut layers = honest[..=op].to_vec();
                nudge(&f, &mut layers[op], op, j, up);
                let forged = with_layers(&f, &layers);
                let traces = build_traces(&f.model, &forged).unwrap();
                let outcome = f.attempt(&forged.public_io(), &traces);
                assert!(sum_check_rejects(&outcome), "{matmul:?}, {op}: {outcome:?}");
            }
        }
    }

    /// The witness of a layer for accumulators that are given, not computed:
    /// the rescale, the saturation and the activation the spec prescribes
    /// for them.
    fn rescaled(op: &Op, acc: Vec<i64>) -> LayerWitness {
        let (shift, q_bits) = op.rescale().unwrap();
        let (half, scale) = (1i64 << (shift - 1), 1i64 << shift);
        let q: Vec<i64> = acc.iter().map(|a| (a + half).div_euclid(scale)).collect();
        let limit = 1i64 << (q_bits - 1);
        assert!(q.iter().all(|q| (-limit..limit).contains(q)), "{q:?}");
        let pre: Vec<i64> = q.iter().map(|&q| q.clamp(-128, 127)).collect();
        LayerWitness {
            r: acc.iter().map(|a| (a + half).rem_euclid(scale)).collect(),
            b_lo: q.iter().map(|&q| (q < -128) as i64).collect(),
            b_hi: q.iter().map(|&q| (q > 127) as i64).collect(),
            d: q.iter()
                .map(|&q| match q {
                    q if q > 127 => q - 128,
                    q if q < -128 => -129 - q,
                    _ => 0,
                })
                .collect(),
            y: pre.iter().map(|&v| op.activate(v)).collect(),
            pre,
            q,
            acc,
            ..LayerWitness::default()
        }
    }

    /// Two layers of one shape that both read the model's input, and an add
    /// of their outputs. They share a matmul check table and a rescale
    /// table, and nothing one of them computes is read by the other.
    fn two_branches() -> Fixture {
        (1..2000)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let n = 9;
                let mut dense = |name: &str, to: &str, table: Vec<i8>| {
                    let weight: Vec<i8> = (0..n * n).map(|_| rng.int8()).collect();
                    let bias: Vec<i32> =
                        (0..n).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
                    let wiring = crate::model::MacWiring::dense(n, n);
                    let mut op =
                        LinearOp::new(name, "t0", to, n, n, 8, weight, bias, wiring, table)
                            .unwrap();
                    op.matmul = Matmul::Check;
                    op
                };
                let first = dense("left", "t1", relu_table());
                let second = dense("right", "t2", identity_table());
                let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
                let ops: Vec<Op> = vec![
                    first.into(),
                    second.into(),
                    AddOp::new("add", "t1", "t2", "t3", n, relu_table())
                        .unwrap()
                        .into(),
                ];
                (Model::new(ops).unwrap(), x)
            })
            .filter(|(model, _)| {
                model.ops[0].linear().bound.q_bits == model.ops[1].linear().bound.q_bits
            })
            .map(|(model, x)| fixture_of(model, x))
            .next()
            .expect("some seed gives the two layers one quotient width")
    }

    /// Two layers that share their tables exchange their products: each
    /// layer's accumulators are the other layer's products with its own
    /// biases added, rescaled as its own, and the add follows honestly from
    /// the outputs that gives. Both layers read the model's input, so every
    /// read is of a value its tensor holds, every row is a right rescale,
    /// and each layer's rescale side adds up to exactly the other layer's
    /// matmul side. The same two sums are put on the bus and read from it.
    /// If a layer's two sums met under a key the layers shared, the bus
    /// would balance. They meet under the layer's own key.
    #[test]
    fn two_layers_of_a_table_cannot_exchange_their_products() {
        let f = two_branches();
        let shared = |wanted: fn(&TableSpec) -> bool| table_of(&f, wanted).ops().to_vec();
        assert_eq!(shared(|t| t.check_shape().is_some()), [0, 1]);
        assert_eq!(shared(|t| matches!(t, TableSpec::Rescale { .. })), [0, 1]);
        assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));

        let honest = &f.witness.layers;
        let bias = |k: usize| &f.model.ops[k].linear().bias;
        // What a layer's weights and its input give, before the bias.
        let products = |k: usize| -> Vec<i64> {
            honest[k]
                .acc
                .iter()
                .zip(bias(k))
                .map(|(acc, &b)| acc - b as i64)
                .collect()
        };
        let exchanged = |own: usize, other: usize| -> LayerWitness {
            let acc = products(other)
                .iter()
                .zip(bias(own))
                .map(|(p, &b)| p + b as i64)
                .collect();
            rescaled(&f.model.ops[own], acc)
        };
        // The helper is the spec: on a layer's own accumulators it gives
        // the layer's own witness.
        assert_eq!(rescaled(&f.model.ops[0], honest[0].acc.clone()), honest[0]);
        assert_eq!(rescaled(&f.model.ops[1], honest[1].acc.clone()), honest[1]);

        let layers = [exchanged(0, 1), exchanged(1, 0)];
        assert!(layers[0] != honest[0] && layers[1] != honest[1]);
        let forged = with_layers(&f, &layers);
        let io = forged.public_io();
        let traces = build_traces(&f.model, &forged).unwrap();
        // The rows of the two matmul check tables are the honest ones: both
        // layers still read the model's input.
        for k in [0, 1] {
            assert_eq!(traces.layers[k].check_x, f.traces.layers[k].check_x);
        }
        let mut sums = Vec::new();
        let outcome = f.attempt_check(&io, &traces, |_, inputs, check| {
            sums.push((
                check.matmul_sum[inputs.matmul_end],
                check.rescale_sum[inputs.rescale_end],
            ));
        });
        // Each layer's rescale sum is the other's matmul sum, and not its
        // own.
        assert_eq!(sums.len(), 2);
        assert_eq!(sums[0].1, sums[1].0);
        assert_eq!(sums[1].1, sums[0].0);
        assert_ne!(sums[0].0, sums[0].1);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A layer's sum is an element of the extension field, and goes on the
    /// bus as all four of its coordinates under the layer's key. Changing
    /// any one coordinate, or the key, is another tuple.
    #[test]
    fn a_layers_sum_goes_on_the_bus_whole() {
        let relation = Bus::dummy();
        let rows = 16;
        let key = vec![m31(77); rows];
        let sum = |coordinates: [u32; 4]| -> Vec<SecureField> {
            vec![SecureField::from_m31_array(coordinates.map(m31)); rows]
        };
        let denominator = |key: &[M31], sum: &[SecureField]| -> [M31; 4] {
            let entry = Entry::claim(Num::One, key, sum);
            assert_eq!(entry.values.len(), 6);
            let (_, denominator) = entry.packed(0, &relation);
            denominator.to_array()[0].to_m31_array()
        };
        let base = denominator(&key, &sum([5, 6, 7, 8]));
        let mut seen = vec![base];
        for coordinate in 0..4 {
            let mut altered = [5, 6, 7, 8];
            altered[coordinate] += 1;
            seen.push(denominator(&key, &sum(altered)));
        }
        seen.push(denominator(&vec![m31(78); rows], &sum([5, 6, 7, 8])));
        for (i, a) in seen.iter().enumerate() {
            for b in &seen[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // It is not an ordinary tuple with the same first three elements.
        let ordinary = Entry::new(Num::One, konst(bus::CLAIM), &key, &vec![m31(5); rows]);
        let (_, short) = ordinary.packed(0, &relation);
        assert_ne!(short.to_array()[0].to_m31_array(), base);
    }

    /// A row says which tensor it reads in a preprocessed column. The second
    /// layer is run, honestly and completely, on the model's input and not
    /// on the tensor the model wires it to, and its rows hold the values it
    /// was run on. Its products are right and its two sums meet. The values
    /// are not elements of the tensor its rows name.
    #[test]
    fn a_layer_of_a_shared_table_cannot_read_another_layers_tensor() {
        for matmul in Matmul::ALL {
            let f = two_blocks(matmul);
            let honest = &f.witness.layers;
            let x: Vec<i8> = f.x.clone();
            assert_ne!(f.witness.tensor(0), f.witness.tensor(2));
            let on_the_input = LayerWitness::honest(&f.model.ops[2], &[&x]);
            let forged = with_layers(&f, &[honest[0].clone(), honest[1].clone(), on_the_input]);
            let io = forged.public_io();
            assert_ne!(io.output, f.io.output, "the claim under test must be false");
            let mut traces = build_traces(&f.model, &forged).unwrap();
            // The layer's rows, holding the model's input.
            match matmul {
                Matmul::Check => {
                    for (cell, &value) in traces.layers[2].check_x[0].iter_mut().zip(&x) {
                        *cell = felt(value as i64);
                    }
                }
                Matmul::Rows => {
                    let wiring = &f.model.ops[2].linear().wiring;
                    let op = f.model.ops[2].linear();
                    let mut running = M31::zero();
                    let mut group = 0;
                    for row in 0..wiring.n_rows() {
                        if wiring.reset[row] {
                            if row > 0 {
                                group += 1;
                            }
                            running = felt(op.bias[group] as i64);
                        }
                        let value = felt(x[wiring.input_index[row] as usize] as i64);
                        running +=
                            felt(op.weight[wiring.weight_index[row] as usize] as i64) * value;
                        traces.layers[2].mac_x[row] = value;
                        traces.layers[2].mac_acc[row] = running;
                    }
                }
            }
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
            // Without the rows holding the input, the products are wrong
            // too, and it is rejected all the same.
            let traces = build_traces(&f.model, &forged).unwrap();
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{matmul:?}: {outcome:?}");
        }
    }

    /// The same for the add table: the second add is computed from the
    /// tensors the first add reads, one at a time, and its rows hold them.
    /// Each row's sum is right. The values are not elements of the tensors
    /// its rows name.
    #[test]
    fn an_add_of_a_shared_table_cannot_read_another_adds_tensors() {
        let f = two_blocks(Matmul::Check);
        let honest = &f.witness.layers;
        let int8 = |t: usize| -> Vec<i8> { f.witness.tensor(t).iter().map(|&v| v as i8).collect() };
        // The second add reads tensors 3 and 2; the first reads 1 and 0.
        assert_eq!(f.model.inputs(3), &[3, 2]);
        assert_eq!(f.model.inputs(1), &[1, 0]);
        type Put = fn(&mut AddTrace, &[M31]);
        let cases: [(&str, [usize; 2], Put); 2] = [
            ("its first tensor", [1, 2], |add, values| {
                add.a[..9].copy_from_slice(values)
            }),
            ("its second tensor", [3, 0], |add, values| {
                add.b[..9].copy_from_slice(values)
            }),
        ];
        for (what, read, put) in cases {
            let (a, b) = (int8(read[0]), int8(read[1]));
            let forged_add = LayerWitness::honest(&f.model.ops[3], &[&a, &b]);
            let mut forged = f.witness.clone();
            forged.layers[3] = forged_add;
            assert_eq!(forged.layers[..3], honest[..3]);
            // The output this gives may happen to be the true one, where
            // saturation and ReLU hide the difference. The rows are still
            // not what the model computes: they read other values.
            let io = forged.public_io();
            let mut traces = build_traces(&f.model, &forged).unwrap();
            let other = if read[0] == 3 { read[1] } else { read[0] };
            let values: Vec<M31> = f.witness.tensor(other).iter().map(|&v| felt(v)).collect();
            put(&mut traces.layers[3].add, &values);
            assert_ne!(traces.layers[3].add, f.traces.layers[3].add, "{what}");
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    /// A row says which activation table it uses in a preprocessed column.
    /// Each operation of a shared table is given the outputs that the other
    /// operation's activation table would give, with everything after
    /// following honestly.
    #[test]
    fn an_operation_of_a_shared_table_cannot_use_another_operations_activation() {
        for matmul in Matmul::ALL {
            let f = two_blocks(matmul);
            let honest = &f.witness.layers;
            // Each operation and the one it shares a table with.
            for (op, other) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
                let mut layers = honest[..=op].to_vec();
                let table = &f.model.ops[other];
                layers[op].y = layers[op].pre.iter().map(|&v| table.activate(v)).collect();
                assert_ne!(layers[op].y, honest[op].y, "operation {op}");
                // The model's output may happen to come out the same, where
                // what follows hides the difference. The operation's own
                // output tensor does not.
                let forged = with_layers(&f, &layers);
                let io = forged.public_io();
                let mut traces = build_traces(&f.model, &forged).unwrap();
                assert_ne!(traces.layers[op], f.traces.layers[op]);
                let outcome = f.attempt(&io, &traces);
                // The prover's count of how often each entry is used follows
                // the operation's own table, so the altered outputs are
                // lookups of entries that table does not have.
                assert!(
                    sum_check_rejects(&outcome),
                    "{matmul:?}, operation {op}: {outcome:?}"
                );
                // Counting them against the other operation's table instead
                // does not help: the rows name the operation's own.
                let mut counts = vec![0u32; 256];
                for (&x, &y) in layers[op].pre.iter().zip(&layers[op].y) {
                    assert_eq!(table.activate(x), y);
                    counts[(x + 128) as usize] += 1;
                }
                for (count, extra) in traces.layers[other].activation_mult.iter_mut().zip(counts) {
                    *count += m31(extra);
                }
                let outcome = f.attempt(&io, &traces);
                assert!(
                    sum_check_rejects(&outcome),
                    "{matmul:?}, operation {op}, counted against the other table: {outcome:?}"
                );
            }
        }
    }

    /// Where an operation's rows are in a shared table.
    #[test]
    fn operations_have_consecutive_rows_and_the_last_takes_the_padding() {
        let f = two_blocks(Matmul::Check);
        let layout = Layout::new(&f.model, &f.commitment.tables);
        let block = |op, offset, len, real| Block {
            op,
            offset,
            len,
            real,
        };
        assert_eq!(layout.main(0), block(0, 0, 9, 9));
        assert_eq!(layout.main(2), block(2, 9, 23, 9));
        assert_eq!(layout.rescale(0), block(0, 0, 9, 9));
        assert_eq!(layout.rescale(2), block(2, 9, 23, 9));
        assert_eq!(layout.main(1), block(1, 0, 9, 9));
        assert_eq!(layout.main(3), block(3, 9, 23, 9));
        // ReLU is the first activation table to appear and the identity the
        // second.
        assert_eq!(layout.activation, [0, 1, 1, 0].map(Some));
        assert_eq!(layout.activation_first, [0, 1]);
        // Tables that belong to no operation have no blocks.
        for (table, blocks) in f.commitment.tables.iter().zip(&layout.blocks) {
            assert_eq!(blocks.len(), table.ops().len());
        }
        // The columns that differ from one operation of a table to the
        // next: the tensors read and written and the activation table used.
        let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
        let column = |table: usize, name: &str| -> Vec<u32> {
            prepared.pre.tables[table]
                .col(name)
                .iter()
                .map(|v| v.0)
                .collect()
        };
        let expect = |first: u32, second: u32| -> Vec<u32> {
            let mut values = vec![first; 9];
            values.extend(vec![second; 23]);
            values
        };
        let (check, rescale, add) = (1, 2, 3);
        assert_eq!(column(check, "src"), expect(bus::tensor(0), bus::tensor(2)));
        assert_eq!(column(check, "key"), expect(bus::tensor(1), bus::tensor(3)));
        assert_eq!(
            column(rescale, "tensor"),
            expect(bus::tensor(1), bus::tensor(3))
        );
        assert_eq!(
            column(rescale, "act"),
            expect(bus::activation(0), bus::activation(1))
        );
        assert_eq!(
            column(add, "a_tensor"),
            expect(bus::tensor(1), bus::tensor(3))
        );
        assert_eq!(
            column(add, "b_tensor"),
            expect(bus::tensor(0), bus::tensor(2))
        );
        assert_eq!(
            column(add, "tensor"),
            expect(bus::tensor(2), bus::tensor(4))
        );
        assert_eq!(
            column(add, "act"),
            expect(bus::activation(1), bus::activation(0))
        );
        // A layer's sum starts on its first row and is handed over on its
        // last, and the rescale table's does the same.
        let ones = |table: usize, name: &str| -> Vec<usize> {
            column(table, name)
                .iter()
                .enumerate()
                .filter(|(_, &v)| v == 1)
                .map(|(row, _)| row)
                .collect()
        };
        assert_eq!(ones(check, "start"), [0, 9]);
        assert_eq!(ones(check, "end"), [8, 17]);
        assert_eq!(ones(rescale, "is_end"), [8, 17]);
        let step = column(rescale, "step");
        assert_eq!(
            (step[0], step[1], step[8], step[9], step[10], step[17]),
            (0, 1, 1, 0, 1, 1)
        );
        assert!(step[18..].iter().all(|&v| v == 0));
    }

    /// A shared table does not grow past twice the tallest table any one
    /// operation would have. Seven layers of one shape, 6 rows each where a
    /// table of one's own is 16: five fit in 32 rows and the other two start
    /// a second table with the same parameters.
    #[test]
    fn a_table_that_would_grow_too_tall_is_split() {
        assert_eq!(LOG_SHARING_HEADROOM, 1);
        // An output that can move a step, in a layer of each table.
        let movable = |f: &Fixture, layers: std::ops::Range<usize>| {
            layers.into_iter().find_map(|k| {
                let j = (0..6).find(|&j| (2..100).contains(&f.witness.layers[k].q[j]))?;
                Some((k, j))
            })
        };
        let f = (1..100)
            .map(|seed| {
                mlp_fixture(seed, &[6; 8], &[6; 7], vec![relu_table(); 7])
                    .with_matmul(&[Matmul::Check; 7])
            })
            .find(|f| movable(f, 0..5).is_some() && movable(f, 5..7).is_some())
            .expect("some seed has such outputs");
        let checks: Vec<&TableSpec> = f
            .commitment
            .tables
            .iter()
            .filter(|t| t.check_shape().is_some())
            .collect();
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].ops(), [0, 1, 2, 3, 4]);
        assert_eq!(checks[1].ops(), [5, 6]);
        assert_eq!(checks[0].check_shape(), checks[1].check_shape());
        assert_eq!((checks[0].log_size(), checks[1].log_size()), (5, 4));
        assert_ne!(checks[0].prefix(), checks[1].prefix());
        // No table of operations is taller than the limit, and every layer
        // is in one rescale table.
        let mut rescaled: Vec<u32> = Vec::new();
        for table in &f.commitment.tables {
            if !table.ops().is_empty() {
                assert!(table.log_size() <= 5, "{table:?}");
            }
            if matches!(table, TableSpec::Rescale { .. }) {
                rescaled.extend(table.ops());
            }
        }
        rescaled.sort();
        assert_eq!(rescaled, [0, 1, 2, 3, 4, 5, 6]);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");

        // A false product in a layer of the first table, and in one of the
        // second, each with everything after it honest.
        for (k, j) in [movable(&f, 0..5).unwrap(), movable(&f, 5..7).unwrap()] {
            let honest = &f.witness.layers;
            let mut layers = honest[..=k].to_vec();
            nudge(&f, &mut layers[k], k, j, true);
            let forged = with_layers(&f, &layers);
            let traces = build_traces(&f.model, &forged).unwrap();
            assert_ne!(traces.layers[k], f.traces.layers[k]);
            let outcome = f.attempt(&forged.public_io(), &traces);
            assert!(sum_check_rejects(&outcome), "layer {k}: {outcome:?}");
        }
    }

    /// Tables are let grow to twice the tallest operation's own only where
    /// that leaves at most three quarters of the columns. A model with
    /// layers to share is given the taller tables; one with little to share
    /// keeps tables no taller than an operation's own, and its prover is no
    /// slower for sharing.
    #[test]
    fn taller_tables_are_taken_only_where_they_save_columns() {
        let columns =
            |tables: &[TableSpec]| -> usize { crate::air::size(tables).columns.iter().sum() };
        let mut taken = [0, 0];
        let models: Vec<Model> = fixtures_of_every_kind()
            .into_iter()
            .chain([two_blocks(Matmul::Check), two_branches()])
            .map(|f| f.model)
            .collect();
        for model in &models {
            let plain = table_specs_with(model, 0);
            let taller = table_specs_with(model, LOG_SHARING_HEADROOM);
            let pays = 4 * columns(&taller) <= 3 * columns(&plain);
            assert_eq!(
                table_specs(model),
                if pays { taller } else { plain.clone() }
            );
            taken[pays as usize] += 1;
            // Either list is a well-formed list for the model, and neither
            // has more tables than three for each operation.
            for headroom in [0, 1, 2, 30] {
                let tables = table_specs_with(model, headroom);
                crate::commitment::validate_tables(&tables).unwrap();
                assert_eq!(crate::commitment::n_ops(&tables), Ok(model.ops.len()));
                assert!(tables.len() <= 2 + 3 * model.ops.len());
                assert!(columns(&tables) <= columns(&plain) || headroom == 0);
            }
        }
        // The fixtures have both kinds of model.
        assert!(taken[0] > 0 && taken[1] > 0, "{taken:?}");
        // With no limit at all, a table for each set of parameters.
        let f = two_blocks(Matmul::Check);
        assert_eq!(
            table_specs_with(&f.model, 30).len(),
            fewest_tables(&f.model)
        );
    }

    // ---- prepared models and threads -------------------------------------

    /// Fixtures that between them have every kind of table: dense layers
    /// proved both ways, a convolution with groups of several rows, an add
    /// with two readers of a tensor, and a small CNN.
    fn fixtures_of_every_kind() -> Vec<Fixture> {
        let mut all = Vec::from(standard_both());
        all.extend(mlp_all());
        all.extend([
            conv(),
            residual(Matmul::Check),
            residual(Matmul::Rows),
            cnn(Matmul::Check),
        ]);
        all
    }

    /// Another input for a fixture's model, with its honest statement and
    /// trace columns.
    fn another_input(f: &Fixture, seed: u64) -> (PublicIo, Traces) {
        let mut rng = Lcg(seed);
        let x: Vec<i8> = (0..f.model.n_in()).map(|_| rng.int8()).collect();
        let witness = ModelWitness::honest(&f.model, &x);
        let traces = build_traces(&f.model, &witness).unwrap();
        (witness.public_io(), traces)
    }

    #[test]
    fn a_prepared_model_gives_the_proof_prove_gives_for_every_input() {
        for f in fixtures_of_every_kind() {
            eprintln!("fixture: {:?}", f.modes());
            let config = f.commitment.config;
            let prepared = ModelProver::new(&f.model, config).unwrap();
            assert_eq!(prepared.root(), f.commitment.preprocessed_root);
            assert_eq!(prepared.tables(), f.commitment.tables.as_slice());
            let mut proofs = Vec::new();
            let inputs = [
                (f.io.clone(), f.traces.clone()),
                another_input(&f, 11),
                another_input(&f, 12),
            ];
            for (io, traces) in &inputs {
                let proof = prepared.prove(io, traces).unwrap();
                let fresh = prove(&f.model, config, io, traces).unwrap();
                assert_eq!(proof.to_bytes(), fresh.to_bytes());
                verify(&f.commitment, io, proof.clone()).unwrap();
                proofs.push(proof.to_bytes());
            }
            // Three inputs, three proofs: none is a stale copy of another.
            assert_ne!(inputs[0].0, inputs[1].0);
            assert!(proofs[0] != proofs[1] && proofs[1] != proofs[2] && proofs[0] != proofs[2]);
            // And each proof is of its own input alone.
            let first = Proof::from_bytes(&proofs[0]).unwrap();
            assert!(verify(&f.commitment, &inputs[1].0, first).is_err());
        }
    }

    #[test]
    fn the_number_of_threads_does_not_change_a_proof() {
        for f in fixtures_of_every_kind() {
            eprintln!("fixture: {:?}", f.modes());
            let config = f.commitment.config;
            let expected = f.prove_honest().to_bytes();
            for threads in [1usize, 2, 5, 64] {
                let prepared = ModelProver::with_threads(&f.model, config, threads).unwrap();
                assert_eq!(prepared.root(), f.commitment.preprocessed_root, "{threads}");
                let proof = prepared.prove(&f.io, &f.traces).unwrap();
                assert_eq!(proof.to_bytes(), expected, "{threads} threads");
                assert_eq!(
                    build_traces_on(&f.model, &f.witness, threads).unwrap(),
                    f.traces,
                    "{threads} threads"
                );
            }
        }
    }

    #[test]
    fn a_prepared_model_commits_to_what_setup_commits_to() {
        for f in fixtures_of_every_kind() {
            for name in crate::commitment::PARAMETER_NAMES {
                let config = crate::commitment::named_parameters(name).unwrap();
                let prepared = ModelProver::new(&f.model, config).unwrap();
                assert_eq!(
                    prepared.commitment(name).unwrap(),
                    setup(&f.model, name).unwrap()
                );
                // It will not put another set's name on its own numbers.
                for other in crate::commitment::PARAMETER_NAMES {
                    if other != name {
                        assert!(prepared.commitment(other).is_err(), "{name} as {other}");
                    }
                }
                assert!(prepared.commitment("production").is_err());
            }
        }
    }

    /// The test hook is handed each checked layer's columns once, under
    /// that layer's own number, and no other layer's.
    #[test]
    fn the_check_hook_is_given_each_checked_layer_under_its_own_number() {
        for f in mlp_all() {
            let mut seen = Vec::new();
            let outcome = f.attempt_check(&f.io, &f.traces, |k, inputs, _| {
                seen.push((k, inputs.terms.clone()));
            });
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            // A layer's terms are its own accumulators less its own biases.
            let expected: Vec<(usize, Vec<M31>)> = f
                .modes()
                .iter()
                .enumerate()
                .filter(|(_, &mode)| mode == Matmul::Check)
                .map(|(k, _)| {
                    let bias = &f.model.ops[k].linear().bias;
                    let terms = f.traces.layers[k]
                        .rescale
                        .acc
                        .iter()
                        .enumerate()
                        .map(|(j, &acc)| acc - felt(bias.get(j).copied().unwrap_or(0) as i64))
                        .collect();
                    (k, terms)
                })
                .collect();
            assert_eq!(seen, expected, "{:?}", f.modes());
            // No two layers have the same terms, so a layer's columns under
            // another layer's number would show.
            for (i, a) in expected.iter().enumerate() {
                for b in &expected[i + 1..] {
                    assert_ne!(a.1, b.1);
                }
            }
        }
    }

    /// A proof that fails leaves the prepared model as it was: the next
    /// honest proof is the one a fresh prover makes.
    #[test]
    fn a_refused_proof_does_not_spoil_a_prepared_model() {
        for f in [checked(), conv(), cnn(Matmul::Check)] {
            let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
            let expected = f.prove_honest().to_bytes();
            let mut broken = f.traces.clone();
            let acc = &mut broken.layers[0].rescale.acc[0];
            *acc += m31(1);
            assert!(matches!(
                prepared.prove(&f.io, &broken),
                Err(ProvingError::ConstraintsNotSatisfied)
            ));
            // A false statement proves, and is rejected.
            let mut io = f.io.clone();
            io.output[0] = io.output[0].wrapping_add(1);
            let false_claim = prepared.prove(&io, &f.traces).unwrap();
            assert!(verify(&f.commitment, &io, false_claim).is_err());
            let proof = prepared.prove(&f.io, &f.traces).unwrap();
            assert_eq!(proof.to_bytes(), expected);
            verify(&f.commitment, &f.io, proof).unwrap();
        }
    }

    /// A model prepared for one parameter set makes proofs for that set
    /// only, and a model that cannot be laid out is refused when prepared.
    #[test]
    fn a_prepared_model_is_for_its_own_model_and_parameters() {
        let f = checked();
        let weak = crate::util::insecure_weaker_test_pcs_config();
        let prepared = ModelProver::new(&f.model, weak).unwrap();
        let proof = prepared.prove(&f.io, &f.traces).unwrap();
        assert!(matches!(
            verify(&f.commitment, &f.io, proof),
            Err(VerifyError::ConfigMismatch)
        ));
        // A model with one weight changed has another root, and its proofs
        // are refused under the first model's commitment.
        let mut other = f.model.clone();
        let weight = &mut other.ops[0].linear_mut().weight[0];
        *weight = weight.wrapping_add(1);
        let prepared = ModelProver::new(&other, f.commitment.config).unwrap();
        assert_ne!(prepared.root(), f.commitment.preprocessed_root);
        let witness = ModelWitness::honest(&other, &f.x);
        let traces = build_traces(&other, &witness).unwrap();
        let proof = prepared.prove(&witness.public_io(), &traces).unwrap();
        assert!(matches!(
            verify(&f.commitment, &witness.public_io(), proof),
            Err(VerifyError::RootMismatch)
        ));
        // A convolution by rows cannot be laid out.
        let mut by_rows = conv().model;
        by_rows.ops[0].linear_mut().matmul = Matmul::Rows;
        assert!(ModelProver::new(&by_rows, f.commitment.config).is_err());
    }

    // ---- the draft parameters -------------------------------------------

    /// The standard fixture, each way, committed under the draft parameters.
    fn standard_under_draft() -> [Fixture; 2] {
        standard_both().map(|mut f| {
            f.commitment = setup(&f.model, PARAMETERS_UNREVIEWED_DRAFT_1).unwrap();
            f
        })
    }

    #[test]
    fn proofs_under_the_draft_parameters_verify() {
        for f in standard_under_draft() {
            eprintln!("fixture: {:?}", f.modes());
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{outcome:?}");
            // The proof carries the draft set's numbers and no others.
            let proof = f.prove_honest();
            assert_eq!(proof.stark_proof.config, f.commitment.config);
        }
    }

    #[test]
    fn false_statements_are_rejected_under_the_draft_parameters() {
        for f in standard_under_draft() {
            eprintln!("fixture: {:?}", f.modes());
            // A false output.
            let mut io = f.io.clone();
            io.output[0] = io.output[0].wrapping_add(1);
            assert!(!matches!(f.attempt(&io, &f.traces), Accepted));
            // A false input.
            let mut io = f.io.clone();
            io.input[0] = io.input[0].wrapping_add(1);
            assert!(!matches!(f.attempt(&io, &f.traces), Accepted));
            // A witness with one altered output element.
            let outcome = f.attempt_model_edit(|witness, io| {
                let y = &mut witness.layers[0].y[0];
                *y = if *y == 127 { 126 } else { *y + 1 };
                io.output[0] = *y as i8 as i32;
            });
            assert!(!matches!(outcome, Accepted), "{outcome:?}");
        }
    }

    /// A proof made under one parameter set is refused under a commitment
    /// to the other, whichever way round, before anything else is looked at.
    #[test]
    fn the_parameter_sets_do_not_stand_in_for_each_other() {
        for (test, draft) in standard_both().into_iter().zip(standard_under_draft()) {
            assert_ne!(test.commitment.config, draft.commitment.config);
            // The blowup differs, so the two commit to different roots.
            assert_ne!(
                test.commitment.preprocessed_root,
                draft.commitment.preprocessed_root
            );
            assert!(matches!(
                verify(&draft.commitment, &draft.io, test.prove_honest()),
                Err(VerifyError::ConfigMismatch)
            ));
            assert!(matches!(
                verify(&test.commitment, &test.io, draft.prove_honest()),
                Err(VerifyError::ConfigMismatch)
            ));
            // Nor does a draft commitment relabelled as the test set, or
            // carrying the test set's numbers, pass as either.
            let mut relabelled = draft.commitment.clone();
            relabelled.parameters = PARAMETERS_INSECURE_TEST.into();
            assert!(verify(&relabelled, &draft.io, draft.prove_honest()).is_err());
            let mut renumbered = draft.commitment.clone();
            renumbered.config = test.commitment.config;
            assert!(verify(&renumbered, &draft.io, draft.prove_honest()).is_err());
            assert!(verify(&renumbered, &test.io, test.prove_honest()).is_err());
        }
    }

    #[test]
    fn commitment_with_a_different_root_is_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let mut commitment = f.commitment.clone();
            commitment.preprocessed_root.0[0] ^= 1;
            assert!(matches!(
                verify(&commitment, &f.io, f.prove_honest()),
                Err(VerifyError::RootMismatch)
            ));
        }
    }

    #[test]
    fn commitment_with_other_table_parameters_is_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            type Edit = fn(&mut TableSpec);
            let edits: [(usize, &str, Edit); 5] = [
                (0, "input height", |t| *t = TableSpec::Input { log_size: 5 }),
                (1, "mac height", |t| {
                    *t = TableSpec::Mac {
                        op: 0,
                        input: 0,
                        log_size: 7,
                    }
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
    }

    #[test]
    fn uninterpretable_commitment_is_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let mut commitment = f.commitment.clone();
            commitment.statement = "partial-m2".into();
            assert!(matches!(
                verify(&commitment, &f.io, f.prove_honest()),
                Err(VerifyError::Commitment(_))
            ));
        }
    }

    #[test]
    fn tampered_claimed_sums_are_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    #[test]
    fn malformed_proofs_are_refused_without_panicking() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    #[test]
    fn witness_of_the_wrong_length_is_an_error_not_a_panic() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    // ---- field elements in canonical form -----------------------------------

    /// The same field element written as `v + P`. Stwo's field type decodes
    /// it without complaint.
    fn alias(v: &mut M31) {
        v.0 += P;
    }

    #[test]
    fn non_canonical_field_elements_are_refused() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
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
    }

    /// The proof-of-work nonce is a 64-bit integer, not a field element, and
    /// may exceed P. The canonical-form check must not trip on it.
    #[test]
    fn a_large_proof_of_work_nonce_is_not_mistaken_for_a_field_element() {
        for f in standard_both() {
            eprintln!("fixture: {:?}", f.modes());
            let mut proof = f.prove_honest();
            proof.stark_proof.0.proof_of_work = u64::MAX;
            let result = verify(&f.commitment, &f.io, proof);
            assert!(
                !matches!(result, Err(VerifyError::NonCanonicalFieldElement)),
                "got {result:?}"
            );
            assert!(result.is_err(), "a wrong nonce must still be rejected");
        }
    }

    #[test]
    fn decompose_and_as_int() {
        let plan = LimbPlan::new(12);
        assert_eq!(decompose(0x0abc, plan), vec![m31(0xbc), m31(0x0a)]);
        assert_eq!(decompose(0, plan), vec![m31(0), m31(0)]);
        // 2^12 does not fit 12 bits but fits two bytes: the limbs hold it, and
        // the scaled lookup of the top limb is what rejects it.
        assert_eq!(decompose(1 << 12, plan), vec![m31(0), m31(16)]);
        // A value two bytes cannot hold, and a negative one, go whole into limb 0.
        assert_eq!(decompose(1 << 16, plan), vec![m31(1 << 16), m31(0)]);
        assert_eq!(decompose(-1, plan), vec![felt(-1), m31(0)]);

        assert_eq!(as_int(felt(-128), 8), Some(-128));
        assert_eq!(as_int(felt(-1), 8), Some(-1));
        assert_eq!(as_int(felt(0), 8), Some(0));
        assert_eq!(as_int(felt(127), 8), Some(127));
        assert_eq!(as_int(felt(128), 8), None);
        assert_eq!(as_int(felt(-129), 8), None);
        assert_eq!(as_int(felt(-32768), 16), Some(-32768));
        assert_eq!(as_int(felt(32767), 16), Some(32767));
        assert_eq!(as_int(felt(32768), 16), None);
    }

    // ---- channel dot ----------------------------------------------------------

    /// Two convolutions of the input, then the channel dot of their outputs:
    /// the attention scores of a small image. Six channels in three groups;
    /// the first tensor has 12 positions and the second 5, so nothing is
    /// square by accident.
    fn scores_with(seed: u64, layout: Option<DotLayout>) -> Fixture {
        let mut rng = Lcg(seed);
        let queries = conv_shape(2, [3, 4], 6, [1, 1], [1, 1], [0, 0]);
        // A 3 x 4 kernel over a padded image: 1 x 5 positions.
        let keys = conv_shape(2, [3, 4], 6, [3, 4], [1, 1], [0, 2]);
        let q = random_conv(&mut rng, "q", ("x", "qs"), queries, 7, identity_table());
        let k = random_conv(&mut rng, "k", ("x", "ks"), keys, 9, identity_table());
        let mut dot = DotOp::new("dot", "qs", "ks", "y", 6, 3, [12, 5], 8, relu_table()).unwrap();
        if let Some(layout) = layout {
            dot.layout = layout;
        }
        let x: Vec<i8> = (0..24).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![q.into(), k.into(), dot.into()];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    /// Three rows to a channel, with spare slots on both sides: 15 for 12
    /// positions and 6 for 5.
    const SPARE_SLOTS: DotLayout = DotLayout {
        a_cols: 5,
        b_cols: 2,
    };

    fn scores() -> Fixture {
        scores_with(5, Some(SPARE_SLOTS))
    }

    fn dot_of(f: &Fixture, k: usize) -> &DotOp {
        match &f.model.ops[k] {
            Op::Dot(dot) => dot,
            other => panic!("{other:?} is not a channel dot"),
        }
    }

    /// The accumulators by their definition, output by output, sharing
    /// nothing with [`DotOp::accumulate`] but the formula.
    fn dot_by_definition(op: &DotOp, a: &[i64], b: &[i64]) -> Vec<i64> {
        let terms = op.channels / op.groups;
        (0..op.groups * op.a_positions * op.b_positions)
            .map(|out| {
                let j = out % op.b_positions;
                let i = out / op.b_positions % op.a_positions;
                let group = out / op.b_positions / op.a_positions;
                let mut sum = 0;
                for k in 0..op.channels {
                    if k / terms == group {
                        sum += a[k * op.a_positions + i] * b[k * op.b_positions + j];
                    }
                }
                sum
            })
            .collect()
    }

    #[test]
    fn honest_channel_dots_verify_across_shapes() {
        let cols = |a_cols, b_cols| Some(DotLayout { a_cols, b_cols });
        for (seed, layout) in [
            (1, None),
            (2, Some(SPARE_SLOTS)),
            (3, cols(1, 1)),
            (4, cols(12, 5)), // one row to a channel
            (5, cols(12, 1)),
            (6, cols(1, 5)),
            (7, cols(7, 3)),
        ] {
            let f = scores_with(seed, layout);
            let dot = dot_of(&f, 2);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{layout:?}: {outcome:?}");
            let by_definition = dot_by_definition(dot, f.witness.tensor(1), f.witness.tensor(2));
            assert_eq!(f.witness.layers[2].acc, by_definition);
            // Each element of each tensor is read once, whatever the layout.
            let rows = real_rows(&f.model.ops[2]).0;
            assert_eq!(rows, 6 * dot_shape(dot).rows_per_group());
            for side in [Side::A, Side::B] {
                let reads = DotReads::new(dot, side);
                let mut read: Vec<usize> = (0..reads.cols)
                    .flat_map(|t| {
                        reads
                            .column(t)
                            .map(|(_, element)| element)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                read.sort_unstable();
                let expected = (0..6 * reads.positions).collect::<Vec<_>>();
                assert_eq!(read, expected, "{side:?}");
            }
        }
        // A tensor with itself, with every number of groups. The model's
        // input is read twice, by the two sides of one operation.
        for (groups, positions, shift) in [(1, 7, 8), (2, 3, 8), (3, 1, 9), (6, 2, 7), (6, 1, 6)] {
            let mut rng = Lcg(groups as u64);
            let x: Vec<i8> = (0..6 * positions).map(|_| rng.int8()).collect();
            let sides = [positions, positions];
            let dot = DotOp::new(
                "d",
                "x",
                "x",
                "y",
                6,
                groups,
                sides,
                shift,
                identity_table(),
            );
            let f = fixture_of(Model::new(vec![dot.unwrap()]).unwrap(), x);
            assert_eq!(f.model.read_counts(0), vec![2; 6 * positions]);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{groups} groups: {outcome:?}");
        }
    }

    /// The largest accumulators a channel dot may have: every element -128,
    /// as many channels as the bound accepts.
    #[test]
    fn a_channel_dot_at_the_accumulator_bound_verifies() {
        let (channels, shift) = (1 << 14, 6);
        let dot = |channels| {
            DotOp::new(
                "d",
                "x",
                "x",
                "y",
                channels,
                1,
                [1, 1],
                shift,
                identity_table(),
            )
        };
        assert_eq!(dot(channels).unwrap().bound.q_bits + shift, 30);
        assert!(dot(2 * channels).is_err());
        let x = vec![-128i8; channels];
        let f = fixture_of(Model::new(vec![dot(channels).unwrap()]).unwrap(), x);
        assert_eq!(f.witness.layers[0].acc, [1 << 28]);
        assert_eq!(f.io.output, [127]);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn a_dot_checks_table_marks_its_channels_and_groups() {
        let f = scores();
        let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
        let at = f
            .commitment
            .tables
            .iter()
            .position(|t| t.dot_shape().is_some())
            .unwrap();
        assert_eq!(
            f.commitment.tables[at],
            TableSpec::DotCheck {
                ops: vec![2],
                log_size: 5,
                a_positions: 12,
                b_positions: 5,
                a_cols: 5,
                b_cols: 2,
            }
        );
        let pre = &prepared.pre.tables[at];
        let marked = |name: &str| -> Vec<usize> {
            let column = pre.col(name);
            assert!(column.iter().all(|&v| v == m31(0) || v == m31(1)));
            (0..column.len()).filter(|&r| column[r] == m31(1)).collect()
        };
        // Six channels of three rows, two channels to a group.
        assert_eq!(marked("start"), [0]);
        assert_eq!(marked("next"), [6, 12]);
        assert_eq!(marked("end"), [17]);
        assert_eq!(marked("last"), [2, 5, 8, 11, 14, 17]);
        let inner: Vec<usize> = (0..18).filter(|r| r % 3 != 0).collect();
        assert_eq!(marked("keep"), inner);
        // The spare slots come first: three of the first side, one of the
        // second.
        assert_eq!(
            marked("a_real0"),
            [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17]
        );
        assert_eq!(marked("a_real3").len(), 18);
        assert_eq!(marked("b_real0"), marked("a_real0"));
        assert_eq!(marked("b_real1").len(), 18);
        assert_eq!(pre.col("a_tensor")[0], m31(bus::tensor(1)));
        assert_eq!(pre.col("b_tensor")[0], m31(bus::tensor(2)));
    }

    /// Accumulators that are not the dot products, with everything after
    /// them right for them and the output that results claimed.
    fn attempt_with_accumulators(f: &Fixture, k: usize, acc: Vec<i64>) -> Outcome {
        assert_eq!(k + 1, f.model.ops.len());
        assert_ne!(acc, f.witness.layers[k].acc, "the claim is the true one");
        let mut witness = f.witness.clone();
        witness.layers[k] = rescaled(&f.model.ops[k], acc);
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output);
        let traces = build_traces(&f.model, &witness).unwrap();
        f.attempt(&io, &traces)
    }

    #[test]
    fn a_false_dot_product_in_any_group_is_rejected() {
        let f = scores();
        let dot = dot_of(&f, 2);
        let honest = &f.witness.layers[2];
        assert_eq!(rescaled(&f.model.ops[2], honest.acc.clone()), *honest);
        for group in 0..3 {
            let j = (group * 60..(group + 1) * 60)
                .find(|&j| (2..100).contains(&honest.q[j]))
                .expect("the fixture has such an output in every group");
            let mut acc = honest.acc.clone();
            acc[j] += 1 << dot.shift;
            let outcome = attempt_with_accumulators(&f, 2, acc);
            assert!(sum_check_rejects(&outcome), "group {group}: {outcome:?}");
        }
    }

    /// Every accumulator is a true dot product of the two tensors, of the
    /// wrong group, or of the wrong pair of positions. Only the powers of the
    /// challenge tell them apart.
    #[test]
    fn dot_products_in_the_wrong_place_are_rejected() {
        let f = scores();
        let honest = &f.witness.layers[2].acc;
        for (what, from) in [("two exchanged", [1, 0, 2]), ("all three moved", [2, 0, 1])] {
            let acc = (0..180)
                .map(|j| honest[from[j / 60] * 60 + j % 60])
                .collect();
            let outcome = attempt_with_accumulators(&f, 2, acc);
            assert!(sum_check_rejects(&outcome), "groups, {what}: {outcome:?}");
        }
        // Two positions of the first tensor exchanged, then two of the second.
        let swapped = |v: usize, n: usize| match v {
            0 => n - 1,
            v if v == n - 1 => 0,
            v => v,
        };
        let rows = (0..180).map(|out| {
            let (g, i, j) = (out / 60, out / 5 % 12, out % 5);
            honest[(g * 12 + swapped(i, 12)) * 5 + j]
        });
        let columns = (0..180).map(|out| {
            let (g, i, j) = (out / 60, out / 5 % 12, out % 5);
            honest[(g * 12 + i) * 5 + swapped(j, 5)]
        });
        for (what, acc) in [("first", rows.collect()), ("second", columns.collect())] {
            let outcome = attempt_with_accumulators(&f, 2, acc);
            assert!(sum_check_rejects(&outcome), "{what} tensor: {outcome:?}");
        }
    }

    /// The table of a channel dot run on other values than its tensors hold:
    /// its cells and its accumulators agree with each other, so the check is
    /// satisfied, and only the reads tie the cells to the tensors. Each side
    /// is replaced in turn.
    #[test]
    fn a_channel_dot_of_other_values_is_rejected() {
        let f = scores();
        let dot = dot_of(&f, 2).clone();
        for side in [Side::A, Side::B] {
            // One element, then all of them.
            for all in [false, true] {
                let mut tensors = [f.witness.tensor(1).to_vec(), f.witness.tensor(2).to_vec()];
                let changed = &mut tensors[side as usize];
                let n = if all { changed.len() } else { 1 };
                for value in &mut changed[..n] {
                    *value += if *value < 0 { 90 } else { -90 };
                }
                let [a, b] = &tensors;
                let mut witness = f.witness.clone();
                witness.layers[2] = rescaled(&f.model.ops[2], dot_by_definition(&dot, a, b));
                let io = witness.public_io();
                assert_ne!(io.output, f.io.output);
                let mut traces = build_traces(&f.model, &witness).unwrap();
                let layer = &mut traces.layers[2];
                let (main, rescale) = (layer.dot_a[0].len(), layer.rescale.acc.len());
                *layer = LayerTrace {
                    activation_mult: layer.activation_mult.clone(),
                    ..dot_trace(&dot, a, b, &witness.layers[2], main, rescale)
                };
                let outcome = f.attempt(&io, &traces);
                assert!(sum_check_rejects(&outcome), "{side:?}, {all}: {outcome:?}");
            }
        }
    }

    /// Which of a layer's two tensors is which is preprocessed. The model
    /// takes the dot of the first with the second; the claim is the dot of
    /// the second with the first, or of one with itself.
    #[test]
    fn a_channel_dot_of_other_tensors_is_rejected() {
        let mut rng = Lcg(12);
        let shape = conv_shape(2, [2, 3], 4, [1, 1], [1, 1], [0, 0]);
        let q = random_conv(&mut rng, "q", ("x", "qs"), shape, 7, identity_table());
        let k = random_conv(&mut rng, "k", ("x", "ks"), shape, 7, identity_table());
        let dot = DotOp::new("dot", "qs", "ks", "y", 4, 2, [6, 6], 8, identity_table()).unwrap();
        let x: Vec<i8> = (0..12).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![q.into(), k.into(), dot.clone().into()];
        let f = fixture_of(Model::new(ops).unwrap(), x);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        for (a, b) in [(2, 1), (1, 1), (2, 2)] {
            let (a, b) = (f.witness.tensor(a), f.witness.tensor(b));
            let mut witness = f.witness.clone();
            witness.layers[2] = rescaled(&f.model.ops[2], dot_by_definition(&dot, a, b));
            let io = witness.public_io();
            assert_ne!(io.output, f.io.output);
            let mut traces = build_traces(&f.model, &witness).unwrap();
            let honest = traces.layers[2].clone();
            let (main, rescale) = (honest.dot_a[0].len(), honest.rescale.acc.len());
            traces.layers[2] = LayerTrace {
                activation_mult: honest.activation_mult,
                ..dot_trace(&dot, a, b, &witness.layers[2], main, rescale)
            };
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
        }
    }

    #[test]
    fn an_altered_running_column_of_a_dot_check_is_refused() {
        // With three rows to a channel and with one: both have the columns.
        for f in [
            scores(),
            scores_with(
                5,
                Some(DotLayout {
                    a_cols: 12,
                    b_cols: 5,
                }),
            ),
        ] {
            let real = real_rows(&f.model.ops[2]).0;
            let len = f.traces.layers[2].dot_a[0].len();
            assert!(len > real, "the table has padding");
            type Column = fn(&mut CheckTrace) -> &mut Vec<SecureField>;
            let columns: [(&str, Column); 3] = [
                ("first side", |c| &mut c.group_weights),
                ("second side", |c| &mut c.group_values),
                ("sum", |c| &mut c.matmul_sum),
            ];
            for (what, column) in columns {
                for row in [0, 1, 2, real - 1, real, len - 1] {
                    let outcome = f.attempt_check(&f.io, &f.traces, |k, _, check| {
                        if k == 2 {
                            column(check)[row] += SecureField::one();
                        }
                    });
                    assert!(matches!(outcome, Refused), "{what}, {row}: {outcome:?}");
                }
            }
        }
    }

    /// A false accumulator, and one running column of the dot check moved by
    /// just what makes the two tables' sums meet. The bus balances, so the
    /// column's own constraint is all that stands in the way.
    #[test]
    fn a_dot_checks_columns_cannot_be_bent_to_a_false_product() {
        let f = scores();
        let mut acc = f.witness.layers[2].acc.clone();
        let j = (0..180)
            .find(|&j| (2..100).contains(&f.witness.layers[2].q[j]))
            .unwrap();
        acc[j] += 1 << dot_of(&f, 2).shift;
        let mut witness = f.witness.clone();
        witness.layers[2] = rescaled(&f.model.ops[2], acc);
        let io = witness.public_io();
        assert_ne!(io.output, f.io.output);
        let traces = build_traces(&f.model, &witness).unwrap();
        for what in ["first side", "second side", "sum"] {
            let mut met = false;
            let outcome = f.attempt_check(&io, &traces, |k, inputs, check| {
                if k != 2 {
                    return;
                }
                let end = inputs.matmul_end;
                let missing = check.rescale_sum[inputs.rescale_end] - check.matmul_sum[end];
                assert!(!missing.is_zero());
                // The last channel's product is added on the last row.
                match what {
                    "first side" => check.group_weights[end] += missing / check.group_values[end],
                    "second side" => check.group_values[end] += missing / check.group_weights[end],
                    _ => {}
                }
                if what != "sum" {
                    let products = inputs.products_of(&check.group_weights, &check.group_values);
                    check.matmul_sum =
                        grouped_matmul_sum_column(&products, &inputs.next, inputs.group_step);
                } else {
                    for value in &mut check.matmul_sum[end..] {
                        *value += missing;
                    }
                }
                met = check.matmul_sum[end] == check.rescale_sum[inputs.rescale_end];
            });
            assert!(met, "{what}: the two sums meet");
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
        }
    }

    #[test]
    fn a_dot_checks_sum_that_mistreats_a_groups_step_is_refused() {
        running_sums_that_mistreat_a_step_are_refused(&scores(), 2, 60);
    }

    /// Where a cell reads nothing, because it is spare or padding, what the
    /// prover writes there is ignored. A cell that reads is tied to its
    /// tensor.
    #[test]
    fn dot_check_cells_that_read_nothing_do_not_count() {
        let f = scores();
        let dot = dot_of(&f, 2).clone();
        for side in [Side::A, Side::B] {
            let reads = DotReads::new(&dot, side);
            let reading: Vec<Vec<usize>> = (0..reads.cols)
                .map(|t| reads.column(t).map(|(row, _)| row).collect())
                .collect();
            let of = |t: &mut Traces| match side {
                Side::A => std::mem::take(&mut t.layers[2].dot_a),
                Side::B => std::mem::take(&mut t.layers[2].dot_b),
            };
            let put = |t: &mut Traces, cells| match side {
                Side::A => t.layers[2].dot_a = cells,
                Side::B => t.layers[2].dot_b = cells,
            };
            let mut ignored = 0;
            let outcome = f.attempt_traces(|t| {
                let mut columns = of(t);
                for (column, reading) in columns.iter_mut().zip(&reading) {
                    for (row, value) in column.iter_mut().enumerate() {
                        if !reading.contains(&row) {
                            *value = m31(77 + row as u32);
                            ignored += 1;
                        }
                    }
                }
                put(t, columns);
            });
            assert!(ignored > 20, "{side:?} has spare and padding cells");
            assert!(matches!(outcome, Accepted), "{side:?}: {outcome:?}");
            for (column, rows) in reading.iter().enumerate() {
                for row in [rows[0], rows[rows.len() - 1]] {
                    let outcome = f.attempt_traces(|t| {
                        let mut columns = of(t);
                        columns[column][row] += m31(1);
                        put(t, columns);
                    });
                    assert!(
                        sum_check_rejects(&outcome),
                        "{side:?}, column {column}, row {row}: {outcome:?}"
                    );
                }
            }
        }
    }

    /// Any one value of a channel dot's witness altered, with nothing else
    /// following.
    #[test]
    fn any_altered_value_of_a_channel_dot_is_not_accepted() {
        let f = scores();
        type Values = fn(&mut LayerWitness) -> &mut Vec<i64>;
        let parts: [(&str, Values); 8] = [
            ("acc", |w| &mut w.acc),
            ("q", |w| &mut w.q),
            ("r", |w| &mut w.r),
            ("b_lo", |w| &mut w.b_lo),
            ("b_hi", |w| &mut w.b_hi),
            ("d", |w| &mut w.d),
            ("pre", |w| &mut w.pre),
            ("y", |w| &mut w.y),
        ];
        for (what, part) in parts {
            for j in [0, 77, 179] {
                let outcome = f.attempt_model_edit(|witness, _| {
                    part(&mut witness.layers[2])[j] += 1;
                });
                assert!(!matches!(outcome, Accepted), "{what}[{j}]");
            }
        }
        // And a claimed output the run does not have.
        let outcome = f.attempt_model_edit(|_, io| io.output[5] ^= 1);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Two channel dots with the same numbers of positions share a table,
    /// whatever their channels and groups, and the rescale table of layers
    /// proved with the check where the shift and width are the same.
    #[test]
    fn channel_dots_of_one_shape_share_a_table() {
        let mut rng = Lcg(31);
        let dot = |name, a, b, y, channels, groups| {
            DotOp::new(name, a, b, y, channels, groups, [6, 6], 8, relu_table()).unwrap()
        };
        let first = dot("first", "x", "x", "s", 4, 2);
        // The scores are a (2, 6, 6) tensor: 6 "channels" of 12 to a
        // convolution would be another reading, so a convolution brings them
        // back to (3, 2, 3).
        let shape = conv_shape(2, [6, 6], 3, [5, 4], [1, 1], [0, 0]);
        let back = random_conv(&mut rng, "back", ("s", "t"), shape, 9, relu_table());
        let second = dot("second", "t", "t", "y", 3, 3);
        let x: Vec<i8> = (0..24).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![first.into(), back.into(), second.clone().into()];
        let f = fixture_of(Model::new(ops).unwrap(), x);
        let shared: Vec<&TableSpec> = f
            .commitment
            .tables
            .iter()
            .filter(|t| t.dot_shape().is_some())
            .collect();
        assert_eq!(
            shared,
            [&TableSpec::DotCheck {
                ops: vec![0, 2],
                log_size: 4,
                a_positions: 6,
                b_positions: 6,
                a_cols: 3,
                b_cols: 3,
            }]
        );
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        let mut acc = f.witness.layers[2].acc.clone();
        let j = (36..108)
            .find(|&j| (2..100).contains(&f.witness.layers[2].q[j]))
            .expect("a later group has such an output");
        acc[j] += 1 << second.shift;
        let outcome = attempt_with_accumulators(&f, 2, acc);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // A false product of the first, with everything after it honest.
        let j = (0..72)
            .find(|&j| (2..100).contains(&f.witness.layers[0].q[j]))
            .unwrap();
        let mut acc = f.witness.layers[0].acc.clone();
        acc[j] += 40 << 8;
        let forged = [rescaled(&f.model.ops[0], acc)];
        let witness = ModelWitness::honest_from(&f.model, &f.x, 1, &forged);
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_commitment_with_another_dot_check_table_is_refused() {
        let f = scores();
        let at = f
            .commitment
            .tables
            .iter()
            .position(|t| t.dot_shape().is_some())
            .unwrap();
        type Edit = fn(&mut TableSpec);
        let edits: [(&str, Edit); 5] = [
            ("positions of the first", |t| {
                if let TableSpec::DotCheck { a_positions, .. } = t {
                    *a_positions += 1
                }
            }),
            ("positions of the second", |t| {
                if let TableSpec::DotCheck { b_positions, .. } = t {
                    *b_positions += 1
                }
            }),
            ("elements of the first to a row", |t| {
                if let TableSpec::DotCheck { a_cols, .. } = t {
                    *a_cols -= 1
                }
            }),
            ("elements of the second to a row", |t| {
                if let TableSpec::DotCheck { b_cols, .. } = t {
                    *b_cols += 1
                }
            }),
            ("height", |t| {
                if let TableSpec::DotCheck { log_size, .. } = t {
                    *log_size += 1
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables[at]);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            let result = verify(&commitment, &f.io, f.prove_honest());
            assert!(result.is_err(), "{what} was accepted");
        }
    }

    // ---- softmax ----------------------------------------------------------------

    /// Weights that fall with distance, but not exponentially. With true
    /// exponentials a maximum that is too large scales every weight of a row
    /// alike, and the average hardly moves. With these it does, so a false
    /// maximum is a false output.
    fn falling_weights() -> Vec<u8> {
        (0..256)
            .map(|d| (255.0 / (1.0 + (d as f64 / 8.0).powi(2))).round() as u8)
            .collect()
    }

    /// Attention as a transformer has it, on a small image: queries, keys
    /// and values by convolutions of the input, the scores by a channel dot,
    /// and the softmax average. Six channels in three groups, 12 queries and
    /// 5 keys.
    fn attention_with(seed: u64, score_cols: Option<usize>) -> Fixture {
        let mut rng = Lcg(seed);
        let queries = conv_shape(2, [3, 4], 6, [1, 1], [1, 1], [0, 0]);
        let keys = conv_shape(2, [3, 4], 6, [3, 4], [1, 1], [0, 2]);
        let q = random_conv(&mut rng, "q", ("x", "qs"), queries, 7, identity_table());
        let k = random_conv(&mut rng, "k", ("x", "ks"), keys, 9, identity_table());
        let v = random_conv(&mut rng, "v", ("x", "vs"), keys, 9, identity_table());
        let dot = DotOp::new("dot", "qs", "ks", "s", 6, 3, [12, 5], 9, identity_table()).unwrap();
        let mut softmax = SoftmaxOp::new(
            "softmax",
            ["s", "vs"],
            "y",
            6,
            3,
            [12, 5],
            falling_weights(),
            identity_table(),
        )
        .unwrap();
        if let Some(cols) = score_cols {
            softmax.score_cols = cols;
        }
        let x: Vec<i8> = (0..24).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![q.into(), k.into(), v.into(), dot.into(), softmax.into()];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    /// The softmax is operation 4, its scores tensor 4 and its values
    /// tensor 3. A row of 5 scores is two table rows of 4 cells, with three
    /// spare.
    fn attention() -> Fixture {
        attention_with(3, None)
    }

    const SOFTMAX: usize = 4;

    fn softmax_of(f: &Fixture, k: usize) -> &SoftmaxOp {
        match &f.model.ops[k] {
            Op::Softmax(softmax) => softmax,
            other => panic!("{other:?} is not a softmax"),
        }
    }

    fn int8s(values: &[i64]) -> Vec<i8> {
        values.iter().map(|&v| v as i8).collect()
    }

    /// A softmax by its definition, output by output, in exact fractions'
    /// terms: the integer nearest to `acc / total`, halves up. It shares
    /// nothing with [`LayerWitness::honest`] but the formula.
    fn softmax_by_definition(op: &SoftmaxOp, scores: &[i64], values: &[i64]) -> Vec<i64> {
        let (keys, per_group) = (op.keys, op.channels / op.groups);
        let mut out = Vec::new();
        for channel in 0..op.channels {
            for query in 0..op.queries {
                let at = (channel / per_group * op.queries + query) * keys;
                let row = &scores[at..at + keys];
                // Over the keys the mask keeps, which is every key without
                // one.
                let kept = |key: &usize| op.keeps(query, *key);
                let largest = (0..keys)
                    .filter(kept)
                    .map(|key| row[key])
                    .fold(i64::MIN, i64::max);
                let (mut acc, mut total) = (0i64, 0i64);
                for (key, score) in row.iter().enumerate().filter(|(key, _)| kept(key)) {
                    let weight = op.weights[(largest - score) as usize] as i64;
                    acc += weight * values[channel * keys + key];
                    total += weight;
                }
                // The y with 2 y total <= 2 acc + total < 2 (y + 1) total.
                let y = (-128..=127)
                    .find(|y| {
                        2 * y * total <= 2 * acc + total && 2 * acc + total < 2 * (y + 1) * total
                    })
                    .expect("an average of int8 values is one");
                out.push(op.table[(y + 128) as usize] as i64);
            }
        }
        out
    }

    // ---- padding ---------------------------------------------------------------

    /// A padded model's padding token, of the vocabulary of [`VOCAB`].
    const PAD: usize = 0;

    /// Weights that are all at least 1, so that a key given no weight where
    /// it takes part cannot pass for one whose distance weighs nothing.
    fn positive_weights() -> Vec<u8> {
        (0..256).map(|d| (255 - d).max(1) as u8).collect()
    }

    /// Attention over a padded text of `tokens` positions: an embedding of
    /// four channels with a padding token, queries, keys and values by 1 x 1
    /// convolutions, the scores by a channel dot in two groups, and a padded
    /// softmax over the keys `mask` keeps. The softmax is operation 5, its
    /// scores tensor 5 and its values tensor 4. The weights do not depend on
    /// `tokens`, so the same seed gives the same model for any length.
    fn padded_model(seed: u64, tokens: usize, mask: Option<Vec<u8>>, padded: bool) -> Model {
        Model::new(padded_ops(seed, tokens, mask, padded)).unwrap()
    }

    /// The operations of [`padded_model`].
    fn padded_ops(seed: u64, tokens: usize, mask: Option<Vec<u8>>, padded: bool) -> Vec<Op> {
        let mut rng = Lcg(seed);
        let rows = embedding_rows(&mut rng, VOCAB, 4);
        let mut embedding =
            EmbeddingOp::new("embed", "ids", "e", [VOCAB, 4], tokens, rows).unwrap();
        if padded {
            embedding = embedding.with_pad(PAD).unwrap();
        }
        let shape = conv_shape(4, [1, tokens], 4, [1, 1], [1, 1], [0, 0]);
        let q = random_conv(&mut rng, "q", ("e", "qs"), shape, 7, identity_table());
        let k = random_conv(&mut rng, "k", ("e", "ks"), shape, 7, identity_table());
        let v = random_conv(&mut rng, "v", ("e", "vs"), shape, 7, identity_table());
        let dot = DotOp::new(
            "dot",
            "qs",
            "ks",
            "s",
            4,
            2,
            [tokens, tokens],
            6,
            identity_table(),
        )
        .unwrap();
        let mut softmax = SoftmaxOp::new(
            "softmax",
            ["s", "vs"],
            "y",
            4,
            2,
            [tokens, tokens],
            positive_weights(),
            identity_table(),
        )
        .unwrap();
        if let Some(mask) = mask {
            softmax = softmax.with_mask(mask).unwrap();
        }
        if padded {
            softmax = softmax.with_padding().unwrap();
        }
        vec![
            embedding.into(),
            q.into(),
            k.into(),
            v.into(),
            dot.into(),
            softmax.into(),
        ]
    }

    #[test]
    fn a_part_of_a_padded_text_is_given_a_length_inside_its_positions() {
        // The attention without its embedding: a segment of a chain, given
        // the text's length.
        let ops = padded_ops(26, TEXT, None, true)[1..].to_vec();
        let model = Model::part_of_text(ops.clone(), INT8_BITS).unwrap();
        assert_eq!(model.text_tokens(), Some(TEXT));
        assert!(Model::reading(ops, INT8_BITS).is_err());
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        assert_eq!(commitment.public_input.tokens, Some(TEXT));
        let mut rng = Lcg(5);
        let x: Vec<i64> = (0..4 * TEXT).map(|_| rng.int8() as i64).collect();
        let f = |length| ModelWitness::honest_from_text(&model, x.clone(), 0, &[], Some(length));
        let prover = |witness: &ModelWitness, length, io: &PublicIo| {
            let traces = build_traces_at(&model, witness, 1, Some(length)).unwrap();
            let proof = prove(&model, commitment.config, io, &traces).unwrap();
            verify(&commitment, io, proof)
        };
        let honest = f(3);
        assert!(prover(&honest, 3, &honest.public_io()).is_ok());
        assert!(build_traces(
            &model,
            &ModelWitness {
                length: None,
                ..honest.clone()
            }
        )
        .is_err());
        // Every bit 1, as for the whole text, claimed as a text longer than
        // it: the verifier refuses the length before the bits.
        let whole = f(TEXT);
        for length in [TEXT + 1, 0] {
            let io = PublicIo {
                length: Some(length),
                ..whole.public_io()
            };
            let result = prover(&whole, TEXT, &io);
            assert!(
                matches!(result, Err(VerifyError::PublicValueRange)),
                "{result:?}"
            );
        }
        // A part that reads the ids, or has no padded softmax, is not one.
        assert!(Model::part_of_text(padded_ops(26, TEXT, None, true), INT8_BITS).is_err());
        let plain = padded_ops(26, TEXT, None, false)[1..].to_vec();
        assert!(Model::part_of_text(plain, INT8_BITS).is_err());
    }

    #[test]
    fn setup_refuses_a_padded_model_that_mixes_positions_otherwise() {
        let ops = || padded_ops(26, TEXT, None, true);
        assert!(Model::new(ops()).is_ok());
        let refused = |ops: Vec<Op>, what: &str| {
            let result = Model::new(ops);
            assert!(result.is_err(), "{what} was accepted");
        };
        let mut o = ops();
        if let Op::Softmax(softmax) = &mut o[PADDED_SOFTMAX] {
            softmax.padded = false;
        }
        refused(o, "a softmax that is not padded");
        let mut o = ops();
        if let Op::Embedding(embedding) = &mut o[0] {
            embedding.pad = None;
        }
        refused(o, "a padded softmax without a padding token");
        let mut o = ops();
        let wider = conv_shape(4, [1, TEXT], 4, [1, 3], [1, 1], [0, 1]);
        o[1] = random_conv(&mut Lcg(3), "q", ("e", "qs"), wider, 7, identity_table()).into();
        refused(o, "a convolution three positions wide");
        let mut o = ops();
        let window = conv_shape(4, [1, TEXT], 4, [1, 3], [1, 1], [0, 1]);
        o.push(
            MaxPoolOp::new("pool", "y", "p", window, identity_table())
                .unwrap()
                .into(),
        );
        refused(o, "a pooling");
        let mut o = ops();
        let mut dense = LinearOp::dense(
            "fc",
            4 * TEXT,
            2,
            9,
            vec![1; 8 * TEXT],
            vec![0; 2],
            identity_table(),
        )
        .unwrap();
        (dense.input, dense.output) = ("y".into(), "z".into());
        o.push(dense.into());
        refused(o, "a dense layer");
        // A part that moves positions is refused. A join of whole tensors
        // keeps each element at a copy of its position, which is all the
        // prover needs; the Python refuses a join along the positions too.
        let mut o = ops();
        let take = CopyOp::take("part", "y", [4, TEXT], "p", Axis::Positions, 1..TEXT);
        o.push(take.unwrap().into());
        refused(o, "a part that moves the positions");
        let both = [("y", 4, TEXT), ("y", 4, TEXT)];
        for axis in [Axis::Channels, Axis::Positions] {
            let mut o = ops();
            o.push(CopyOp::concat("join", &both, "j", axis).unwrap().into());
            assert!(
                Model::new(o).is_ok(),
                "a join along {axis:?} keeps each position"
            );
        }
        let mut o = ops();
        o.truncate(PADDED_SOFTMAX);
        o.remove(3);
        refused(o, "a channel dot's scores read by no softmax");
        // A mask that leaves out a query's own key cannot be padded.
        let others: Vec<u8> = (0..TEXT * TEXT)
            .map(|at| (at % TEXT != at / TEXT) as u8)
            .collect();
        let Op::Softmax(softmax) = &ops()[PADDED_SOFTMAX] else {
            unreachable!()
        };
        let mut plain = softmax.clone();
        plain.padded = false;
        assert!(plain.with_mask(others).unwrap().with_padding().is_err());
    }

    const TEXT: usize = 6;
    const PADDED_SOFTMAX: usize = 5;

    /// The first `length` of `TEXT` ids, then the padding token.
    fn padded_ids(seed: u64, length: usize) -> Vec<i64> {
        let mut rng = Lcg(seed);
        (0..TEXT)
            .map(|p| match p < length {
                true => 1 + (rng.next() % (VOCAB as u64 - 1)) as i64,
                false => PAD as i64,
            })
            .collect()
    }

    /// Keys at most two away from each query, of `tokens`.
    fn window(tokens: usize) -> Vec<u8> {
        (0..tokens)
            .flat_map(|q| (0..tokens).map(move |k| (q.abs_diff(k) <= 2) as u8))
            .collect()
    }

    fn padded_attention(length: usize, mask: Option<Vec<u8>>) -> Fixture {
        fixture_of_ids(
            padded_model(26, TEXT, mask, true),
            padded_ids(length as u64, length),
        )
    }

    /// The witness of the same ids with the padded softmax's rule for a text
    /// of `length`, and what follows it, as a prover who claims another
    /// length would have it.
    fn witness_for_length(f: &Fixture, length: usize) -> ModelWitness {
        let inputs: Vec<&[i64]> = f
            .model
            .inputs(PADDED_SOFTMAX)
            .iter()
            .map(|&t| f.witness.tensor(t))
            .collect();
        let mut layers = f.witness.layers[..PADDED_SOFTMAX].to_vec();
        layers.push(LayerWitness::honest_in(
            &f.model.ops[PADDED_SOFTMAX],
            &inputs,
            Some(length),
        ));
        ModelWitness::honest_from_input(&f.model, f.witness.x.clone(), layers.len(), &layers)
    }

    #[test]
    fn honest_padded_softmaxes_verify_and_give_the_text_alone() {
        for mask in [None, Some(window(TEXT))] {
            for length in 1..=TEXT {
                let f = padded_attention(length, mask.clone());
                assert_eq!(f.commitment.public_input.pad, Some(PAD));
                assert!(
                    f.commitment.tables[1].is_length(),
                    "{:?}",
                    f.commitment.tables
                );
                let outcome = f.attempt(&f.io, &f.traces);
                assert!(matches!(outcome, Accepted), "{length}: {outcome:?}");
                // The text's positions are what the model gives for the text
                // alone, as a model of `length` tokens that is not padded.
                let alone_mask = mask.as_ref().map(|_| window(length));
                let alone = padded_model(26, length, alone_mask, false);
                let ids = &f.witness.x[..length];
                let want = ModelWitness::honest_ids(&alone, ids);
                let (got, want) = (f.witness.tensor(6), want.tensor(6));
                for channel in 0..4 {
                    assert_eq!(
                        got[channel * TEXT..][..length],
                        want[channel * length..][..length],
                        "{length}, channel {channel}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_padded_softmax_differs_from_one_over_every_key() {
        // The padding matters: the softmax over every key gives another
        // output for a short text.
        let f = padded_attention(2, None);
        let every = witness_for_length(&f, TEXT);
        assert_ne!(
            every.layers[PADDED_SOFTMAX].y,
            f.witness.layers[PADDED_SOFTMAX].y
        );
    }

    #[test]
    fn a_key_past_the_text_given_a_weight_is_refused() {
        let f = padded_attention(3, None);
        // Every key weighed, as a softmax over the whole text would: the
        // cells past the text are off and must weigh 0.
        let witness = witness_for_length(&f, TEXT);
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn a_key_of_the_text_given_no_weight_is_rejected() {
        let f = padded_attention(4, None);
        // Key 3 left out, as a text of three tokens would: the cells of key
        // 3 are on, and look up a weight of 0, which no distance has.
        let witness = witness_for_length(&f, 3);
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
    }

    /// Traces of `witness` whose cells take part as a text of `claimed`
    /// tokens' would, while each key's bit, and the length table's, stay
    /// those of the ids: a prover who sets `on` as it likes.
    fn traces_with_cells_of(f: &Fixture, witness: &ModelWitness, claimed: usize) -> Traces {
        let mut traces = build_traces_at(&f.model, witness, 1, Some(claimed)).unwrap();
        traces.length_bits = f.traces.length_bits.clone();
        traces.layers[PADDED_SOFTMAX].softmax.live =
            f.traces.layers[PADDED_SOFTMAX].softmax.live.clone();
        traces
    }

    #[test]
    fn cells_that_take_part_against_their_keys_bits_are_refused() {
        // Every key weighed, with every cell on: the keys past the text are
        // on though their bits are 0.
        let f = padded_attention(3, None);
        let witness = witness_for_length(&f, TEXT);
        let traces = traces_with_cells_of(&f, &witness, TEXT);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // Key 3 of a text of four left out, its cells off though its bit
        // is 1.
        let f = padded_attention(4, None);
        let witness = witness_for_length(&f, 3);
        let traces = traces_with_cells_of(&f, &witness, 3);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    #[test]
    fn a_largest_score_past_the_text_is_refused() {
        // The largest score of every key the mask keeps, a padded one where it
        // is larger than the text's, with the text's keys weighed from it.
        let mut tried = 0;
        for length in 1..TEXT {
            let f = padded_attention(length, None);
            let Op::Softmax(op) = &f.model.ops[PADDED_SOFTMAX] else {
                unreachable!()
            };
            let (scores, values) = (f.witness.tensor(5), f.witness.tensor(4));
            let (max, arg): (Vec<i64>, Vec<i64>) = scores
                .chunks_exact(op.keys)
                .map(|row| {
                    let max = *row.iter().max().unwrap();
                    (max, row.iter().position(|&s| s == max).unwrap() as i64)
                })
                .unzip();
            if max == f.witness.layers[PADDED_SOFTMAX].max {
                continue;
            }
            let weight: Vec<i64> = scores
                .iter()
                .enumerate()
                .map(|(at, &s)| match op.takes_score(at, Some(length)) {
                    true => op.weights[(max[at / op.keys] - s) as usize] as i64,
                    false => 0,
                })
                .collect();
            let values: Vec<i8> = values.iter().map(|&v| v as i8).collect();
            let cheat = LayerWitness::from_softmax_weights(op, &values, max, arg, weight);
            let mut layers = f.witness.layers[..PADDED_SOFTMAX].to_vec();
            layers.push(cheat);
            let witness = ModelWitness::honest_from_input(
                &f.model,
                f.witness.x.clone(),
                layers.len(),
                &layers,
            );
            let traces = build_traces(&f.model, &witness).unwrap();
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(matches!(outcome, Refused), "{length}: {outcome:?}");
            tried += 1;
        }
        assert!(tried > 0);
    }

    #[test]
    fn a_commitment_has_the_length_table_and_padded_softmaxes_together() {
        let f = padded_attention(3, None);
        assert!(f.commitment.validate().is_ok());
        let at = f
            .commitment
            .tables
            .iter()
            .position(TableSpec::is_padded)
            .unwrap();
        type Edit = fn(&mut Commitment, usize);
        let edits: [(&str, Edit); 3] = [
            ("no padding token", |c, _| c.public_input.pad = None),
            ("no length table", |c, _| drop(c.tables.remove(1))),
            ("a softmax table not padded", |c, at| {
                if let TableSpec::Softmax { padded, .. } = &mut c.tables[at] {
                    *padded = false;
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment, at);
            let error = commitment.validate().unwrap_err();
            assert!(error.contains("length table"), "{what}: {error}");
        }
    }

    #[test]
    fn a_query_past_the_text_without_its_own_key_is_rejected() {
        let f = padded_attention(2, None);
        // The text's keys alone, for every query, by a softmax that is not
        // padded and whose mask keeps keys 0 and 1.
        let Op::Softmax(padded) = &f.model.ops[PADDED_SOFTMAX] else {
            unreachable!()
        };
        let mut plain = padded.clone();
        plain.padded = false;
        let plain = plain
            .with_mask((0..TEXT * TEXT).map(|at| (at % TEXT < 2) as u8).collect())
            .unwrap();
        let inputs: Vec<&[i64]> = f
            .model
            .inputs(PADDED_SOFTMAX)
            .iter()
            .map(|&t| f.witness.tensor(t))
            .collect();
        let mut layers = f.witness.layers[..PADDED_SOFTMAX].to_vec();
        layers.push(LayerWitness::honest(&plain.into(), &inputs));
        let witness =
            ModelWitness::honest_from_input(&f.model, f.witness.x.clone(), layers.len(), &layers);
        assert_ne!(
            witness.layers[PADDED_SOFTMAX].y,
            f.witness.layers[PADDED_SOFTMAX].y
        );
        let traces = build_traces(&f.model, &witness).unwrap();
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn a_proof_of_another_length_is_rejected() {
        // Every column of a text of 4, the length table's bits included, for
        // ids that say 3: the verifier's bits are of 3.
        let f = padded_attention(3, None);
        let witness = witness_for_length(&f, 4);
        let traces = build_traces_at(&f.model, &witness, 1, Some(4)).unwrap();
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // The same with the length table's bits the verifier's: then the
        // cells' bits are not the length table's.
        let mut honest_bits = traces.clone();
        honest_bits.length_bits = f.traces.length_bits.clone();
        let outcome = f.attempt(&witness.public_io(), &honest_bits);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // And the honest columns with one bit of the length table changed.
        let mut flipped = f.traces.clone();
        flipped.length_bits[3] = m31(1);
        let outcome = f.attempt(&f.io, &flipped);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn ids_that_are_not_a_padded_text_are_refused() {
        let f = padded_attention(3, None);
        let proof = f.prove_honest();
        for ids in [
            // The padding token first: no text.
            vec![0, 0, 0, 0, 0, 0],
            // A token after the padding.
            vec![5, 6, 0, 7, 0, 0],
            // Another length: the proof is of 3.
            vec![5, 6, 7, 8, 0, 0],
        ] {
            let mut io = f.io.clone();
            io.input = ids.clone();
            let result = verify(&f.commitment, &io, proof.clone());
            assert!(result.is_err(), "{ids:?}");
            if ids[0] == 0 || ids[3] == 7 {
                assert!(
                    matches!(result, Err(VerifyError::PublicValueRange)),
                    "{result:?}"
                );
            }
            let witness = ModelWitness::honest_ids(&f.model, &f.witness.x);
            let mut witness = witness.clone();
            witness.x = ids.iter().map(|&v| v as i64).collect();
            if ids[0] == 0 || ids[3] == 7 {
                assert!(build_traces(&f.model, &witness).is_err(), "{ids:?}");
            }
        }
    }

    #[test]
    fn a_padded_commitment_edited_is_refused() {
        let f = padded_attention(3, Some(window(TEXT)));
        let softmax_table = f
            .commitment
            .tables
            .iter()
            .position(TableSpec::is_padded)
            .unwrap();
        type Edit = fn(&mut Commitment, usize);
        let edits: [(&str, Edit); 5] = [
            ("no padding token", |c, _| c.public_input.pad = None),
            ("another padding token", |c, _| c.public_input.pad = Some(5)),
            ("no length table", |c, _| drop(c.tables.remove(1))),
            ("a softmax table not padded", |c, at| {
                if let TableSpec::Softmax { padded, .. } = &mut c.tables[at] {
                    *padded = false;
                }
            }),
            ("a length table too short", |c, _| {
                c.tables[1] = TableSpec::Length { log_size: 2 };
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment, softmax_table);
            assert_ne!(commitment, f.commitment, "{what}");
            let result = verify(&commitment, &f.io, f.prove_honest());
            assert!(result.is_err(), "{what} was accepted");
        }
        // A whole text, of no padding token, says the same length whatever
        // the padding token is: the proof is still of its commitment's.
        let full = fixture_of_ids(padded_model(26, TEXT, None, true), padded_ids(4, TEXT));
        let mut other = full.commitment.clone();
        other.public_input.pad = Some(VOCAB - 1);
        assert!(!full.io.input.contains(&(VOCAB as i32 - 1)));
        assert!(verify(&other, &full.io, full.prove_honest()).is_err());
        // A model that is not padded, given a padding token, is refused too.
        let plain = fixture_of_ids(padded_model(26, TEXT, None, false), padded_ids(9, TEXT));
        let mut commitment = plain.commitment.clone();
        commitment.public_input.pad = Some(PAD);
        let result = verify(&commitment, &plain.io, plain.prove_honest());
        assert!(result.is_err(), "{result:?}");
    }

    #[test]
    fn a_padded_softmax_table_holds_the_padded_columns() {
        let f = padded_attention(2, Some(window(TEXT)));
        let table = f.commitment.tables.iter().find(|t| t.is_padded()).unwrap();
        let names = table.preprocessed_names();
        assert!(names.contains(&"key".to_string()) && names.contains(&"own0".to_string()));
        // Each position's bit is read once for each cell whose key it is.
        let reads = f.model.length_reads();
        let Op::Softmax(softmax) = &f.model.ops[PADDED_SOFTMAX] else {
            unreachable!()
        };
        for (key, &count) in reads.iter().enumerate() {
            let kept = (0..TEXT).filter(|&q| softmax.keeps(q, key)).count();
            assert_eq!(count as usize, 2 * kept);
        }
    }

    // ---- masked softmax --------------------------------------------------------

    /// Which keys each of the attention's 12 queries takes, of its 5: all but
    /// those where `query + key` is a multiple of 3, and always key
    /// `query % 5`.
    fn a_mask() -> Vec<u8> {
        (0..12)
            .flat_map(|q| (0..5).map(move |k| ((q + k) % 3 != 0 || k == q % 5) as u8))
            .collect()
    }

    /// [`attention_with`] over the keys `mask` keeps.
    fn masked_attention_with(seed: u64, score_cols: Option<usize>, mask: Vec<u8>) -> Fixture {
        let plain = attention_with(seed, score_cols);
        let mut ops = plain.model.ops.clone();
        ops[SOFTMAX] = softmax_of(&plain, SOFTMAX)
            .clone()
            .with_mask(mask)
            .unwrap()
            .into();
        fixture_of(Model::new(ops).unwrap(), plain.x.clone())
    }

    fn masked_attention() -> Fixture {
        masked_attention_with(3, None, a_mask())
    }

    #[test]
    fn honest_masked_softmaxes_verify() {
        let mask = a_mask();
        assert!(mask.contains(&0) && mask.contains(&1));
        for (seed, cols) in [
            (1, None),
            (2, Some(1)),
            (3, Some(5)),
            (4, Some(2)),
            (5, Some(3)),
        ] {
            let f = masked_attention_with(seed, cols, mask.clone());
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{cols:?}: {outcome:?}");
            let op = softmax_of(&f, SOFTMAX);
            let by_definition = softmax_by_definition(op, f.witness.tensor(4), f.witness.tensor(3));
            assert_eq!(f.witness.layers[SOFTMAX].y, by_definition);
            // The mask matters: without it the output is another.
            let plain = attention_with(seed, cols);
            assert_ne!(plain.witness.layers[SOFTMAX].y, by_definition, "{cols:?}");
            // A dropped score is not read and has no weight.
            for (at, &count) in f.model.read_counts(4).iter().enumerate() {
                assert_eq!(count, op.keeps_score(at) as u32);
                if !op.keeps_score(at) {
                    assert_eq!(f.witness.layers[SOFTMAX].weight[at], 0);
                }
            }
        }
        // One key for each query: the output is that key's value.
        let one: Vec<u8> = (0..12)
            .flat_map(|q| (0..5).map(move |k| (k == q % 5) as u8))
            .collect();
        let f = masked_attention_with(3, None, one);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        let values = f.witness.tensor(3);
        let want: Vec<i64> = (0..6 * 12)
            .map(|out| values[out / 12 * 5 + out % 12 % 5])
            .collect();
        assert_eq!(f.witness.layers[SOFTMAX].y, want);
    }

    /// A query whose largest score is at a key its mask drops: that score
    /// claimed as the largest, the kept keys weighted from it, and the
    /// output that follows.
    #[test]
    fn a_largest_score_from_a_dropped_key_is_refused() {
        let f = masked_attention();
        let op = softmax_of(&f, SOFTMAX);
        let scores = f.witness.tensor(4);
        let honest = &f.witness.layers[SOFTMAX];
        let claim = |run: usize, key: usize, arg: usize| {
            let max = scores[run * op.keys + key];
            let mut weight = honest.weight.clone();
            for at in run * op.keys..(run + 1) * op.keys {
                weight[at] = match op.keeps_score(at) {
                    true => op.weights[(max - scores[at]) as usize] as i64,
                    false => 0,
                };
            }
            let (mut maxes, mut args) = (honest.max.clone(), honest.arg.clone());
            (maxes[run], args[run]) = (max, arg as i64);
            with_weights(&f, maxes, args, weight)
        };
        let (run, key) = (0..op.runs())
            .flat_map(|run| (0..op.keys).map(move |key| (run, key)))
            .find(|&(run, key)| {
                let gap = scores[run * op.keys + key] - honest.max[run];
                !op.keeps(run % op.queries, key)
                    && (1..40).contains(&gap)
                    && claim(run, key, key).layers[SOFTMAX].y != honest.y
            })
            .expect("a dropped key above every kept one, which moves the output");
        // The dropped key selected: it is not counted, so nothing is.
        let witness = claim(run, key, key);
        assert!(matches!(attempt_witness(&f, &witness), Refused));
        // A kept key selected: it is not the claimed largest.
        for kept in (0..op.keys).filter(|&j| op.keeps(run % op.queries, j)) {
            let witness = claim(run, key, kept);
            let outcome = attempt_witness(&f, &witness);
            assert!(matches!(outcome, Refused), "{kept}: {outcome:?}");
        }
    }

    /// Weights the mask does not allow: one on a dropped key, and the
    /// softmax over every key, each with the output that follows.
    #[test]
    fn a_softmax_over_dropped_keys_is_not_accepted() {
        let f = masked_attention();
        let op = softmax_of(&f, SOFTMAX);
        let scores = f.witness.tensor(4);
        let honest = &f.witness.layers[SOFTMAX];
        let mut tried = 0;
        for at in (0..scores.len()).filter(|&at| !op.keeps_score(at)) {
            let Ok(distance) = usize::try_from(honest.max[at / op.keys] - scores[at]) else {
                continue;
            };
            let mut weight = honest.weight.clone();
            weight[at] = op.weights[distance] as i64;
            let witness = with_weights(&f, honest.max.clone(), honest.arg.clone(), weight);
            if witness.layers[SOFTMAX].y == honest.y {
                continue;
            }
            let outcome = attempt_witness(&f, &witness);
            assert!(sum_check_rejects(&outcome), "{at}: {outcome:?}");
            tried += 1;
            if tried == 3 {
                break;
            }
        }
        assert_eq!(tried, 3);
        // The softmax without its mask, on the same tensors: every key
        // weighted and totalled.
        let plain = attention();
        assert_eq!(plain.x, f.x);
        let mut witness = f.witness.clone();
        witness.layers[SOFTMAX] = plain.witness.layers[SOFTMAX].clone();
        assert_ne!(witness.public_io().output, f.io.output);
        let outcome = attempt_witness(&f, &witness);
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
        // And the masked softmax claimed for the model without a mask.
        let mut witness = plain.witness.clone();
        witness.layers[SOFTMAX] = f.witness.layers[SOFTMAX].clone();
        let outcome = attempt_witness(&plain, &witness);
        assert!(!matches!(outcome, Accepted), "{outcome:?}");
    }

    #[test]
    fn a_mask_is_checked() {
        let op = || {
            let table = identity_table();
            SoftmaxOp::new("s", ["x", "x"], "y", 1, 1, [2, 3], falling_weights(), table).unwrap()
        };
        let ok = op().with_mask(vec![1, 0, 0, 0, 1, 1]).unwrap();
        assert_eq!(
            (0..6).map(|at| ok.keeps_score(at)).collect::<Vec<_>>(),
            [true, false, false, false, true, true]
        );
        assert!(op().keeps(1, 2));
        // A query with no key, a mask of another size, and an entry that is
        // not 0 or 1.
        assert!(op().with_mask(vec![1, 0, 0, 0, 0, 0]).is_err());
        assert!(op().with_mask(vec![0, 0, 0, 1, 1, 1]).is_err());
        assert!(op().with_mask(vec![1, 0, 0, 0, 1]).is_err());
        assert!(op().with_mask(vec![1, 0, 0, 0, 1, 1, 1]).is_err());
        assert!(op().with_mask(vec![1, 0, 0, 0, 2, 1]).is_err());
    }

    /// The mask is in the preprocessed columns: another mask, or none, has
    /// the same table list and another root, and a proof under one is not a
    /// proof under the other.
    #[test]
    fn another_mask_is_another_model() {
        let f = masked_attention();
        let mut mask = a_mask();
        let dropped = mask.iter().position(|&m| m == 0).unwrap();
        mask[dropped] = 1;
        for other in [attention(), masked_attention_with(3, None, mask)] {
            assert_eq!(other.commitment.tables, f.commitment.tables);
            assert_ne!(
                other.commitment.preprocessed_root,
                f.commitment.preprocessed_root
            );
            assert!(verify(&f.commitment, &other.io, other.prove_honest()).is_err());
            assert!(verify(&other.commitment, &f.io, f.prove_honest()).is_err());
        }
    }

    /// The witness with the softmax's largest scores, selections and weights
    /// as given, and the totals, sums, quotients and output that follow.
    fn with_weights(f: &Fixture, max: Vec<i64>, arg: Vec<i64>, weight: Vec<i64>) -> ModelWitness {
        let mut witness = f.witness.clone();
        let values = int8s(f.witness.tensor(3));
        witness.layers[SOFTMAX] =
            LayerWitness::from_softmax_weights(softmax_of(f, SOFTMAX), &values, max, arg, weight);
        witness
    }

    fn attempt_witness(f: &Fixture, witness: &ModelWitness) -> Outcome {
        let traces = build_traces(&f.model, witness).unwrap();
        f.attempt(&witness.public_io(), &traces)
    }

    #[test]
    fn honest_softmaxes_verify_across_shapes() {
        for (seed, cols) in [
            (1, None),
            (2, Some(1)),
            (3, Some(5)),
            (4, Some(2)),
            (5, Some(3)),
        ] {
            let f = attention_with(seed, cols);
            let op = softmax_of(&f, SOFTMAX);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{cols:?}: {outcome:?}");
            let by_definition = softmax_by_definition(op, f.witness.tensor(4), f.witness.tensor(3));
            assert_eq!(f.witness.layers[SOFTMAX].y, by_definition);
            let distinct: std::collections::BTreeSet<_> = by_definition.iter().collect();
            assert!(distinct.len() > 10, "the output is not a constant");
        }
        // One tensor as both scores and values, with rows of every length
        // around a table row's, of one score, and long enough that the
        // remainder needs a third limb. (groups, channels, queries, keys)
        for (groups, channels, queries, keys) in [
            (1, 1, 1, 1),
            (2, 4, 2, 3),
            (1, 2, 2, 4),
            (3, 3, 1, 6),
            (1, 2, 2, 128),
            (1, 2, 2, 129),
            (2, 2, 1, 300),
        ] {
            let mut rng = Lcg(keys as u64);
            let x: Vec<i8> = (0..channels * keys).map(|_| rng.int8()).collect();
            let op = SoftmaxOp::new(
                "softmax",
                ["x", "x"],
                "y",
                channels,
                groups,
                [queries, keys],
                falling_weights(),
                relu_table(),
            )
            .unwrap();
            let limbs = softmax_limbs(keys);
            assert_eq!(limbs, if keys <= 128 { 2 } else { 3 });
            let f = fixture_of(Model::new(vec![op]).unwrap(), x);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{keys} keys: {outcome:?}");
            let x = f.witness.tensor(0);
            let by_definition = softmax_by_definition(softmax_of(&f, 0), x, x);
            assert_eq!(f.witness.layers[0].y, by_definition);
        }
    }

    /// The most scores in a row, all with the largest weight and the values
    /// at their largest size: the division's two sides at their greatest.
    #[test]
    fn a_softmax_at_the_limit_verifies() {
        let keys = crate::model::MAX_SOFTMAX_KEYS;
        let op = |keys| {
            let table = identity_table();
            SoftmaxOp::new("s", ["x", "x"], "y", 1, 1, [1, keys], vec![255; 256], table)
        };
        assert!(op(keys + 1).is_err());
        for value in [-128i8, 127] {
            let f = fixture_of(
                Model::new(vec![op(keys).unwrap()]).unwrap(),
                vec![value; keys],
            );
            assert_eq!(f.witness.layers[0].total, [255 * keys as i64]);
            assert_eq!(f.io.output, [i32::from(value)]);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{value}: {outcome:?}");
            // The neighbouring answer, with the remainder it would need.
            let outcome = f.attempt_model_edit(|witness, io| {
                let step = if value == 127 { -1 } else { 1 };
                let layer = &mut witness.layers[0];
                layer.pre[0] += step;
                layer.y[0] += step;
                layer.r[0] -= step * 2 * layer.total[0];
                io.output[0] = layer.y[0] as i8 as i32;
            });
            assert!(sum_check_rejects(&outcome), "{value}: {outcome:?}");
        }
    }

    /// A row of scores whose largest is below 127, with a second largest
    /// below it, and where raising or lowering the maximum changes the
    /// output.
    fn movable_run(f: &Fixture) -> usize {
        let op = softmax_of(f, SOFTMAX);
        let layer = &f.witness.layers[SOFTMAX];
        (0..op.runs())
            .find(|&run| {
                let row = &f.witness.tensor(4)[run * op.keys..(run + 1) * op.keys];
                let mut sorted = row.to_vec();
                sorted.sort_unstable();
                let gap = sorted[op.keys - 1] - sorted[op.keys - 2];
                layer.max[run] < 100 && (1..40).contains(&gap)
            })
            .expect("the fixture has such a row")
    }

    /// The weights of a row of scores for a claimed largest score, with the
    /// weight 0 where the distance has none.
    fn weights_for(op: &SoftmaxOp, row: &[i64], max: i64) -> Vec<i64> {
        row.iter()
            .map(|&s| usize::try_from(max - s).map_or(0, |d| op.weights[d] as i64))
            .collect()
    }

    fn claim_max(f: &Fixture, run: usize, max: i64, arg: usize) -> ModelWitness {
        let op = softmax_of(f, SOFTMAX);
        let honest = &f.witness.layers[SOFTMAX];
        let own = run * op.keys..(run + 1) * op.keys;
        let (mut maxes, mut args) = (honest.max.clone(), honest.arg.clone());
        let mut weight = honest.weight.clone();
        let claimed = weights_for(op, &f.witness.tensor(4)[own.clone()], max);
        weight[own].copy_from_slice(&claimed);
        (maxes[run], args[run]) = (max, arg as i64);
        with_weights(f, maxes, args, weight)
    }

    /// A maximum above every score: the weights are the table's entries for
    /// the larger distances, and everything after is honest. Only the
    /// selection says the maximum is one of the scores.
    #[test]
    fn a_largest_score_that_is_no_score_is_refused() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX);
        let run = movable_run(&f);
        let honest = &f.witness.layers[SOFTMAX];
        let same = claim_max(&f, run, honest.max[run], honest.arg[run] as usize);
        assert_eq!(same, f.witness, "the helper is the spec");
        let max = honest.max[run] + 20;
        for arg in 0..op.keys {
            let witness = claim_max(&f, run, max, arg);
            assert_ne!(witness.public_io(), f.io);
            let outcome = attempt_witness(&f, &witness);
            assert!(matches!(outcome, Refused), "key {arg}: {outcome:?}");
        }
        // The same with nothing selected, and the running count right for
        // that, or claiming one all the same.
        let witness = claim_max(&f, run, max, 0);
        let rows = op.keys.div_ceil(op.score_cols);
        for claimed in [false, true] {
            let mut traces = build_traces(&f.model, &witness).unwrap();
            let softmax = &mut traces.layers[SOFTMAX].softmax;
            for row in run * rows..(run + 1) * rows {
                for selector in &mut softmax.selector {
                    selector[row] = m31(0);
                }
                softmax.count[row] = m31(claimed as u32);
            }
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(matches!(outcome, Refused), "{claimed}: {outcome:?}");
        }
    }

    /// A maximum that is a score, but not the largest. The selection holds;
    /// the larger score's distance is negative and has no weight.
    #[test]
    fn a_largest_score_below_another_is_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX);
        let run = movable_run(&f);
        let row = &f.witness.tensor(4)[run * op.keys..(run + 1) * op.keys];
        let largest = f.witness.layers[SOFTMAX].max[run];
        for (key, &score) in row.iter().enumerate().filter(|(_, &s)| s < largest) {
            let mut witness = claim_max(&f, run, score, key);
            // Whatever weight the larger score is given.
            for weight in [0, 255] {
                let at = run * op.keys + f.witness.layers[SOFTMAX].arg[run] as usize;
                let layer = &witness.layers[SOFTMAX];
                let mut weights = layer.weight.clone();
                weights[at] = weight;
                witness = with_weights(&f, layer.max.clone(), layer.arg.clone(), weights);
                let outcome = attempt_witness(&f, &witness);
                assert!(sum_check_rejects(&outcome), "key {key}: {outcome:?}");
            }
        }
    }

    /// Two selectors that are not bits, solved so that they add up to one
    /// and their distances from a maximum that is no score cancel. Every
    /// other constraint and every lookup holds.
    #[test]
    fn a_softmaxs_selector_that_is_not_a_bit_is_refused() {
        let f = attention_with(3, Some(5));
        let op = softmax_of(&f, SOFTMAX);
        let run = movable_run(&f);
        let row = &f.witness.tensor(4)[run * op.keys..(run + 1) * op.keys];
        let max = f.witness.layers[SOFTMAX].max[run] + 20;
        let (first, second) = (0, (1..op.keys).find(|&j| row[j] != row[0]).unwrap());
        let witness = claim_max(&f, run, max, first);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        // b1 + b2 = 1 and b1 d1 + b2 d2 = 0.
        let (d1, d2) = (felt(max - row[first]), felt(max - row[second]));
        let b1 = d2 * (d2 - d1).inverse();
        let b2 = m31(1) - b1;
        assert_eq!(b1 * d1 + b2 * d2, m31(0));
        let selector = &mut traces.layers[SOFTMAX].softmax.selector;
        (selector[first][run], selector[second][run]) = (b1, b2);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// A spare cell reads nothing, so what is in it is the prover's. It must
    /// not count as the selected score, nor cancel one, nor add a weight.
    #[test]
    fn spare_cells_of_a_softmax_do_not_count() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX);
        let run = movable_run(&f);
        // The run's second row: the last score, then three spare cells.
        let row = 2 * run + 1;
        let outcome = f.attempt_traces(|t| {
            let softmax = &mut t.layers[SOFTMAX].softmax;
            for cell in 1..4 {
                softmax.score[cell][row] = m31(1000 + cell as u32);
                softmax.weight[cell][row] = m31(77);
                softmax.selector[cell][row] = m31(1);
            }
            // And a padding row, whose every cell is spare.
            let last = softmax.max.len() - 1;
            assert!(last >= op.runs() * 2, "the table has padding");
            softmax.max[last] = m31(9);
            softmax.score[0][last] = m31(5);
            softmax.selector[0][last] = m31(1);
            softmax.weight[0][last] = m31(255);
        });
        assert!(matches!(outcome, Accepted), "{outcome:?}");

        // A maximum that is no score, with the last score selected and a
        // spare cell's term chosen to cancel its distance.
        let max = f.witness.layers[SOFTMAX].max[run] + 20;
        let witness = claim_max(&f, run, max, 4);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        let softmax = &mut traces.layers[SOFTMAX].softmax;
        let distance = softmax.max[row] - softmax.score[0][row];
        softmax.selector[1][row] = m31(1);
        softmax.score[1][row] = softmax.max[row] + distance;
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // Or the spare cell alone selected, holding the claimed maximum.
        let softmax = &mut traces.layers[SOFTMAX].softmax;
        softmax.selector[0][row] = m31(0);
        softmax.score[1][row] = softmax.max[row];
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// The columns that run along a row of scores: one maximum for all its
    /// table rows, and a count and a total that add up its cells.
    #[test]
    fn an_altered_running_column_of_a_softmax_is_refused() {
        let f = attention();
        let run = movable_run(&f);
        // A larger maximum on the table row that does not hold the
        // selected score, with the weights right for it there.
        let op = softmax_of(&f, SOFTMAX);
        let honest = &f.witness.layers[SOFTMAX];
        let selected_row = honest.arg[run] as usize / 4;
        let other = 1 - selected_row;
        let keys = other * 4..(other * 4 + 4).min(op.keys);
        let mut weight = honest.weight.clone();
        let max = honest.max[run] + 20;
        for key in keys {
            let at = run * op.keys + key;
            weight[at] = op.weights[(max - f.witness.tensor(4)[at]) as usize] as i64;
        }
        let witness = with_weights(&f, honest.max.clone(), honest.arg.clone(), weight);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        traces.layers[SOFTMAX].softmax.max[2 * run + other] = felt(max);
        traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "maximum: {outcome:?}");

        type Column = fn(&mut SoftmaxTrace) -> &mut Vec<M31>;
        let columns: [(&str, Column); 3] = [
            ("maximum", |t| &mut t.max),
            ("count", |t| &mut t.count),
            ("total", |t| &mut t.total),
        ];
        for (what, column) in columns {
            for row in [0, 1, 2 * run, 2 * run + 1, 71] {
                let outcome = f.attempt_traces(|t| {
                    column(&mut t.layers[SOFTMAX].softmax)[row] += m31(1);
                });
                assert!(!matches!(outcome, Accepted), "{what}, {row}: {outcome:?}");
                // The total and the count are constrained on every row,
                // and the maximum on the selected one.
                if what != "maximum" {
                    assert!(matches!(outcome, Refused), "{what}, {row}: {outcome:?}");
                }
            }
        }
        // Two scores selected where two are the largest, and a count of two.
        let x = vec![5i8, 5, 1, 5, 5, 1];
        let table = identity_table();
        let op = SoftmaxOp::new("s", ["x", "x"], "y", 2, 2, [1, 3], falling_weights(), table);
        let f = fixture_of(Model::new(vec![op.unwrap()]).unwrap(), x);
        let outcome = f.attempt_model_edit(|witness, _| witness.layers[0].arg[1] = 1);
        assert!(matches!(outcome, Accepted), "either of two: {outcome:?}");
        let outcome = f.attempt_traces(|t| {
            let softmax = &mut t.layers[0].softmax;
            softmax.selector[1][0] = m31(1);
            softmax.count[0] = m31(2);
        });
        assert!(matches!(outcome, Refused), "both: {outcome:?}");
    }

    /// One score's weight is not the table's, and everything after follows.
    #[test]
    fn a_false_weight_is_rejected() {
        let f = attention();
        let honest = &f.witness.layers[SOFTMAX];
        let run = movable_run(&f);
        for key in 0..5 {
            for change in [-200, 1, 60] {
                let mut weight = honest.weight.clone();
                weight[run * 5 + key] += change;
                let witness = with_weights(&f, honest.max.clone(), honest.arg.clone(), weight);
                let outcome = attempt_witness(&f, &witness);
                assert!(sum_check_rejects(&outcome), "{key}, {change}: {outcome:?}");
            }
        }
        // All the weights of a row doubled, or zero: the first leaves the
        // average as it is, and is false all the same.
        for factor in [2, 0] {
            let mut weight = honest.weight.clone();
            for w in &mut weight[run * 5..run * 5 + 5] {
                *w *= factor;
            }
            if factor == 0 {
                // With no weight at all there is nothing to divide by.
                weight[run * 5] = 1;
            }
            let witness = with_weights(&f, honest.max.clone(), honest.arg.clone(), weight);
            let outcome = attempt_witness(&f, &witness);
            assert!(sum_check_rejects(&outcome), "{factor}: {outcome:?}");
        }
    }

    /// The witness of the division for sums and totals that are given, not
    /// computed.
    fn divided(f: &Fixture, acc: Vec<i64>, total_of: impl Fn(usize) -> i64) -> LayerWitness {
        let op = softmax_of(f, SOFTMAX);
        let mut layer = f.witness.layers[SOFTMAX].clone();
        for (out, &acc) in acc.iter().enumerate() {
            let total = total_of(out);
            layer.pre[out] = (2 * acc + total).div_euclid(2 * total);
            layer.r[out] = (2 * acc + total).rem_euclid(2 * total);
            layer.y[out] = op.table[(layer.pre[out] + 128) as usize] as i64;
        }
        layer.acc = acc;
        layer
    }

    #[test]
    fn a_false_weighted_sum_is_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX);
        let honest = &f.witness.layers[SOFTMAX];
        let total_of = |out: usize| honest.total[op.run_of(out)];
        assert_eq!(divided(&f, honest.acc.clone(), total_of), *honest);
        // Larger by enough to move the output by ten, in each group.
        for group in 0..3 {
            let out = (group * 24..(group + 1) * 24)
                .find(|&out| honest.pre[out] < 100)
                .unwrap();
            let mut acc = honest.acc.clone();
            acc[out] += 10 * total_of(out);
            let mut witness = f.witness.clone();
            witness.layers[SOFTMAX] = divided(&f, acc, total_of);
            assert_ne!(witness.public_io(), f.io);
            let outcome = attempt_witness(&f, &witness);
            assert!(sum_check_rejects(&outcome), "group {group}: {outcome:?}");
        }
        // Two groups' sums exchanged, or two queries', each with its total.
        type Moved = fn(usize) -> usize;
        let exchanged: [(&str, Moved); 2] = [
            ("groups", |out| match out / 24 {
                0 => out + 24,
                1 => out - 24,
                _ => out,
            }),
            ("queries", |out| match out % 12 {
                0 => out + 1,
                1 => out - 1,
                _ => out,
            }),
        ];
        for (what, from) in exchanged {
            let mut witness = f.witness.clone();
            let layer = &mut witness.layers[SOFTMAX];
            for out in 0..72 {
                layer.acc[out] = honest.acc[from(out)];
                layer.pre[out] = honest.pre[from(out)];
                layer.r[out] = honest.r[from(out)];
                layer.y[out] = honest.y[from(out)];
            }
            let mut traces = build_traces(&f.model, &witness).unwrap();
            let division = &mut traces.layers[SOFTMAX].division;
            let moved = divided(&f, layer_acc(&witness), |out| total_of(from(out)));
            assert_eq!(moved.y, witness.layers[SOFTMAX].y);
            let plan = division_limb_plan(2);
            for out in 0..72 {
                let total = total_of(from(out));
                division.total[out] = felt(total);
                let gap = decompose(2 * total - 1 - moved.r[out], plan);
                set_limbs(&mut division.gap_limbs, out, gap);
            }
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    fn layer_acc(witness: &ModelWitness) -> Vec<i64> {
        witness.layers[SOFTMAX].acc.clone()
    }

    fn set_limbs(columns: &mut [Vec<M31>], row: usize, limbs: Vec<M31>) {
        for (column, limb) in columns.iter_mut().zip(limbs) {
            column[row] = limb;
        }
    }

    /// A division by something other than its row's total, right in itself:
    /// the total of another row, and a smaller number.
    #[test]
    fn a_division_by_another_total_is_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX);
        let honest = &f.witness.layers[SOFTMAX];
        let plan = division_limb_plan(2);
        let out = (0..72)
            .find(|&out| (10..60).contains(&honest.pre[out]))
            .unwrap();
        let own = honest.total[op.run_of(out)];
        let other = *honest.total.iter().find(|&&t| t > own + 100).unwrap();
        for total in [other, own - 50] {
            let mut traces = f.traces.clone();
            let mut io = f.io.clone();
            let division = &mut traces.layers[SOFTMAX].division;
            let dividend = 2 * honest.acc[out] + total;
            let (y, r) = (
                dividend.div_euclid(2 * total),
                dividend.rem_euclid(2 * total),
            );
            division.total[out] = felt(total);
            (division.y_sat[out], division.y[out]) = (felt(y), felt(y));
            set_limbs(&mut division.r_limbs, out, decompose(r, plan));
            set_limbs(
                &mut division.gap_limbs,
                out,
                decompose(2 * total - 1 - r, plan),
            );
            io.output[out] = y as i8 as i32;
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{total}: {outcome:?}");
        }
    }

    /// A quotient one too large or too small, with the remainder that makes
    /// the equation hold. It is out of its bound on one side or the other.
    #[test]
    fn a_false_quotient_is_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX).clone();
        for out in [0, 30, 71] {
            for step in [1, -1, 7] {
                let outcome = f.attempt_model_edit(|witness, io| {
                    let layer = &mut witness.layers[SOFTMAX];
                    let total = layer.total[op.run_of(out)];
                    layer.pre[out] += step;
                    layer.y[out] = layer.pre[out];
                    layer.r[out] -= step * 2 * total;
                    io.output[out] = layer.y[out] as i8 as i32;
                });
                assert!(sum_check_rejects(&outcome), "{out}, {step}: {outcome:?}");
            }
            // With the honest remainder, the equation itself fails.
            let outcome = f.attempt_model_edit(|witness, io| {
                let layer = &mut witness.layers[SOFTMAX];
                layer.pre[out] += 1;
                layer.y[out] += 1;
                io.output[out] += 1;
            });
            assert!(matches!(outcome, Refused), "{out}: {outcome:?}");
            // A remainder past the divisor whose distance is claimed to be
            // something in range.
            let mut traces = f.traces.clone();
            let layer = &f.witness.layers[SOFTMAX];
            let total = layer.total[op.run_of(out)];
            let (y, r) = (layer.pre[out] - 1, layer.r[out] + 2 * total);
            let division = &mut traces.layers[SOFTMAX].division;
            (division.y_sat[out], division.y[out]) = (felt(y), felt(y));
            let plan = division_limb_plan(2);
            set_limbs(&mut division.r_limbs, out, decompose(r, plan));
            set_limbs(&mut division.gap_limbs, out, decompose(0, plan));
            traces.recount_multiplicities(&f.model);
            let mut io = f.io.clone();
            io.output[out] = y as i8 as i32;
            let outcome = f.attempt(&io, &traces);
            assert!(
                matches!(outcome, Refused),
                "{out}, no distance: {outcome:?}"
            );
        }
    }

    /// The dot check run on values or weights that are not the operation's,
    /// with the sums and everything after right for them: only the reads
    /// tie its cells to the values and to the softmax table's weights.
    #[test]
    fn weighted_sums_of_other_values_or_weights_are_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX).clone();
        let honest = &f.witness.layers[SOFTMAX];
        let total_of = |out: usize| honest.total[op.run_of(out)];
        let values = f.witness.tensor(3).to_vec();
        for side in [Side::A, Side::B] {
            let (mut values, mut weight) = (values.clone(), honest.weight.clone());
            match side {
                Side::A => values[7] = if values[7] < 0 { 100 } else { -100 },
                // Two weights of one row exchanged, so that its total holds.
                Side::B => {
                    let run = movable_run(&f);
                    let row = &weight[run * 5..run * 5 + 5];
                    let other = (1..5).find(|&key| row[key] != row[0]).unwrap();
                    weight.swap(run * 5, run * 5 + other);
                }
            }
            let mut witness = f.witness.clone();
            let acc = op.accumulate(&weight, &int8s(&values));
            witness.layers[SOFTMAX] = divided(&f, acc, total_of);
            assert_ne!(witness.public_io(), f.io, "{side:?}");
            let mut traces = build_traces(&f.model, &witness).unwrap();
            let layer = &mut traces.layers[SOFTMAX];
            let len = layer.dot_a[0].len();
            layer.dot_a = DotReads::new(&op, Side::A).cells(&values, len);
            layer.dot_b = DotReads::new(&op, Side::B).cells(&weight, len);
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(sum_check_rejects(&outcome), "{side:?}: {outcome:?}");
        }
    }

    /// The softmax table run on scores that are not the operation's.
    #[test]
    fn a_softmax_of_other_scores_is_rejected() {
        let f = attention();
        let op = softmax_of(&f, SOFTMAX).clone();
        let mut scores = int8s(f.witness.tensor(4));
        let run = movable_run(&f);
        scores[run * 5..run * 5 + 5].reverse();
        let mut witness = f.witness.clone();
        let values = int8s(f.witness.tensor(3));
        let inputs: [&[i8]; 2] = [&scores, &values];
        witness.layers[SOFTMAX] = LayerWitness::honest(&f.model.ops[SOFTMAX], &inputs);
        assert_ne!(witness.public_io(), f.io);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        let lens = {
            let layer = &traces.layers[SOFTMAX];
            [
                layer.softmax.max.len(),
                layer.dot_a[0].len(),
                layer.division.acc.len(),
            ]
        };
        let scores: Vec<i64> = scores.iter().map(|&s| s as i64).collect();
        let hints = &witness.layers[SOFTMAX];
        traces.layers[SOFTMAX] =
            softmax_trace(&op, &scores, f.witness.tensor(3), hints, lens, None);
        traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn an_altered_running_column_of_a_softmaxs_sums_is_refused() {
        let f = attention();
        type Column = fn(&mut CheckTrace) -> &mut Vec<SecureField>;
        let columns: [(&str, Column); 4] = [
            ("values", |c| &mut c.group_weights),
            ("weights", |c| &mut c.group_values),
            ("products", |c| &mut c.matmul_sum),
            ("dividends", |c| &mut c.rescale_sum),
        ];
        for (what, column) in columns {
            for row in [0, 1, 40, 63] {
                let outcome = f.attempt_check(&f.io, &f.traces, |k, _, check| {
                    if k == SOFTMAX {
                        column(check)[row] += SecureField::one();
                    }
                });
                assert!(matches!(outcome, Refused), "{what}, {row}: {outcome:?}");
            }
        }
    }

    #[test]
    fn any_altered_value_of_a_softmax_is_not_accepted() {
        let f = attention();
        type Values = fn(&mut LayerWitness) -> &mut Vec<i64>;
        let parts: [(&str, Values); 7] = [
            ("acc", |w| &mut w.acc),
            ("r", |w| &mut w.r),
            ("pre", |w| &mut w.pre),
            ("y", |w| &mut w.y),
            ("max", |w| &mut w.max),
            ("weight", |w| &mut w.weight),
            ("total", |w| &mut w.total),
        ];
        for (what, part) in parts {
            let n = part(&mut f.witness.layers[SOFTMAX].clone()).len();
            for j in [0, n / 2, n - 1] {
                let outcome = f.attempt_model_edit(|witness, _| {
                    part(&mut witness.layers[SOFTMAX])[j] += 1;
                });
                assert!(!matches!(outcome, Accepted), "{what}[{j}]");
            }
        }
        // A selection that names no score cannot be laid out at all.
        for arg in [-1, 5] {
            let mut witness = f.witness.clone();
            witness.layers[SOFTMAX].arg[0] = arg;
            assert!(build_traces(&f.model, &witness).is_err());
        }
    }

    /// Two softmaxes with different weights, of one shape: they share every
    /// table but the exponential ones, and neither can use the other's.
    #[test]
    fn softmaxes_share_tables_but_not_weights() {
        let mut rng = Lcg(8);
        let op = |name, inputs, y, weights| {
            SoftmaxOp::new(name, inputs, y, 6, 2, [3, 6], weights, identity_table()).unwrap()
        };
        let shape = conv_shape(6, [1, 6], 6, [1, 1], [1, 1], [0, 0]);
        let wide: Vec<u8> = (0..256).map(|d| 255 - d as u8 / 2).collect();
        let first = op("first", ["x", "x"], "a", falling_weights());
        let grow = conv_shape(6, [1, 3], 12, [1, 1], [1, 1], [0, 0]);
        let grow = random_conv(&mut rng, "grow", ("a", "b"), grow, 8, identity_table());
        let mix = random_conv(&mut rng, "mix", ("x", "c"), shape, 8, identity_table());
        let second = op("second", ["b", "c"], "y", wide);
        let x: Vec<i8> = (0..36).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![first.into(), grow.into(), mix.into(), second.into()];
        let f = fixture_of(Model::new(ops).unwrap(), x);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        let tables = &f.commitment.tables;
        let held = |want: fn(&TableSpec) -> bool| -> Vec<Vec<u32>> {
            tables
                .iter()
                .filter(|t| want(t))
                .map(|t| t.ops().to_vec())
                .collect()
        };
        assert_eq!(held(|t| matches!(t, TableSpec::Softmax { .. })), [[0, 3]]);
        assert_eq!(held(|t| matches!(t, TableSpec::DotCheck { .. })), [[0, 3]]);
        assert_eq!(held(|t| matches!(t, TableSpec::Division { .. })), [[0, 3]]);
        let exponentials = tables
            .iter()
            .filter(|t| matches!(t, TableSpec::Exponential { .. }));
        assert_eq!(exponentials.count(), 2);

        // The second with the first's weights, and all that follows.
        let mut other = softmax_of(&f, 3).clone();
        other.weights = falling_weights();
        let (scores, values) = (int8s(f.witness.tensor(2)), int8s(f.witness.tensor(3)));
        let mut witness = f.witness.clone();
        let inputs: [&[i8]; 2] = [&scores, &values];
        witness.layers[3] = LayerWitness::honest(&other.into(), &inputs);
        assert_ne!(witness.public_io(), f.io);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        // As if the weights were counted in the first's table.
        let rows = softmax_rows(softmax_of(&f, 0));
        let uses = traces.layers[3]
            .softmax
            .exponential_uses(softmax_of(&f, 0), rows);
        for (sum, uses) in traces.layers[0].exponential_mult.iter_mut().zip(uses) {
            *sum += m31(uses);
        }
        traces.layers[3].exponential_mult = zeros(256);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_commitment_with_other_softmax_tables_is_refused() {
        let f = attention();
        type Edit = fn(&mut TableSpec);
        let edits: [(&str, Edit); 4] = [
            ("scores to a row", |t| {
                if let TableSpec::Softmax { cols, .. } = t {
                    *cols += 1
                }
            }),
            ("height of the softmax table", |t| {
                if let TableSpec::Softmax { log_size, .. } = t {
                    *log_size += 1
                }
            }),
            ("limbs of the remainder", |t| {
                if let TableSpec::Division { limbs, .. } = t {
                    *limbs += 1
                }
            }),
            ("height of the division table", |t| {
                if let TableSpec::Division { log_size, .. } = t {
                    *log_size += 1
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            commitment.tables.iter_mut().for_each(edit);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            let result = verify(&commitment, &f.io, f.prove_honest());
            assert!(result.is_err(), "{what} was accepted");
        }
    }

    // ---- layer normalization ------------------------------------------------------

    fn norm_fixture(op: NormOp, x: Vec<i8>) -> Fixture {
        fixture_of(Model::new(vec![op]).unwrap(), x)
    }

    fn norm_op(positions: usize, scale: Vec<i32>, gain: Vec<i32>, shift: u32) -> NormOp {
        let table = identity_table();
        NormOp::new("norm", "x", "y", positions, scale, gain, shift, table).unwrap()
    }

    /// Six channels at five positions, with scales and gains of several sizes
    /// and either sign. Quotients are past each bound, and within on either
    /// side of zero.
    fn norm() -> Fixture {
        let gain = vec![300, -900, 2000, 1500, -700, 0];
        (1..200)
            .map(|seed| {
                let mut rng = Lcg(seed);
                let op = norm_op(5, vec![1, 3, 1, 2, 1, 1], gain.clone(), 3);
                let mut x: Vec<i8> = (0..30).map(|_| rng.int8()).collect();
                // The second position's channels are all zero: no variance.
                for k in 0..6 {
                    x[k * 5 + 1] = 0;
                }
                norm_fixture(op, x)
            })
            .find(|f| {
                let y = &f.witness.layers[0].pre;
                let has = |range: std::ops::Range<i64>| y.iter().any(|y| range.contains(y));
                // The first position and the third channel there, which
                // tests below alter, are within.
                y[10].abs() < 100
                    && has(127..128)
                    && has(-128..-127)
                    && has(20..100)
                    && has(-100..-20)
            })
            .expect("some seed covers every case")
    }

    /// 600 channels of values at the ends of int8, at two positions: the
    /// variance is several times the field's modulus.
    fn wide_norm() -> Fixture {
        let x = (0..1200)
            .map(|at| match (at / 2 + at % 2) % 2 {
                0 => 127 - (at % 7) as i8,
                _ => -128 + (at % 5) as i8,
            })
            .collect();
        let gain = (0..600).map(|k| 40 + k % 30).collect();
        norm_fixture(norm_op(2, vec![1; 600], gain, 2), x)
    }

    fn norm_of(f: &Fixture) -> &NormOp {
        match &f.model.ops[0] {
            Op::Norm(norm) => norm,
            other => panic!("{other:?} is not a layer normalization"),
        }
    }

    /// The witness for given sums and roots, with all that follows from them.
    fn with_sums(f: &Fixture, edit: impl FnOnce(&mut Vec<NormSums>)) -> ModelWitness {
        let op = norm_of(f);
        let mut sums: Vec<NormSums> = (0..op.positions).map(|p| op.sums(&f.x, p)).collect();
        edit(&mut sums);
        let mut witness = f.witness.clone();
        let x: Vec<i64> = f.x.iter().map(|&v| v as i64).collect();
        witness.layers[0] = LayerWitness::from_norm_sums(op, &x, sums);
        witness
    }

    /// Layer normalization by its definition, in 128-bit integers: the root
    /// found by counting, and the quotient by trying every int8.
    fn norm_by_definition(op: &NormOp, x: &[i8]) -> Vec<i64> {
        let n = op.channels as i128;
        let at = |k: usize, p: usize| op.scale[k] as i128 * x[k * op.positions + p] as i128;
        let mut out = vec![0; op.n()];
        for p in 0..op.positions {
            let sum: i128 = (0..op.channels).map(|k| at(k, p)).sum();
            // n^2 times the variance, as the sum of squared deviations.
            let variance: i128 = (0..op.channels)
                .map(|k| (n * at(k, p) - sum).pow(2))
                .sum::<i128>()
                / n;
            let mut root = 0i128;
            while (root + 1) * (root + 1) <= variance {
                root += 1;
            }
            let divisor = (root + 1) << op.shift;
            for k in 0..op.channels {
                let num = (n * at(k, p) - sum) * op.gain[k] as i128;
                // The largest y that is at most num / divisor + 1 / 2.
                let y = (-128..=127)
                    .rev()
                    .find(|y| 2 * y * divisor <= 2 * num + divisor)
                    .unwrap_or(-128);
                out[k * op.positions + p] = op.table[(y + 128) as usize] as i64;
            }
        }
        out
    }

    #[test]
    fn honest_layer_normalizations_verify_across_shapes() {
        let f = norm();
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        let w = &f.witness.layers[0];
        assert!(w.pre.contains(&127) && w.pre.contains(&-128));
        assert!(w.pre.iter().filter(|&&y| y != 0 && y.abs() < 127).count() > 8);
        assert_eq!((w.squares[1], w.root[1]), (0, 0));
        assert_eq!(w.y, norm_by_definition(norm_of(&f), &f.x));

        let f = wide_norm();
        let op = norm_of(&f);
        let w = &f.witness.layers[0];
        let variance = 600 * w.squares[0] - w.sum[0] * w.sum[0];
        assert!(
            variance > 2 * P as i64,
            "the variance does not fit the field"
        );
        assert_eq!(w.y, norm_by_definition(op, &f.x));
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");

        // (channels, positions, largest scale, largest gain, shift)
        for (n, positions, scale, gain, shift) in [
            (1, 1, 1, 5, 0),
            (1, 20, 7, 5, 4),
            (2, 3, 1, 500, 6),
            (16, 1, 1, 100, 5), // exactly fills its table
            (17, 4, 4, 900, 4),
            (192, 3, 4, 1000, 5),
            (256, 2, 1, 60, 3), // nothing in the lowest byte of n
            (384, 1, 3, 100, 2),
        ] {
            let mut rng = Lcg(n as u64 + 3);
            let mut up_to = |top: i32| (rng.next() % top as u64) as i32 + 1;
            let scales = (0..n).map(|_| up_to(scale)).collect();
            let gains = (0..n).map(|k| up_to(gain) * (1 - 2 * (k % 2))).collect();
            let mut op = norm_op(positions, scales, gains, shift);
            op.table = relu_table();
            let x = (0..n as usize * positions).map(|_| rng.int8()).collect();
            let f = norm_fixture(op, x);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{n} channels: {outcome:?}");
            let by_definition = norm_by_definition(norm_of(&f), &f.x);
            assert_eq!(f.witness.layers[0].y, by_definition, "{n} channels");
        }
    }

    /// A root that is not the variance's, with the divisor, the quotients
    /// and the output that follow from it.
    #[test]
    fn a_false_root_is_rejected() {
        for f in [norm(), wide_norm()] {
            let honest = with_sums(&f, |_| {});
            assert_eq!(honest, f.witness, "the helper is the spec");
            let root = f.witness.layers[0].root[0];
            for false_root in [root - 1, root + 1, root / 2, 2 * root, 0] {
                let witness = with_sums(&f, |sums| sums[0].root = false_root);
                let outcome = attempt_witness(&f, &witness);
                assert!(sum_check_rejects(&outcome), "{false_root}: {outcome:?}");
            }
        }
    }

    /// The first position's row of the root table rewritten for a false root,
    /// with the distances given and the carry that their low bytes call for,
    /// and everything that follows from the root claimed. Returns the traces
    /// and the statement.
    fn forged_root(f: &Fixture, root: i64, above: i64, below: i64) -> (Traces, PublicIo) {
        let witness = with_sums(f, |sums| sums[0].root = root);
        assert_ne!(witness.public_io(), f.io, "root {root}");
        let mut traces = build_traces(&f.model, &witness).unwrap();
        let w = &f.witness.layers[0];
        let low = |v: i64| v.rem_euclid(256);
        let terms = low(norm_of(f).channels as i64) * low(w.squares[0])
            - low(w.sum[0]).pow(2)
            - low(root).pow(2)
            - low(above);
        let table = &mut traces.layers[0].root;
        set_limbs(
            &mut table.above_limbs,
            0,
            decompose(above, ROOT_DISTANCE_PLAN),
        );
        set_limbs(
            &mut table.below_limbs,
            0,
            decompose(below, ROOT_DISTANCE_PLAN),
        );
        let carry = decompose(terms.div_euclid(256) + ROOT_CARRY_OFFSET, ROOT_CARRY_PLAN);
        set_limbs(&mut table.carry_limbs, 0, carry);
        traces.recount_multiplicities(&f.model);
        (traces, witness.public_io())
    }

    /// A root that satisfies the equation modulo 256 and both bounds, and
    /// not the one in the field: any root will do for that, with a distance
    /// chosen by its lowest byte.
    #[test]
    fn a_root_that_is_right_only_modulo_256_is_refused() {
        for f in [norm(), wide_norm()] {
            let w = &f.witness.layers[0];
            let n = norm_of(&f).channels as i64;
            for root in [w.root[0] * 2, w.root[0] + 300, w.root[0] / 2] {
                let above = (n * w.squares[0] - w.sum[0].pow(2) - root * root).rem_euclid(256);
                assert!(above <= 2 * root);
                let (traces, io) = forged_root(&f, root, above, 2 * root - above);
                let outcome = f.attempt(&io, &traces);
                assert!(matches!(outcome, Refused), "{root}: {outcome:?}");
            }
        }
    }

    /// A root too small. Both equations hold and its distance from the
    /// variance is in range, but is more than twice the root: the next
    /// root's square is below the variance too.
    #[test]
    fn a_root_that_is_not_the_largest_is_refused() {
        for f in [norm(), wide_norm()] {
            let w = &f.witness.layers[0];
            let n = norm_of(&f).channels as i64;
            for less in [1, 7, 60] {
                let root = w.root[0] - less;
                let above = n * w.squares[0] - w.sum[0].pow(2) - root * root;
                assert!(2 * root < above && above < 1 << 24);
                // One less may change no output of a wide position. The claim
                // is as false.
                let witness = with_sums(&f, |sums| sums[0].root = root);
                let mut traces = build_traces(&f.model, &witness).unwrap();
                let table = &mut traces.layers[0].root;
                set_limbs(&mut table.below_limbs, 0, decompose(0, ROOT_DISTANCE_PLAN));
                traces.recount_multiplicities(&f.model);
                let outcome = f.attempt(&witness.public_io(), &traces);
                assert!(matches!(outcome, Refused), "{root}: {outcome:?}");
            }
        }
    }

    /// The equation modulo 256 is only as good as the lowest bytes it is
    /// about. A root that is right in the field, and one lowest limb that is
    /// not a byte but whatever field element solves the equation, with the
    /// limb above it changed so that the whole is the same number. Every
    /// constraint holds, and only the limbs' lookups are in the way.
    #[test]
    fn a_root_tables_lowest_limbs_must_be_bytes() {
        use stwo::core::fields::FieldExpOps;
        let f = wide_norm();
        let w = &f.witness.layers[0];
        let variance = 600 * w.squares[0] - w.sum[0] * w.sum[0] - P as i64;
        let root = (variance as u64).isqrt() as i64;
        let above = variance - root * root;
        let (honest, io) = forged_root(&f, root, above, 2 * root - above);
        // In a field of this modulus a square's root is its power by a
        // quarter of one more than the modulus.
        let root_of = |v: M31| {
            let root = v.pow((1 << 31) / 4);
            (root * root == v).then_some(root)
        };
        for what in ["sum", "squares", "root"] {
            let mut traces = honest.clone();
            let table = &mut traces.layers[0].root;
            let low = |limbs: &[Vec<M31>]| limbs[0][0];
            // Try carries until what is left can be solved for the limb.
            let limb = (0..40u32)
                .find_map(|carry| {
                    set_limbs(
                        &mut table.carry_limbs,
                        0,
                        decompose(ROOT_CARRY_OFFSET + carry as i64, ROOT_CARRY_PLAN),
                    );
                    let others = low(&table.above_limbs) + m31(256 * carry);
                    let sum = low(&table.sum_limbs) * low(&table.sum_limbs);
                    let root = low(&table.root_limbs) * low(&table.root_limbs);
                    let channels = m31(600 % 256);
                    let squares = channels * low(&table.squares_limbs);
                    match what {
                        "sum" => root_of(squares - root - others),
                        "squares" => Some((sum + root + others) * channels.inverse()),
                        _ => root_of(squares - sum - others),
                    }
                })
                .expect("half of all numbers are squares");
            let limbs = match what {
                "sum" => &mut table.sum_limbs,
                "squares" => &mut table.squares_limbs,
                _ => &mut table.root_limbs,
            };
            let moved = (limbs[0][0] - limb) * m31(256).inverse();
            limbs[0][0] = limb;
            limbs[1][0] += moved;
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&io, &traces);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    /// The forgery the field alone would allow. Where the variance is above
    /// the modulus, the root of the variance less the modulus satisfies the
    /// equation in the field, and both of its bounds. Only the equation
    /// modulo 256 is in its way: with the carry an integer it does not hold,
    /// and with the carry that makes it hold the carry is out of range.
    #[test]
    fn a_root_that_is_right_only_in_the_field_is_rejected() {
        let f = wide_norm();
        let w = &f.witness.layers[0];
        let variance = 600 * w.squares[0] - w.sum[0] * w.sum[0];
        let mut tried = 0;
        for multiple in -3..=6i64 {
            let other = variance + multiple * P as i64;
            if multiple == 0 || !(0..1i64 << 36).contains(&other) {
                continue;
            }
            tried += 1;
            let root = (other as u64).isqrt() as i64;
            let above = other - root * root;
            assert!((0..=2 * root).contains(&above));
            let witness = with_sums(&f, |sums| sums[0].root = root);
            assert_ne!(witness.public_io(), f.io, "{multiple}");
            let mut traces = build_traces(&f.model, &witness).unwrap();
            // The distances of the variance in the field.
            let table = &mut traces.layers[0].root;
            set_limbs(
                &mut table.above_limbs,
                0,
                decompose(above, ROOT_DISTANCE_PLAN),
            );
            set_limbs(
                &mut table.below_limbs,
                0,
                decompose(2 * root - above, ROOT_DISTANCE_PLAN),
            );
            let low = |limbs: &[Vec<M31>]| limbs[0][0];
            let terms = m31(600 % 256) * low(&table.squares_limbs)
                - low(&table.sum_limbs) * low(&table.sum_limbs)
                - low(&table.root_limbs) * low(&table.root_limbs)
                - low(&table.above_limbs);
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(matches!(outcome, Refused), "{multiple}: {outcome:?}");
            // A carry that solves the equation, as a field element.
            let carry = terms * m31(256).inverse() + m31(ROOT_CARRY_OFFSET as u32);
            let table = &mut traces.layers[0].root;
            (table.carry_limbs[0][0], table.carry_limbs[1][0]) = (carry, m31(0));
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(sum_check_rejects(&outcome), "{multiple}: {outcome:?}");
        }
        assert!(tried >= 4, "several false roots fit");
    }

    /// A position's sum, or its sum of squares, that is not its channels'.
    /// The root is right for the claim, and all that follows.
    #[test]
    fn a_false_sum_is_refused_and_false_squares_are_rejected() {
        let f = norm();
        let op = norm_of(&f);
        let claim = |edit: fn(&mut NormSums)| {
            with_sums(&f, |sums| {
                edit(&mut sums[0]);
                let variance = op.channels as i64 * sums[0].squares - sums[0].sum.pow(2);
                sums[0].root = (variance as u64).isqrt() as i64;
            })
        };
        let witness = claim(|s| s.sum += 40);
        assert_ne!(witness.public_io(), f.io);
        let outcome = attempt_witness(&f, &witness);
        assert!(matches!(outcome, Refused), "sum: {outcome:?}");
        let witness = claim(|s| s.squares *= 2);
        assert_ne!(witness.public_io(), f.io);
        let outcome = attempt_witness(&f, &witness);
        assert!(sum_check_rejects(&outcome), "squares: {outcome:?}");
    }

    /// The sum and the divisor are one for all of a position's channels.
    /// Here one channel is normalized with others, and the rest honestly.
    #[test]
    fn a_position_has_one_sum_and_one_divisor() {
        let f = norm();
        let op = norm_of(&f).clone();
        // The third channel of the first position: not the last row of its
        // run, where the sum is compared and the divisor handed over.
        let (row, at) = (2, 2 * 5);
        let w = &f.witness.layers[0];
        let plan = LimbPlan::new(op.bound.bits);
        for (what, sum, divisor) in [
            ("sum", w.sum[0] + 300, op.divisor(w.root[0])),
            ("divisor", w.sum[0], op.divisor(w.root[0]) * 3),
        ] {
            let num = op.numerator(2, f.x[at] as i64, sum);
            let y = (2 * num + divisor).div_euclid(2 * divisor).clamp(-128, 127);
            assert_ne!(y, w.pre[at], "{what}");
            let rest = 2 * num + divisor - 2 * y * divisor;
            let mut traces = f.traces.clone();
            let norm = &mut traces.layers[0].norm;
            (norm.sum[row], norm.divisor[row]) = (felt(sum), felt(divisor));
            (norm.y_sat[row], norm.y[row]) = (felt(y), felt(y));
            set_limbs(&mut norm.above_limbs, row, decompose(rest.max(0), plan));
            let below = (2 * divisor - 1 - rest).max(0);
            set_limbs(&mut norm.below_limbs, row, decompose(below, plan));
            traces.recount_multiplicities(&f.model);
            let mut io = f.io.clone();
            io.output[at] = y as i8 as i32;
            let outcome = f.attempt(&io, &traces);
            assert!(matches!(outcome, Refused), "{what}: {outcome:?}");
        }
    }

    /// A whole position divided by something other than the root table's
    /// divisor, right in itself; and a root table whose divisor is not its
    /// root's.
    #[test]
    fn a_divisor_that_is_not_the_roots_is_not_accepted() {
        let f = norm();
        let op = norm_of(&f);
        let other = f.witness.layers[0].root[0] * 2;
        let witness = with_sums(&f, |sums| sums[0].root = other);
        assert_ne!(witness.public_io(), f.io);
        let mut traces = build_traces(&f.model, &witness).unwrap();
        // The root table as it should be.
        traces.layers[0].root = f.traces.layers[0].root.clone();
        traces.recount_multiplicities(&f.model);
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        // And claiming the layer norm table's divisor for it.
        traces.layers[0].root.divisor[0] = felt(op.divisor(other));
        let outcome = f.attempt(&witness.public_io(), &traces);
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// Quotients that are not the ones the division gives: one too large or
    /// small, a bound claimed for a quotient within, and a value within for
    /// a quotient past a bound.
    #[test]
    fn a_false_normalized_value_is_rejected() {
        let f = norm();
        let honest = f.witness.layers[0].pre.clone();
        let within = honest.iter().position(|&y| (20..100).contains(&y)).unwrap();
        let below = honest
            .iter()
            .position(|&y| (-100..-20).contains(&y))
            .unwrap();
        let high = honest.iter().position(|&y| y == 127).unwrap();
        let low = honest.iter().position(|&y| y == -128).unwrap();
        for (at, claims) in [
            (
                within,
                vec![honest[within] + 1, honest[within] - 1, 127, -128, 0],
            ),
            (
                below,
                vec![honest[below] + 1, honest[below] - 1, 127, -128, 0],
            ),
            (high, vec![126, 0, -128]),
            (low, vec![-127, 0, 127]),
        ] {
            for y in claims {
                let outcome = f.attempt_model_edit(|witness, io| {
                    let layer = &mut witness.layers[0];
                    (layer.pre[at], layer.y[at]) = (y, y);
                    io.output[at] = y as i8 as i32;
                });
                assert!(
                    sum_check_rejects(&outcome),
                    "{} as {y}: {outcome:?}",
                    honest[at]
                );
                // The same with distances that are in range, and so not the
                // ones the quotient has.
                let mut traces = f.traces.clone();
                let norm = &mut traces.layers[0].norm;
                let row = at % 5 * 6 + at / 5;
                (norm.y_sat[row], norm.y[row]) = (felt(y), felt(y));
                let plan = LimbPlan::new(norm_of(&f).bound.bits);
                set_limbs(&mut norm.above_limbs, row, decompose(1, plan));
                set_limbs(&mut norm.below_limbs, row, decompose(1, plan));
                traces.recount_multiplicities(&f.model);
                let mut io = f.io.clone();
                io.output[at] = y as i8 as i32;
                let outcome = f.attempt(&io, &traces);
                assert!(matches!(outcome, Refused), "{y}: {outcome:?}");
            }
        }
    }

    /// Every bound of int8 exactly: quotients of 127 and -128 that are within,
    /// and the ones just past them.
    #[test]
    fn normalized_values_at_the_bounds_of_int8() {
        // Two channels, x and -x: the deviations are 2x and -2x, the
        // variance 4x^2 and the root 2|x|.
        let mut seen = std::collections::BTreeSet::new();
        for gain in 1000..1040 {
            let op = norm_op(1, vec![1, 1], vec![gain, gain], 3);
            let f = norm_fixture(op, vec![100, -100]);
            assert_eq!(f.witness.layers[0].root, [200]);
            let exact = 200.0 * gain as f64 / (201.0 * 8.0);
            let expected = [
                (exact + 0.5).floor().min(127.0) as i64,
                (0.5 - exact).floor().max(-128.0) as i64,
            ];
            assert_eq!(f.witness.layers[0].pre, expected);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "gain {gain}: {outcome:?}");
            seen.insert((exact * 2.0).floor() as i64);
        }
        // On either side of 127, of 127.5 and of 128.5.
        assert!(seen.len() >= 8, "{seen:?}");
    }

    /// The table run on values that are not the tensor's, and on the sums of
    /// another position.
    #[test]
    fn a_layer_normalization_of_other_values_is_rejected() {
        let f = norm();
        let op = norm_of(&f).clone();
        for exchange in [false, true] {
            let mut x = f.x.clone();
            if exchange {
                // Two positions exchanged: every row is right for another.
                for k in 0..6 {
                    x.swap(k * 5, k * 5 + 2);
                }
            } else {
                x[10] = if x[10] < 0 { 90 } else { -90 };
            }
            let mut witness = f.witness.clone();
            witness.layers[0] = LayerWitness::honest(&f.model.ops[0], &[&x]);
            assert_ne!(witness.public_io(), f.io);
            let mut traces = build_traces(&f.model, &witness).unwrap();
            let x: Vec<i64> = x.iter().map(|&v| v as i64).collect();
            let (norm, root) = {
                let layer = &traces.layers[0];
                (layer.norm.x.len(), layer.root.divisor.len())
            };
            traces.layers[0] = norm_trace(&op, &x, &witness.layers[0], norm, root);
            traces.recount_multiplicities(&f.model);
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(sum_check_rejects(&outcome), "{exchange}: {outcome:?}");
        }
        // Two positions' rows of the root table exchanged with each other:
        // each is a true root, of the other's sums.
        let outcome = f.attempt_traces(|t| {
            let root = &mut t.layers[0].root;
            for column in [
                &mut root.sum_limbs,
                &mut root.squares_limbs,
                &mut root.root_limbs,
                &mut root.above_limbs,
                &mut root.below_limbs,
                &mut root.carry_limbs,
            ]
            .into_iter()
            .flatten()
            {
                column.swap(0, 2);
            }
            root.divisor.swap(0, 2);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn an_altered_column_of_a_layer_normalization_is_not_accepted() {
        let f = norm();
        type Column = fn(&mut LayerTrace) -> &mut Vec<M31>;
        // Those that are running sums are constrained on every row.
        let running: [(&str, Column); 2] = [
            ("sum so far", |t| &mut t.norm.sum_so_far),
            ("squares so far", |t| &mut t.norm.squares),
        ];
        for (what, column) in running {
            for row in [0, 1, 5, 6, 29, 30, 31] {
                let outcome = f.attempt_traces(|t| column(&mut t.layers[0])[row] += m31(1));
                assert!(matches!(outcome, Refused), "{what}, {row}: {outcome:?}");
            }
        }
        let others: [(&str, Column); 12] = [
            ("x", |t| &mut t.norm.x),
            ("sum", |t| &mut t.norm.sum),
            ("divisor", |t| &mut t.norm.divisor),
            ("quotient", |t| &mut t.norm.y_sat),
            ("output", |t| &mut t.norm.y),
            ("root's sum", |t| &mut t.root.sum_limbs[0]),
            ("root's squares", |t| &mut t.root.squares_limbs[0]),
            ("root", |t| &mut t.root.root_limbs[0]),
            ("above the root", |t| &mut t.root.above_limbs[0]),
            ("below the next root", |t| &mut t.root.below_limbs[0]),
            ("carry", |t| &mut t.root.carry_limbs[0]),
            ("root's divisor", |t| &mut t.root.divisor),
        ];
        for (what, column) in others {
            for row in [0, 2, 4] {
                let outcome = f.attempt_traces(|t| column(&mut t.layers[0])[row] += m31(1));
                assert!(!matches!(outcome, Accepted), "{what}, {row}");
            }
        }
    }

    #[test]
    fn any_altered_value_of_a_layer_normalization_is_not_accepted() {
        for f in [norm(), wide_norm()] {
            type Values = fn(&mut LayerWitness) -> &mut Vec<i64>;
            let parts: [(&str, Values); 5] = [
                ("pre", |w| &mut w.pre),
                ("y", |w| &mut w.y),
                ("sum", |w| &mut w.sum),
                ("squares", |w| &mut w.squares),
                ("root", |w| &mut w.root),
            ];
            for (what, part) in parts {
                let n = part(&mut f.witness.layers[0].clone()).len();
                for j in [0, n / 2, n - 1] {
                    for step in [1, -1, 256] {
                        let outcome = f.attempt_model_edit(|witness, _| {
                            part(&mut witness.layers[0])[j] += step;
                        });
                        assert!(!matches!(outcome, Accepted), "{what}[{j}] {step}");
                    }
                }
            }
        }
    }

    /// Two layer normalizations with divisions of one width share both their
    /// tables, whatever their shapes; one of another width shares the root
    /// table alone.
    #[test]
    fn layer_normalizations_share_tables() {
        let op = |name, input, output, positions, n: usize, gain, shift| {
            let (scale, gain) = (vec![1; n], vec![gain; n]);
            NormOp::new(
                name,
                input,
                output,
                positions,
                scale,
                gain,
                shift,
                relu_table(),
            )
            .unwrap()
        };
        let first = op("first", "t", "a", 6, 4, 120, 2);
        let second = op("second", "a", "b", 3, 8, 70, 1);
        let third = op("third", "b", "y", 6, 4, 9, 0);
        let widths = [&first, &second, &third].map(|op| op.bound.bits);
        assert!(
            widths[0] == widths[1] && widths[1] != widths[2],
            "{widths:?}"
        );
        let mut rng = Lcg(44);
        // A dense layer proved by rows, whose tall table leaves the others
        // room to share.
        let weight = (0..24 * 24).map(|_| rng.int8()).collect();
        let wiring = crate::model::MacWiring::dense(24, 24);
        let (bias, table) = (vec![0; 24], identity_table());
        let dense = LinearOp::new("fc", "x", "t", 24, 24, 9, weight, bias, wiring, table).unwrap();
        let x: Vec<i8> = (0..24).map(|_| rng.int8()).collect();
        let ops: Vec<Op> = vec![dense.into(), first.into(), second.into(), third.into()];
        let f = fixture_of(Model::new(ops).unwrap(), x);
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        let held = |want: fn(&TableSpec) -> bool| -> Vec<Vec<u32>> {
            let tables = f.commitment.tables.iter().filter(|t| want(t));
            tables.map(|t| t.ops().to_vec()).collect()
        };
        let norms = held(|t| matches!(t, TableSpec::LayerNorm { .. }));
        assert_eq!(norms, [vec![1, 2], vec![3]]);
        assert_eq!(held(|t| matches!(t, TableSpec::Root { .. })), [[1, 2, 3]]);
        // A false root in the second, and everything after it honest.
        let mut forged = f.witness.layers[..3].to_vec();
        let Op::Norm(second) = &f.model.ops[2] else {
            unreachable!("a layer normalization")
        };
        let x = int8s(&forged[1].y);
        let mut sums: Vec<NormSums> = (0..3).map(|p| second.sums(&x, p)).collect();
        sums[1].root += 40;
        let x: Vec<i64> = x.iter().map(|&v| v as i64).collect();
        forged[2] = LayerWitness::from_norm_sums(second, &x, sums);
        let witness = ModelWitness::honest_from(&f.model, &f.x, 3, &forged);
        let outcome = attempt_witness(&f, &witness);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    #[test]
    fn a_commitment_with_other_layer_norm_tables_is_refused() {
        let f = norm();
        type Edit = fn(&mut TableSpec);
        let edits: [(&str, Edit); 3] = [
            ("width", |t| {
                if let TableSpec::LayerNorm { bits, .. } = t {
                    *bits -= 1
                }
            }),
            ("height of the layer norm table", |t| {
                if let TableSpec::LayerNorm { log_size, .. } = t {
                    *log_size += 1
                }
            }),
            ("height of the root table", |t| {
                if let TableSpec::Root { log_size, .. } = t {
                    *log_size += 1
                }
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            commitment.tables.iter_mut().for_each(edit);
            assert_ne!(commitment.tables, f.commitment.tables, "{what}");
            let result = verify(&commitment, &f.io, f.prove_honest());
            assert!(result.is_err(), "{what} was accepted");
        }
    }

    // ---- joins, parts and constants ----------------------------------------------

    /// Two channels at three positions, and in the first position a constant
    /// is joined to them, as a class token is. Then a constant is added to
    /// all, as a position embedding is; the first three positions are taken;
    /// the result is joined to itself by its channels; and three of the four
    /// channels are taken.
    const CLASS: usize = 0;
    const JOIN: usize = 1;
    const EMBEDDING: usize = 2;
    const PART: usize = 4;
    const TWICE: usize = 5;
    const LAST: usize = 6;

    fn tokens_with(class: Vec<i8>, embedding: Vec<i8>, x: Vec<i8>) -> Fixture {
        let (by_position, by_channel) = (Axis::Positions, Axis::Channels);
        let ops: Vec<Op> = vec![
            ConstantOp::new("class", "t1", class).unwrap().into(),
            CopyOp::concat("join", &[("t1", 2, 1), ("t0", 2, 3)], "t2", by_position)
                .unwrap()
                .into(),
            ConstantOp::new("embedding", "t3", embedding)
                .unwrap()
                .into(),
            AddOp::new("add", "t2", "t3", "t4", 8, identity_table())
                .unwrap()
                .into(),
            CopyOp::take("part", "t4", [2, 4], "t5", by_position, 0..3)
                .unwrap()
                .into(),
            CopyOp::concat("twice", &[("t5", 2, 3), ("t5", 2, 3)], "t6", by_channel)
                .unwrap()
                .into(),
            CopyOp::take("last", "t6", [4, 3], "t7", by_channel, 1..4)
                .unwrap()
                .into(),
        ];
        fixture_of(Model::new(ops).unwrap(), x)
    }

    fn tokens() -> Fixture {
        tokens_with(
            vec![11, -22],
            vec![1, 2, 3, 4, -5, -6, -7, -8],
            vec![10, 20, 30, -40, -50, -60],
        )
    }

    #[test]
    fn honest_joins_parts_and_constants_verify() {
        let f = tokens();
        let outcome = f.attempt(&f.io, &f.traces);
        assert!(matches!(outcome, Accepted), "{outcome:?}");
        // By hand.
        let y = |k: usize| f.witness.layers[k].y.clone();
        assert_eq!(y(JOIN), [11, 10, 20, 30, -22, -40, -50, -60]);
        assert_eq!(y(3), [12, 12, 23, 34, -27, -46, -57, -68]);
        assert_eq!(y(PART), [12, 12, 23, -27, -46, -57]);
        assert_eq!(y(TWICE), [y(PART), y(PART)].concat());
        assert_eq!(y(LAST), [-27, -46, -57, 12, 12, 23, -27, -46, -57]);
        assert_eq!(f.io.output, wide(&int8s(&y(LAST))));
        // The public input is what the first operation that reads one reads.
        assert_eq!((f.model.input_name(), f.model.n_in()), ("t0", 6));
        // No table here is taller than 16 rows, so the copies are in three.
        // Both constants are in one.
        let held = |want: fn(&TableSpec) -> bool| -> Vec<Vec<u32>> {
            let tables = f.commitment.tables.iter().filter(|t| want(t));
            tables.map(|t| t.ops().to_vec()).collect()
        };
        let copies = held(|t| matches!(t, TableSpec::Copy { .. }));
        assert_eq!(
            copies,
            [
                vec![JOIN as u32, PART as u32],
                vec![TWICE as u32],
                vec![LAST as u32]
            ]
        );
        let constants = held(|t| matches!(t, TableSpec::Constant { .. }));
        assert_eq!(constants, [[CLASS, EMBEDDING].map(|k| k as u32)]);
        let kinds: Vec<&str> = f.commitment.info.iter().map(|i| i.kind.as_str()).collect();
        assert_eq!(
            kinds,
            ["constant", "concat", "constant", "add", "take", "concat", "take"]
        );
        assert_eq!(f.commitment.info[JOIN].n_in, 8);
    }

    /// Tensors of other shapes, a constant that is read more than once, and a
    /// table of copies that is exactly full.
    #[test]
    fn copies_of_other_shapes_verify() {
        for (channels, a, b) in [(1, 1, 1), (1, 7, 9), (4, 3, 1), (5, 16, 13)] {
            let n = channels * (a + b);
            let mut rng = Lcg(n as u64);
            let values = (0..channels * b).map(|_| rng.int8()).collect();
            let twice = [("x", channels, a), ("c", channels, b)].repeat(2);
            let whole = 2 * n;
            let ops: Vec<Op> = vec![
                ConstantOp::new("constant", "c", values).unwrap().into(),
                CopyOp::concat("join", &twice, "j", Axis::Positions)
                    .unwrap()
                    .into(),
                AddOp::new("add", "j", "j", "y", whole, relu_table())
                    .unwrap()
                    .into(),
            ];
            let x = (0..channels * a).map(|_| rng.int8()).collect();
            let f = fixture_of(Model::new(ops).unwrap(), x);
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{channels}: {outcome:?}");
            // The input and the constant are read twice, element by element.
            assert_eq!(f.model.read_counts(0), vec![2; channels * a]);
            assert_eq!(f.model.read_counts(1), vec![2; channels * b]);
        }
    }

    /// The claim a false output of one operation leads to, with everything
    /// after it honest.
    fn forged_from(f: &Fixture, k: usize, y: Vec<i64>) -> ModelWitness {
        let mut given = f.witness.layers[..=k].to_vec();
        given[k].y = y;
        ModelWitness::honest_from(&f.model, &f.x, k + 1, &given)
    }

    /// Any element of any join or part that says something other than what it
    /// is a copy of.
    #[test]
    fn a_false_copy_is_rejected() {
        let f = tokens();
        for k in [JOIN, PART, TWICE, LAST] {
            for at in 0..f.model.ops[k].n_out() {
                for off in [1, -1, 37] {
                    let mut y = f.witness.layers[k].y.clone();
                    y[at] += off;
                    let outcome = attempt_witness(&f, &forged_from(&f, k, y));
                    assert!(sum_check_rejects(&outcome), "{k}, {at}: {outcome:?}");
                }
            }
        }
    }

    /// The right values in the wrong places: two elements exchanged, the
    /// tensors joined in the other order, and another part taken.
    #[test]
    fn a_copy_from_another_place_is_rejected() {
        let f = tokens();
        let joined = &f.witness.layers[JOIN].y;
        let sum = &f.witness.layers[3].y;
        let exchanged = |y: &[i64], a: usize, b: usize| {
            let mut y = y.to_vec();
            y.swap(a, b);
            y
        };
        for (what, k, y) in [
            ("neighbours", JOIN, exchanged(joined, 1, 2)),
            ("constant and input", JOIN, exchanged(joined, 0, 3)),
            ("channels", JOIN, exchanged(joined, 2, 6)),
            (
                "the other order",
                JOIN,
                vec![10, 20, 30, 11, -40, -50, -60, -22],
            ),
            (
                "the part after",
                PART,
                [&sum[1..4], &sum[5..8]].concat().to_vec(),
            ),
        ] {
            let witness = forged_from(&f, k, y);
            assert_ne!(witness.public_io(), f.io, "{what}");
            let outcome = attempt_witness(&f, &witness);
            assert!(sum_check_rejects(&outcome), "{what}: {outcome:?}");
        }
    }

    /// A constant is the model's, whatever the witness says it is. There is
    /// no column for the prover to put another in, so a false one can only be
    /// what its readers claim to have read.
    #[test]
    fn a_false_constant_is_rejected() {
        let f = tokens();
        for k in [CLASS, EMBEDDING] {
            for at in 0..f.model.ops[k].n_out() {
                let mut y = f.witness.layers[k].y.clone();
                y[at] += 5;
                let witness = forged_from(&f, k, y);
                let outcome = attempt_witness(&f, &witness);
                assert!(sum_check_rejects(&outcome), "{k}, {at}: {outcome:?}");
            }
        }
    }

    /// Every cell of the copy table, altered alone. On a padding row a cell
    /// is neither read nor written, and may hold anything.
    #[test]
    fn any_altered_cell_of_a_copy_table_is_not_accepted() {
        let f = tokens();
        let mut padding = 0;
        for k in [JOIN, PART, TWICE, LAST] {
            let real = f.model.ops[k].n_out();
            for row in 0..f.traces.layers[k].copy.len() {
                let outcome = f.attempt_traces(|t| t.layers[k].copy[row] += m31(3));
                if row < real {
                    assert!(sum_check_rejects(&outcome), "{k}, {row}: {outcome:?}");
                } else {
                    assert!(matches!(outcome, Accepted), "{k}, {row}: {outcome:?}");
                    padding += 1;
                }
            }
        }
        // 8 and 6, 12, and 9 copies, in tables of 16 rows.
        assert_eq!(padding, 48 - 35);
    }

    /// Operations in one copy table have the same columns. One that puts its
    /// values in another's rows is found out by the tensors the rows name.
    #[test]
    fn copies_that_share_a_table_cannot_exchange_their_rows() {
        let x: Vec<i8> = (1..=8).collect();
        let part = |name: &str, output: &str, start: usize| -> Op {
            let range = start..start + 1;
            CopyOp::take(name, "x", [2, 4], output, Axis::Channels, range)
                .unwrap()
                .into()
        };
        let join = CopyOp::concat("join", &[("a", 1, 4), ("b", 1, 4)], "j", Axis::Channels);
        let constant = ConstantOp::new("c", "c", vec![0; 8]).unwrap();
        let add = AddOp::new("add", "j", "c", "y", 8, identity_table()).unwrap();
        let ops = vec![
            part("first", "a", 0),
            part("second", "b", 1),
            join.unwrap().into(),
            constant.into(),
            add.into(),
        ];
        let f = fixture_of(Model::new(ops).unwrap(), x);
        assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
        let mut given = f.witness.layers[..2].to_vec();
        given.swap(0, 1);
        let witness = ModelWitness::honest_from(&f.model, &f.x, 2, &given);
        assert_ne!(witness.public_io(), f.io);
        let outcome = attempt_witness(&f, &witness);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Which elements are copied, and what a constant holds, are part of the
    /// committed model.
    #[test]
    fn a_proof_for_other_copies_or_constants_fails_against_the_commitment() {
        let f = tokens();
        let altered = |edit: &dyn Fn(&mut Vec<Op>)| {
            let mut ops = f.model.ops.clone();
            edit(&mut ops);
            fixture_of(Model::new(ops).unwrap(), f.x.clone())
        };
        type Edit = fn(&mut Vec<Op>);
        let edits: [(&str, Edit); 4] = [
            ("a constant's element", |ops| {
                let Op::Constant(op) = &mut ops[CLASS] else {
                    unreachable!()
                };
                op.values[1] += 1;
            }),
            ("another part", |ops| {
                let part = CopyOp::take("part", "t4", [2, 4], "t5", Axis::Positions, 1..4);
                ops[PART] = part.unwrap().into();
            }),
            ("the other order", |ops| {
                let inputs = [("t0", 2, 3), ("t1", 2, 1)];
                let join = CopyOp::concat("join", &inputs, "t2", Axis::Positions);
                ops[JOIN] = join.unwrap().into();
            }),
            ("two sources exchanged", |ops| {
                let Op::Copy(op) = &mut ops[LAST] else {
                    unreachable!()
                };
                op.sources.swap(0, 1);
            }),
        ];
        for (what, edit) in edits {
            let other = altered(&edit);
            assert_eq!(other.commitment.tables, f.commitment.tables, "{what}");
            let proof = other.prove_honest();
            verify(&other.commitment, &other.io, proof.clone()).unwrap();
            assert_ne!(other.io, f.io, "{what}");
            let result = verify(&f.commitment, &other.io, proof);
            assert!(
                matches!(result, Err(VerifyError::RootMismatch)),
                "{what}: {result:?}"
            );
        }
    }

    #[test]
    fn a_commitment_with_other_copy_or_constant_tables_is_refused() {
        let f = tokens();
        let at = |want: fn(&TableSpec) -> bool| f.commitment.tables.iter().position(want).unwrap();
        let copy = at(|t| matches!(t, TableSpec::Copy { .. }));
        let constant = at(|t| matches!(t, TableSpec::Constant { .. }));
        assert_eq!(constant, copy + 3);
        type Edit = Box<dyn Fn(&mut Vec<TableSpec>)>;
        let edits: Vec<(&str, Edit)> = vec![
            (
                "height of the copy table",
                Box::new(move |t| {
                    if let TableSpec::Copy { log_size, .. } = &mut t[copy] {
                        *log_size += 1
                    }
                }),
            ),
            (
                "height of the constant table",
                Box::new(move |t| {
                    if let TableSpec::Constant { log_size, .. } = &mut t[constant] {
                        *log_size += 1
                    }
                }),
            ),
            (
                "the tables exchanged",
                Box::new(move |t| t.swap(copy, constant)),
            ),
            (
                "a copy called a constant",
                Box::new(move |t| {
                    t[copy] = TableSpec::Copy {
                        ops: vec![1],
                        log_size: 4,
                    };
                    t[constant] = TableSpec::Constant {
                        ops: vec![0, 2, 4],
                        log_size: 4,
                    };
                }),
            ),
            (
                "an operation in both",
                Box::new(move |t| {
                    t[constant] = TableSpec::Constant {
                        ops: vec![0, 1, 2],
                        log_size: 4,
                    };
                }),
            ),
            (
                "no constant table",
                Box::new(move |t| {
                    t.remove(constant);
                }),
            ),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            edit(&mut commitment.tables);
            let result = verify(&commitment, &f.io, f.prove_honest());
            assert!(result.is_err(), "{what} was accepted");
        }
    }

    // ---- wide tensors ------------------------------------------------------

    /// A model with every kind of wide tensor (quantization spec v1). Two
    /// dense layers read the int8 input and write 12 bits; an add of the two
    /// writes 12; a product of the input with itself writes 13; an add that
    /// shifts reads those two and writes 16; a join copies it twice; and a
    /// dense layer reads the join and writes int8, through ReLU. The seed is
    /// one whose values saturate at 12 and 13 bits on both sides, and stay
    /// within them too.
    fn wide_stream(matmul: Matmul) -> Fixture {
        let n = 8;
        let dense = |rng: &mut Lcg, name: &str, io: [&str; 2], n_in: usize, n_out: usize| {
            let weight: Vec<i8> = (0..n_in * n_out).map(|_| rng.int8()).collect();
            let bias: Vec<i32> = (0..n_out)
                .map(|_| (rng.next() % 2001) as i32 - 1000)
                .collect();
            let wiring = crate::model::MacWiring::dense(n_in, n_out);
            let (shift, table) = match n_out {
                4 => (14, relu_table()),
                _ => (3, identity_table()),
            };
            let mut op = LinearOp::new(
                name, io[0], io[1], n_in, n_out, shift, weight, bias, wiring, table,
            )
            .unwrap();
            op.matmul = matmul;
            op
        };
        let model = |seed: u64| {
            let mut rng = Lcg(seed);
            let ops: Vec<Op> = vec![
                dense(&mut rng, "fc0", ["t0", "t1"], n, n)
                    .with_widths(8, 12)
                    .unwrap()
                    .into(),
                dense(&mut rng, "fc1", ["t0", "t2"], n, n)
                    .with_widths(8, 12)
                    .unwrap()
                    .into(),
                AddOp::new("add", "t1", "t2", "t3", n, identity_table())
                    .unwrap()
                    .with_widths([12, 12], 12)
                    .unwrap()
                    .into(),
                ProductOp::new("prod", "t0", "t0", "t4", n, 1, identity_table())
                    .unwrap()
                    .with_bits(13)
                    .unwrap()
                    .into(),
                AddOp::scaled("sadd", "t3", "t4", "t5", n, [1, 0], 1, identity_table())
                    .unwrap()
                    .with_widths([12, 13], 16)
                    .unwrap()
                    .into(),
                CopyOp::concat("cat", &[("t5", n, 1), ("t5", n, 1)], "t6", Axis::Channels)
                    .unwrap()
                    .into(),
                dense(&mut rng, "fc2", ["t6", "t7"], 2 * n, 4)
                    .with_widths(16, 8)
                    .unwrap()
                    .into(),
            ];
            let x: Vec<i8> = (0..n).map(|_| rng.int8()).collect();
            (Model::new(ops).unwrap(), x)
        };
        (1..400)
            .map(|seed| {
                let (model, x) = model(seed);
                fixture_of(model, x)
            })
            .find(|f| {
                let q = |k: usize| &f.witness.layers[k].q;
                let sums: Vec<i64> = (0..n)
                    .map(|j| f.witness.tensor(1)[j] + f.witness.tensor(2)[j])
                    .collect();
                let covers = |values: &[i64], bits: u32| {
                    let (low, high) = crate::model::bits_range(bits);
                    values.iter().any(|&v| v > high)
                        && values.iter().any(|&v| v < low)
                        && values.iter().any(|&v| (128..high).contains(&v.abs()))
                };
                covers(q(0), 12)
                    && covers(&sums, 12)
                    && q(3).iter().any(|&v| v > 4095)
                    && q(3).iter().any(|&v| (128..4095).contains(&v))
                    && q(6).iter().any(|&v| v > 127)
                    && q(6).iter().any(|&v| (1..128).contains(&v))
            })
            .expect("some seed covers every branch")
    }

    /// The same fixture with layer `k`'s witness edited and every later
    /// layer computed honestly from what that one says it wrote.
    fn wide_edit(f: &Fixture, k: usize, edit: impl FnOnce(&mut LayerWitness)) -> Outcome {
        let mut layers = f.witness.layers[..=k].to_vec();
        edit(&mut layers[k]);
        let input: Vec<i64> = f.x.iter().map(|&v| v as i64).collect();
        let witness = ModelWitness::honest_from_input(&f.model, input, k + 1, &layers);
        let io = witness.public_io();
        let traces = build_traces(&f.model, &witness).unwrap();
        f.attempt(&io, &traces)
    }

    #[test]
    fn honest_proofs_of_wide_tensors_verify() {
        for matmul in Matmul::ALL {
            let f = wide_stream(matmul);
            let widths: Vec<u32> = (0..=f.model.ops.len())
                .map(|t| f.model.tensor_bits(t))
                .collect();
            assert_eq!(widths, [8, 12, 12, 12, 13, 16, 16, 8]);
            assert_eq!(f.commitment.quantization, "tinystark-quant-v1");
            let tables = &f.commitment.tables;
            let rescale_bits: Vec<u32> = tables
                .iter()
                .filter_map(|t| match t {
                    TableSpec::Rescale { bits, .. } => Some(*bits),
                    _ => None,
                })
                .collect();
            assert_eq!(rescale_bits, [12, 13, 16, 8], "{matmul:?}");
            assert!(tables.iter().any(|t| matches!(
                t,
                TableSpec::Add {
                    bits: 12,
                    distance_bits: 12,
                    ..
                }
            )));
            assert!(tables.iter().any(|t| matches!(
                t,
                TableSpec::ScaledAdd {
                    bits_a: 12,
                    bits_b: 13,
                    ..
                }
            )));
            let activations: Vec<u32> = tables
                .iter()
                .filter_map(|t| match t {
                    TableSpec::Activation { bits, .. } => Some(*bits),
                    _ => None,
                })
                .collect();
            assert_eq!(activations, [12, 13, 16, 8]);
            // A wide output's activation table is the identity on its width.
            assert_eq!(f.traces.layers[0].activation_mult.len(), 1 << 12);
            assert!(
                matches!(f.attempt(&f.io, &f.traces), Accepted),
                "{matmul:?}"
            );
        }
    }

    #[test]
    fn a_model_of_int8_tensors_is_of_v0_and_its_tables_say_no_width() {
        let f = residual(Matmul::Rows);
        assert_eq!(f.commitment.quantization, "tinystark-quant-v0");
        let json = serde_json::to_string(&f.commitment.tables).unwrap();
        for key in ["bits", "distance_bits", "bits_a", "bits_b"] {
            assert!(!json.contains(&format!("\"{key}\"")), "{json}");
        }
    }

    /// A wide value past its width, claimed as it is: the identity table of
    /// the width has no row for it. Every later layer is computed from it
    /// honestly.
    #[test]
    fn a_wide_value_past_its_width_is_rejected() {
        let f = wide_stream(Matmul::Rows);
        type Past = fn(i64) -> bool;
        let cases: [(usize, Past); 2] = [(0, |q| !(-2048..2048).contains(&q)), (3, |q| q > 4095)];
        for (k, past) in cases {
            let j = f.witness.layers[k].q.iter().position(|&q| past(q)).unwrap();
            let outcome = wide_edit(&f, k, |w| {
                (w.b_lo[j], w.b_hi[j], w.d[j]) = (0, 0, 0);
                w.pre[j] = w.q[j];
                w.y[j] = w.q[j];
            });
            assert!(sum_check_rejects(&outcome), "layer {k}: {outcome:?}");
        }
    }

    /// A wide value saturated at int8's bounds, as an int8 output would be.
    /// With a selector set, the gadget says the saturated value is the
    /// width's bound, not int8's, and its distance is measured from the
    /// width's: from int8's it does not meet the equation, and from the
    /// width's it would be negative.
    #[test]
    fn a_wide_value_saturated_at_int8s_bounds_is_rejected() {
        let f = wide_stream(Matmul::Check);
        let q = &f.witness.layers[0].q;
        let high = q.iter().position(|&q| (128..2048).contains(&q)).unwrap();
        let low = q.iter().position(|&q| (-2048..-128).contains(&q)).unwrap();
        for (j, side) in [(high, 1), (low, -1)] {
            let (bound, from_int8, from_width) = match side {
                1 => (127, q[j] - 128, q[j] - 2048),
                _ => (-128, -129 - q[j], -2049 - q[j]),
            };
            for d in [from_int8, from_width] {
                let outcome = wide_edit(&f, 0, |w| {
                    (w.b_lo[j], w.b_hi[j]) = ((side < 0) as i64, (side > 0) as i64);
                    w.d[j] = d;
                    w.pre[j] = bound;
                    w.y[j] = bound;
                });
                assert!(matches!(outcome, Refused), "{j} with d {d}: {outcome:?}");
            }
        }
    }

    /// The reverse: an int8 output given a wide one's bounds, its quotient
    /// claimed whole, with the output its activation gives at int8's bound.
    /// Its activation table has no row for the quotient.
    #[test]
    fn an_int8_value_saturated_at_a_wide_width_is_rejected() {
        let f = wide_stream(Matmul::Rows);
        let last = f.model.ops.len() - 1;
        let q = &f.witness.layers[last].q;
        let j = q.iter().position(|&q| (128..2048).contains(&q)).unwrap();
        let outcome = wide_edit(&f, last, |w| {
            (w.b_lo[j], w.b_hi[j], w.d[j]) = (0, 0, 0);
            w.pre[j] = w.q[j];
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// An add of two wide tensors saturates at its own width, with a distance
    /// of two bytes: a sum past 12 bits claimed as it is has no row in the
    /// width's table, and one claimed at int8's bound fails the gadget.
    #[test]
    fn a_wide_add_must_saturate_at_its_width() {
        let f = wide_stream(Matmul::Rows);
        let (a, b) = (f.witness.tensor(1), f.witness.tensor(2));
        let sums: Vec<i64> = a.iter().zip(b).map(|(a, b)| a + b).collect();
        let past = sums.iter().position(|&s| s > 2047).unwrap();
        let outcome = wide_edit(&f, 2, |w| {
            (w.b_hi[past], w.d[past]) = (0, 0);
            (w.pre[past], w.y[past]) = (sums[past], sums[past]);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        let within = sums
            .iter()
            .position(|&s| (128..2048).contains(&s.abs()))
            .unwrap();
        let sum = sums[within];
        let outcome = wide_edit(&f, 2, |w| {
            (w.b_lo[within], w.b_hi[within]) = ((sum < 0) as i64, (sum > 0) as i64);
            w.d[within] = if sum > 0 { sum - 128 } else { -129 - sum };
            w.pre[within] = if sum > 0 { 127 } else { -128 };
            w.y[within] = w.pre[within];
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
        // The honest distance of a sum past the bound needs both bytes.
        let d = &f.witness.layers[2].d;
        assert!(d.iter().any(|&d| d > 0));
        let traces = &f.traces.layers[2].add.d_limbs;
        assert_eq!(traces.len(), 2);
    }

    #[test]
    fn a_reader_whose_bound_fails_for_a_wide_input_is_refused_at_setup() {
        // 258 weights of 127 by one shift: an int8 input's accumulator fits,
        // and a 16-bit input's is 256 times larger.
        let op = LinearOp::dense("fc", 258, 1, 1, vec![127; 258], vec![0], identity_table());
        let op = op.unwrap();
        assert!(op.clone().with_widths(8, 8).is_ok());
        let refused = op.with_widths(16, 8).unwrap_err();
        assert!(refused.0.contains("30"), "{refused}");
        // An add that shifts a 16-bit input by more than 13 bits.
        let add = AddOp::scaled("add", "a", "b", "y", 4, [14, 0], 1, identity_table()).unwrap();
        assert!(add.clone().with_widths([15, 8], 16).is_ok());
        let refused = add.with_widths([16, 8], 16).unwrap_err();
        assert!(refused.0.contains("at most 13"), "{refused}");
        for bits in [7, 17] {
            let op = ProductOp::new("p", "a", "b", "y", 4, 1, identity_table()).unwrap();
            assert!(op.with_bits(bits).is_err(), "{bits}");
        }
    }

    /// Each operation is made for the widths it reads, and only a dense
    /// layer, a convolution, an add, a join and a part may read a wide
    /// tensor. A join's tensors are of one width. A model's input may be
    /// wide, read by what is made for its width; a model's output may be
    /// wide, which is a segment's that ends at a wide tensor.
    #[test]
    fn a_wide_tensor_given_where_it_cannot_be_read_is_refused_at_setup() {
        let n = 4;
        let wide = || {
            LinearOp::new(
                "w",
                "x",
                "h",
                n,
                n,
                4,
                vec![1; n * n],
                vec![0; n],
                crate::model::MacWiring::dense(n, n),
                identity_table(),
            )
            .unwrap()
            .with_widths(8, 12)
            .unwrap()
        };
        let narrow = |name: &str, input: &str, output: &str, input_bits: u32| -> Op {
            LinearOp::new(
                name,
                input,
                output,
                n,
                n,
                4,
                vec![1; n * n],
                vec![0; n],
                crate::model::MacWiring::dense(n, n),
                identity_table(),
            )
            .unwrap()
            .with_widths(input_bits, 8)
            .unwrap()
            .into()
        };
        let cases: Vec<(&str, Vec<Op>, &str)> = vec![
            (
                "a dense layer made for int8",
                vec![wide().into(), narrow("r", "h", "y", 8)],
                "made for one of 8",
            ),
            (
                "a dense layer made for another width",
                vec![wide().into(), narrow("r", "h", "y", 13)],
                "made for one of 13",
            ),
            (
                "a product",
                vec![
                    wide().into(),
                    ProductOp::new("p", "h", "h", "y", n, 4, identity_table())
                        .unwrap()
                        .into(),
                ],
                "reads int8 alone",
            ),
            (
                "an add made for int8",
                vec![
                    wide().into(),
                    AddOp::new("a", "h", "h", "y", n, identity_table())
                        .unwrap()
                        .into(),
                ],
                "made for one of 8",
            ),
            (
                "a max pooling",
                vec![
                    wide().into(),
                    MaxPoolOp::new(
                        "m",
                        "h",
                        "y",
                        conv_shape(n, [1, 1], n, [1, 1], [1, 1], [0, 0]),
                        identity_table(),
                    )
                    .unwrap()
                    .into(),
                ],
                "reads int8 alone",
            ),
            (
                "a join of two widths",
                vec![
                    wide().into(),
                    CopyOp::concat("c", &[("x", n, 1), ("h", n, 1)], "j", Axis::Channels)
                        .unwrap()
                        .into(),
                    narrow("r", "j", "y", 8),
                ],
                "of one width",
            ),
        ];
        for (what, ops, message) in cases {
            let refused = Model::new(ops).unwrap_err();
            assert!(refused.0.contains(message), "{what}: {refused}");
        }
        // A wide input, given to a layer made for int8 or another width.
        for (input_bits, made_for) in [(12, 8), (12, 13), (8, 12)] {
            let refused =
                Model::reading(vec![narrow("r", "x", "y", made_for)], input_bits).unwrap_err();
            assert!(
                refused.0.contains(&format!("made for one of {made_for}")),
                "{input_bits}: {refused}"
            );
        }
        for input_bits in [7, 17] {
            let refused = Model::reading(vec![narrow("r", "x", "y", 8)], input_bits).unwrap_err();
            assert!(refused.0.contains("bits wide"), "{input_bits}: {refused}");
        }
        // Token ids are never a wide tensor: an embedding reads int8 alone,
        // which ids are counted as.
        let embedded = || -> Vec<Op> {
            vec![
                EmbeddingOp::new("e", "ids", "e1", [6, 2], n / 2, vec![1; 12])
                    .unwrap()
                    .into(),
                narrow("r", "e1", "y", 8),
            ]
        };
        assert!(Model::new(embedded()).is_ok());
        let refused = Model::reading(embedded(), 12).unwrap_err();
        assert!(refused.0.contains("made for one of 8"), "{refused}");
        // What reads its width, and a wide output.
        let model = Model::reading(vec![narrow("r", "x", "y", 12)], 12).unwrap();
        assert_eq!((model.input_bits(), model.output_bits()), (12, 8));
        let model = Model::new(vec![wide()]).unwrap();
        assert_eq!((model.input_bits(), model.output_bits()), (8, 12));
        assert_eq!(model.quantization(), crate::model::QUANTIZATION_V1);
    }

    #[test]
    fn a_commitment_with_other_widths_is_refused() {
        let f = wide_stream(Matmul::Rows);
        let proof = f.prove_honest();
        type Edit = fn(&mut TableSpec) -> bool;
        let edits: [(&str, Edit); 7] = [
            ("a rescale's width", |t| match t {
                TableSpec::Rescale { bits: b @ 12, .. } => {
                    *b = 13;
                    true
                }
                _ => false,
            }),
            ("a rescale at int8", |t| match t {
                TableSpec::Rescale { bits: b @ 12, .. } => {
                    *b = 8;
                    true
                }
                _ => false,
            }),
            ("an add's width", |t| match t {
                TableSpec::Add { bits, .. } => {
                    *bits = 13;
                    true
                }
                _ => false,
            }),
            ("an add's distance", |t| match t {
                TableSpec::Add { distance_bits, .. } => {
                    *distance_bits = 8;
                    true
                }
                _ => false,
            }),
            ("a scaled add's input", |t| match t {
                TableSpec::ScaledAdd { bits_b, .. } => {
                    *bits_b = 12;
                    true
                }
                _ => false,
            }),
            ("an activation table's width", |t| match t {
                TableSpec::Activation { bits: b @ 13, .. } => {
                    *b = 14;
                    true
                }
                _ => false,
            }),
            ("a wide activation table at int8", |t| match t {
                TableSpec::Activation { bits: b @ 12, .. } => {
                    *b = 8;
                    true
                }
                _ => false,
            }),
        ];
        for (what, edit) in edits {
            let mut commitment = f.commitment.clone();
            let edited = commitment
                .tables
                .iter_mut()
                .map(edit)
                .filter(|&e| e)
                .count();
            assert_eq!(edited, 1, "{what}");
            assert!(
                verify(&commitment, &f.io, proof.clone()).is_err(),
                "{what} was accepted"
            );
        }
        // And the spec it names must be the tables'.
        let mut commitment = f.commitment.clone();
        commitment.quantization = "tinystark-quant-v0".into();
        let refused = verify(&commitment, &f.io, proof).unwrap_err();
        assert!(matches!(refused, VerifyError::Commitment(_)), "{refused}");
    }

    // ---- layer normalization of a wide tensor -----------------------------

    /// A dense layer of one input that writes a wide tensor of `channels` by
    /// the positions, each element chosen through its bias, and a layer
    /// normalization of it, through ReLU, which is the model's output. The
    /// elements of position `p` are below `magnitudes[p]` in size.
    fn wide_ln_fixture(channels: usize, magnitudes: &[i64], gain: Vec<i32>, shift: u32) -> Fixture {
        let positions = magnitudes.len();
        let n = channels * positions;
        let mut rng = Lcg(7);
        let value = |at: usize, rng: &mut Lcg| -> i64 {
            let top = magnitudes[at % positions];
            match rng.next() % 5 {
                0 => top,
                1 => -top,
                _ => (rng.next() as i64).rem_euclid(2 * top + 1) - top,
            }
        };
        let bias: Vec<i32> = (0..n).map(|at| 2 * value(at, &mut rng) as i32).collect();
        let dense = LinearOp::dense("fc", 1, n, 1, vec![0; n], bias, identity_table())
            .unwrap()
            .with_widths(8, 16)
            .unwrap();
        let norm = NormOp::wide("ln", "y", "z", positions, gain, shift, 16, relu_table()).unwrap();
        fixture_of(
            Model::new(vec![Op::from(dense), Op::from(norm)]).unwrap(),
            vec![3],
        )
    }

    /// Eight channels at four positions, of sizes that shift them by
    /// nothing, nothing, two and six; gains that saturate some
    /// quotients and leave others in range.
    fn wide_ln() -> Fixture {
        let gain = vec![40, -40, 300, 2000, -2000, 7, 1000, -300];
        wide_ln_fixture(8, &[3, 200, 3000, 30000], gain, 2)
    }

    /// 1,500 channels at two positions, the second shifted by 14.
    fn wide_ln_deep() -> Fixture {
        // Gains that are multiples of 16, for which 2^27 times the gain is
        // small modulo p: see the second answers of a shifted numerator.
        let gain = (0..1500)
            .map(|k| if k % 2 == 0 { 96 } else { -80 })
            .collect();
        wide_ln_fixture(1500, &[3, 32000], gain, 0)
    }

    fn wide_ln_op(f: &Fixture) -> &NormOp {
        let Op::Norm(norm) = &f.model.ops[1] else {
            unreachable!("the fixture's second operation is its layer normalization")
        };
        norm
    }

    /// Lays out the layer normalization's tables from `values`, edited, and
    /// attempts a proof of the output the values give.
    fn attempt_wide_norm(f: &Fixture, edit: impl FnOnce(&mut wide_norm::Values)) -> Outcome {
        attempt_wide(f, edit, |_| {})
    }

    /// The same, with the laid out columns edited too.
    fn attempt_wide(
        f: &Fixture,
        edit: impl FnOnce(&mut wide_norm::Values),
        columns: impl FnOnce(&mut LayerTrace),
    ) -> Outcome {
        let op = wide_ln_op(f);
        let mut values = wide_norm::values(op, f.witness.tensor(1), &f.witness.layers[1]);
        edit(&mut values);
        let mut traces = f.traces.clone();
        let lens = (
            traces.layers[1].wide_norm[0].len(),
            traces.layers[1].wide_root[0].len(),
        );
        traces.layers[1] = wide_norm::lay_out(op, &values, lens.0, lens.1);
        columns(&mut traces.layers[1]);
        traces.recount_multiplicities(&f.model);
        let mut io = f.io.clone();
        for (row, e) in values.elements.iter().enumerate() {
            let (position, k) = (row / op.channels, row % op.channels);
            io.output[k * op.positions + position] = e.y as i8 as i32;
        }
        f.attempt(&io, &traces)
    }

    /// An element's numerator, remainder and quotient for its position's
    /// shift, as the spec computes them: what an honest prover would put
    /// there were that shift the position's.
    fn requotient(op: &NormOp, values: &mut wide_norm::Values, position: usize) {
        let p = values.positions[position];
        let t = p.shift.min(15);
        let [power, _, half, _] = crate::air::wide_shift_values(t);
        let divisor = wide_norm::divisor_of(op, &p);
        for k in 0..op.channels {
            let e = &mut values.elements[position * op.channels + k];
            let z = (e.z_lo + 256 * e.z_hi).rem_euclid(P as i64);
            let whole = op.channels as i64 * z - p.sum + half;
            (e.numerator, e.remainder) = (whole.div_euclid(power), whole.rem_euclid(power));
            quotient(op, e, k, divisor);
        }
    }

    /// An element's saturated quotient and output from its numerator.
    fn quotient(op: &NormOp, e: &mut wide_norm::Element, k: usize, divisor: i64) {
        let q = (2 * e.numerator * op.gain[k] as i64 + divisor).div_euclid(2 * divisor);
        e.y_sat = q.clamp(-128, 127);
        e.y = op.table[(e.y_sat + 128) as usize] as i64;
    }

    #[test]
    fn honest_wide_layer_normalizations_verify() {
        for (f, shifts) in [(wide_ln(), vec![0, 0, 2, 6]), (wide_ln_deep(), vec![0, 14])] {
            let op = wide_ln_op(&f);
            let values = wide_norm::values(op, f.witness.tensor(1), &f.witness.layers[1]);
            let found: Vec<u32> = values.positions.iter().map(|p| p.shift).collect();
            assert_eq!(found, shifts);
            let pre = &f.witness.layers[1].pre;
            // The small fixture saturates on both sides.
            assert!(shifts.len() == 2 || (pre.contains(&127) && pre.contains(&-128)));
            assert!(pre.iter().any(|&q| (-100..100).contains(&q) && q != 0));
            assert_eq!(f.commitment.quantization, "tinystark-quant-v1");
            assert!(f
                .commitment
                .tables
                .iter()
                .any(|t| matches!(t, TableSpec::LayerNorm { wide: true, .. })));
            assert!(f
                .commitment
                .tables
                .iter()
                .any(|t| matches!(t, TableSpec::Root { wide: true, .. })));
            assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
            // The tables laid out from the values are the ones built.
            let laid = attempt_wide_norm(&f, |_| {});
            assert!(matches!(laid, Accepted), "{laid:?}");
        }
    }

    /// A false byte: the element is still what its two bytes add up to, and
    /// every sum follows them, but a byte is not a byte.
    #[test]
    fn a_false_byte_is_rejected() {
        let f = wide_ln();
        for row in [3, 17, 30] {
            let outcome = attempt_wide_norm(&f, |v| {
                let e = &mut v.elements[row];
                assert!(e.z_hi > 0);
                (e.z_lo, e.z_hi) = (e.z_lo + 256, e.z_hi - 1);
            });
            assert!(sum_check_rejects(&outcome), "row {row}: {outcome:?}");
        }
    }

    /// The root table given other sums than the elements' bytes add up to,
    /// any of the three, or the elements another sum than theirs.
    #[test]
    fn a_false_wide_sum_is_rejected() {
        let f = wide_ln();
        for position in 0..4 {
            for i in 0..3 {
                let outcome = attempt_wide_norm(&f, |v| {
                    let mut sums = [0; 3];
                    let n = 8;
                    for e in &v.elements[position * n..(position + 1) * n] {
                        sums[0] += e.z_lo * e.z_lo;
                        sums[1] += e.z_lo * e.z_hi;
                        sums[2] += e.z_hi * e.z_hi;
                    }
                    sums[i] += 1;
                    v.positions[position].sums = Some(sums);
                });
                assert!(sum_check_rejects(&outcome), "{position} {i}: {outcome:?}");
            }
            let outcome = attempt_wide_norm(&f, |v| v.positions[position].sum += 1);
            assert!(!matches!(outcome, Accepted), "{position}: {outcome:?}");
        }
    }

    /// A false root, with every quotient of its position as that root would
    /// give it: the root's equation in bytes does not hold within its
    /// bounds.
    #[test]
    fn a_false_wide_root_is_rejected() {
        for f in [wide_ln(), wide_ln_deep()] {
            let op = wide_ln_op(&f);
            for position in 0..op.positions {
                for step in [-1, 1] {
                    let outcome = attempt_wide_norm(&f, |v| {
                        let p = &mut v.positions[position];
                        p.root += step;
                        p.shift = op.position_shift(p.root);
                        requotient(op, v, position);
                    });
                    assert!(
                        sum_check_rejects(&outcome),
                        "{position} {step}: {outcome:?}"
                    );
                }
            }
        }
    }

    /// Another shift than the position's, at each edge, with every quotient
    /// of the position as that shift would give it: the shifted divisor is
    /// then not of 12 bits with its top bit set, or not below 2^12.
    #[test]
    fn another_shift_than_the_positions_is_rejected() {
        for f in [wide_ln(), wide_ln_deep()] {
            let op = wide_ln_op(&f);
            for position in 0..op.positions {
                let t = wide_norm::values(op, f.witness.tensor(1), &f.witness.layers[1]).positions
                    [position]
                    .shift;
                for other in [t.wrapping_sub(1), t + 1] {
                    if other > 15 {
                        continue;
                    }
                    let outcome = attempt_wide_norm(&f, |v| {
                        v.positions[position].shift = other;
                        requotient(op, v, position);
                    });
                    assert!(
                        sum_check_rejects(&outcome),
                        "{position}: {t} as {other}: {outcome:?}"
                    );
                }
            }
        }
    }

    /// The second answer the field allows a shifted numerator: 2^t times
    /// 2^(31 - t) is 1 modulo p, so N' + 2^(31 - t), with a remainder one
    /// less, satisfies the numerator's equation. At t = 14 it is within N''s
    /// 19 bits; the bound by the shift is what refuses it.
    #[test]
    fn a_second_quotient_two_to_the_thirty_one_less_t_away_is_rejected() {
        let f = wide_ln_deep();
        let op = wide_ln_op(&f);
        let values = wide_norm::values(op, f.witness.tensor(1), &f.witness.layers[1]);
        let position = 1;
        assert_eq!(values.positions[position].shift, 14);
        let p = values.positions[position];
        let divisor = ((p.root + 1) >> p.shift) << op.shift;
        let rows = position * op.channels..(position + 1) * op.channels;
        let row = rows
            .clone()
            .find(|&row| values.elements[row].remainder > 0)
            .expect("an element with a remainder");
        let k = row - rows.start;
        let outcome = attempt_wide_norm(&f, |v| {
            let e = &mut v.elements[row];
            e.numerator += 1 << (31 - 14);
            e.remainder -= 1;
            assert!(e.numerator + (1 << 18) < 1 << 19);
            quotient(op, e, k, divisor);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// A false quotient, one off either way, where it saturates and where it
    /// does not, at a position shifted by nothing and at one shifted.
    #[test]
    fn a_false_wide_quotient_is_rejected() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let values = wide_norm::values(op, f.witness.tensor(1), &f.witness.layers[1]);
        let mut tried = 0;
        for (row, e) in values.elements.iter().enumerate() {
            let shifted = values.positions[row / op.channels].shift > 0;
            let saturated = e.y_sat.abs() >= 127;
            if !(row % 3 == 0 || saturated) {
                continue;
            }
            for step in [-1, 1] {
                let y_sat = e.y_sat + step;
                if !(-128..=127).contains(&y_sat) {
                    continue;
                }
                let outcome = attempt_wide_norm(&f, |v| {
                    let e = &mut v.elements[row];
                    e.y_sat = y_sat;
                    e.y = op.table[(y_sat + 128) as usize] as i64;
                });
                assert!(
                    !matches!(outcome, Accepted),
                    "{row} ({shifted}): {outcome:?}"
                );
                tried += 1;
            }
        }
        assert!(tried > 20);
    }

    #[test]
    fn a_wide_layer_normalization_beyond_its_bounds_is_refused_at_setup() {
        let ok = |n: usize, gain: i32, shift: u32, bits: u32| {
            NormOp::wide(
                "ln",
                "x",
                "y",
                1,
                vec![gain; n],
                shift,
                bits,
                identity_table(),
            )
        };
        // 2,047 channels of 16 bits, not 2,048.
        assert!(ok(2047, 1, 0, 16).is_ok());
        assert!(ok(2048, 1, 0, 16).unwrap_err().0.contains("52 bits"));
        assert!(ok(4095, 1, 0, 15).is_ok());
        // Gains up to about 4,093 at 1,024 channels, as the spec has it.
        assert!(ok(1024, 4000, 0, 16).is_ok());
        assert!(ok(1024, 4200, 0, 16).is_err());
        // Not a wide tensor.
        assert!(ok(8, 1, 0, 8).is_err());
        assert!(ok(8, 1, 0, 17).is_err());
        // An int8 layer normalization does not read a wide tensor.
        let dense = LinearOp::dense("fc", 1, 8, 1, vec![0; 8], vec![0; 8], identity_table())
            .unwrap()
            .with_widths(8, 12)
            .unwrap();
        let norm = NormOp::new(
            "ln",
            "y",
            "z",
            1,
            vec![1; 8],
            vec![1; 8],
            0,
            identity_table(),
        )
        .unwrap();
        let refused = Model::new(vec![Op::from(dense), Op::from(norm)]).unwrap_err();
        assert!(refused.0.contains("made for one of 8"), "{refused}");
    }

    #[test]
    fn a_wide_layer_normalizations_tables_must_be_of_one_kind() {
        let f = wide_ln();
        let proof = f.prove_honest();
        for flip in [true, false] {
            let mut commitment = f.commitment.clone();
            for t in &mut commitment.tables {
                match t {
                    TableSpec::Root { wide, .. } if flip => *wide = false,
                    TableSpec::LayerNorm { wide, .. } if !flip => *wide = false,
                    _ => {}
                }
            }
            let refused = verify(&commitment, &f.io, proof.clone()).unwrap_err();
            assert!(matches!(refused, VerifyError::Commitment(_)), "{refused}");
        }
    }

    use crate::air::{
        WIDE_DIVISOR_PLAN, WIDE_NUMERATOR_OFFSET, WIDE_NUMERATOR_PLAN, WIDE_REMAINDER_PLAN,
        WIDE_SUM_PLAN,
    };

    /// Writes `value`'s limbs into a set of limb columns at a row.
    fn set_wide_limbs(columns: &mut [Vec<M31>], at: usize, plan: LimbPlan, row: usize, value: i64) {
        for (i, limb) in decompose(value, plan).into_iter().enumerate() {
            columns[at + i][row] = limb;
        }
    }

    fn wide_values(f: &Fixture) -> wide_norm::Values {
        wide_norm::values(wide_ln_op(f), f.witness.tensor(1), &f.witness.layers[1])
    }

    /// A position made again from its elements' bytes: its sum, its root and
    /// shift, and every quotient, as the spec gives them for those bytes.
    fn refit(op: &NormOp, values: &mut wide_norm::Values, position: usize) {
        let n = op.channels;
        let z: Vec<i64> = values.elements[position * n..(position + 1) * n]
            .iter()
            .map(|e| e.z_lo + 256 * e.z_hi)
            .collect();
        let sum: i64 = z.iter().sum();
        let squares: i128 = z.iter().map(|&z| (z as i128).pow(2)).sum();
        let root = ((n as i128 * squares - (sum as i128).pow(2)) as u64).isqrt() as i64;
        let p = &mut values.positions[position];
        (p.sum, p.root, p.shift) = (sum, root, op.position_shift(root));
        requotient(op, values, position);
    }

    /// An element's quotient again, for its own position's divisor.
    fn requotient_one(op: &NormOp, values: &mut wide_norm::Values, row: usize) {
        let p = values.elements[row]
            .own
            .unwrap_or(values.positions[row / op.channels]);
        let divisor = wide_norm::divisor_of(op, &p);
        quotient(op, &mut values.elements[row], row % op.channels, divisor);
    }

    /// The element is not the value its two bytes make: one more, with its
    /// position made again from the bytes.
    #[test]
    fn an_element_must_be_its_two_bytes() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        for row in [2, 13, 27] {
            let outcome = attempt_wide_norm(&f, |v| {
                let e = &mut v.elements[row];
                assert!(e.z_lo < 255);
                e.z_lo += 1;
                refit(op, v, row / op.channels);
            });
            assert!(matches!(outcome, Refused), "row {row}: {outcome:?}");
        }
    }

    /// A running sum changed on a row inside a position, where only its own
    /// equation sees it.
    #[test]
    fn a_positions_running_sums_must_follow_its_bytes() {
        let f = wide_ln();
        for column in [
            wide_norm::SUM_SO_FAR,
            wide_norm::S0,
            wide_norm::S1,
            wide_norm::S2,
        ] {
            let outcome = attempt_wide(&f, |_| {}, |t| t.wide_norm[column][3] += m31(1));
            assert!(matches!(outcome, Refused), "{column}: {outcome:?}");
        }
    }

    /// One row of a position holding another divisor, or another shift,
    /// than its position, with its quotient as those would give it.
    #[test]
    fn a_positions_values_are_the_same_on_each_of_its_rows() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let row = 2 * op.channels + 3;
        type Edit = fn(&NormOp, &mut wide_norm::Position);
        let edits: [Edit; 2] = [
            |op, p| p.divisor = Some(wide_norm::divisor_of(op, p) + 4),
            |_, p| p.shift += 1,
        ];
        for edit in edits {
            let outcome = attempt_wide_norm(&f, |v| {
                let mut own = v.positions[2];
                edit(op, &mut own);
                let e = &mut v.elements[row];
                let z = e.z_lo + 256 * e.z_hi;
                let [power, _, half, _] = crate::air::wide_shift_values(own.shift);
                let whole = op.channels as i64 * z - own.sum + half;
                (e.numerator, e.remainder) = (whole.div_euclid(power), whole.rem_euclid(power));
                e.own = Some(own);
                requotient_one(op, v, row);
            });
            assert!(matches!(outcome, Refused), "{outcome:?}");
        }
    }

    /// A position's sum one more than its elements', with its root and every
    /// quotient as that sum would give them.
    #[test]
    fn a_positions_sum_must_be_its_elements() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let n = op.channels;
        for position in 0..op.positions {
            let outcome = attempt_wide_norm(&f, |v| {
                let z: Vec<i64> = v.elements[position * n..(position + 1) * n]
                    .iter()
                    .map(|e| e.z_lo + 256 * e.z_hi)
                    .collect();
                let squares: i128 = z.iter().map(|&z| (z as i128).pow(2)).sum();
                let p = &mut v.positions[position];
                p.sum += 1;
                p.root = ((n as i128 * squares - (p.sum as i128).pow(2)) as u64).isqrt() as i64;
                p.shift = op.position_shift(p.root);
                requotient(op, v, position);
            });
            assert!(matches!(outcome, Refused), "{position}: {outcome:?}");
        }
    }

    /// The numerator one less and the remainder 2^t more, at a position
    /// shifted by two: the remainder is then not below 2^t, which only its
    /// check scaled by 2^(15 - t) sees. With 2^(15 - t) other than the one
    /// 2^t gives, or the scaled copy other than the remainder's, a
    /// constraint refuses it.
    #[test]
    fn a_shifts_remainder_of_two_to_the_t_or_more_is_rejected() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        assert_eq!(wide_values(&f).positions[2].shift, 2);
        let row = 2 * op.channels + 1;
        let forge = |v: &mut wide_norm::Values| {
            let e = &mut v.elements[row];
            (e.numerator, e.remainder) = (e.numerator - 1, e.remainder + 4);
            requotient_one(op, v, row);
        };
        let remainder = wide_values(&f).elements[row].remainder + 4;
        let outcome = attempt_wide_norm(&f, forge);
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
        let scaled = wide_norm::SCALED_REMAINDER;
        let outcome = attempt_wide(&f, forge, |t| {
            t.wide_norm[wide_norm::COMPLEMENT][row] = m31(1);
            set_wide_limbs(
                &mut t.wide_norm,
                scaled,
                WIDE_REMAINDER_PLAN,
                row,
                remainder,
            );
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
        let outcome = attempt_wide(&f, forge, |t| {
            set_wide_limbs(&mut t.wide_norm, scaled, WIDE_REMAINDER_PLAN, row, 0);
        });
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// The second quotient 2^(31 - t) away, with the bound's limbs those of
    /// the honest numerator: the bound's equation refuses it.
    #[test]
    fn a_shifted_numerators_bound_must_be_its_own() {
        let f = wide_ln_deep();
        let op = wide_ln_op(&f);
        let values = wide_values(&f);
        let row = (op.channels..2 * op.channels)
            .find(|&row| values.elements[row].remainder > 0)
            .unwrap();
        let honest = values.elements[row].numerator * 32 + WIDE_NUMERATOR_OFFSET;
        let outcome = attempt_wide(
            &f,
            |v| {
                let e = &mut v.elements[row];
                (e.numerator, e.remainder) = (e.numerator + (1 << 17), e.remainder - 1);
                requotient_one(op, v, row);
            },
            |t| {
                set_wide_limbs(
                    &mut t.wide_norm,
                    wide_norm::BOUNDED,
                    WIDE_NUMERATOR_PLAN,
                    row,
                    honest,
                )
            },
        );
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// A numerator one more, with its remainder as it was and its quotient
    /// as that numerator gives it.
    #[test]
    fn a_shifted_numerator_must_satisfy_its_equation() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        for row in [1, 12, 21, 30] {
            let outcome = attempt_wide_norm(&f, |v| {
                v.elements[row].numerator += 1;
                requotient_one(op, v, row);
            });
            assert!(matches!(outcome, Refused), "{row}: {outcome:?}");
        }
    }

    /// A quotient one off, with the distance it then has outside its range
    /// given as zero: the division's equation for it refuses it.
    #[test]
    fn a_quotients_distances_must_be_its_own() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let plan = LimbPlan::new(op.bound.bits);
        let values = wide_values(&f);
        let row = values
            .elements
            .iter()
            .position(|e| (-100..100).contains(&e.y_sat) && e.y_sat != 0)
            .unwrap();
        for (step, at) in [(1, wide_norm::ABOVE), (-1, wide_norm::ABOVE + plan.n_limbs)] {
            let outcome = attempt_wide(
                &f,
                |v| {
                    let e = &mut v.elements[row];
                    e.y_sat += step;
                    e.y = op.table[(e.y_sat + 128) as usize] as i64;
                },
                |t| set_wide_limbs(&mut t.wide_norm, at, plan, row, 0),
            );
            assert!(matches!(outcome, Refused), "{step}: {outcome:?}");
        }
    }

    /// A false root with its distance a given in range, and one with the
    /// distance on the other side given as zero: the equation in bytes, and
    /// the one that ties the two distances to the root, refuse them.
    #[test]
    fn a_false_root_with_its_distances_in_range_is_refused() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        for position in 0..op.positions {
            let false_root = |v: &mut wide_norm::Values, step: i64| {
                let p = &mut v.positions[position];
                p.root += step;
                p.shift = op.position_shift(p.root);
                requotient(op, v, position);
            };
            let outcome = attempt_wide_norm(&f, |v| {
                false_root(v, 1);
                v.positions[position].distance = Some(0);
            });
            assert!(matches!(outcome, Refused), "{position} +1: {outcome:?}");
            let below = wide_norm::ROOT_BELOW;
            let outcome = attempt_wide(
                &f,
                |v| false_root(v, -1),
                |t| set_wide_limbs(&mut t.wide_root, below, WIDE_SUM_PLAN, position, 0),
            );
            assert!(matches!(outcome, Refused), "{position} -1: {outcome:?}");
        }
    }

    /// Selectors that are not bits but give every value one shift gives:
    /// -2, 7, -7 and 2 on shifts 1 to 4 add up to nothing in each, and to
    /// nothing in all.
    #[test]
    fn selectors_that_are_not_bits_are_refused() {
        let f = wide_ln();
        for position in 0..4 {
            let outcome = attempt_wide(
                &f,
                |_| {},
                |t| {
                    for (i, h) in [-2i64, 7, -7, 2].into_iter().enumerate() {
                        let cell = &mut t.wide_root[wide_norm::ROOT_SELECTORS + 1 + i][position];
                        *cell += felt(h);
                    }
                },
            );
            assert!(matches!(outcome, Refused), "{position}: {outcome:?}");
        }
    }

    /// A divisor that is not the root's: a shifted divisor one more, with
    /// its remainder given as zero, and a divisor one more than the shifted
    /// divisor gives. Every quotient of the position is as it would give.
    #[test]
    fn a_divisor_not_from_its_root_is_refused() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        for position in 0..op.positions {
            let outcome = attempt_wide(
                &f,
                |v| {
                    let p = &mut v.positions[position];
                    p.shifted = Some(wide_norm::shifted_of(p) + 1);
                    requotient(op, v, position);
                },
                |t| {
                    for at in [wide_norm::ROOT_REMAINDER, wide_norm::ROOT_SCALED_REMAINDER] {
                        set_wide_limbs(&mut t.wide_root, at, WIDE_REMAINDER_PLAN, position, 0);
                    }
                },
            );
            assert!(
                matches!(outcome, Refused),
                "{position} shifted: {outcome:?}"
            );
            let outcome = attempt_wide_norm(&f, |v| {
                let p = &mut v.positions[position];
                p.divisor = Some(wide_norm::divisor_of(op, p) + 1);
                requotient(op, v, position);
            });
            assert!(
                matches!(outcome, Refused),
                "{position} divisor: {outcome:?}"
            );
        }
    }

    /// The shifted divisor one less and its remainder 2^t more, where that
    /// is still at least 2^11: only the remainder's scaled check sees it,
    /// and with the scaled copy other than the remainder's, its equation.
    #[test]
    fn a_roots_remainder_of_two_to_the_t_or_more_is_rejected() {
        let mut tried = 0;
        for f in [wide_ln(), wide_ln_deep()] {
            let op = wide_ln_op(&f);
            let values = wide_values(&f);
            for (position, p) in values.positions.iter().enumerate() {
                let shifted = wide_norm::shifted_of(p);
                if p.shift == 0 || shifted < (1 << 11) + 1 {
                    continue;
                }
                let forge = |v: &mut wide_norm::Values| {
                    v.positions[position].shifted = Some(shifted - 1);
                    requotient(op, v, position);
                };
                let outcome = attempt_wide_norm(&f, forge);
                assert!(sum_check_rejects(&outcome), "{position}: {outcome:?}");
                let scaled = wide_norm::ROOT_SCALED_REMAINDER;
                let outcome = attempt_wide(&f, forge, |t| {
                    set_wide_limbs(&mut t.wide_root, scaled, WIDE_REMAINDER_PLAN, position, 0);
                });
                assert!(matches!(outcome, Refused), "{position}: {outcome:?}");
                tried += 1;
            }
        }
        assert!(tried > 0);
    }

    /// Another shift, one more than the position's, with its shifted
    /// divisor's distance from its least given as zero: the equation that
    /// defines that distance refuses it.
    #[test]
    fn a_shifted_divisor_below_its_least_is_refused() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let least = wide_norm::ROOT_LEAST;
        for position in 0..op.positions {
            let outcome = attempt_wide(
                &f,
                |v| {
                    v.positions[position].shift += 1;
                    requotient(op, v, position);
                },
                |t| set_wide_limbs(&mut t.wide_root, least, WIDE_DIVISOR_PLAN, position, 0),
            );
            assert!(matches!(outcome, Refused), "{position}: {outcome:?}");
        }
    }

    /// The field's second answers to a shifted numerator's equation, found
    /// by search, at the position of 1,500 channels shifted by 14.
    ///
    /// By remainder: every remainder `s * 2^(t + 16)` modulo p, whose scaled
    /// copy is `s`, below 2^15, with the numerator that then satisfies the
    /// equation. None but the honest one has that numerator and its bound in
    /// range, so the remainder's own range check is not what refuses one;
    /// the search shows it, and the check stays, as the design has it.
    ///
    /// By numerator: one 512 * 2^(31 - t) more, with a remainder 512 less,
    /// whose bound by the shift is then one more than the honest one's
    /// modulo p. With a quotient whose division holds modulo p it passes
    /// every check but the numerator's range, which refuses it.
    #[test]
    fn the_second_answers_of_a_shifted_numerator_are_rejected() {
        let f = wide_ln_deep();
        let op = wide_ln_op(&f);
        let values = wide_values(&f);
        let p = values.positions[1];
        assert_eq!(p.shift, 14);
        let field = |v: i128| -> i64 {
            let v = v.rem_euclid(P as i128) as i64;
            if v > P as i64 / 2 {
                v - P as i64
            } else {
                v
            }
        };
        let divisor = wide_norm::divisor_of(op, &p);
        let bits = op.bound.bits;
        // A quotient whose division holds modulo p, if there is one.
        let quotient_of = |numerator: i64, k: usize| -> Option<i64> {
            (-128..=127).find(|&y| {
                let rest = field(
                    2 * numerator as i128 * op.gain[k] as i128 + divisor as i128
                        - 2 * y as i128 * divisor as i128,
                );
                let below = field(2 * divisor as i128 - 1 - rest as i128);
                (y == -128 || (0..1 << bits).contains(&rest))
                    && (y == 127 || (0..1 << bits).contains(&below))
            })
        };
        let small = |v: i64| (-(1 << 18)..1 << 18).contains(&v);
        let mut found = None;
        'search: for row in op.channels..2 * op.channels {
            let e = values.elements[row];
            let whole = e.numerator as i128 * (1 << 14) + e.remainder as i128;
            for scaled in 0..1i64 << 15 {
                let remainder = field(scaled as i128 * (1 << 30));
                if remainder == e.remainder {
                    continue;
                }
                let numerator = field((whole - remainder as i128) * (1 << 17));
                if small(numerator) && small(numerator * 32) {
                    if let Some(y) = quotient_of(numerator, row - op.channels) {
                        found = Some((row, numerator, remainder, y));
                        break 'search;
                    }
                }
            }
        }
        assert_eq!(found, None);
        let row = (op.channels..2 * op.channels)
            .find(|&row| {
                let e = values.elements[row];
                e.remainder >= 512
                    && quotient_of(e.numerator + (1 << 26), row - op.channels).is_some()
            })
            .expect("a second answer by numerator");
        let outcome = attempt_wide_norm(&f, |v| {
            let e = &mut v.elements[row];
            (e.numerator, e.remainder) = (e.numerator + (1 << 26), e.remainder - 512);
            e.y_sat = quotient_of(e.numerator, row - op.channels).unwrap();
            e.y = op.table[(e.y_sat + 128) as usize] as i64;
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// Two selectors set, 2^0 and 2^1, where their sum is not held to 1:
    /// the position's values are then 2^t = 3, 2^max(0, t-9) = 2 and
    /// floor(2^(t-1)) = 1, and the shifted divisor a third of the root's
    /// next. Nine channels of 0 but one of 1 have the root 2, and every
    /// shifted numerator `9x / 3` with no remainder, so the forgery holds
    /// everywhere but there, and its quotients are not the honest ones.
    #[test]
    fn selectors_that_are_not_one_are_refused() {
        let x = [0i64, 0, 0, 0, 0, 0, 0, 0, 1];
        let bias: Vec<i32> = x.iter().map(|&v| 2 * v as i32).collect();
        let dense = LinearOp::dense("fc", 1, 9, 1, vec![0; 9], bias, identity_table())
            .unwrap()
            .with_widths(8, 16)
            .unwrap();
        let norm = NormOp::wide("ln", "y", "z", 1, vec![300; 9], 0, 16, identity_table()).unwrap();
        let f = fixture_of(
            Model::new(vec![Op::from(dense), Op::from(norm)]).unwrap(),
            vec![3],
        );
        assert_eq!(f.witness.layers[1].root, [2]);
        let op = wide_ln_op(&f);
        let plan = LimbPlan::new(op.bound.bits);
        let complement = m31(1 << 15) * m31(3).inverse();
        let mut elements = wide_values(&f).elements;
        for (k, e) in elements.iter_mut().enumerate() {
            (e.numerator, e.remainder) = (3 * x[k], 0);
            quotient(op, e, k, 1);
        }
        let forged: Vec<i64> = elements.iter().map(|e| e.y_sat).collect();
        let outcome = attempt_wide(
            &f,
            |v| v.elements = elements.clone(),
            |t| {
                for k in 0..9 {
                    let n = &mut t.wide_norm;
                    for (column, value) in [
                        (wide_norm::POWER, 3),
                        (wide_norm::SCALED, 2),
                        (wide_norm::HALF, 1),
                        (wide_norm::DIVISOR, 1),
                    ] {
                        n[column][k] = m31(value);
                    }
                    n[wide_norm::COMPLEMENT][k] = complement;
                    let numerator = 3 * x[k];
                    set_wide_limbs(
                        n,
                        wide_norm::BOUNDED,
                        WIDE_NUMERATOR_PLAN,
                        k,
                        2 * numerator + WIDE_NUMERATOR_OFFSET,
                    );
                    let y = forged[k];
                    let rest = 2 * numerator * 300 + 1 - 2 * y;
                    set_wide_limbs(
                        n,
                        wide_norm::ABOVE,
                        plan,
                        k,
                        if y == -128 { rest.max(0) } else { rest },
                    );
                    let below = 1 - rest;
                    set_wide_limbs(
                        n,
                        wide_norm::ABOVE + plan.n_limbs,
                        plan,
                        k,
                        if y == 127 { below.max(0) } else { below },
                    );
                }
                let r = &mut t.wide_root;
                for i in 0..2 {
                    r[wide_norm::ROOT_SELECTORS + i][0] = m31(1);
                }
                set_wide_limbs(r, wide_norm::ROOT_SHIFTED, WIDE_DIVISOR_PLAN, 0, 1);
                set_wide_limbs(r, wide_norm::ROOT_LEAST, WIDE_DIVISOR_PLAN, 0, 0);
                r[wide_norm::ROOT_DIVISOR][0] = m31(1);
            },
        );
        assert_ne!(
            forged, f.witness.layers[1].pre,
            "the forgery says something else"
        );
        assert!(matches!(outcome, Refused), "{outcome:?}");
    }

    /// A low byte one more, and the high byte whatever the field then makes
    /// it, searched for one whose position's sums of the bytes' products
    /// stay below 2^27: with them the variance is not the elements', and a
    /// root of it, with every quotient that root gives, passes every check
    /// but the high byte's range.
    #[test]
    fn a_high_byte_that_is_not_a_byte_is_rejected() {
        let f = wide_ln();
        let op = wide_ln_op(&f);
        let n = op.channels;
        let values = wide_values(&f);
        let p = P as i64;
        let field = |v: i128| -> i64 { v.rem_euclid(p as i128) as i64 };
        let inverse = 1i128 << 23;
        let mut found = None;
        'search: for row in 0..values.elements.len() {
            let position = row / n;
            let e = values.elements[row];
            let z = e.z_lo + 256 * e.z_hi;
            for z_lo in 0..256 {
                if z_lo == e.z_lo {
                    continue;
                }
                let z_hi = field((z - z_lo) as i128 * inverse);
                let mut sums = [0i64; 3];
                for (k, other) in values.elements[position * n..(position + 1) * n]
                    .iter()
                    .enumerate()
                {
                    let (lo, hi) = match position * n + k == row {
                        true => (z_lo, z_hi),
                        false => (other.z_lo, other.z_hi),
                    };
                    for (sum, (a, b)) in sums.iter_mut().zip([(lo, lo), (lo, hi), (hi, hi)]) {
                        *sum = field(*sum as i128 + a as i128 * b as i128);
                    }
                }
                if sums.iter().all(|&s| s < 1 << 27) {
                    found = Some((row, z_lo, z_hi, sums));
                    break 'search;
                }
            }
        }
        let (row, z_lo, z_hi, [s0, s1, s2]) = found.expect("a high byte whose sums stay small");
        let position = row / n;
        let outcome = attempt_wide_norm(&f, |v| {
            (v.elements[row].z_lo, v.elements[row].z_hi) = (z_lo, z_hi);
            let p = &mut v.positions[position];
            let variance = n as i128 * (s0 as i128 + 512 * s1 as i128 + 65536 * s2 as i128)
                - (p.sum as i128).pow(2);
            assert!(variance >= 0);
            p.root = (variance as u64).isqrt() as i64;
            p.shift = op.position_shift(p.root);
            requotient(op, v, position);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    /// The roots the field alone allows: a root whose square is the
    /// variance less a distance from 0 to twice it, modulo p and not over
    /// the integers, found by search near the honest one. Each column of the
    /// equation in bytes then holds modulo p with carries the field gives,
    /// which are not below 2^14: their range refuses it.
    #[test]
    fn a_root_the_field_alone_allows_is_rejected() {
        let f = wide_ln_deep();
        let op = wide_ln_op(&f);
        let values = wide_values(&f);
        let position = 1;
        let p = values.positions[position];
        let n = op.channels as i128;
        let (mut s0, mut s1, mut s2) = (0i128, 0i128, 0i128);
        for e in &values.elements[position * op.channels..(position + 1) * op.channels] {
            s0 += (e.z_lo * e.z_lo) as i128;
            s1 += (e.z_lo * e.z_hi) as i128;
            s2 += (e.z_hi * e.z_hi) as i128;
        }
        let variance = n * (s0 + 512 * s1 + 65536 * s2) - (p.sum as i128).pow(2);
        assert_eq!((variance as u64).isqrt() as i64, p.root);
        let alias = (1..1 << 16)
            .flat_map(|step| [p.root - step, p.root + step])
            .find_map(|root| {
                let distance = (variance - (root as i128).pow(2)).rem_euclid(P as i128) as i64;
                (distance <= 2 * root && root < 1 << 26).then_some((root, distance))
            });
        let (root, distance) = alias.expect("a root the field alone allows");
        let outcome = attempt_wide_norm(&f, |v| {
            let q = &mut v.positions[position];
            (q.root, q.distance) = (root, Some(distance));
            q.shift = op.position_shift(root);
            requotient(op, v, position);
        });
        assert!(sum_check_rejects(&outcome), "{outcome:?}");
    }

    // ---- weights wider than int8: quantization spec v2 --------------------

    /// Weights of `bits` bits, with both ends of the width among them.
    fn weights_of(rng: &mut Lcg, bits: u32, count: usize) -> crate::model::Weights {
        let (low, span) = (-(1i64 << (bits - 1)), 1u64 << bits);
        let mut weight: Vec<i16> = (0..count)
            .map(|_| (low + (rng.next() % span) as i64) as i16)
            .collect();
        (weight[0], weight[1]) = (low as i16, (-low - 1) as i16);
        crate::model::Weights::wide(weight, bits)
    }

    /// A dense layer whose weights are of `bits` bits, reading int8.
    fn wide_weights(seed: u64, bits: u32, n_in: usize, n_out: usize, shift: u32) -> Fixture {
        let mut rng = Lcg(seed);
        let weight = weights_of(&mut rng, bits, n_in * n_out);
        let bias: Vec<i32> = (0..n_out)
            .map(|_| (rng.next() % 4001) as i32 - 2000)
            .collect();
        let x: Vec<i8> = (0..n_in).map(|_| rng.int8()).collect();
        let wiring = crate::model::MacWiring::dense(n_in, n_out);
        let table = relu_table();
        let op = LinearOp::new_wide(
            "fc", "x", "y", n_in, n_out, shift, weight, bias, wiring, table,
        )
        .unwrap();
        fixture_of(Model::single(op), x)
    }

    /// The first accumulator of a fixture's one layer, from its weights and
    /// its input, without the code that makes a witness.
    fn first_accumulator(f: &Fixture) -> i64 {
        let op = f.op();
        let row = &op.weight[..op.window()];
        op.bias[0] as i64
            + (0..op.window())
                .map(|k| row[k] as i64 * f.x[k] as i64)
                .sum::<i64>()
    }

    #[test]
    fn honest_proofs_of_wide_weights_verify() {
        // (bits, n_in, n_out, shift). The shifts leave quotients on both
        // sides of the int8 range, and take the remainder past one byte.
        let cases = [
            (9, 7, 9, 8),
            (12, 7, 9, 11),
            (12, 33, 5, 13),
            (16, 7, 9, 15),
            (16, 60, 4, 17),
        ];
        for (i, &(bits, n_in, n_out, shift)) in cases.iter().enumerate() {
            for matmul in Matmul::ALL {
                let f =
                    wide_weights(300 + i as u64, bits, n_in, n_out, shift).with_matmul(&[matmul]);
                let what = format!("({bits}, {n_in}, {n_out}, {shift}), {matmul:?}");
                // The weights are wide, and they are what was accumulated.
                assert!(
                    f.op().weight.iter().any(|&w| !(-128..128).contains(&w)),
                    "{what}"
                );
                assert_eq!(f.witness.layers[0].acc[0], first_accumulator(&f), "{what}");
                assert_eq!(f.model.quantization(), crate::model::QUANTIZATION_V2);
                assert_eq!(f.commitment.quantization, "tinystark-quant-v2", "{what}");
                let outcome = f.attempt(&f.io, &f.traces);
                assert!(matches!(outcome, Accepted), "{what}: {outcome:?}");
            }
        }
    }

    #[test]
    fn an_honest_convolution_of_wide_weights_verifies() {
        // With groups and without, a border that reads padding, 12 bits.
        for (groups, shape) in [
            (1, conv_shape(2, [6, 6], 3, [3, 3], [1, 1], [1, 1])),
            (2, conv_shape(4, [5, 5], 4, [3, 3], [1, 1], [1, 1])),
        ] {
            let mut rng = Lcg(310 + groups as u64);
            let weight = weights_of(&mut rng, 12, shape.c_out * shape.groups() / groups);
            let bias: Vec<i32> = vec![5; shape.c_out];
            let x: Vec<i8> = (0..shape.c_in * shape.h * shape.w)
                .map(|_| rng.int8())
                .collect();
            let table = relu_table();
            let op = LinearOp::grouped_conv_wide(
                "conv", "x", "y", shape, groups, 13, weight, bias, table,
            )
            .unwrap();
            let f = fixture_of(Model::single(op), x);
            assert_eq!(f.commitment.quantization, "tinystark-quant-v2");
            let outcome = f.attempt(&f.io, &f.traces);
            assert!(matches!(outcome, Accepted), "{groups} groups: {outcome:?}");
        }
    }

    /// What is refused of an int8 layer is refused of one with wide weights:
    /// a false output, an accumulator that is not the weights' sum, and a
    /// proof made with other weights of the same width.
    #[test]
    fn a_false_claim_about_wide_weights_is_not_accepted() {
        for matmul in Matmul::ALL {
            let f = wide_weights(301, 12, 7, 9, 11).with_matmul(&[matmul]);
            // Another output, with an honest witness.
            let mut io = f.io.clone();
            io.output[0] = io.output[0].wrapping_add(1);
            let outcome = f.attempt(&io, &f.traces);
            assert!(!matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // An accumulator one more than the weights give, with the
            // quotient and remainder that follow from it.
            let outcome = f.attempt_edit(|w, _| {
                w.acc[0] += 1;
                w.r[0] += 1;
            });
            assert!(!matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
            // One weight changed, within its width: another model. Its own
            // proof is honest, and is refused under this model's commitment.
            let mut other = f.model.clone();
            let weight = &mut other.ops[0].linear_mut().weight[5];
            *weight = if *weight == 2047 { 2046 } else { *weight + 1 };
            let prepared = ModelProver::new(&other, f.commitment.config).unwrap();
            assert_ne!(prepared.root(), f.commitment.preprocessed_root);
            let witness = ModelWitness::honest(&other, &f.x);
            let traces = build_traces(&other, &witness).unwrap();
            let proof = prepared.prove(&witness.public_io(), &traces).unwrap();
            assert!(matches!(
                verify(&f.commitment, &witness.public_io(), proof),
                Err(VerifyError::RootMismatch)
            ));
            // And the first model, given the other's values, cannot prove them.
            let outcome = f.attempt(&witness.public_io(), &traces);
            assert!(!matches!(outcome, Accepted), "{matmul:?}: {outcome:?}");
        }
    }

    /// A commitment says which spec its model is of, and a proof is bound to
    /// it. The tables do not show a weight's width, so v2 is the one name a
    /// commitment may have that its tables do not give; a proof made under
    /// one name is not a proof under another.
    #[test]
    fn a_proof_is_bound_to_the_spec_its_commitment_names() {
        // A model of wide weights, whose tables are int8's: of v0 by them.
        let f = wide_weights(301, 12, 7, 9, 11);
        let proof = f.prove_honest();
        verify(&f.commitment, &f.io, proof.clone()).unwrap();
        let mut relabelled = f.commitment.clone();
        relabelled.quantization = "tinystark-quant-v0".into();
        relabelled.validate().unwrap();
        let refused = verify(&relabelled, &f.io, proof.clone()).unwrap_err();
        assert!(!matches!(refused, VerifyError::Commitment(_)), "{refused}");
        // Neither v1, which these tables are not of, nor a name of no spec.
        for name in ["tinystark-quant-v1", "tinystark-quant-v3", ""] {
            let mut relabelled = f.commitment.clone();
            relabelled.quantization = name.into();
            let refused = verify(&relabelled, &f.io, proof.clone()).unwrap_err();
            assert!(
                matches!(refused, VerifyError::Commitment(_)),
                "{name}: {refused}"
            );
        }
        // An int8 model's proof is not one under v2 either, though a
        // commitment may be of v2 with any tables.
        let g = standard();
        let proof = g.prove_honest();
        verify(&g.commitment, &g.io, proof.clone()).unwrap();
        let mut relabelled = g.commitment.clone();
        relabelled.quantization = "tinystark-quant-v2".into();
        relabelled.validate().unwrap();
        let refused = verify(&relabelled, &g.io, proof).unwrap_err();
        assert!(!matches!(refused, VerifyError::Commitment(_)), "{refused}");
    }

    // ---- the argmax ---------------------------------------------------------

    mod argmax {
        use super::*;
        use crate::air::argmax_distance_plan;
        use crate::model::{ArgmaxOp, ConvShape, Weights};

        /// A convolution of one by one, then an argmax among `choices` at each of
        /// `h * w` positions. Rows 1 and `choices - 2` of the argmax's weights
        /// are alike and larger than the others', so that every position has a
        /// tie and at many it is for the largest. Row 0 is as large.
        fn model(seed: u64, choices: usize, [h, w]: [usize; 2], weight_bits: u32) -> Model {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = move |bound: i64| -> i64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % (2 * bound as u64 + 1)) as i64 - bound
            };
            let (c_in, mid) = (3usize, 5usize);
            let conv = LinearOp::conv(
                "conv",
                "x",
                "h",
                ConvShape {
                    c_in,
                    h,
                    w,
                    c_out: mid,
                    kernel: [1, 1],
                    stride: [1, 1],
                    padding: [0, 0],
                },
                6,
                (0..mid * c_in).map(|_| next(127) as i8).collect(),
                (0..mid).map(|_| next(300) as i32).collect(),
                relu_table(),
            )
            .unwrap();
            let top = (1i64 << (weight_bits - 1)) - 1;
            let mut weight: Vec<i16> = (0..choices * mid).map(|_| next(top / 8) as i16).collect();
            let mut bias: Vec<i32> = (0..choices).map(|_| next(500) as i32).collect();
            for c in 0..mid {
                // What they read has been through a ReLU, so weights above zero
                // make theirs the largest sums. Output 0 is as large, so
                // that the pick is not the same at every position.
                weight[c] = (top / 2 + next(top / 2).abs()) as i16;
                weight[mid + c] = (top / 2 + next(top / 2).abs()) as i16;
                weight[(choices - 2) * mid + c] = weight[mid + c];
            }
            bias[choices - 2] = bias[1];
            let argmax = ArgmaxOp::new(
                "pick",
                "h",
                "ids",
                [mid, h, w],
                choices,
                Weights::wide(weight, weight_bits),
                bias,
                8,
            )
            .unwrap();
            Model::new(vec![Op::from(conv), Op::from(argmax)]).unwrap()
        }

        fn input(model: &Model, seed: u64) -> Vec<i8> {
            (0..model.n_in())
                .map(|i| ((i as u64 * 37 + seed * 101) % 251) as i64 - 125)
                .map(|v| v as i8)
                .collect()
        }

        /// A fixture from the first seed, from `seed` on, whose positions do
        /// not all pick the same output and one of which has a tie for the
        /// largest. With two outputs the two are alike: every position is a
        /// tie, and picks output 0.
        pub(super) fn fixture(
            seed: u64,
            choices: usize,
            shape: [usize; 2],
            weight_bits: u32,
        ) -> Fixture {
            (seed..seed + 200)
                .map(|seed| {
                    let model = model(seed, choices, shape, weight_bits);
                    let x = input(&model, seed);
                    of_model(model, x)
                })
                .find(|f| {
                    let picks = picks(f);
                    let tie = (0..picks.op.positions()).any(|p| picks.holders(p).len() > 1);
                    let varied = f.io.output.iter().any(|&id| id != f.io.output[0]);
                    tie && (varied || choices == 2)
                })
                .expect("some seed has a tie for the largest and picks that differ")
        }

        fn of_model(model: Model, x: Vec<i8>) -> Fixture {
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

        /// What a test needs of a fixture's argmax, its last operation.
        struct Picks<'a> {
            op: &'a ArgmaxOp,
            /// The accumulators, at `o * positions + p`.
            acc: &'a [i64],
            k: usize,
        }

        impl Picks<'_> {
            fn at(&self, o: usize, p: usize) -> i64 {
                self.acc[o * self.op.positions() + p]
            }

            fn largest(&self, p: usize) -> i64 {
                (0..self.op.choices()).map(|o| self.at(o, p)).max().unwrap()
            }

            /// The outputs that hold the largest at a position, in order.
            fn holders(&self, p: usize) -> Vec<usize> {
                let largest = self.largest(p);
                (0..self.op.choices())
                    .filter(|&o| self.at(o, p) == largest)
                    .collect()
            }

            /// A position where two outputs or more hold the largest.
            fn tied(&self) -> usize {
                (0..self.op.positions())
                    .find(|&p| self.holders(p).len() > 1)
                    .expect("the fixture has a tie for the largest")
            }

            /// The table row of output `o` at position `p`.
            fn row(&self, o: usize, p: usize) -> usize {
                p * self.op.choices() + o
            }
        }

        fn picks(f: &Fixture) -> Picks<'_> {
            let k = f.model.ops.len() - 1;
            let Op::Argmax(op) = &f.model.ops[k] else {
                unreachable!("the fixture ends in an argmax")
            };
            Picks {
                op,
                acc: &f.witness.layers[k].acc,
                k,
            }
        }

        /// The argmax table's columns for one position, set from what a
        /// dishonest prover says of each row: its selector, the largest it
        /// claims there, and its distance. The count and the index follow
        /// the selectors, as the constraints make them.
        fn set_position(
            traces: &mut Traces,
            picks: &Picks,
            p: usize,
            row: impl Fn(usize) -> (i64, i64, i64),
        ) {
            let plan = argmax_distance_plan(picks.op.d_bits);
            let table = &mut traces.layers[picks.k].argmax;
            let (mut count, mut index) = (0i64, 0i64);
            for o in 0..picks.op.choices() {
                let (s, m, d) = row(o);
                (count, index) = (count + s, index + s * o as i64);
                let at = picks.row(o, p);
                table.s[at] = felt(s);
                table.m[at] = felt(m);
                table.c[at] = felt(count);
                table.k[at] = felt(index);
                for (limb, value) in table.d_limbs.iter_mut().zip(decompose(d, plan)) {
                    limb[at] = value;
                }
            }
        }

        /// Attempts a proof of traces altered by `edit`, claiming `id` at
        /// position `p`. The lookups' multiplicities follow the alteration.
        fn attempt_claim(
            f: &Fixture,
            p: usize,
            id: i64,
            edit: impl FnOnce(&mut Traces, &Picks),
        ) -> Outcome {
            let picks = picks(f);
            let mut traces = f.traces.clone();
            edit(&mut traces, &picks);
            traces.recount_multiplicities(&f.model);
            let mut io = f.io.clone();
            io.output[p] = id as i32;
            f.attempt(&io, &traces)
        }

        // ---- the honest path -------------------------------------------------

        #[test]
        fn an_argmax_is_proved_and_its_ids_are_the_lowest_of_the_largest() {
            // 16 rows and 64 are tables exactly full; the others have padding.
            for (seed, choices, shape, weight_bits) in [
                (1, 9, [1, 5], 8),
                (2, 6, [2, 3], 12),
                (3, 33, [1, 4], 8),
                (4, 4, [2, 2], 8),
                (5, 16, [1, 4], 16),
                (6, 2, [3, 3], 8),
            ] {
                let f = fixture(seed, choices, shape, weight_bits);
                let picks = picks(&f);
                let positions = picks.op.positions();
                for p in 0..positions {
                    assert_eq!(f.io.output[p] as usize, picks.holders(p)[0], "seed {seed}");
                }
                if choices > 2 {
                    picks.tied();
                }
                assert_eq!(f.commitment.public_output.vocab, Some(choices));
                assert_eq!(f.commitment.public_output.len, positions);
                assert!(
                    matches!(f.attempt(&f.io, &f.traces), Accepted),
                    "seed {seed}"
                );
            }
        }

        #[test]
        fn the_table_list_of_a_model_that_ends_in_an_argmax() {
            let f = fixture(1, 9, [1, 5], 8);
            let tables = &f.commitment.tables;
            // The convolution's check table, in every other layer's order of
            // powers, and the argmax's, in its own: the two share nothing.
            let checks: Vec<(Vec<u32>, bool)> = tables
                .iter()
                .filter_map(|table| match table {
                    TableSpec::MatmulCheck {
                        ops, by_position, ..
                    } => Some((ops.clone(), *by_position)),
                    _ => None,
                })
                .collect();
            assert_eq!(checks, [(vec![0], false), (vec![1], true)]);
            let argmax: Vec<&TableSpec> = tables
                .iter()
                .filter(|table| matches!(table, TableSpec::Argmax { .. }))
                .collect();
            let picks = picks(&f);
            assert_eq!(
                argmax,
                [&TableSpec::Argmax {
                    ops: vec![1],
                    log_size: log_table_size(9 * 5),
                    d_bits: picks.op.d_bits,
                }]
            );
            // The one rescale table is the convolution's.
            let rescaled: Vec<&[u32]> = tables
                .iter()
                .filter(|table| matches!(table, TableSpec::Rescale { .. }))
                .map(TableSpec::ops)
                .collect();
            assert_eq!(rescaled, [&[0][..]]);
            // And the commitment says so in words a reader can follow.
            let text = serde_json::to_string(&f.commitment).unwrap();
            assert!(text.contains(r#""kind":"argmax""#) && text.contains(r#""by_position":true"#));
            let again: Commitment = serde_json::from_str(&text).unwrap();
            assert_eq!(again, f.commitment);
        }

        #[test]
        fn a_model_that_is_an_argmax_alone_is_proved() {
            // No operation has an activation, so there is no activation
            // table: a chain's last segment may be this.
            let whole = model(7, 9, [1, 5], 12);
            let Op::Argmax(argmax) = whole.ops[1].clone() else {
                unreachable!()
            };
            let model = Model::new(vec![Op::from(argmax)]).unwrap();
            let x = input(&model, 7);
            let f = of_model(model, x);
            assert!(!f
                .commitment
                .tables
                .iter()
                .any(|table| matches!(table, TableSpec::Activation { .. })));
            assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
        }

        #[test]
        fn an_argmax_of_a_wide_tensor_is_proved() {
            let whole = model(8, 9, [1, 5], 8);
            let [Op::Linear(conv), Op::Argmax(argmax)] = &whole.ops[..] else {
                unreachable!()
            };
            let conv = conv.clone().with_widths(8, 12).unwrap();
            let layer = &argmax.layer;
            let argmax = ArgmaxOp::new(
                "pick",
                "h",
                "ids",
                [5, 1, 5],
                9,
                layer.weights(),
                layer.bias.clone(),
                12,
            )
            .unwrap();
            // The bound is of the width read, and so is the distance's.
            assert!(argmax.d_bits > picks(&fixture(8, 9, [1, 5], 8)).op.d_bits);
            let model = Model::new(vec![Op::from(conv), Op::from(argmax)]).unwrap();
            let x = input(&model, 8);
            let f = of_model(model, x);
            assert!(f.witness.layers[0].y.iter().any(|&v| v > 127));
            assert!(matches!(f.attempt(&f.io, &f.traces), Accepted));
        }

        // ---- a dishonest prover's claims ------------------------------------------

        #[test]
        fn a_pick_whose_accumulator_is_not_the_largest_is_rejected() {
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            for p in 0..picks.op.positions() {
                let honest = picks.holders(p)[0];
                for id in (0..picks.op.choices()).filter(|&o| picks.at(o, p) < picks.largest(p)) {
                    // The witness says so, and everything follows it: the
                    // largest it claims is its pick's accumulator, and some
                    // row is then above it. That row's distance is below
                    // zero, and has no limbs.
                    let outcome = f.attempt_model_edit(|witness, io| {
                        witness.layers[1].y[p] = id as i64;
                        io.output[p] = id as i32;
                    });
                    assert!(
                        sum_check_rejects(&outcome),
                        "{id} for {honest}: {outcome:?}"
                    );
                }
            }
        }

        #[test]
        fn a_pick_that_shares_the_largest_with_a_lower_index_is_rejected() {
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let p = picks.tied();
            let holders = picks.holders(p);
            for &id in &holders[1..] {
                // The lower index's row is before the pick, where a row must
                // be strictly below the largest: its distance is -1.
                let outcome = f.attempt_model_edit(|witness, io| {
                    witness.layers[1].y[p] = id as i64;
                    io.output[p] = id as i32;
                });
                assert!(sum_check_rejects(&outcome), "{id}: {outcome:?}");
                // With that distance written as 0, the lookups balance and
                // the row's own equation does not hold.
                let largest = picks.largest(p);
                let outcome = attempt_claim(&f, p, id as i64, |traces, picks| {
                    set_position(traces, picks, p, |o| {
                        let c = (o >= id) as i64;
                        let d = largest - picks.at(o, p) - (1 - c);
                        ((o == id) as i64, largest, d.max(0))
                    })
                });
                assert!(matches!(outcome, Refused), "{id}: {outcome:?}");
            }
        }

        #[test]
        fn a_selector_that_is_not_a_bit_is_refused() {
            // Four outputs, of which 1 and 2 are alike and the largest. With
            // selectors 2 and -1 on those two rows the count ends at 1, the
            // largest is each one's accumulator, every distance is at least
            // 0, and the index adds up to 2 * 1 - 2 = 0: a claim of output 0,
            // which is not among the largest.
            let f = fixture(4, 4, [2, 2], 8);
            let picks = picks(&f);
            let p = picks.tied();
            assert_eq!(picks.holders(p), [1, 2]);
            let largest = picks.largest(p);
            let outcome = attempt_claim(&f, p, 0, |traces, picks| {
                set_position(traces, picks, p, |o| {
                    let s = [0, 2, -1, 0][o];
                    let c = [0, 2, 1, 1][o];
                    (s, largest, largest - picks.at(o, p) - (1 - c))
                })
            });
            assert!(matches!(outcome, Refused), "{outcome:?}");
        }

        #[test]
        fn no_row_picked_and_two_rows_picked_are_refused() {
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let p = picks.tied();
            let largest = picks.largest(p);
            // None: every row is strictly below a largest that is no row's,
            // and the index is 0.
            let outcome = attempt_claim(&f, p, 0, |traces, picks| {
                set_position(traces, picks, p, |o| {
                    (0, largest + 1, largest - picks.at(o, p))
                })
            });
            assert!(matches!(outcome, Refused), "{outcome:?}");
            // Two, both of the largest: the indices add up to another id.
            let holders = picks.holders(p);
            let (a, b) = (holders[0], holders[1]);
            let outcome = attempt_claim(&f, p, (a + b) as i64, |traces, picks| {
                set_position(traces, picks, p, |o| {
                    let c = (o >= a) as i64 + (o >= b) as i64;
                    (
                        (o == a || o == b) as i64,
                        largest,
                        largest - picks.at(o, p) - (1 - c),
                    )
                })
            });
            assert!(matches!(outcome, Refused), "{outcome:?}");
        }

        #[test]
        fn a_count_that_does_not_follow_the_selectors_is_refused() {
            // No row is picked and the count is 1 on every row all the same:
            // the largest is then free, the index is 0, and output 0 is
            // claimed.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let p = (0..picks.op.positions())
                .find(|&p| picks.holders(p)[0] != 0)
                .unwrap();
            let largest = picks.largest(p);
            let outcome = attempt_claim(&f, p, 0, |traces, picks| {
                set_position(traces, picks, p, |o| (0, largest, largest - picks.at(o, p)));
                for o in 0..picks.op.choices() {
                    traces.layers[picks.k].argmax.c[picks.row(o, p)] = m31(1);
                }
            });
            assert!(matches!(outcome, Refused), "{outcome:?}");
        }

        #[test]
        fn a_largest_that_changes_inside_a_position_is_refused() {
            // Each row has a largest of its own, just large enough for it,
            // and the picked row's is its accumulator: any output passes.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            for p in 0..picks.op.positions() {
                let id = (0..picks.op.choices())
                    .find(|&o| picks.at(o, p) < picks.largest(p))
                    .unwrap();
                let outcome = attempt_claim(&f, p, id as i64, |traces, picks| {
                    set_position(traces, picks, p, |o| {
                        let c = (o >= id) as i64;
                        ((o == id) as i64, picks.at(o, p) + (1 - c), 0)
                    })
                });
                assert!(matches!(outcome, Refused), "position {p}: {outcome:?}");
            }
        }

        #[test]
        fn a_largest_that_is_no_rows_accumulator_is_refused() {
            // One largest for the position, above every accumulator, and a
            // pick that is not among the largest: every distance is at
            // least 0.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            for p in 0..picks.op.positions() {
                let id = (0..picks.op.choices())
                    .find(|&o| picks.at(o, p) < picks.largest(p))
                    .unwrap();
                let claimed = picks.largest(p) + 1;
                let outcome = attempt_claim(&f, p, id as i64, |traces, picks| {
                    set_position(traces, picks, p, |o| {
                        let c = (o >= id) as i64;
                        (
                            (o == id) as i64,
                            claimed,
                            claimed - picks.at(o, p) - (1 - c),
                        )
                    })
                });
                assert!(matches!(outcome, Refused), "position {p}: {outcome:?}");
            }
        }

        #[test]
        fn an_index_that_is_not_the_picked_rows_is_refused() {
            // Everything honest but the index on the position's last row,
            // which is what goes out.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let choices = picks.op.choices();
            for p in 0..picks.op.positions() {
                let other = (f.io.output[p] as usize + 1) % choices;
                let outcome = attempt_claim(&f, p, other as i64, |traces, picks| {
                    traces.layers[picks.k].argmax.k[picks.row(choices - 1, p)] = M31::from(other);
                });
                assert!(matches!(outcome, Refused), "position {p}: {outcome:?}");
            }
        }

        #[test]
        fn limbs_of_a_distance_below_zero_are_rejected() {
            // A row above the claimed largest, with its distance as the
            // field has it: a number of 2^30 or more, which no limbs hold.
            // Put whole into one limb, the row's equation holds and the
            // limb's lookup finds nothing.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let plan = argmax_distance_plan(picks.op.d_bits);
            let p = (0..picks.op.positions())
                .find(|&p| picks.holders(p)[0] != 0)
                .unwrap();
            // Output 0 is claimed, with its own accumulator as the largest.
            let claimed = picks.at(0, p);
            assert!(claimed < picks.largest(p));
            let outcome = attempt_claim(&f, p, 0, |traces, picks| {
                set_position(traces, picks, p, |o| {
                    ((o == 0) as i64, claimed, claimed - picks.at(o, p))
                })
            });
            assert!(sum_check_rejects(&outcome), "{outcome:?}");
            // The distance as limbs would hold it, were it 2^bits more: the
            // lookups balance, and the equation is off by that much.
            let outcome = attempt_claim(&f, p, 0, |traces, picks| {
                set_position(traces, picks, p, |o| {
                    let d = claimed - picks.at(o, p);
                    let wrapped = if d < 0 {
                        d + (1 << (8 * plan.n_limbs))
                    } else {
                        d
                    };
                    ((o == 0) as i64, claimed, wrapped)
                })
            });
            assert!(!matches!(outcome, Accepted), "{outcome:?}");
        }

        #[test]
        fn an_accumulator_that_is_not_the_weights_sum_is_rejected() {
            // The accumulators are tied to the weights by the matmul check,
            // in the argmax's order of powers. One accumulator off by one,
            // and the pick that follows from it, with every row's own
            // conditions met.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let (choices, positions) = (picks.op.choices(), picks.op.positions());
            for (o, p) in [(0, 0), (choices - 1, positions - 1), (3, 2)] {
                for by in [1i64, -1, 1 << 20] {
                    let outcome = f.attempt_model_edit(|witness, io| {
                        let layer = &mut witness.layers[1];
                        layer.acc[o * positions + p] += by;
                        let Op::Argmax(op) = &f.model.ops[1] else {
                            unreachable!()
                        };
                        layer.y = op.choose(&layer.acc);
                        io.output = layer.y.iter().map(|&v| v as i32).collect();
                    });
                    assert!(
                        f.accumulator_link_rejects(&outcome),
                        "{o} {p} {by}: {outcome:?}"
                    );
                }
            }
            // Two accumulators exchanged: the same numbers, each at the
            // other's power of the challenge.
            let outcome = f.attempt_model_edit(|witness, io| {
                let layer = &mut witness.layers[1];
                let (a, b) = (positions + 1, 4 * positions + 3);
                assert_ne!(layer.acc[a], layer.acc[b]);
                layer.acc.swap(a, b);
                let Op::Argmax(op) = &f.model.ops[1] else {
                    unreachable!()
                };
                layer.y = op.choose(&layer.acc);
                io.output = layer.y.iter().map(|&v| v as i32).collect();
            });
            assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
        }

        #[test]
        fn a_running_sum_that_is_not_the_accumulators_folded_is_refused() {
            // An output made the largest by an accumulator that is not the
            // weights' sum, with the pick and every row's own conditions
            // following from it. The table's running sum is then made to
            // end where the matmul check table's does, so that the two
            // agree on the bus: it is no longer the accumulators folded.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let positions = picks.op.positions();
            for p in 0..positions {
                let other = (0..picks.op.choices())
                    .find(|&o| picks.at(o, p) < picks.largest(p))
                    .unwrap();
                let (mut witness, mut io) = (f.witness.clone(), f.io.clone());
                witness.layers[1].acc[other * positions + p] = picks.largest(p) + 1;
                witness.layers[1].y[p] = other as i64;
                io.output[p] = other as i32;
                let traces = build_traces(&f.model, &witness).unwrap();
                // As it stands the two sums differ, and the bus says so.
                let outcome = f.attempt(&io, &traces);
                assert!(f.accumulator_link_rejects(&outcome), "{outcome:?}");
                let outcome = f.attempt_check(&io, &traces, |k, inputs, check| {
                    if k == 1 {
                        check.rescale_sum[inputs.rescale_end] = check.matmul_sum[inputs.matmul_end];
                    }
                });
                assert!(matches!(outcome, Refused), "position {p}: {outcome:?}");
            }
        }

        #[test]
        fn a_running_sum_in_another_order_of_powers_is_rejected() {
            // The argmax table's sum folded as a rescale table's rows would
            // be, output by output: the two tables then disagree.
            let f = fixture(1, 9, [1, 5], 8);
            let picks = picks(&f);
            let (choices, positions) = (picks.op.choices(), picks.op.positions());
            let outcome = f.attempt_check(&f.io, &f.traces, |k, inputs, check| {
                if k != 1 {
                    return;
                }
                let n = choices * positions;
                let reordered: Vec<M31> = (0..inputs.terms.len())
                    .map(|j| match j < n {
                        true => inputs.terms[(j % positions) * choices + j / positions],
                        false => inputs.terms[j],
                    })
                    .collect();
                check.rescale_sum = rescale_sum_column(&reordered, &inputs.step, inputs.challenge);
            });
            assert!(!matches!(outcome, Accepted), "{outcome:?}");
        }

        // ---- the public output ---------------------------------------------------

        #[test]
        fn public_ids_are_what_the_proof_is_of() {
            let f = fixture(1, 9, [1, 5], 8);
            let proof = || f.prove_honest();
            verify(&f.commitment, &f.io, proof()).unwrap();
            // One id changed, to each other id.
            for p in 0..f.io.output.len() {
                for id in (0..9).filter(|&id| id != f.io.output[p]) {
                    let mut io = f.io.clone();
                    io.output[p] = id;
                    let refused = verify(&f.commitment, &io, proof()).unwrap_err();
                    assert!(
                        matches!(refused, VerifyError::LogupSumNonZero),
                        "{refused:?}"
                    );
                }
            }
            // An id that is none of the nine, whatever it is.
            for id in [9, -1, 127, 128, i32::MAX, i32::MIN] {
                let mut io = f.io.clone();
                io.output[2] = id;
                let refused = verify(&f.commitment, &io, proof()).unwrap_err();
                assert!(
                    matches!(refused, VerifyError::PublicValueRange),
                    "{id}: {refused:?}"
                );
            }
            // Ids of another length.
            for len in [0, 4, 6] {
                let mut io = f.io.clone();
                io.output.resize(len, 0);
                let refused = verify(&f.commitment, &io, proof()).unwrap_err();
                assert!(
                    matches!(refused, VerifyError::PublicValueShape),
                    "{len}: {refused:?}"
                );
            }
            // Two ids exchanged between positions.
            let (a, b) = (0..5)
                .flat_map(|a| (0..5).map(move |b| (a, b)))
                .find(|&(a, b)| f.io.output[a] != f.io.output[b])
                .expect("two positions pick differently");
            let mut io = f.io.clone();
            io.output.swap(a, b);
            let refused = verify(&f.commitment, &io, proof()).unwrap_err();
            assert!(
                matches!(refused, VerifyError::LogupSumNonZero),
                "{refused:?}"
            );
        }

        #[test]
        fn the_number_chosen_among_is_part_of_what_is_proved() {
            // Ids are mixed into the transcript with the number they are
            // chosen among, and as ids: a proof made for a statement that
            // mixes them any other way is of another transcript.
            let f = fixture(1, 9, [1, 5], 8);
            let widths = f.model.widths();
            assert_eq!(widths.output_vocab, Some(9));
            let transcript = |widths| {
                let channel = &mut Blake2sChannel::default();
                mix_statement(
                    channel,
                    f.model.quantization(),
                    &f.commitment.tables,
                    &f.io,
                    widths,
                );
                channel.draw_secure_felt()
            };
            let honest = transcript(widths);
            for other in [
                crate::commitment::PublicWidths {
                    output_vocab: Some(10),
                    ..widths
                },
                crate::commitment::PublicWidths {
                    output_vocab: None,
                    ..widths
                },
            ] {
                assert_ne!(transcript(other), honest);
            }
            // A commitment that says another number is refused before any
            // proof is looked at: the number is the argmax's own.
            for vocab in [Some(8), Some(10), None] {
                let mut commitment = f.commitment.clone();
                commitment.public_output.vocab = vocab;
                let refused = verify(&commitment, &f.io, f.prove_honest()).unwrap_err();
                assert!(
                    matches!(refused, VerifyError::Commitment(_)),
                    "{vocab:?}: {refused:?}"
                );
            }
        }

        #[test]
        fn a_witness_id_that_is_none_of_the_choices_is_refused() {
            let f = fixture(1, 9, [1, 5], 8);
            for id in [9, -1] {
                let mut witness = f.witness.clone();
                witness.layers[1].y[0] = id;
                let refused = build_traces(&f.model, &witness).unwrap_err().0;
                assert!(refused.contains("none of the 9"), "{refused}");
            }
            // And accumulators of another number.
            let mut witness = f.witness.clone();
            witness.layers[1].acc.pop();
            let refused = build_traces(&f.model, &witness).unwrap_err().0;
            assert!(
                refused.contains("pick.acc has 44 elements, expected 45"),
                "{refused}"
            );
        }
    }

    // ---- the backends a proof is made on ----------------------------------------

    #[test]
    fn a_backend_is_chosen_by_name() {
        assert_eq!(BackendChoice::named("simd"), Ok(BackendChoice::Simd));
        assert_eq!(BackendChoice::Simd.name(), "simd");
        for unknown in ["", "SIMD", "cpu", "cuda", "tinygrad "] {
            let refused = BackendChoice::named(unknown).unwrap_err();
            assert!(refused.contains("unknown backend"), "{refused}");
        }
        #[cfg(not(feature = "tinygrad-backend"))]
        {
            let refused = BackendChoice::named("tinygrad").unwrap_err();
            assert!(
                refused.contains("built without the tinygrad backend"),
                "{refused}"
            );
        }
        // A model is prepared for the backend asked for, and says which.
        let f = standard();
        let prepared =
            ModelProver::on_backend(&f.model, f.commitment.config, 2, BackendChoice::Simd).unwrap();
        assert_eq!(prepared.backend(), BackendChoice::Simd);
        // Unasked, it is the one the environment names: the SIMD backend
        // where it names none. This suite is also run with it naming the
        // other, and every proof in it is then made there.
        let named = BackendChoice::from_environment().unwrap();
        if std::env::var(crate::backend::BACKEND_VARIABLE).is_err() {
            assert_eq!(named, BackendChoice::Simd);
        }
        let prepared = ModelProver::new(&f.model, f.commitment.config).unwrap();
        assert_eq!(prepared.backend(), named);
    }

    #[cfg(feature = "tinygrad-backend")]
    mod backends {
        use super::*;
        use crate::air::model_symbols;
        use crate::backend::{calls, TinygradBackend};

        /// Models that between them have every kind of table this prover
        /// has, the argmax's and a padded text model's among them.
        fn fixtures() -> Vec<Fixture> {
            let mut all = fixtures_of_every_kind();
            all.push(argmax::fixture(1, 9, [1, 5], 12));
            all.push(padded_attention(5, None));
            all
        }

        fn prepared(f: &Fixture, backend: BackendChoice) -> ModelProver<'_> {
            if backend == BackendChoice::Tinygrad {
                TinygradBackend::use_test_kernels();
            }
            let prover =
                ModelProver::on_backend(&f.model, f.commitment.config, worker_threads(), backend)
                    .unwrap();
            assert_eq!(prover.backend(), backend);
            prover
        }

        #[test]
        fn the_tinygrad_backend_is_chosen_by_name() {
            assert_eq!(
                BackendChoice::named("tinygrad"),
                Ok(BackendChoice::Tinygrad)
            );
            assert_eq!(BackendChoice::Tinygrad.name(), "tinygrad");
        }

        /// The constraints of every table of the fixtures, as the file of
        /// structures a pack's constraint kernels are written from.
        fn fixtures_structures() -> String {
            let mut recorded = Vec::new();
            for f in fixtures() {
                let prover = prepared(&f, BackendChoice::Simd);
                recorded.extend(model_symbols(prover.tables()));
            }
            // And of a table that no model has, whose constraints use every
            // operation: the models' own leave some out.
            recorded.extend(crate::symbols::tests::every_operation());
            crate::symbols::structures_file(&recorded)
        }

        #[test]
        fn the_tinygrad_backend_makes_lookup_columns_with_its_kernels() {
            // And for the lookup argument: the pack counts the rows of
            // entries' fractions its kernels make, the rows they sum, and
            // the rows of a running sum. A table's lookup columns are made
            // when a proof is, one sum and one running sum for a table.
            let f = argmax::fixture(1, 9, [1, 5], 12);
            TinygradBackend::use_test_kernels();
            let pack = TinygradBackend::kernels().unwrap();
            let prover = prepared(&f, BackendChoice::Tinygrad);
            let before = pack.lookup_rows();
            prover.prove(&f.io, &f.traces).unwrap();
            let proved = pack.lookup_rows();
            let rows: u64 = prover
                .tables()
                .iter()
                .map(|table| 1u64 << table.log_size())
                .sum();
            assert!(proved.0 >= before.0 + rows, "the entries' fractions");
            assert!(proved.1 >= before.1 + rows, "each table's sum");
            assert!(proved.2 >= before.2 + rows, "each table's running sum");
        }

        #[test]
        fn the_tinygrad_backend_evaluates_constraints_with_its_kernels() {
            // The same proof says nothing of what evaluated the
            // constraints. The backend counts the tables it evaluated with
            // kernels and those it left to the SIMD backend, on the thread
            // that makes the proof, and the pack counts the rows. The
            // repository's pack has a kernel for every constraint of these
            // models, and every table of theirs has rows enough: none is
            // left.
            TinygradBackend::use_test_kernels();
            let pack = TinygradBackend::kernels().unwrap();
            let mut tables = 0;
            for f in fixtures() {
                let prover = prepared(&f, BackendChoice::Tinygrad);
                let rows = pack.constraint_rows();
                let before = TinygradBackend::constraint_tables();
                prover.prove(&f.io, &f.traces).unwrap();
                let after = TinygradBackend::constraint_tables();
                let asked = prover.tables().len() as u64;
                assert_eq!((after.0 - before.0, after.1 - before.1), (asked, 0));
                // A table's every constraint, on 32 rows at the least.
                let least: usize = model_symbols(prover.tables()).len() * 32;
                assert!(pack.constraint_rows() >= rows + least as u64);
                tables += asked;
            }
            assert!(tables > 100, "{tables} tables");
        }

        #[test]
        fn a_constraints_structure_is_the_same_whatever_the_challenges_and_the_sums() {
            // A kernel is written at setup, from constraints recorded with
            // challenges and claimed sums that stand in for a proof's. It
            // serves a proof only if the structure recorded then is the
            // same: the same operations on the same columns, with as many
            // constants, whose values alone differ.
            let channel = &mut Blake2sChannel::default();
            channel.mix_u32s(&[1, 2, 3]);
            for f in fixtures() {
                let prover = prepared(&f, BackendChoice::Simd);
                let tables = prover.tables();
                let zeros = vec![SecureField::zero(); tables.len()];
                let drawn = Challenges::draw(channel);
                let sums = channel.draw_secure_felts(tables.len());
                let before = components(tables, &Challenges::dummy(), &zeros);
                let proving = components(tables, &drawn, &sums);
                let mut differ = 0;
                for ((before, proving), &sum) in before.iter().zip(&proving).zip(&sums) {
                    let was = before.recorded(SecureField::zero());
                    let now = proving.recorded(sum);
                    assert_eq!(now.len(), proving.as_component().n_constraints());
                    assert_eq!(was.len(), now.len());
                    for (was, now) in was.iter().zip(&now) {
                        assert_eq!(was.hash, now.hash);
                        assert!(was.structure == now.structure);
                        assert_eq!(was.values, now.values);
                        assert_eq!(was.base.len(), now.base.len());
                        assert_eq!(was.secure.len(), now.secure.len());
                        differ += usize::from(was.secure != now.secure);
                    }
                }
                // The lookup challenges are among every table's constants.
                assert!(differ >= tables.len(), "{differ} of {}", tables.len());
            }
        }

        #[test]
        fn every_tables_recorded_constraints_are_the_frameworks_at_a_point() {
            // The kernels are written from what the recorder gives. Here
            // that is held to the constraint framework itself, with no
            // kernel between: each table's structures, worked through with
            // the proof library's field types on values at a point, against
            // the framework's own evaluation of the table on those values.
            let channel = &mut Blake2sChannel::default();
            channel.mix_u32s(&[4, 5, 6]);
            let (mut tables, mut constraints) = (0u32, 0);
            for f in fixtures() {
                let prover = prepared(&f, BackendChoice::Simd);
                let specs = prover.tables();
                let challenges = Challenges::draw(channel);
                let sums = channel.draw_secure_felts(specs.len());
                for (component, &sum) in components(specs, &challenges, &sums).iter().zip(&sums) {
                    constraints += component.held_to_the_framework(sum, tables);
                    tables += 1;
                }
            }
            assert!(tables > 100 && constraints > 400, "{tables}, {constraints}");
        }

        #[test]
        fn the_repositorys_pack_is_written_for_the_fixtures_constraints() {
            // The pack in the repository has a constraint kernel for every
            // table of these models, and for a table of every operation,
            // written from this file. A change to a
            // table's constraints changes its structure: then
            // `TINYSTARK_WRITE_CONSTRAINTS=1 cargo test --features
            // tinygrad-backend --lib fixtures_constraints` writes the file
            // again, and `python -m tinystark kernels prover/tests/data/kernels
            // --constraints prover/tests/data/kernels/constraints.json` the
            // pack.
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/kernels/constraints.json");
            let now = fixtures_structures();
            if std::env::var_os("TINYSTARK_WRITE_CONSTRAINTS").is_some() {
                std::fs::write(&path, &now).unwrap();
            }
            let kept = std::fs::read_to_string(&path).unwrap();
            assert!(
                kept == now,
                "the fixtures' constraints are not the ones in {}",
                path.display()
            );
        }

        #[test]
        fn each_backend_gives_the_same_commitment_and_the_same_proof() {
            let mut kinds = std::collections::BTreeSet::new();
            for f in fixtures() {
                let simd = prepared(&f, BackendChoice::Simd);
                let tinygrad = prepared(&f, BackendChoice::Tinygrad);
                // The commitment is the model's, whatever computes it.
                assert_eq!(tinygrad.root(), simd.root());
                let parameters = &f.commitment.parameters;
                assert_eq!(
                    tinygrad.commitment(parameters).unwrap(),
                    simd.commitment(parameters).unwrap()
                );
                assert_eq!(tinygrad.commitment(parameters).unwrap(), f.commitment);
                // And so is the proof, byte for byte.
                let ours = tinygrad.prove(&f.io, &f.traces).unwrap().to_bytes();
                let theirs = simd.prove(&f.io, &f.traces).unwrap().to_bytes();
                assert!(ours == theirs, "the two backends' proofs differ");
                let proof = Proof::from_bytes(&ours).unwrap();
                verify(&f.commitment, &f.io, proof).unwrap();
                // Another input, under the same prepared model.
                if f.model.vocab().is_none() {
                    let (io, traces) = another_input(&f, 77);
                    let ours = tinygrad.prove(&io, &traces).unwrap().to_bytes();
                    assert!(ours == simd.prove(&io, &traces).unwrap().to_bytes());
                }
                kinds.extend(f.commitment.tables.iter().map(|table| {
                    let text = serde_json::to_value(table).unwrap();
                    text["kind"].as_str().unwrap().to_string()
                }));
            }
            // Every kind of table but those of operations these models lack.
            for kind in [
                "input",
                "mac",
                "matmul_check",
                "rescale",
                "argmax",
                "add",
                "softmax",
                "division",
                "dot_check",
                "embedding",
                "entries",
                "activation",
                "exponential",
                "length",
                "range",
            ] {
                assert!(
                    kinds.contains(kind),
                    "no model here has a {kind} table: {kinds:?}"
                );
            }
        }

        #[test]
        fn each_backend_finds_the_same_proof_of_work() {
            // The draft parameters ask for 22 bits of work, and the SIMD
            // backend does not search 0, 1, 2 and on: it tries the first
            // 2^20 nonces under each value of the upper half in turn. A
            // nonce of 2^32 or more is one that a search in plain order
            // would not have come to first, so a backend that searched in
            // plain order would give another proof. The test parameters'
            // 10 bits are found at the same nonce either way, and tell
            // nothing.
            let config = named_parameters(PARAMETERS_UNREVIEWED_DRAFT_1).unwrap();
            TinygradBackend::use_test_kernels();
            let mut telling = 0;
            for f in fixtures().into_iter().take(6) {
                let made = |backend| {
                    ModelProver::on_backend(&f.model, config, worker_threads(), backend)
                        .unwrap()
                        .prove(&f.io, &f.traces)
                        .unwrap()
                };
                let (simd, tinygrad) = (made(BackendChoice::Simd), made(BackendChoice::Tinygrad));
                assert!(tinygrad.to_bytes() == simd.to_bytes());
                telling += (tinygrad.stark_proof.proof_of_work >= 1 << 32) as usize;
            }
            assert!(
                telling > 0,
                "no nonce here tells one order of search from another"
            );
        }

        #[test]
        fn a_false_claim_is_refused_on_the_tinygrad_backend_as_on_the_other() {
            // The same wrong columns, on each backend: the same outcome, and
            // where a proof comes out, the same bytes.
            let f = standard_both().into_iter().next_back().unwrap();
            let mut traces = f.traces.clone();
            traces.layers[0].rescale.acc[0] += m31(1);
            let mut io = f.io.clone();
            io.output[0] ^= 1;
            for (io, traces) in [(&f.io, &traces), (&io, &f.traces)] {
                let made: Vec<_> = [BackendChoice::Simd, BackendChoice::Tinygrad]
                    .map(|backend| {
                        prepared(&f, backend)
                            .prove(io, traces)
                            .map(|p| p.to_bytes())
                    })
                    .into_iter()
                    .collect();
                match (&made[0], &made[1]) {
                    (Ok(simd), Ok(tinygrad)) => {
                        assert!(simd == tinygrad);
                        let proof = Proof::from_bytes(tinygrad).unwrap();
                        assert!(verify(&f.commitment, io, proof).is_err());
                    }
                    (Err(_), Err(_)) => {}
                    _ => panic!("one backend made a proof where the other refused"),
                }
            }
        }

        #[test]
        fn the_tinygrad_backend_hashes_with_its_kernels() {
            // The same hashes say nothing of what computed them. The pack
            // counts the compressions its kernels do, for leaves and for
            // layers: both rise when a model's tree is committed, and again
            // when it is proved. Other tests hash at the same time, and
            // only ever raise them.
            let f = argmax::fixture(1, 9, [1, 5], 12);
            TinygradBackend::use_test_kernels();
            let pack = TinygradBackend::kernels().unwrap();
            let before = pack.blake2s_compressions();
            let prover = prepared(&f, BackendChoice::Tinygrad);
            let committed = pack.blake2s_compressions();
            assert!(committed.0 > before.0, "the leaves of the model's tree");
            assert!(committed.1 > before.1, "the layers of the model's tree");
            prover.prove(&f.io, &f.traces).unwrap();
            let proved = pack.blake2s_compressions();
            assert!(proved.0 > committed.0, "the leaves of a proof's trees");
            assert!(proved.1 > committed.1, "the layers of a proof's trees");
        }

        #[test]
        fn the_tinygrad_backend_transforms_and_sums_with_its_kernels() {
            // As for the hashing: the pack counts the values its kernels
            // take through the FFT in each direction, and the rows they
            // sum for a column's value at a point. A model's tree is
            // interpolated and evaluated when it is committed, and nothing
            // is summed until a proof is made.
            let f = argmax::fixture(1, 9, [1, 5], 12);
            TinygradBackend::use_test_kernels();
            let pack = TinygradBackend::kernels().unwrap();
            let before = pack.transformed();
            let prover = prepared(&f, BackendChoice::Tinygrad);
            let committed = pack.transformed();
            assert!(committed.0 > before.0, "the model's columns, evaluated");
            assert!(committed.1 > before.1, "the model's columns, interpolated");
            let summed = pack.inner_product_rows();
            prover.prove(&f.io, &f.traces).unwrap();
            let proved = pack.transformed();
            assert!(proved.0 > committed.0, "a proof's columns, evaluated");
            assert!(proved.1 > committed.1, "a proof's columns, interpolated");
            assert!(
                pack.inner_product_rows() > summed,
                "a proof's columns at a point"
            );
        }

        #[test]
        fn the_tinygrad_backend_makes_quotients_and_folds_with_its_kernels() {
            // The same for FRI: the pack counts the rows its folds write,
            // the rows of columns it sums into numerators, and the rows of
            // sample points' terms it adds into a quotient. None is done
            // until a proof is made.
            let f = argmax::fixture(1, 9, [1, 5], 12);
            TinygradBackend::use_test_kernels();
            let pack = TinygradBackend::kernels().unwrap();
            let prover = prepared(&f, BackendChoice::Tinygrad);
            let before = pack.secure_rows();
            prover.prove(&f.io, &f.traces).unwrap();
            let proved = pack.secure_rows();
            assert!(proved.0 > before.0, "a proof's layers of FRI, folded");
            assert!(proved.1 > before.1, "a proof's numerators, summed");
            assert!(proved.2 > before.2, "a proof's quotient, combined");
        }

        #[test]
        fn the_tinygrad_backend_is_reached_for_every_part_of_a_proof() {
            // Two backends that give the same proof say nothing if one of
            // them never ran. Counts only rise, and other tests may raise
            // them too, so each is held to having risen.
            let f = argmax::fixture(1, 9, [1, 5], 12);
            let before = calls::snapshot();
            let prover = prepared(&f, BackendChoice::Tinygrad);
            prover.prove(&f.io, &f.traces).unwrap();
            let after = calls::snapshot();
            let risen = |name: &str| {
                let at =
                    |all: &[(&str, u64)]| all.iter().find(|(known, _)| *known == name).unwrap().1;
                at(&after) > at(&before)
            };
            for name in [
                "PRECOMPUTE_TWIDDLES",
                "INTERPOLATE_COLUMNS",
                "EVALUATE_POLYNOMIALS",
                "BUILD_LEAVES",
                "BUILD_NEXT_LAYER",
                "CONSTRAINTS",
                "GENERATE_SECURE_POWERS",
                "LIFT_AND_ACCUMULATE",
                "INTERPOLATE",
                "SPLIT_AT_MID",
                "BARYCENTRIC_WEIGHTS",
                "BARYCENTRIC_EVAL_AT_POINT",
                "ACCUMULATE_NUMERATORS",
                "COMPUTE_QUOTIENTS_AND_COMBINE",
                "FOLD_CIRCLE_INTO_LINE",
                "FOLD_LINE",
                "GRIND",
            ] {
                assert!(risen(name), "{name} was not asked of the tinygrad backend");
                assert!(calls::of(name) > 0);
            }
        }
    }
}
