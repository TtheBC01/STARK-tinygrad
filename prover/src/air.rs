//! The tables and their constraints.
//!
//! One dense layer with a table activation is five tables, all linked by a
//! single LogUp relation, the **bus**. Every bus tuple is `(id, a, b)`, and
//! the id says what kind of thing it is (see [`bus`]).
//!
//! | table | rows | what it does |
//! | --- | --- | --- |
//! | Input | one per input element | takes each public input value from the verifier and re-emits it for the model's tables, as often as the wiring reads it |
//! | Multiply-accumulate | one per scalar multiply | reads an input element, accumulates `w * x`, and emits each output's final accumulator |
//! | Matmul check | one per input element | takes the place of multiply-accumulate: reads each input element once and proves a random combination of the layer's products |
//! | Rescale | one per output element | takes an accumulator, proves the rescale, saturates, applies the activation, and emits the output element |
//! | Activation | 256 | the layer's activation table |
//! | Range | 256 | the values 0 to 255 |
//!
//! Everything that depends on the model is in preprocessed columns, except
//! the rescale table's shift and quotient width. Those decide how many limb
//! columns the table has, so they are parameters of the table and come from
//! the commitment's table list.
//!
//! # The randomized matmul check
//!
//! A layer computes `acc_j = b_j + sum_i W[j][i] * x_i`. With one row per
//! multiply that is `n_in * n_out` rows. The check proves the same thing
//! from one row per input element.
//!
//! After the main trace is committed, a challenge `r` is drawn from the
//! extension field. Write `rho_j = r^(n_out - 1 - j)`. Two tables each
//! commit to a running sum in the interaction trace, and both are compared
//! with one **claim** that the proof carries:
//!
//! * the matmul check table proves `claim = sum_i x_i * (sum_j rho_j * W[j][i])`.
//!   The weights are preprocessed, one column per output, so the inner sum
//!   is a fixed combination of the row's columns;
//! * the rescale table proves `claim = sum_j rho_j * (acc_j - b_j)` over the
//!   accumulators it commits to.
//!
//! Together: `sum_j rho_j * (acc_j - b_j - sum_i W[j][i] * x_i) = 0`. The
//! accumulators, the inputs and the weights are all fixed before `r` is
//! drawn, so the left side is a polynomial in `r` of degree below `n_out`
//! with fixed coefficients. If any accumulator is wrong it is not the zero
//! polynomial, and a random `r` is a root with probability at most
//! `(n_out - 1) / |QM31|`.
//!
//! Sign convention (Stwo's): reading a tuple is multiplicity `+1`, producing
//! it `n` times is `-n`. A proof is a statement only if every table's claimed
//! sum and the verifier's own terms add to zero.

use num_traits::{One, Zero};
use serde::{Deserialize, Serialize};
use stwo::core::air::Component;
use stwo::core::channel::Channel;
use stwo::core::fields::qm31::SecureField;
use stwo::core::fields::FieldExpOps;
use stwo::core::pcs::TreeVec;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{
    relation, EvalAtRow, FrameworkComponent, FrameworkEval, RelationEntry, TraceLocationAllocator,
    INTERACTION_TRACE_IDX, ORIGINAL_TRACE_IDX,
};

use crate::model::Matmul;
use crate::util::{felt, m31, pp_id};

relation!(Bus, 3);

/// Everything drawn from the transcript after the main trace is committed.
/// There is one draw: the lookup challenges and the matmul check's challenge
/// come from the same point.
#[derive(Clone)]
pub struct Challenges {
    pub relation: Bus,
    /// `r` of the randomized matmul check, shared by every checked layer.
    pub matmul: SecureField,
}

impl Challenges {
    pub fn draw(channel: &mut impl Channel) -> Self {
        let relation = Bus::draw(channel);
        let matmul = channel.draw_secure_felt();
        Self { relation, matmul }
    }

    pub fn dummy() -> Self {
        Self {
            relation: Bus::dummy(),
            matmul: SecureField::one(),
        }
    }
}

/// A matmul check claim divided by the height of its table: what each row of
/// the table gives back.
pub fn claim_share(claim: SecureField, log_size: u32) -> SecureField {
    claim * SecureField::from(m31(1 << log_size)).inverse()
}

/// The coefficient of each output in the matmul check: `rho_j = r^(n_out - 1 - j)`.
///
/// The order is the one a Horner recurrence over the outputs produces, which
/// is how the rescale table accumulates its side.
pub fn matmul_powers(r: SecureField, n_out: usize) -> Vec<SecureField> {
    let mut powers = Vec::with_capacity(n_out);
    let mut power = SecureField::one();
    for _ in 0..n_out {
        powers.push(power);
        power *= r;
    }
    powers.reverse();
    powers
}

/// The first element of every bus tuple.
///
/// Different kinds of tuple share one relation, so they must never collide:
/// each kind gets its own ids.
pub mod bus {
    /// `(PUBLIC_INPUT, index, value)`: produced by the verifier, read by the
    /// Input table.
    pub const PUBLIC_INPUT: u32 = 0;
    /// `(RANGE8, value, 0)`: produced by the Range table for 0 to 255.
    pub const RANGE8: u32 = 1;

    /// `(tensor(t), index, value)`: one element of tensor `t`. Tensor 0 is the
    /// model input as the model's tables read it; tensor `k + 1` is the output
    /// of operation `k`.
    pub const fn tensor(t: u32) -> u32 {
        16 + 4 * t
    }

    /// `(accumulator(op), output index, acc)`: an output element's final
    /// accumulator, on its way from the multiply table to the rescale table.
    pub const fn accumulator(op: u32) -> u32 {
        17 + 4 * op
    }

    /// `(activation(op), x, y)`: one entry of operation `op`'s table.
    pub const fn activation(op: u32) -> u32 {
        18 + 4 * op
    }
}

/// log2 of the height of the Range and Activation tables.
pub const LOG_BYTE_TABLE: u32 = 8;

/// One table of the proof. The list of these is part of the model
/// commitment: it is everything the verifier knows about the tables besides
/// the preprocessed root.
///
/// Tensors are numbered: 0 is the model's input and `k + 1` is the output of
/// operation `k`. A table that reads a tensor names it by number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TableSpec {
    Input {
        log_size: u32,
    },
    Mac {
        op: u32,
        /// The tensor read.
        input: u32,
        log_size: u32,
    },
    /// The randomized check, in place of `Mac`.
    MatmulCheck {
        op: u32,
        /// The tensor read.
        input: u32,
        log_size: u32,
        /// Rows of the layer's weight matrix: outputs of a dense layer,
        /// output channels of a convolution.
        c_out: u32,
        /// Output positions: 1 for a dense layer.
        positions: u32,
        /// Weights held by one row.
        w_cols: u32,
        /// Input values held by one row.
        x_cols: u32,
    },
    Rescale {
        op: u32,
        log_size: u32,
        /// The rescale shift `s`.
        shift: u32,
        /// `B_q`: the signed bit width the quotient is range-checked to.
        q_bits: u32,
        /// Where the accumulators come from: the multiply table's rows, over
        /// the bus, or the matmul check's claim.
        matmul: Matmul,
    },
    /// An elementwise add of two tensors, saturated, with its activation.
    Add {
        op: u32,
        /// The two tensors read.
        a: u32,
        b: u32,
        log_size: u32,
    },
    Activation {
        op: u32,
    },
    /// Written with braces so that serde refuses unknown fields on it too.
    Range {},
}

pub const INPUT_PREPROCESSED: [&str; 3] = ["idx", "is_real", "read_count"];
pub const MAC_PREPROCESSED: [&str; 7] = [
    "w", "init", "keep", "is_last", "out_idx", "in_idx", "is_real",
];
/// A matmul check table with several rows to a group has these two
/// selectors: `keep` is 0 on a group's first row, `last` is 1 on its last.
pub const MATMUL_CHECK_GROUP_PREPROCESSED: [&str; 2] = ["keep", "last"];
pub const RESCALE_PREPROCESSED: [&str; 3] = ["out_idx", "is_real", "read_count"];
/// With the matmul check the rescale table has no bus read to gate, so no
/// `is_real`; it has the bias and the two selectors of its running sum.
pub const RESCALE_CHECK_PREPROCESSED: [&str; 5] =
    ["out_idx", "read_count", "bias", "step", "is_end"];
pub const ADD_PREPROCESSED: [&str; 3] = ["idx", "is_real", "read_count"];
pub const ACTIVATION_PREPROCESSED: [&str; 2] = ["x", "y"];
pub const RANGE_PREPROCESSED: [&str; 1] = ["value"];

/// The shape of a matmul check table.
///
/// Each column of the layer's weight matrix is a group of
/// [`Self::rows_per_group`] rows. Over a group's rows, in order, the weight
/// slots hold that column's `c_out` weights and the value slots hold the
/// `positions` input elements the column multiplies. A group has at least as
/// many slots of each kind as it needs; the spare ones come first and hold
/// zeros, which is what lets a running sum by Horner's rule ignore them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckShape {
    pub c_out: usize,
    pub positions: usize,
    pub w_cols: usize,
    pub x_cols: usize,
}

impl CheckShape {
    pub fn rows_per_group(&self) -> usize {
        self.c_out
            .div_ceil(self.w_cols)
            .max(self.positions.div_ceil(self.x_cols))
    }

    /// Whether a group is a single row. Then the two sides of a group's
    /// product are expressions over that row, and nothing but the running
    /// sum of the products is committed.
    pub fn single_row(&self) -> bool {
        self.rows_per_group() == 1
    }

    /// The output whose weight is in weight slot `slot` of a group, counting
    /// slots across the group's rows. None for a spare slot.
    pub fn output_of_slot(&self, slot: usize) -> Option<usize> {
        slot.checked_sub(self.rows_per_group() * self.w_cols - self.c_out)
    }

    /// The position whose input element is in value slot `slot` of a group.
    pub fn position_of_slot(&self, slot: usize) -> Option<usize> {
        slot.checked_sub(self.rows_per_group() * self.x_cols - self.positions)
    }
}

impl TableSpec {
    pub const fn log_size(&self) -> u32 {
        match *self {
            TableSpec::Input { log_size }
            | TableSpec::Mac { log_size, .. }
            | TableSpec::MatmulCheck { log_size, .. }
            | TableSpec::Rescale { log_size, .. }
            | TableSpec::Add { log_size, .. } => log_size,
            TableSpec::Activation { .. } | TableSpec::Range {} => LOG_BYTE_TABLE,
        }
    }

    /// The operation this table belongs to, if it belongs to one.
    pub const fn op(&self) -> Option<u32> {
        match *self {
            TableSpec::Mac { op, .. }
            | TableSpec::MatmulCheck { op, .. }
            | TableSpec::Rescale { op, .. }
            | TableSpec::Add { op, .. }
            | TableSpec::Activation { op } => Some(op),
            TableSpec::Input { .. } | TableSpec::Range {} => None,
        }
    }

    /// The shape of a matmul check table. None for any other table.
    pub const fn check_shape(&self) -> Option<CheckShape> {
        match *self {
            TableSpec::MatmulCheck {
                c_out,
                positions,
                w_cols,
                x_cols,
                ..
            } => Some(CheckShape {
                c_out: c_out as usize,
                positions: positions as usize,
                w_cols: w_cols as usize,
                x_cols: x_cols as usize,
            }),
            _ => None,
        }
    }

    pub fn preprocessed_names(&self) -> Vec<String> {
        let fixed: &[&str] = match self {
            TableSpec::Input { .. } => &INPUT_PREPROCESSED,
            TableSpec::Mac { .. } => &MAC_PREPROCESSED,
            TableSpec::MatmulCheck { .. } => &[],
            TableSpec::Rescale { matmul, .. } => match matmul {
                Matmul::Rows => &RESCALE_PREPROCESSED,
                Matmul::Check => &RESCALE_CHECK_PREPROCESSED,
            },
            TableSpec::Add { .. } => &ADD_PREPROCESSED,
            TableSpec::Activation { .. } => &ACTIVATION_PREPROCESSED,
            TableSpec::Range {} => &RANGE_PREPROCESSED,
        };
        let mut names: Vec<String> = fixed.iter().map(|name| name.to_string()).collect();
        if let Some(shape) = self.check_shape() {
            names.extend((0..shape.w_cols as u32).map(weight_column_name));
            names.extend((0..shape.x_cols as u32).map(index_column_name));
            names.extend((0..shape.x_cols as u32).map(real_column_name));
            if !shape.single_row() {
                names.extend(MATMUL_CHECK_GROUP_PREPROCESSED.map(String::from));
            }
        }
        names
    }

    fn prefix(&self) -> String {
        match self {
            TableSpec::Input { .. } => "input".into(),
            TableSpec::Mac { op, .. } => format!("op{op}/mac"),
            TableSpec::MatmulCheck { op, .. } => format!("op{op}/matmul"),
            TableSpec::Rescale { op, .. } => format!("op{op}/rescale"),
            TableSpec::Add { op, .. } => format!("op{op}/add"),
            TableSpec::Activation { op } => format!("op{op}/activation"),
            TableSpec::Range {} => "range".into(),
        }
    }

    pub fn column_id(&self, name: &str) -> PreProcessedColumnId {
        pp_id(&format!("{}/{name}", self.prefix()))
    }

    /// This table's preprocessed columns, in the order they are committed.
    pub fn preprocessed_ids(&self) -> Vec<PreProcessedColumnId> {
        self.preprocessed_names()
            .iter()
            .map(|name| self.column_id(name))
            .collect()
    }
}

/// The matmul check table's weight column `t`.
pub fn weight_column_name(t: u32) -> String {
    format!("w{t}")
}

/// The matmul check table's column of input element indices for value
/// column `t`.
pub fn index_column_name(t: u32) -> String {
    format!("idx{t}")
}

/// The matmul check table's column saying whether value column `t` reads an
/// input element. It is 0 for padding and for a spare slot.
pub fn real_column_name(t: u32) -> String {
    format!("real{t}")
}

/// The operations proved with the matmul check, in table order. The proof
/// carries one claim for each, in this order.
pub fn checked_ops(tables: &[TableSpec]) -> Vec<u32> {
    tables
        .iter()
        .filter_map(|table| match *table {
            TableSpec::MatmulCheck { op, .. } => Some(op),
            _ => None,
        })
        .collect()
}

/// Every preprocessed column of the proof, in tree order: table by table.
pub fn preprocessed_ids(tables: &[TableSpec]) -> Vec<PreProcessedColumnId> {
    tables
        .iter()
        .flat_map(TableSpec::preprocessed_ids)
        .collect()
}

pub fn preprocessed_log_sizes(tables: &[TableSpec]) -> Vec<u32> {
    tables
        .iter()
        .flat_map(|t| std::iter::repeat_n(t.log_size(), t.preprocessed_names().len()))
        .collect()
}

/// How a non-negative value of a given bit width is split into byte limbs.
///
/// All limbs but the last hold 8 bits. The last holds `top_bits`. Each limb is
/// looked up in the Range table; when `top_bits < 8` the last limb times
/// `2^(8 - top_bits)` is looked up as well, which holds only if the limb is
/// below `2^top_bits`. Together these prove the value is below `2^bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LimbPlan {
    pub n_limbs: usize,
    pub top_bits: u32,
}

impl LimbPlan {
    pub const fn new(bits: u32) -> Self {
        assert!(bits >= 1 && bits <= 30);
        let n_limbs = bits.div_ceil(8);
        Self {
            n_limbs: n_limbs as usize,
            top_bits: bits - 8 * (n_limbs - 1),
        }
    }

    pub const fn needs_scaled_lookup(&self) -> bool {
        self.top_bits < 8
    }

    /// The factor that moves the top limb's `top_bits` to the top of a byte.
    pub const fn top_scale(&self) -> u32 {
        1 << (8 - self.top_bits)
    }

    /// How many Range lookups a value with this plan makes.
    pub const fn n_lookups(&self) -> usize {
        self.n_limbs + self.needs_scaled_lookup() as usize
    }
}

/// The bus tuples a table row can produce or read, with their multiplicities.
/// Collected in the order the constraints declare them.
struct Entries<'a, E: EvalAtRow> {
    eval: &'a mut E,
    relation: &'a Bus,
}

impl<E: EvalAtRow> Entries<'_, E> {
    fn add(&mut self, multiplicity: E::EF, id: u32, a: E::F, b: E::F) {
        self.eval.add_to_relation(RelationEntry::new(
            self.relation,
            multiplicity,
            &[E::F::from(m31(id)), a, b],
        ));
    }

    fn read(&mut self, id: u32, a: E::F, b: E::F) {
        self.add(E::EF::one(), id, a, b);
    }

    /// Looks a value up in the Range table.
    fn range(&mut self, value: E::F) {
        self.read(bus::RANGE8, value, E::F::zero());
    }

    /// Looks up every limb of a value, and the scaled top limb if the plan
    /// calls for it.
    fn range_limbs(&mut self, limbs: &[E::F], plan: LimbPlan) {
        for limb in limbs {
            self.range(limb.clone());
        }
        if plan.needs_scaled_lookup() {
            let top = limbs.last().expect("a plan has at least one limb").clone();
            self.range(top * m31(plan.top_scale()));
        }
    }
}

/// `sum_i limbs[i] * 256^i`.
fn recompose<E: EvalAtRow>(limbs: &[E::F]) -> E::F {
    limbs
        .iter()
        .enumerate()
        .fold(E::F::zero(), |acc, (i, limb)| {
            acc + limb.clone() * m31(1 << (8 * i))
        })
}

fn constant<E: EvalAtRow>(value: i64) -> E::F {
    E::F::from(felt(value))
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct InputEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for InputEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let value = eval.next_trace_mask();

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Take the public value from the verifier, once.
        entries.add(
            E::EF::from(is_real),
            bus::PUBLIC_INPUT,
            idx.clone(),
            value.clone(),
        );
        // Emit it for the model's tables. How often is fixed by the wiring.
        entries.add(-E::EF::from(read_count), bus::tensor(0), idx, value);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Multiply-accumulate
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MacEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for MacEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Mac { op, input, .. } = self.spec else {
            unreachable!("a MacEval is built from a Mac spec")
        };
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let w = pre(&mut eval, "w");
        let init = pre(&mut eval, "init");
        let keep = pre(&mut eval, "keep");
        let is_last = pre(&mut eval, "is_last");
        let out_idx = pre(&mut eval, "out_idx");
        let in_idx = pre(&mut eval, "in_idx");
        let is_real = pre(&mut eval, "is_real");

        let x = eval.next_trace_mask();
        let [acc_prev, acc] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);

        // On the first row of an output element keep = 0 and init is the
        // bias, so the accumulator restarts. Row 0 is always such a row, which
        // cuts the wrap-around from the table's last row.
        eval.add_constraint(acc.clone() - keep * acc_prev - init - w * x.clone());

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Read the input element this row multiplies. Which element is
        // preprocessed; the value must be the one the Input table emitted.
        entries.add(E::EF::from(is_real), bus::tensor(input), in_idx, x);
        // Hand the finished accumulator to the rescale table.
        entries.add(-E::EF::from(is_last), bus::accumulator(op), out_idx, acc);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Matmul check
// ---------------------------------------------------------------------------

/// The constants of one matmul check table: the powers of the challenge that
/// weight its outputs and positions.
///
/// Output element `o * positions + p` is weighted by
/// `z^(c_out * positions - 1 - o * positions - p)`, which is
/// `r^(c_out - 1 - o) * z^(positions - 1 - p)` with `r = z^positions`. So a
/// column of weights is folded with `r` and a row of the unfolded input with
/// `z`, and the rescale table folds its accumulators, in order, with `z`.
#[derive(Clone, Debug)]
pub struct CheckPowers {
    /// For each weight column `t`: `r^(w_cols - 1 - t)`.
    pub w: Vec<SecureField>,
    /// For each value column `t`: `z^(x_cols - 1 - t)`.
    pub x: Vec<SecureField>,
    /// `r^w_cols`: what a group's weight sum is multiplied by from one row
    /// to the next.
    pub w_step: SecureField,
    /// `z^x_cols`, likewise for the values.
    pub x_step: SecureField,
}

impl CheckPowers {
    pub fn new(z: SecureField, shape: CheckShape) -> Self {
        let r = z.pow(shape.positions as u128);
        Self {
            w: matmul_powers(r, shape.w_cols),
            x: matmul_powers(z, shape.x_cols),
            w_step: r.pow(shape.w_cols as u128),
            x_step: z.pow(shape.x_cols as u128),
        }
    }
}

#[derive(Clone)]
pub struct MatmulCheckEval {
    pub spec: TableSpec,
    pub relation: Bus,
    pub shape: CheckShape,
    pub powers: CheckPowers,
    /// The layer's claim divided by the table height.
    pub claim_share: SecureField,
}

impl MatmulCheckEval {
    pub fn new(spec: TableSpec, challenges: &Challenges, claim: SecureField) -> Self {
        let shape = spec
            .check_shape()
            .expect("a MatmulCheckEval is built from a MatmulCheck spec");
        Self {
            spec,
            relation: challenges.relation.clone(),
            shape,
            powers: CheckPowers::new(challenges.matmul, shape),
            claim_share: claim_share(claim, spec.log_size()),
        }
    }
}

/// `sum_t terms[t] * powers[t]`, one coordinate of the extension field at a
/// time so that every product is in the base field.
fn combine_with_powers<E: EvalAtRow>(terms: &[E::F], powers: &[SecureField]) -> E::EF {
    let mut sum: [E::F; 4] = std::array::from_fn(|_| E::F::zero());
    for (term, power) in terms.iter().zip(powers) {
        for (coordinate, part) in sum.iter_mut().zip(power.to_m31_array()) {
            *coordinate += term.clone() * part;
        }
    }
    E::combine_ef(sum)
}

impl FrameworkEval for MatmulCheckEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::MatmulCheck { input, .. } = self.spec else {
            unreachable!("a MatmulCheckEval is built from a MatmulCheck spec")
        };
        let pre =
            |eval: &mut E, name: &str| eval.get_preprocessed_column(self.spec.column_id(name));

        // This row's weights, folded: sum_t r^(w_cols - 1 - t) * w_t. The
        // weights are preprocessed and the powers are constants the verifier
        // computes, so this is not a column.
        let weights: Vec<E::F> = (0..self.shape.w_cols as u32)
            .map(|t| pre(&mut eval, &weight_column_name(t)))
            .collect();
        let row_weights = combine_with_powers::<E>(&weights, &self.powers.w);

        // This row's input values, folded the same way. A value column that
        // reads nothing (padding, or a spare slot) has `real` = 0: its value
        // is left out of the sum and makes no lookup, so what the prover
        // puts there does not matter. Padding reads as zero because it is
        // not read at all.
        let mut reads = Vec::with_capacity(self.shape.x_cols);
        let mut values = Vec::with_capacity(self.shape.x_cols);
        for t in 0..self.shape.x_cols as u32 {
            let index = pre(&mut eval, &index_column_name(t));
            let real = pre(&mut eval, &real_column_name(t));
            let x = eval.next_trace_mask();
            values.push(real.clone() * x.clone());
            reads.push((real, index, x));
        }
        let row_values = combine_with_powers::<E>(&values, &self.powers.x);

        // The product this row adds to the running sum.
        let product = if self.shape.single_row() {
            // A group is one row: both sides are this row's expressions.
            row_weights * row_values
        } else {
            // A group is several rows. Each side is folded over the group's
            // rows by Horner's rule into a running column, restarted where
            // `keep` is 0, and the group's last row adds the product of the
            // two. Both columns depend on the challenge, so they live in the
            // interaction trace.
            let keep = pre(&mut eval, "keep");
            let last = pre(&mut eval, "last");
            let [u_prev, u] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
            let [v_prev, v] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
            eval.add_constraint(
                u.clone() - u_prev * self.powers.w_step * keep.clone() - row_weights,
            );
            eval.add_constraint(v.clone() - v_prev * self.powers.x_step * keep - row_values);
            u * v * last
        };

        // Every row adds its product and gives back an equal share of the
        // claim. The rows form a cycle, so the steps add to zero all the way
        // round: the products add up to the claim. No selector marks a first
        // or last row, and a padding row, whose weights are all zero, adds
        // nothing.
        let [sum_prev, sum] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
        eval.add_constraint(sum - sum_prev - product + self.claim_share);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Read each input element this row holds. Which element is
        // preprocessed.
        for (real, index, x) in reads {
            entries.add(E::EF::from(real), bus::tensor(input), index, x);
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Rescale, saturate and activation
// ---------------------------------------------------------------------------

/// What the rescale table needs to take its accumulators from a matmul check.
#[derive(Clone, Copy)]
pub struct RescaleCheck {
    /// The matmul challenge `r`.
    pub challenge: SecureField,
    /// The layer's claim.
    pub claim: SecureField,
}

#[derive(Clone)]
pub struct RescaleEval {
    pub spec: TableSpec,
    pub relation: Bus,
    /// Present exactly when the spec says the layer uses the matmul check.
    pub check: Option<RescaleCheck>,
}

impl RescaleEval {
    pub fn new(spec: TableSpec, challenges: &Challenges, claim: Option<SecureField>) -> Self {
        let TableSpec::Rescale { matmul, .. } = spec else {
            unreachable!("a RescaleEval is built from a Rescale spec")
        };
        let check = match matmul {
            Matmul::Rows => None,
            Matmul::Check => Some(RescaleCheck {
                challenge: challenges.matmul,
                claim: claim.expect("a checked layer has a claim"),
            }),
        };
        Self {
            spec,
            relation: challenges.relation.clone(),
            check,
        }
    }

    fn params(&self) -> (u32, u32, u32) {
        let TableSpec::Rescale {
            op, shift, q_bits, ..
        } = self.spec
        else {
            unreachable!("a RescaleEval is built from a Rescale spec")
        };
        (op, shift, q_bits)
    }
}

/// The saturate gadget: `y_sat` is `q` clamped to [-128, 127].
///
/// `b_hi` says q is above 127, `b_lo` that it is below -128, and `d` is how
/// far past the bound it is. The caller range-checks `d` and looks
/// `(y_sat, y)` up in an activation table; the gadget is sound only with
/// both.
fn saturate<E: EvalAtRow>(eval: &mut E, q: E::F, b_lo: E::F, b_hi: E::F, d: E::F, y_sat: E::F) {
    // Each selector must be a bit. Left free, the two equations below could
    // be solved for field-valued "bits" that make y_sat anything at all.
    //
    // There is no constraint that they are not both 1: in that case the
    // equation for d gives -257 whatever q is, and d's range check rejects
    // it.
    eval.add_constraint(b_lo.clone() * (b_lo.clone() - constant::<E>(1)));
    eval.add_constraint(b_hi.clone() * (b_hi.clone() - constant::<E>(1)));
    // y_sat = q when neither bit is set, 127 when b_hi, -128 when b_lo.
    eval.add_constraint(
        y_sat - q.clone() + (b_lo.clone() + b_hi.clone()) * q.clone() - b_hi.clone() * m31(127)
            + b_lo.clone() * m31(128),
    );
    // d = q - 128 when b_hi, -129 - q when b_lo, 0 otherwise. Its range
    // check is what forces a set bit to be justified. With both bits clear,
    // y_sat = q, and the activation lookup forces q into int8, because an
    // activation table has entries for int8 inputs only.
    eval.add_constraint(
        d - b_hi * (q.clone() - constant::<E>(128)) - b_lo * (constant::<E>(-129) - q),
    );
}

/// The limb plans of a rescale table: for the remainder `r`, and for the
/// shifted quotient and the saturation distance `d`, which share a width.
pub const fn rescale_limb_plans(shift: u32, q_bits: u32) -> (LimbPlan, LimbPlan) {
    (LimbPlan::new(shift), LimbPlan::new(q_bits))
}

impl FrameworkEval for RescaleEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let (op, shift, q_bits) = self.params();
        let (r_plan, q_plan) = rescale_limb_plans(shift, q_bits);

        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let out_idx = pre(&mut eval, "out_idx");
        let read_count = pre(&mut eval, "read_count");

        let acc = eval.next_trace_mask();
        let r_limbs: Vec<E::F> = (0..r_plan.n_limbs)
            .map(|_| eval.next_trace_mask())
            .collect();
        let q_limbs: Vec<E::F> = (0..q_plan.n_limbs)
            .map(|_| eval.next_trace_mask())
            .collect();
        let b_lo = eval.next_trace_mask();
        let b_hi = eval.next_trace_mask();
        let d_limbs: Vec<E::F> = (0..q_plan.n_limbs)
            .map(|_| eval.next_trace_mask())
            .collect();
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // The remainder, quotient and saturation distance are not columns of
        // their own: they are what the limbs add up to. The limbs' lookups
        // then prove 0 <= r < 2^s, -2^(B-1) <= q < 2^(B-1) and 0 <= d < 2^B.
        let r = recompose::<E>(&r_limbs);
        let q = recompose::<E>(&q_limbs) - constant::<E>(1 << (q_bits - 1));
        let d = recompose::<E>(&d_limbs);

        // Rescale: acc + 2^(s-1) = q * 2^s + r.
        eval.add_constraint(
            acc.clone() + constant::<E>(1 << (shift - 1)) - q.clone() * m31(1 << shift) - r,
        );

        saturate(&mut eval, q, b_lo, b_hi, d, y_sat.clone());

        // Where the accumulator comes from.
        let acc_read = match &self.check {
            // The multiply table hands it over the bus.
            None => Some(pre(&mut eval, "is_real")),
            // The matmul check: fold the accumulators, less their biases,
            // into a running sum by Horner's rule, so that the row of the
            // last output holds sum_j r^(n_out - 1 - j) * (acc_j - b_j), and
            // compare that with the claim. `step` is 1 on every real row but
            // the first, which is what starts the sum at row 0 and cuts it
            // off from the padding.
            Some(check) => {
                let bias = pre(&mut eval, "bias");
                let step = pre(&mut eval, "step");
                let is_end = pre(&mut eval, "is_end");
                let [sum_prev, sum] =
                    eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
                eval.add_constraint(
                    sum.clone() + (bias - acc.clone()) - sum_prev * check.challenge * step,
                );
                eval.add_constraint((sum - check.claim) * is_end);
                None
            }
        };

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        if let Some(is_real) = acc_read {
            entries.add(
                E::EF::from(is_real),
                bus::accumulator(op),
                out_idx.clone(),
                acc,
            );
        }
        entries.range_limbs(&r_limbs, r_plan);
        entries.range_limbs(&q_limbs, q_plan);
        entries.range_limbs(&d_limbs, q_plan);
        // The activation: (y_sat, y) must be a row of the layer's table. This
        // is also y_sat's range check: no row has an input outside int8.
        entries.read(bus::activation(op), y_sat, y.clone());
        // Emit the output element, as often as it is read.
        entries.add(-E::EF::from(read_count), bus::tensor(op + 1), out_idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Add
// ---------------------------------------------------------------------------

/// The saturation distance of an add fits one byte: the sum of two int8
/// values is at most 254 and at least -256, so it is past a bound by at
/// most 127.
pub const ADD_DISTANCE_PLAN: LimbPlan = LimbPlan::new(8);

#[derive(Clone)]
pub struct AddEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for AddEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Add {
            op,
            a: tensor_a,
            b: tensor_b,
            ..
        } = self.spec
        else {
            unreachable!("an AddEval is built from an Add spec")
        };
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");

        let a = eval.next_trace_mask();
        let b = eval.next_trace_mask();
        let b_lo = eval.next_trace_mask();
        let b_hi = eval.next_trace_mask();
        let d = eval.next_trace_mask();
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // What is saturated is the sum itself. It is not a column: both
        // terms are int8, because they are read from tensors, so the sum is
        // the integer sum.
        saturate(
            &mut eval,
            a.clone() + b.clone(),
            b_lo,
            b_hi,
            d.clone(),
            y_sat.clone(),
        );

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Element i of the output reads element i of each input.
        entries.add(
            E::EF::from(is_real.clone()),
            bus::tensor(tensor_a),
            idx.clone(),
            a,
        );
        entries.add(E::EF::from(is_real), bus::tensor(tensor_b), idx.clone(), b);
        entries.range_limbs(&[d], ADD_DISTANCE_PLAN);
        // The activation, which is also y_sat's range check.
        entries.read(bus::activation(op), y_sat, y.clone());
        // Emit the output element, as often as it is read.
        entries.add(-E::EF::from(read_count), bus::tensor(op + 1), idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Activation and Range
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct ActivationEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for ActivationEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Activation { op } = self.spec else {
            unreachable!("an ActivationEval is built from an Activation spec")
        };
        let x = eval.get_preprocessed_column(self.spec.column_id("x"));
        let y = eval.get_preprocessed_column(self.spec.column_id("y"));
        // How often each entry is used depends on the data, so it is a
        // witness. That is safe: the entries themselves are preprocessed.
        let multiplicity = eval.next_trace_mask();
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(-E::EF::from(multiplicity), bus::activation(op), x, y);
        eval.finalize_logup();
        eval
    }
}

#[derive(Clone)]
pub struct RangeEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for RangeEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let value = eval.get_preprocessed_column(self.spec.column_id("value"));
        let multiplicity = eval.next_trace_mask();
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(-E::EF::from(multiplicity), bus::RANGE8, value, E::F::zero());
        eval.finalize_logup();
        eval
    }
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

pub enum TableComponent {
    Input(FrameworkComponent<InputEval>),
    Mac(FrameworkComponent<MacEval>),
    MatmulCheck(FrameworkComponent<MatmulCheckEval>),
    Rescale(FrameworkComponent<RescaleEval>),
    Add(FrameworkComponent<AddEval>),
    Activation(FrameworkComponent<ActivationEval>),
    Range(FrameworkComponent<RangeEval>),
}

impl TableComponent {
    pub fn as_component(&self) -> &dyn Component {
        match self {
            TableComponent::Input(c) => c,
            TableComponent::Mac(c) => c,
            TableComponent::MatmulCheck(c) => c,
            TableComponent::Rescale(c) => c,
            TableComponent::Add(c) => c,
            TableComponent::Activation(c) => c,
            TableComponent::Range(c) => c,
        }
    }

    #[cfg(feature = "prover")]
    pub fn as_prover(
        &self,
    ) -> &dyn stwo::prover::ComponentProver<stwo::prover::backend::simd::SimdBackend> {
        match self {
            TableComponent::Input(c) => c,
            TableComponent::Mac(c) => c,
            TableComponent::MatmulCheck(c) => c,
            TableComponent::Rescale(c) => c,
            TableComponent::Add(c) => c,
            TableComponent::Activation(c) => c,
            TableComponent::Range(c) => c,
        }
    }
}

/// Builds one component per table. The order of `tables` fixes the order of
/// columns inside the main and interaction trees.
///
/// `matmul_claims` holds one claim per checked operation, in the order of
/// [`checked_ops`]. A checked operation's two tables are given the same one.
pub fn components(
    tables: &[TableSpec],
    challenges: &Challenges,
    claimed_sums: &[SecureField],
    matmul_claims: &[SecureField],
) -> Vec<TableComponent> {
    assert_eq!(tables.len(), claimed_sums.len());
    let checked = checked_ops(tables);
    assert_eq!(checked.len(), matmul_claims.len());
    let claim_of = |op: u32| -> Option<SecureField> {
        let position = checked.iter().position(|&checked_op| checked_op == op)?;
        Some(matmul_claims[position])
    };
    let mut allocator =
        TraceLocationAllocator::new_with_preprocessed_columns(&preprocessed_ids(tables));
    tables
        .iter()
        .zip(claimed_sums)
        .map(|(&spec, &sum)| {
            let relation = challenges.relation.clone();
            let a = &mut allocator;
            match spec {
                TableSpec::Input { .. } => TableComponent::Input(FrameworkComponent::new(
                    a,
                    InputEval { spec, relation },
                    sum,
                )),
                TableSpec::Mac { .. } => {
                    TableComponent::Mac(FrameworkComponent::new(a, MacEval { spec, relation }, sum))
                }
                TableSpec::MatmulCheck { op, .. } => {
                    let claim = claim_of(op).expect("a matmul check table is a checked op");
                    TableComponent::MatmulCheck(FrameworkComponent::new(
                        a,
                        MatmulCheckEval::new(spec, challenges, claim),
                        sum,
                    ))
                }
                TableSpec::Rescale { op, .. } => TableComponent::Rescale(FrameworkComponent::new(
                    a,
                    RescaleEval::new(spec, challenges, claim_of(op)),
                    sum,
                )),
                TableSpec::Add { .. } => {
                    TableComponent::Add(FrameworkComponent::new(a, AddEval { spec, relation }, sum))
                }
                TableSpec::Activation { .. } => TableComponent::Activation(
                    FrameworkComponent::new(a, ActivationEval { spec, relation }, sum),
                ),
                TableSpec::Range {} => TableComponent::Range(FrameworkComponent::new(
                    a,
                    RangeEval { spec, relation },
                    sum,
                )),
            }
        })
        .collect()
}

/// Log sizes of every column in the preprocessed, main and interaction trees,
/// from the table list alone.
pub fn column_log_sizes(tables: &[TableSpec]) -> TreeVec<Vec<u32>> {
    let zeros = vec![SecureField::zero(); tables.len()];
    let claims = vec![SecureField::zero(); checked_ops(tables).len()];
    let built = components(tables, &Challenges::dummy(), &zeros, &claims);
    let mut sizes = TreeVec::concat_cols(
        built
            .iter()
            .map(|c| c.as_component().trace_log_degree_bounds()),
    );
    sizes[0] = preprocessed_log_sizes(tables);
    sizes
}

/// The number of constraints over all tables.
pub fn constraint_count(tables: &[TableSpec]) -> usize {
    let zeros = vec![SecureField::zero(); tables.len()];
    let claims = vec![SecureField::zero(); checked_ops(tables).len()];
    components(tables, &Challenges::dummy(), &zeros, &claims)
        .iter()
        .map(|c| c.as_component().n_constraints())
        .sum()
}

/// What a table list commits to, tree by tree: preprocessed, main trace,
/// interaction trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub columns: [usize; 3],
    /// The heights of a tree's columns, added up.
    pub cells: [u64; 3],
}

pub fn size(tables: &[TableSpec]) -> Size {
    let sizes = column_log_sizes(tables);
    Size {
        columns: std::array::from_fn(|tree| sizes[tree].len()),
        cells: std::array::from_fn(|tree| sizes[tree].iter().map(|&log| 1u64 << log).sum()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cost of the two ways of proving a layer, counted by hand for 7
    /// inputs and 9 outputs with shift 7 and a 12-bit quotient.
    #[test]
    fn sizes_of_a_layer_proved_each_way() {
        let tables = |matmul| {
            vec![
                TableSpec::Input { log_size: 4 },
                match matmul {
                    Matmul::Rows => TableSpec::Mac {
                        op: 0,
                        input: 0,
                        log_size: 6,
                    },
                    Matmul::Check => TableSpec::MatmulCheck {
                        op: 0,
                        input: 0,
                        log_size: 4,
                        c_out: 9,
                        positions: 1,
                        w_cols: 9,
                        x_cols: 1,
                    },
                },
                TableSpec::Rescale {
                    op: 0,
                    log_size: 4,
                    shift: 7,
                    q_bits: 12,
                    matmul,
                },
                TableSpec::Activation { op: 0 },
                TableSpec::Range {},
            ]
        };
        // Everything but the layer's first table and the rescale table's
        // accumulator link: the Input table (3 preprocessed, 1 main, one
        // LogUp column of 4), the rescale table's other columns, the
        // Activation table and the Range table.
        let rows = size(&tables(Matmul::Rows));
        let check = size(&tables(Matmul::Check));
        // Multiply-accumulate: 7 preprocessed, 2 main, one LogUp column.
        // Rescale: 3 preprocessed.
        assert_eq!(rows.columns[0], 3 + 7 + 3 + 2 + 1);
        // Matmul check: index, real-row flag and 9 weight columns; one main
        // column; a running sum and one LogUp column. Rescale: 5
        // preprocessed, and a running sum in place of a bus read.
        assert_eq!(check.columns[0], 3 + (2 + 9) + 5 + 2 + 1);
        assert_eq!(rows.columns[1] - check.columns[1], 1);
        // By rows: 2 * 64 cells in the multiply table's main trace. With
        // the check: 16.
        assert_eq!(rows.cells[1] - check.cells[1], 2 * 64 - 16);
        assert_eq!(
            rows.cells[0] - check.cells[0],
            (7 * 64 + 3 * 16) - (11 * 16 + 5 * 16)
        );
        // The rescale table has 11 bus entries by rows, which is six LogUp
        // columns, and 10 with the check, which is five and the running sum:
        // the same width. The difference is the first table: one LogUp
        // column over 64 rows, against a LogUp column and a running sum
        // over 16.
        assert_eq!(
            check.cells[2] as i64 - rows.cells[2] as i64,
            (4 + 4) * 16 - 4 * 64
        );
    }

    #[test]
    fn limb_plans() {
        let cases = [
            (1, 1, 1),
            (7, 1, 7),
            (8, 1, 8),
            (9, 2, 1),
            (16, 2, 8),
            (17, 3, 1),
            (29, 4, 5),
            (30, 4, 6),
        ];
        for (bits, n_limbs, top_bits) in cases {
            let plan = LimbPlan::new(bits);
            assert_eq!(
                (plan.n_limbs, plan.top_bits),
                (n_limbs, top_bits),
                "{bits} bits"
            );
            assert_eq!(plan.needs_scaled_lookup(), top_bits < 8);
            // The plan covers exactly `bits` bits.
            assert_eq!(8 * (plan.n_limbs as u32 - 1) + plan.top_bits, bits);
            if plan.needs_scaled_lookup() {
                // The largest allowed top limb, scaled, is still a byte; one more is not.
                let max_top = (1u32 << plan.top_bits) - 1;
                assert!(max_top * plan.top_scale() < 256);
                assert!((max_top + 1) * plan.top_scale() >= 256);
            }
        }
    }

    #[test]
    fn bus_ids_do_not_collide() {
        let mut ids = vec![bus::PUBLIC_INPUT, bus::RANGE8];
        for k in 0..50 {
            ids.extend([bus::tensor(k), bus::accumulator(k), bus::activation(k)]);
        }
        let unique: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn table_specs_round_trip_through_json() {
        let tables = vec![
            TableSpec::Input { log_size: 4 },
            TableSpec::Mac {
                op: 0,
                input: 0,
                log_size: 6,
            },
            TableSpec::Rescale {
                op: 0,
                log_size: 4,
                shift: 4,
                q_bits: 12,
                matmul: Matmul::Rows,
            },
            TableSpec::Activation { op: 0 },
            TableSpec::MatmulCheck {
                op: 1,
                input: 1,
                log_size: 4,
                c_out: 3,
                positions: 1,
                w_cols: 3,
                x_cols: 1,
            },
            TableSpec::Rescale {
                op: 1,
                log_size: 4,
                shift: 4,
                q_bits: 12,
                matmul: Matmul::Check,
            },
            TableSpec::Activation { op: 1 },
            TableSpec::Add {
                op: 2,
                a: 2,
                b: 1,
                log_size: 4,
            },
            TableSpec::Activation { op: 2 },
            TableSpec::Range {},
        ];
        let json = serde_json::to_string(&tables).unwrap();
        assert!(json.contains(r#"{"kind":"mac","op":0,"input":0,"log_size":6}"#));
        assert!(json.contains(r#"{"kind":"add","op":2,"a":2,"b":1,"log_size":4}"#));
        assert!(json.contains(
            r#"{"kind":"rescale","op":0,"log_size":4,"shift":4,"q_bits":12,"matmul":"rows"}"#
        ));
        assert!(json.contains(
            r#"{"kind":"matmul_check","op":1,"input":1,"log_size":4,"c_out":3,"positions":1,"w_cols":3,"x_cols":1}"#
        ));
        assert!(json.contains(r#""q_bits":12,"matmul":"check"}"#));
        assert!(json.contains(r#"{"kind":"range"}"#));
        assert_eq!(
            serde_json::from_str::<Vec<TableSpec>>(&json).unwrap(),
            tables
        );
        // Unknown and missing fields are refused.
        assert!(serde_json::from_str::<TableSpec>(r#"{"kind":"range","extra":1}"#).is_err());
        assert!(
            serde_json::from_str::<TableSpec>(r#"{"kind":"activation","op":0,"x":1}"#).is_err()
        );
        assert!(serde_json::from_str::<TableSpec>(r#"{"kind":"mac","op":0}"#).is_err());
        assert!(serde_json::from_str::<TableSpec>(r#"{"kind":"other"}"#).is_err());
    }
}
