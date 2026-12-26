//! The tables and their constraints.
//!
//! A model is a handful of tables, all linked by a single LogUp relation,
//! the **bus**. A bus tuple is `(id, a, b)`, and the id says what kind of
//! thing it is (see [`bus`]).
//!
//! | table | rows | what it does |
//! | --- | --- | --- |
//! | Input | one per input element | takes each public input value from the verifier and re-emits it for the model's tables, as often as the wiring reads it |
//! | Multiply-accumulate | one per scalar multiply | reads an input element, accumulates `w * x`, and emits each output's final accumulator |
//! | Matmul check | a few per column of a weight matrix | takes the place of multiply-accumulate: reads each input element and proves a random combination of a layer's products |
//! | Dot check | a few per channel | reads each element of two tensors and proves a random combination of the products of one's positions with the other's |
//! | Softmax | a few per row of scores | reads the scores, proves which is the largest, looks up each one's weight, and emits the weights and their sum |
//! | Division | one per output element | takes a weighted sum and its row's total, proves the rounded quotient, applies the activation, and emits the output element |
//! | Layer norm | one per element | reads a position's channels, adds them and their squares up, proves each channel's rounded quotient, applies the activation, and emits the output element |
//! | Root | one per position | takes a position's two sums and proves the divisor they give, which is a square root |
//! | Rescale | one per output element | takes an accumulator, proves the rescale, saturates, applies the activation, and emits the output element |
//! | Argmax | one per output at each position | takes a position's accumulators, proves which is the largest and the lowest of those, and emits its index as the position's output element |
//! | Add | one per output element | reads an element of each of two tensors, saturates the sum, applies the activation, and emits the output element |
//! | Scaled add | one per output element | reads an element of each of two tensors and emits the sum of the two, each shifted left, as an accumulator for a rescale table |
//! | Product | one per output element | reads an element of each of two tensors, proves their product, and emits it as an accumulator for a rescale table |
//! | Embedding | one per output element | reads a token's id, looks up the entry of the id in the output's channel, and emits it as the output element |
//! | Entries | one per entry of an embedding's table | an embedding's table: its entries by key, and how often each is looked up |
//! | Rotary | one per output element | reads an element and its partner channel's at the same position, proves `cos * a + sin * b` with the row's own two integers, and emits it as an accumulator for a rescale table |
//! | Max pooling | one per output element | reads the elements of a window, proves which is the largest, applies the activation, and emits the output element |
//! | Copy | one per output element | reads an element of some tensor and emits it as an element of another: tensors joined, or a part of one |
//! | Constant | one per element | emits the elements of a tensor that is part of the model |
//! | Activation | 256 | an activation table |
//! | Exponential | 256 | a softmax's weights, by distance from the largest score |
//! | Range | 256 | the values 0 to 255 |
//!
//! # Tables are shared
//!
//! Operations whose tables would have the same parameters can share one
//! table, so a proof has far fewer columns than a table for every operation
//! would give it.
//!
//! * A matmul check table holds layers of one shape: the same output
//!   channels, positions and row layout. A convolution with groups counts
//!   as the shape of one of its groups.
//! * A dot check table holds channel dots whose two tensors have the same
//!   numbers of positions. How many channels and groups each has is in the
//!   preprocessed columns.
//! * A rescale table holds layers with the same shift and quotient width,
//!   proved the same way.
//! * An argmax table is the one argmax a model has, which is its last
//!   operation. Its matmul check table is in the argmax's order of powers,
//!   and holds no layer of the other order.
//! * An add table holds adds.
//! * A scaled add table holds the adds with one pair of input shifts.
//! * A product table holds products, and a rotary table rotaries.
//! * An embedding table holds embeddings. An entries table is one
//!   embedding's own.
//! * A max pooling table holds poolings with windows of one size.
//! * A copy table holds any joins and parts, and a constant table any constants.
//! * A softmax table holds softmaxes whatever their shapes, as long as a row
//!   holds as many scores.
//! * A division table holds divisions with remainders of one width.
//! * A layer norm table holds layer normalizations whose divisions have one
//!   width, and a root table any.
//! * An exponential table is shared as an activation table is.
//! * An activation table is one table of 256 entries; operations that use
//!   the same entries use the same table.
//! * A multiply-accumulate table is still one operation's own.
//!
//! Which operations share is the prover's choice at setup, recorded in the
//! table list. The verifier needs only that every operation is in the
//! tables it should be.
//!
//! In a shared table each operation has a run of consecutive rows, in the
//! order of the operations. What differs from one operation to the next is
//! in preprocessed columns: the weights and wiring as before, and now also
//! the bus ids of the tensors a row reads and writes and of the activation
//! table it uses. The rows after the last operation are padding.
//!
//! Everything that depends on the model is therefore in preprocessed
//! columns, except the parameters that decide which columns a table has.
//! Those come from the commitment's table list.
//!
//! # The randomized matmul check
//!
//! A layer computes `acc_j = b_j + sum_i W[j][i] * x_i`. With one row per
//! multiply that is `n_in * n_out` rows. The check proves the same thing
//! from far fewer.
//!
//! After the main trace is committed, a challenge `r` is drawn from the
//! extension field. Write `rho_j = r^(n_out - 1 - j)`. Two tables each
//! commit to a running sum in the interaction trace, restarted at each
//! layer's first row:
//!
//! * on a layer's last row the matmul check table holds
//!   `sum_i x_i * (sum_j rho_j * W[j][i])`. The weights are preprocessed,
//!   so the inner sum is a fixed combination of a row's columns;
//! * on a layer's last row the rescale table holds
//!   `sum_j rho_j * (acc_j - b_j)` over the accumulators it commits to.
//!
//! The two are made equal by the bus: the matmul check table puts its sum on
//! the bus under the layer's key, and the rescale table reads it under the
//! same key. The key is the bus id of the layer's output tensor, which no
//! two layers share.
//!
//! An argmax table takes the place of the rescale table for the layer of an
//! argmax: it commits to the same accumulators and folds them the same way,
//! over rows that are in order of position and then output. The matmul check
//! table of that layer gives each output its power in that order: see
//! [`CheckPowers`].
//!
//! Together: `sum_j rho_j * (acc_j - b_j - sum_i W[j][i] * x_i) = 0`. The
//! accumulators, the inputs and the weights are all fixed before `r` is
//! drawn, so the left side is a polynomial in `r` of degree below `n_out`
//! with fixed coefficients. If any accumulator is wrong it is not the zero
//! polynomial, and a random `r` is a root with probability at most
//! `(n_out - 1) / |QM31|`.
//!
//! A convolution with groups has a weight matrix in blocks, and the table
//! holds only the blocks, one group's rows after another's. The identity is
//! the same one; the matmul check table reaches each group's powers of `r`
//! by multiplying its running sum, where a group begins, by the power that
//! a whole group of outputs takes up.
//!
//! # The check between two computed tensors
//!
//! A channel dot computes `acc_ij = sum_k a_ki * b_kj`, with neither side
//! fixed by the model. The identity is the one above with `a_ki` in the
//! place of the weight `W[i][k]`, no bias, and the same challenge. The only
//! difference is where that side comes from: the dot check table reads it
//! over the bus, as it reads the other, where the matmul check table has it
//! in preprocessed columns. The argument needs the accumulators and both
//! tensors to be fixed before `r` is drawn. They are: all three are in the
//! main trace, which is committed first.
//!
//! Groups are a convolution's: the channels are cut into runs, and each run
//! has a block of outputs of its own.
//!
//! # The softmax average
//!
//! One operation in three tables. The softmax table turns scores into
//! weights, and puts each on the bus under the operation's own id, and each
//! row's total. The dot check table proves the weighted sums of the values:
//! they are a channel dot whose channels are the keys, of the values with
//! the weights. The division table holds those sums, reads each one's total,
//! and proves the quotient.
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

use crate::model::{
    bits_range, Matmul, INT8_BITS, NORM_ROOT_BITS, NORM_SQUARES_BITS, NORM_SUM_BYTES,
    WIDE_NORM_DIVISOR_BITS,
};
use crate::util::{felt, m31, pp_id};

// Six elements: an ordinary tuple uses the first three, and a matmul sum on
// its way between two tables uses all six.
relation!(Bus, 6);

impl Bus {
    /// The relation's elements: the powers that an entry's values are
    /// combined with, and `z`, which is taken from the sum.
    pub fn elements(&self) -> ([SecureField; 6], SecureField) {
        (self.0.alpha_powers, self.0.z)
    }
}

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
    /// `(CLAIM, key, s0, s1, s2, s3)`: a layer's matmul sum, an element of
    /// the extension field given by its four coordinates, on its way from
    /// the matmul check table to the rescale table. The key is the bus id of
    /// the layer's output tensor.
    pub const CLAIM: u32 = 2;
    /// `(LENGTH, position, bit)`: produced by the verifier for each position
    /// of a padded model's text, 1 before the text's length and 0 from it on;
    /// read by the length table.
    pub const LENGTH: u32 = 3;
    /// `(LIVE, position, bit)`: the same bit, emitted by the length table for
    /// the cells of padded softmax tables to read.
    pub const LIVE: u32 = 4;

    // Each id below is for one tensor, operation or table. They are kept
    // apart by their remainder modulo `KINDS`.
    const FIRST: u32 = 16;
    const KINDS: u32 = 8;

    const fn numbered(kind: u32, number: u32) -> u32 {
        FIRST + KINDS * number + kind
    }

    /// `(tensor(t), index, value)`: one element of tensor `t`. Tensor 0 is the
    /// model input as the model's tables read it; tensor `k + 1` is the output
    /// of operation `k`.
    pub const fn tensor(t: u32) -> u32 {
        numbered(0, t)
    }

    /// `(accumulator(op), output index, acc)`: an output element's final
    /// accumulator, on its way from the multiply table, or from a scaled add
    /// table, to the rescale table.
    pub const fn accumulator(op: u32) -> u32 {
        numbered(1, op)
    }

    /// `(activation(id), x, y)`: one entry of activation table `id`.
    pub const fn activation(id: u32) -> u32 {
        numbered(2, id)
    }

    /// `(weight(op), index, w)`: the weight of one score of a softmax, at the
    /// score's own index, on its way from the softmax table to the dot check
    /// table.
    pub const fn weight(op: u32) -> u32 {
        numbered(3, op)
    }

    /// `(total(op), run, total)`: the sum of the weights of one row of
    /// scores, on its way from the softmax table to the division table.
    pub const fn total(op: u32) -> u32 {
        numbered(4, op)
    }

    /// `(exponential(id), distance, w)`: one entry of exponential table `id`.
    pub const fn exponential(id: u32) -> u32 {
        numbered(5, id)
    }

    /// `(root(op), position, sum, squares, divisor)`: what the channels of
    /// one position of a layer normalization add up to, and the divisor the
    /// layer norm table uses for it, on their way to the root table.
    pub const fn root(op: u32) -> u32 {
        numbered(6, op)
    }

    /// `(entry(op), key, value)`: one entry of embedding `op`'s table, with
    /// key `channel * vocab + id`. This is the last kind `KINDS` has room
    /// for.
    pub const fn entry(op: u32) -> u32 {
        numbered(7, op)
    }

    /// `(position_shift(op), position, divisor, 2^t, 2^max(0, t - 9),
    /// floor(2^(t-1)))`: a position of a layer normalization of a wide
    /// tensor, its divisor and what its shift `t` gives, on their way from
    /// the root table to the layer norm table. Of the root's kind, after
    /// every operation's number: an operation's number is below
    /// `crate::model::MAX_OPS`.
    pub const fn position_shift(op: u32) -> u32 {
        numbered(6, op + SHIFT_NUMBERS)
    }

    const SHIFT_NUMBERS: u32 = 1024;
    const _: () = assert!(SHIFT_NUMBERS as usize >= crate::model::MAX_OPS);
}

/// log2 of the height of the Range and Activation tables.
pub const LOG_BYTE_TABLE: u32 = 8;

/// One table of the proof. The list of these is part of the model
/// commitment: it is everything the verifier knows about the tables besides
/// the preprocessed root.
///
/// A table that holds several operations lists them in `ops`, in the order
/// their rows come. Which tensors an operation reads and writes is not here:
/// it is in the table's preprocessed columns, under the root.
/// The width of an int8 tensor: what a table's width is when the
/// commitment does not say.
pub(crate) const fn int8_bits() -> u32 {
    INT8_BITS
}

pub(crate) fn is_int8_bits(bits: &u32) -> bool {
    *bits == INT8_BITS
}

fn is_false(flag: &bool) -> bool {
    !*flag
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TableSpec {
    Input {
        log_size: u32,
    },
    /// One operation's own: a row per scalar multiply.
    Mac {
        op: u32,
        /// The tensor read.
        input: u32,
        log_size: u32,
    },
    /// The randomized check, in place of `Mac`, for every operation of one
    /// shape.
    MatmulCheck {
        ops: Vec<u32>,
        log_size: u32,
        /// Rows of a layer's weight matrix: outputs of a dense layer, output
        /// channels of a convolution, or of one group of a convolution with
        /// groups.
        c_out: u32,
        /// Output positions: 1 for a dense layer.
        positions: u32,
        /// Weights held by one row.
        w_cols: u32,
        /// Input values held by one row.
        x_cols: u32,
        /// Whether its layer's accumulators are taken in order of position
        /// and then output, as an argmax table has them. Left out where
        /// not: every other layer's are in order of output and then
        /// position.
        #[serde(default, skip_serializing_if = "is_false")]
        by_position: bool,
    },
    /// The randomized check of the products of two computed tensors, for
    /// every channel dot whose tensors have these numbers of positions.
    DotCheck {
        ops: Vec<u32>,
        log_size: u32,
        /// Positions of each channel of the first tensor and of the second.
        a_positions: u32,
        b_positions: u32,
        /// Elements of each tensor held by one row.
        a_cols: u32,
        b_cols: u32,
    },
    /// The weights of softmaxes: for each row of scores the largest, every
    /// score's weight, and their total.
    Softmax {
        ops: Vec<u32>,
        log_size: u32,
        /// Scores held by one row of the table.
        cols: u32,
        /// Whether its softmaxes are padded: a cell takes part only where
        /// its key is before the text's length or is its query's own. Left
        /// out where not.
        #[serde(default, skip_serializing_if = "is_false")]
        padded: bool,
    },
    /// A padded model's: a row for each position of its text, which reads
    /// the position's bit from the verifier and hands it to the padded
    /// softmax tables.
    Length {
        log_size: u32,
    },
    /// The divisions of softmaxes whose remainders have this many byte
    /// limbs, each with its activation. The dividends come from a dot check.
    Division {
        ops: Vec<u32>,
        log_size: u32,
        limbs: u32,
    },
    /// The layer normalizations whose divisions are range-checked to one
    /// width, each with its saturation and its activation.
    LayerNorm {
        ops: Vec<u32>,
        log_size: u32,
        bits: u32,
        /// Whether its layer normalizations read wide tensors (spec v1),
        /// which have their own constraints. Left out where not.
        #[serde(default, skip_serializing_if = "is_false")]
        wide: bool,
    },
    /// The divisors of layer normalizations: a square root for each
    /// position.
    Root {
        ops: Vec<u32>,
        log_size: u32,
        /// Whether its layer normalizations read wide tensors.
        #[serde(default, skip_serializing_if = "is_false")]
        wide: bool,
    },
    /// The rescale of every operation with one shift and quotient width,
    /// proved one way.
    Rescale {
        ops: Vec<u32>,
        log_size: u32,
        /// The rescale shift `s`.
        shift: u32,
        /// `B_q`: the signed bit width the quotient is range-checked to.
        q_bits: u32,
        /// Where the accumulators come from: the multiply tables' rows, over
        /// the bus, or the matmul check's sums.
        matmul: Matmul,
        /// The width of what the table writes, which it saturates at: 8 for
        /// int8, which the commitment leaves unsaid.
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        bits: u32,
    },
    /// A model's argmax: for each position, a row for each output, in order,
    /// with the output's accumulator. The rows prove which is the largest
    /// and the lowest index that has it, and the position's last row emits
    /// that index.
    Argmax {
        ops: Vec<u32>,
        log_size: u32,
        /// The width a row's distance below its position's largest is
        /// range-checked to.
        d_bits: u32,
    },
    /// Every elementwise add of two tensors of one width of output and of
    /// saturation distance, saturated, with its activation.
    Add {
        ops: Vec<u32>,
        log_size: u32,
        /// The width of what the table writes, which it saturates at.
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        bits: u32,
        /// The width the saturation distance is checked to: that of the
        /// wider input, which a sum is past a bound by less than.
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        distance_bits: u32,
    },
    /// The adds that shift their inputs by one pair of shifts. A row emits
    /// `a * 2^shift_a + b * 2^shift_b` as an accumulator, and the add's
    /// rescale table, which takes accumulators over the bus, does the rest.
    ScaledAdd {
        ops: Vec<u32>,
        log_size: u32,
        shift_a: u32,
        shift_b: u32,
        /// The widths of the two tensors read. With its shift, each bounds
        /// the size of a shifted value.
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        bits_a: u32,
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        bits_b: u32,
    },
    /// Every product of two tensors, element by element. A row commits to
    /// `a * b` and emits it as an accumulator, and the product's rescale
    /// table, which takes accumulators over the bus, does the rest.
    Product {
        ops: Vec<u32>,
        log_size: u32,
    },
    /// Every rotary. A row commits to `cos * a + sin * b`, with `a` its
    /// element, `b` its partner's and the two integers preprocessed, and
    /// emits it as an accumulator for the rotary's rescale table.
    Rotary {
        ops: Vec<u32>,
        log_size: u32,
    },
    /// Every embedding: a row for each output element, which reads its
    /// token's id and looks its value up in the embedding's entries table.
    Embedding {
        ops: Vec<u32>,
        log_size: u32,
    },
    /// Part of the table of one embedding: the entries whose keys are from
    /// `part * 2^ENTRIES_LOG_PART` on, a row for each, at most
    /// `2^ENTRIES_LOG_PART` of them. An embedding's parts together hold its
    /// vocabulary by channels entries, at most 2^26. The proof library holds
    /// memory in proportion to the tallest table, so one table of 2^26 rows
    /// would cost several times what its cells do.
    Entries {
        op: u32,
        part: u32,
        log_size: u32,
    },
    /// The max poolings with one size of window, each with its activation.
    MaxPool {
        ops: Vec<u32>,
        log_size: u32,
        /// Elements of a window: kernel height times kernel width.
        window: u32,
    },
    /// Every join of tensors and every part taken of one.
    Copy {
        ops: Vec<u32>,
        log_size: u32,
    },
    /// Every tensor that is part of the model. It has no witness columns.
    Constant {
        ops: Vec<u32>,
        log_size: u32,
    },
    /// Activation table `id`, with a row for each input of `bits` bits. An
    /// int8 table is the activation; a wide one is the identity on its
    /// width, which a wide output, having no activation, is looked up in for
    /// its range check. Which operations use it is in their own tables'
    /// preprocessed columns.
    Activation {
        id: u32,
        #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
        bits: u32,
    },
    /// Exponential table `id`: the weights of a softmax's scores by their
    /// distance from the largest.
    Exponential {
        id: u32,
    },
    /// Written with braces so that serde refuses unknown fields on it too.
    Range {},
}

pub const INPUT_PREPROCESSED: [&str; 3] = ["idx", "is_real", "read_count"];
/// A length table's: a row's position, whether it is one of the text's, and
/// how many cells of the padded softmax tables read its bit.
pub const LENGTH_PREPROCESSED: [&str; 3] = ["position", "is_real", "reads"];
/// A padded softmax table's, after the others: the key of a row's first cell.
pub const PADDED_SOFTMAX_PREPROCESSED: [&str; 1] = ["key"];
pub const MAC_PREPROCESSED: [&str; 7] = [
    "w", "init", "keep", "is_last", "out_idx", "in_idx", "is_real",
];
/// A matmul check table with several rows to a group has these two
/// selectors: `keep` is 0 on a group's first row, `last` is 1 on its last.
pub const MATMUL_CHECK_GROUP_PREPROCESSED: [&str; 2] = ["keep", "last"];
/// After a matmul check table's weights and wiring: `src` is the bus id of
/// the tensor a row reads, `start` is 1 on a layer's first row and `end` on
/// its last, `next` is 1 on the first row of each group of a convolution
/// with groups but the first, and `key` is the layer's key for its sum.
pub const MATMUL_CHECK_LINK_PREPROCESSED: [&str; 5] = ["src", "start", "next", "end", "key"];
/// A dot check table's columns after those of its reads: `keep` and `last`
/// mark where a channel's rows go on and end, `a_tensor` and `b_tensor` are
/// the bus ids of the two tensors a row reads, and the others are a matmul
/// check table's.
pub const DOT_CHECK_LINK_PREPROCESSED: [&str; 8] = [
    "keep", "last", "a_tensor", "b_tensor", "start", "next", "end", "key",
];
/// A softmax table's columns before the flags of its cells. A row holds
/// consecutive scores of one row of scores, a run: `idx` is the index of the
/// first, `keep` is 0 on a run's first row and `run` is its number. `uses` is
/// 0 but on a run's last row, where it is how many outputs the run's total
/// divides. The rest are bus ids: of the scores, of the operation's weights
/// and totals, and of its exponential table.
pub const SOFTMAX_PREPROCESSED: [&str; 8] = [
    "idx",
    "keep",
    "uses",
    "run",
    "src",
    "weight_bus",
    "total_bus",
    "exponential",
];
/// `run` is the row of scores whose total divides a row's sum, read under
/// `total_bus`. The others are a checked rescale table's.
pub const DIVISION_PREPROCESSED: [&str; 9] = [
    "out_idx",
    "is_real",
    "read_count",
    "step",
    "is_end",
    "tensor",
    "act",
    "run",
    "total_bus",
];
/// A layer norm table holds a position's channels on consecutive rows: `keep`
/// is 0 on the first and `last` is 1 on the last, and `run` is the position.
/// `idx` is the index of the row's element in both tensors. For its channel,
/// `scale` is what its value is multiplied by, `scale_squared` the square of
/// that, `gain` its gain, and `slope` the number of channels times its scale
/// times its gain.
pub const LAYER_NORM_PREPROCESSED: [&str; 14] = [
    "idx",
    "is_real",
    "read_count",
    "keep",
    "last",
    "run",
    "scale",
    "scale_squared",
    "slope",
    "gain",
    "src",
    "tensor",
    "act",
    "root_bus",
];
/// The layer norm table of wide tensors: `channels` is how many channels a
/// position has, and `shift_bus` the bus id of the positions' shifts. The
/// others are as in the int8 table.
pub const WIDE_LAYER_NORM_PREPROCESSED: [&str; 13] = [
    "idx",
    "is_real",
    "read_count",
    "keep",
    "last",
    "run",
    "channels",
    "gain",
    "src",
    "tensor",
    "act",
    "root_bus",
    "shift_bus",
];
/// The root table of wide tensors.
pub const WIDE_ROOT_PREPROCESSED: [&str; 6] = [
    "run",
    "is_real",
    "channels",
    "power",
    "root_bus",
    "shift_bus",
];
/// `channels` is how many channels the position has, `channels_low` that
/// modulo 256, and `power` is two to the operation's shift.
pub const ROOT_PREPROCESSED: [&str; 6] = [
    "run",
    "is_real",
    "channels",
    "channels_low",
    "power",
    "root_bus",
];
/// `tensor` is the bus id of the tensor a row writes, `act` that of the
/// activation table it uses, and `acc_bus` that of the multiply table its
/// accumulator comes from.
pub const RESCALE_PREPROCESSED: [&str; 6] = [
    "out_idx",
    "is_real",
    "read_count",
    "tensor",
    "act",
    "acc_bus",
];
/// With the matmul check the rescale table has no accumulator read to gate,
/// so no `is_real` and no `acc_bus`; it has the bias and the two selectors
/// of its running sum. `step` is 0 on a layer's first row and `is_end` is 1
/// on its last.
pub const RESCALE_CHECK_PREPROCESSED: [&str; 7] = [
    "out_idx",
    "read_count",
    "bias",
    "step",
    "is_end",
    "tensor",
    "act",
];
/// An argmax table's. `id` is the output a row is of, `first` and `last` are
/// 1 on the first and the last row of a position, `position` is the index of
/// the element the position's last row writes, and `tensor` the bus id of
/// the tensor it is written to. `bias`, `step` and `is_end` are a checked
/// rescale table's: they fold the accumulators for the matmul check.
pub const ARGMAX_PREPROCESSED: [&str; 8] = [
    "id", "first", "last", "position", "bias", "step", "is_end", "tensor",
];
/// `a_tensor` and `b_tensor` are the bus ids of the two tensors a row reads.
pub const ADD_PREPROCESSED: [&str; 7] = [
    "idx",
    "is_real",
    "read_count",
    "a_tensor",
    "b_tensor",
    "tensor",
    "act",
];
/// `acc_bus` is the bus id the row's sum goes under, which is where the
/// add's rescale table reads it.
pub const SCALED_ADD_PREPROCESSED: [&str; 5] =
    ["idx", "is_real", "a_tensor", "b_tensor", "acc_bus"];
/// A scaled add's: `acc_bus` is where the product's rescale table reads it.
pub const PRODUCT_PREPROCESSED: [&str; 5] = ["idx", "is_real", "a_tensor", "b_tensor", "acc_bus"];
/// `partner` is the index of the element a row's is paired with, `src` the
/// bus id of the tensor both are read from, and `cos` and `sin` the row's
/// two integers.
/// `token` is the index of the id a row reads, `base` its channel times the
/// vocabulary's size, `src` the bus id of the ids, `tensor` that of the
/// output, and `entry_bus` that of the embedding's entries.
pub const EMBEDDING_PREPROCESSED: [&str; 8] = [
    "idx",
    "is_real",
    "read_count",
    "token",
    "base",
    "src",
    "tensor",
    "entry_bus",
];
/// An entry's key and value, and whether the row holds one.
pub const ENTRIES_PREPROCESSED: [&str; 3] = ["key", "value", "is_real"];

/// log2 of the most rows a part of an embedding's table has. The prover's
/// own tests use parts of 64 rows, so that small embeddings have several.
#[cfg(not(test))]
pub const ENTRIES_LOG_PART: u32 = 22;
#[cfg(test)]
pub const ENTRIES_LOG_PART: u32 = 6;
pub const ROTARY_PREPROCESSED: [&str; 7] =
    ["idx", "is_real", "partner", "src", "cos", "sin", "acc_bus"];
/// A max pooling table's columns before those of its window: `src` is the
/// bus id of the tensor a row reads. After them come, for each element of
/// the window, the index of the input element it reads and whether it reads
/// one at all.
pub const MAX_POOL_PREPROCESSED: [&str; 6] =
    ["idx", "is_real", "read_count", "src", "tensor", "act"];
/// `src` and `src_idx` say which element of which tensor a row copies, and
/// `tensor` and `idx` which element of which it writes.
pub const COPY_PREPROCESSED: [&str; 6] =
    ["idx", "is_real", "read_count", "src", "src_idx", "tensor"];
pub const CONSTANT_PREPROCESSED: [&str; 4] = ["idx", "read_count", "tensor", "value"];
pub const ACTIVATION_PREPROCESSED: [&str; 2] = ["x", "y"];
pub const EXPONENTIAL_PREPROCESSED: [&str; 2] = ["distance", "weight"];
pub const RANGE_PREPROCESSED: [&str; 1] = ["value"];

/// The shape of a matmul check table, or of a dot check table, where the
/// first tensor's positions are in the place of the outputs and its elements
/// in the place of the weights.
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
    /// Whether the outputs take their powers of the challenge in order of
    /// position and then output: the layer of an argmax. See
    /// [`CheckPowers`]. Where the weights and the values sit does not
    /// depend on it.
    pub by_position: bool,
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
            | TableSpec::Length { log_size }
            | TableSpec::Mac { log_size, .. }
            | TableSpec::MatmulCheck { log_size, .. }
            | TableSpec::DotCheck { log_size, .. }
            | TableSpec::Softmax { log_size, .. }
            | TableSpec::Division { log_size, .. }
            | TableSpec::LayerNorm { log_size, .. }
            | TableSpec::Root { log_size, .. }
            | TableSpec::Rescale { log_size, .. }
            | TableSpec::Argmax { log_size, .. }
            | TableSpec::Add { log_size, .. }
            | TableSpec::ScaledAdd { log_size, .. }
            | TableSpec::Product { log_size, .. }
            | TableSpec::Rotary { log_size, .. }
            | TableSpec::Embedding { log_size, .. }
            | TableSpec::Entries { log_size, .. }
            | TableSpec::MaxPool { log_size, .. }
            | TableSpec::Copy { log_size, .. }
            | TableSpec::Constant { log_size, .. } => log_size,
            TableSpec::Activation { bits, .. } => bits,
            TableSpec::Exponential { .. } | TableSpec::Range {} => LOG_BYTE_TABLE,
        }
    }

    /// The widths of tensors the table's parameters name: what a rescale,
    /// an add or an activation table saturates at or holds, an add's
    /// distance, and the two inputs of a scaled add. Empty for any other.
    pub fn widths(&self) -> Vec<u32> {
        match *self {
            TableSpec::Rescale { bits, .. } | TableSpec::Activation { bits, .. } => vec![bits],
            TableSpec::Add {
                bits,
                distance_bits,
                ..
            } => vec![bits, distance_bits],
            TableSpec::ScaledAdd { bits_a, bits_b, .. } => vec![bits_a, bits_b],
            _ => vec![],
        }
    }

    /// Whether the table is a length table.
    pub const fn is_length(&self) -> bool {
        matches!(self, TableSpec::Length { .. })
    }

    /// Whether the table is a padded softmax table.
    pub const fn is_padded(&self) -> bool {
        matches!(self, TableSpec::Softmax { padded: true, .. })
    }

    /// Whether the table is of a layer normalization of wide tensors, whose
    /// width it does not need to know.
    pub const fn reads_wide(&self) -> bool {
        match *self {
            TableSpec::LayerNorm { wide, .. } | TableSpec::Root { wide, .. } => wide,
            _ => false,
        }
    }

    /// The operations whose rows this table holds, in row order. Empty for a
    /// table that belongs to no operation.
    pub fn ops(&self) -> &[u32] {
        match self {
            TableSpec::Mac { op, .. } | TableSpec::Entries { op, .. } => std::slice::from_ref(op),
            TableSpec::MatmulCheck { ops, .. }
            | TableSpec::DotCheck { ops, .. }
            | TableSpec::Softmax { ops, .. }
            | TableSpec::Division { ops, .. }
            | TableSpec::LayerNorm { ops, .. }
            | TableSpec::Root { ops, .. }
            | TableSpec::Rescale { ops, .. }
            | TableSpec::Argmax { ops, .. }
            | TableSpec::Add { ops, .. }
            | TableSpec::ScaledAdd { ops, .. }
            | TableSpec::Product { ops, .. }
            | TableSpec::Rotary { ops, .. }
            | TableSpec::Embedding { ops, .. }
            | TableSpec::MaxPool { ops, .. }
            | TableSpec::Copy { ops, .. }
            | TableSpec::Constant { ops, .. } => ops,
            TableSpec::Input { .. }
            | TableSpec::Length { .. }
            | TableSpec::Activation { .. }
            | TableSpec::Exponential { .. }
            | TableSpec::Range {} => &[],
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
                by_position,
                ..
            } => Some(CheckShape {
                c_out: c_out as usize,
                positions: positions as usize,
                w_cols: w_cols as usize,
                x_cols: x_cols as usize,
                by_position,
            }),
            _ => None,
        }
    }

    /// The shape of a dot check table. None for any other table.
    pub const fn dot_shape(&self) -> Option<CheckShape> {
        match *self {
            TableSpec::DotCheck {
                a_positions,
                b_positions,
                a_cols,
                b_cols,
                ..
            } => Some(CheckShape {
                c_out: a_positions as usize,
                positions: b_positions as usize,
                w_cols: a_cols as usize,
                x_cols: b_cols as usize,
                by_position: false,
            }),
            _ => None,
        }
    }

    pub fn preprocessed_names(&self) -> Vec<String> {
        let fixed: &[&str] = match self {
            TableSpec::Input { .. } => &INPUT_PREPROCESSED,
            TableSpec::Length { .. } => &LENGTH_PREPROCESSED,
            TableSpec::Mac { .. } => &MAC_PREPROCESSED,
            TableSpec::MatmulCheck { .. } | TableSpec::DotCheck { .. } => &[],
            TableSpec::Softmax { .. } => &SOFTMAX_PREPROCESSED,
            TableSpec::Division { .. } => &DIVISION_PREPROCESSED,
            TableSpec::LayerNorm { wide: false, .. } => &LAYER_NORM_PREPROCESSED,
            TableSpec::LayerNorm { wide: true, .. } => &WIDE_LAYER_NORM_PREPROCESSED,
            TableSpec::Root { wide: false, .. } => &ROOT_PREPROCESSED,
            TableSpec::Root { wide: true, .. } => &WIDE_ROOT_PREPROCESSED,
            TableSpec::Exponential { .. } => &EXPONENTIAL_PREPROCESSED,
            TableSpec::Rescale { matmul, .. } => match matmul {
                Matmul::Rows => &RESCALE_PREPROCESSED,
                Matmul::Check => &RESCALE_CHECK_PREPROCESSED,
            },
            TableSpec::Argmax { .. } => &ARGMAX_PREPROCESSED,
            TableSpec::Add { .. } => &ADD_PREPROCESSED,
            TableSpec::ScaledAdd { .. } => &SCALED_ADD_PREPROCESSED,
            TableSpec::Product { .. } => &PRODUCT_PREPROCESSED,
            TableSpec::Rotary { .. } => &ROTARY_PREPROCESSED,
            TableSpec::Embedding { .. } => &EMBEDDING_PREPROCESSED,
            TableSpec::Entries { .. } => &ENTRIES_PREPROCESSED,
            TableSpec::MaxPool { .. } => &MAX_POOL_PREPROCESSED,
            TableSpec::Copy { .. } => &COPY_PREPROCESSED,
            TableSpec::Constant { .. } => &CONSTANT_PREPROCESSED,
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
            names.extend(MATMUL_CHECK_LINK_PREPROCESSED.map(String::from));
        }
        if let Some(shape) = self.dot_shape() {
            for (side, cols) in [(Side::A, shape.w_cols), (Side::B, shape.x_cols)] {
                names.extend((0..cols as u32).map(|t| side.index_column(t)));
                names.extend((0..cols as u32).map(|t| side.real_column(t)));
            }
            names.extend(DOT_CHECK_LINK_PREPROCESSED.map(String::from));
        }
        if let TableSpec::Softmax { cols, padded, .. } = *self {
            names.extend((0..cols).map(real_column_name));
            if padded {
                names.extend(PADDED_SOFTMAX_PREPROCESSED.map(String::from));
                names.extend((0..cols).map(own_column_name));
            }
        }
        if let TableSpec::MaxPool { window, .. } = *self {
            names.extend((0..window).map(index_column_name));
            names.extend((0..window).map(real_column_name));
        }
        names
    }

    /// What this table's preprocessed columns are named after: the first
    /// operation it holds, and its kind. No two tables of a well-formed list
    /// have the same prefix, because an operation is in one table of a kind.
    pub fn prefix(&self) -> String {
        let first = || self.ops()[0];
        match self {
            TableSpec::Input { .. } => "input".into(),
            TableSpec::Length { .. } => "length".into(),
            TableSpec::Mac { .. } => format!("op{}/mac", first()),
            TableSpec::MatmulCheck { .. } => format!("op{}/matmul", first()),
            TableSpec::DotCheck { .. } => format!("op{}/dot", first()),
            TableSpec::Softmax { .. } => format!("op{}/softmax", first()),
            TableSpec::Division { .. } => format!("op{}/division", first()),
            TableSpec::LayerNorm { .. } => format!("op{}/layer_norm", first()),
            TableSpec::Root { .. } => format!("op{}/root", first()),
            TableSpec::Exponential { id } => format!("exponential{id}"),
            TableSpec::Rescale { .. } => format!("op{}/rescale", first()),
            TableSpec::Argmax { .. } => format!("op{}/argmax", first()),
            TableSpec::Add { .. } => format!("op{}/add", first()),
            TableSpec::ScaledAdd { .. } => format!("op{}/scaled_add", first()),
            TableSpec::Product { .. } => format!("op{}/product", first()),
            TableSpec::Rotary { .. } => format!("op{}/rotary", first()),
            TableSpec::Embedding { .. } => format!("op{}/embedding", first()),
            TableSpec::Entries { op, part, .. } => format!("op{op}/entries{part}"),
            TableSpec::MaxPool { .. } => format!("op{}/max_pool", first()),
            TableSpec::Copy { .. } => format!("op{}/copy", first()),
            TableSpec::Constant { .. } => format!("op{}/constant", first()),
            TableSpec::Activation { id, .. } => format!("activation{id}"),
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

/// The column of input element indices for value column `t` of a matmul
/// check table, or for window element `t` of a max pooling table.
pub fn index_column_name(t: u32) -> String {
    format!("idx{t}")
}

/// The column saying whether value column `t` of a matmul check table, window
/// element `t` of a max pooling table, or cell `t` of a softmax table, reads
/// an input element. It is
/// 0 for padding and for a spare slot.
pub fn real_column_name(t: u32) -> String {
    format!("real{t}")
}

/// The column saying whether cell `t` of a padded softmax table holds its
/// query's own key.
pub fn own_column_name(t: u32) -> String {
    format!("own{t}")
}

/// One of the two tensors a dot check table reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Side::A => "a",
            Side::B => "b",
        }
    }

    /// The column of element indices for value column `t` of this side.
    pub fn index_column(self, t: u32) -> String {
        format!("{}_idx{t}", self.name())
    }

    /// The column saying whether value column `t` of this side reads an
    /// element. It is 0 for padding and for a spare slot.
    pub fn real_column(self, t: u32) -> String {
        format!("{}_real{t}", self.name())
    }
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
    /// A tuple `(id, a, b)`. The id is a constant of the table or one of
    /// its preprocessed columns.
    fn add(&mut self, multiplicity: E::EF, id: E::F, a: E::F, b: E::F) {
        self.eval
            .add_to_relation(RelationEntry::new(self.relation, multiplicity, &[id, a, b]));
    }

    fn read(&mut self, id: E::F, a: E::F, b: E::F) {
        self.add(E::EF::one(), id, a, b);
    }

    /// Looks a value up in the Range table.
    fn range(&mut self, value: E::F) {
        self.read(bus_id::<E>(bus::RANGE8), value, E::F::zero());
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

    /// A layer's matmul sum under its key: the four coordinates of an
    /// element of the extension field.
    fn claim(&mut self, multiplicity: E::EF, key: E::F, sum: [E::F; 4]) {
        let [s0, s1, s2, s3] = sum;
        self.eval.add_to_relation(RelationEntry::new(
            self.relation,
            multiplicity,
            &[bus_id::<E>(bus::CLAIM), key, s0, s1, s2, s3],
        ));
    }
}

impl<E: EvalAtRow> Entries<'_, E> {
    /// A tuple of any length the relation holds.
    fn tuple(&mut self, multiplicity: E::EF, values: &[E::F]) {
        self.eval
            .add_to_relation(RelationEntry::new(self.relation, multiplicity, values));
    }

    /// A position's sums and divisor: see [`bus::root`].
    fn root(&mut self, multiplicity: E::EF, id: E::F, run: E::F, values: [E::F; 3]) {
        let [sum, squares, divisor] = values;
        self.eval.add_to_relation(RelationEntry::new(
            self.relation,
            multiplicity,
            &[id, run, sum, squares, divisor],
        ));
    }
}

/// A bus id that is a constant of the table.
fn bus_id<E: EvalAtRow>(id: u32) -> E::F {
    E::F::from(m31(id))
}

/// The next extension-field column of the interaction trace on the row
/// before and on this row. This row's value is also returned as its four
/// coordinates, which is how it goes on the bus.
fn running_column<E: EvalAtRow>(eval: &mut E) -> (E::EF, E::EF, [E::F; 4]) {
    let coordinates: [[E::F; 2]; 4] =
        std::array::from_fn(|_| eval.next_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]));
    let previous = E::combine_ef(std::array::from_fn(|i| coordinates[i][0].clone()));
    let now: [E::F; 4] = std::array::from_fn(|i| coordinates[i][1].clone());
    (previous, E::combine_ef(now.clone()), now)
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
            bus_id::<E>(bus::PUBLIC_INPUT),
            idx.clone(),
            value.clone(),
        );
        // Emit it for the model's tables. How often is fixed by the wiring.
        entries.add(
            -E::EF::from(read_count),
            bus_id::<E>(bus::tensor(0)),
            idx,
            value,
        );
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Length
// ---------------------------------------------------------------------------

/// A padded model's positions: on each of the text's rows, the position's bit
/// `L`, read from the verifier's `(LENGTH, p, L)` and emitted as
/// `(LIVE, p, L)` once for each cell of the padded softmax tables whose key
/// is `p`. There is no constraint: the verifier gives each position one
/// tuple, so the read balances for its bit and no other value.
#[derive(Clone)]
pub struct LengthEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for LengthEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let position = pre(&mut eval, "position");
        let is_real = pre(&mut eval, "is_real");
        let reads = pre(&mut eval, "reads");
        let bit = eval.next_trace_mask();

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(
            E::EF::from(is_real),
            bus_id::<E>(bus::LENGTH),
            position.clone(),
            bit.clone(),
        );
        entries.add(-E::EF::from(reads), bus_id::<E>(bus::LIVE), position, bit);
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
        entries.add(
            E::EF::from(is_real),
            bus_id::<E>(bus::tensor(input)),
            in_idx,
            x,
        );
        // Hand the finished accumulator to the rescale table.
        entries.add(
            -E::EF::from(is_last),
            bus_id::<E>(bus::accumulator(op)),
            out_idx,
            acc,
        );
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
///
/// The layer of an argmax has its accumulators in the other order, a
/// position's outputs together: element `p * c_out + o`, weighted by
/// `z^(c_out * positions - 1 - p * c_out - o)`, which is
/// `z^(c_out - 1 - o) * q^(positions - 1 - p)` with `q = z^c_out`. So there a
/// column of weights is folded with `z` and a row of the input with `q`,
/// and the argmax table folds its accumulators, in its order, with `z`. It
/// is the same check: every accumulator has a power of the challenge that
/// no other has, which is all the argument needs.
#[derive(Clone, Debug)]
pub struct CheckPowers {
    /// For each weight column `t`: `r^(w_cols - 1 - t)`, or with `z` in the
    /// place of `r` for the layer of an argmax.
    pub w: Vec<SecureField>,
    /// For each value column `t`: `z^(x_cols - 1 - t)`, or with `q` in the
    /// place of `z`.
    pub x: Vec<SecureField>,
    /// `r^w_cols`: what a group's weight sum is multiplied by from one row
    /// to the next.
    pub w_step: SecureField,
    /// `z^x_cols`, likewise for the values.
    pub x_step: SecureField,
    /// `z^(c_out * positions)`: what the running sum is multiplied by where
    /// one group of a convolution ends and the next begins. A group has
    /// `c_out * positions` output elements, so this moves the sum of the
    /// groups so far up past the powers the next group uses.
    pub group_step: SecureField,
}

impl CheckPowers {
    pub fn new(z: SecureField, shape: CheckShape) -> Self {
        // What a column of weights is folded with, and a row of values.
        let (of_weights, of_values) = match shape.by_position {
            false => (z.pow(shape.positions as u128), z),
            true => (z, z.pow(shape.c_out as u128)),
        };
        Self {
            w: matmul_powers(of_weights, shape.w_cols),
            x: matmul_powers(of_values, shape.x_cols),
            w_step: of_weights.pow(shape.w_cols as u128),
            x_step: of_values.pow(shape.x_cols as u128),
            group_step: z.pow(shape.c_out as u128 * shape.positions as u128),
        }
    }
}

#[derive(Clone)]
pub struct MatmulCheckEval {
    pub spec: TableSpec,
    pub relation: Bus,
    pub shape: CheckShape,
    pub powers: CheckPowers,
}

impl MatmulCheckEval {
    pub fn new(spec: TableSpec, challenges: &Challenges) -> Self {
        let shape = spec
            .check_shape()
            .expect("a MatmulCheckEval is built from a MatmulCheck spec");
        Self {
            spec,
            relation: challenges.relation.clone(),
            shape,
            powers: CheckPowers::new(challenges.matmul, shape),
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

/// The product of the two sides of a group of several rows, as the group's
/// last row adds it to the running sum.
///
/// Each side is folded over the group's rows by Horner's rule into a running
/// column, restarted where `keep` is 0, and `last` selects the row on which
/// both are complete. Both columns depend on the challenge, so they live in
/// the interaction trace.
fn group_product<E: EvalAtRow>(
    eval: &mut E,
    powers: &CheckPowers,
    keep: E::F,
    last: E::F,
    row_weights: E::EF,
    row_values: E::EF,
) -> E::EF {
    let [u_prev, u] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
    let [v_prev, v] = eval.next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0]);
    eval.add_constraint(u.clone() - u_prev * powers.w_step * keep.clone() - row_weights);
    eval.add_constraint(v.clone() - v_prev * powers.x_step * keep - row_values);
    u * v * last
}

/// The running sum of a check table's products. Returns this row's value, as
/// its four coordinates.
///
/// Every row adds its product. The sum restarts on an operation's first row.
/// Row 0 is always such a row, which cuts the wrap-around from the table's
/// last row. A padding row's product is zero, so it adds nothing.
///
/// An operation with groups is several matrices one after another, each with
/// the table's shape. Where the next one begins, the sum so far is
/// multiplied by `group_step`: Horner's rule over the groups, which gives
/// every group's outputs their own powers of the challenge. `start` and
/// `next` are never both 1.
fn running_product_sum<E: EvalAtRow>(
    eval: &mut E,
    powers: &CheckPowers,
    start: E::F,
    next: E::F,
    product: E::EF,
) -> [E::F; 4] {
    let (sum_prev, sum, sum_coordinates) = running_column(eval);
    eval.add_constraint(
        sum - sum_prev.clone() + sum_prev.clone() * start
            - sum_prev * next * (powers.group_step - SecureField::one())
            - product,
    );
    sum_coordinates
}

impl FrameworkEval for MatmulCheckEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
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
            let keep = pre(&mut eval, "keep");
            let last = pre(&mut eval, "last");
            group_product(&mut eval, &self.powers, keep, last, row_weights, row_values)
        };

        // Added up over the layer. A padding row's weights are all zero.
        let start = pre(&mut eval, "start");
        let next = pre(&mut eval, "next");
        let sum_coordinates = running_product_sum(&mut eval, &self.powers, start, next, product);

        let src = pre(&mut eval, "src");
        let end = pre(&mut eval, "end");
        let key = pre(&mut eval, "key");
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Read each input element this row holds. Which element, and of
        // which tensor, is preprocessed.
        for (real, index, x) in reads {
            entries.add(E::EF::from(real), src.clone(), index, x);
        }
        // On a layer's last row, hand its sum to the rescale table.
        entries.claim(-E::EF::from(end), key, sum_coordinates);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Dot check
// ---------------------------------------------------------------------------

/// The matmul check for two computed tensors. A channel is a group of rows:
/// over them the `a` cells hold the channel's elements of the first tensor,
/// one for each of its positions, and the `b` cells those of the second.
///
/// It differs from [`MatmulCheckEval`] in one way. The side that is a
/// matmul check table's weights is read over the bus here, so each of its
/// cells is a witness, tied to the tensor it comes from by a lookup. Both
/// sides then have a flag on every cell, and the product of two flagged
/// sides on one row would be of too high a degree, so a group has its two
/// running columns even when it is a single row.
#[derive(Clone)]
pub struct DotCheckEval {
    pub spec: TableSpec,
    pub relation: Bus,
    pub shape: CheckShape,
    pub powers: CheckPowers,
}

impl DotCheckEval {
    pub fn new(spec: TableSpec, challenges: &Challenges) -> Self {
        let shape = spec
            .dot_shape()
            .expect("a DotCheckEval is built from a DotCheck spec");
        Self {
            spec,
            relation: challenges.relation.clone(),
            shape,
            powers: CheckPowers::new(challenges.matmul, shape),
        }
    }
}

impl FrameworkEval for DotCheckEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre =
            |eval: &mut E, name: &str| eval.get_preprocessed_column(self.spec.column_id(name));

        // The cells of each side, folded over the row. A cell that reads
        // nothing has `real` = 0: it is left out of the sum and makes no
        // lookup, so what the prover puts there does not matter.
        let mut reads = Vec::with_capacity(self.shape.w_cols + self.shape.x_cols);
        let mut side = |eval: &mut E, side: Side, powers: &[SecureField]| -> E::EF {
            let tensor = pre(
                eval,
                match side {
                    Side::A => "a_tensor",
                    Side::B => "b_tensor",
                },
            );
            let mut values = Vec::with_capacity(powers.len());
            for t in 0..powers.len() as u32 {
                let index = pre(eval, &side.index_column(t));
                let real = pre(eval, &side.real_column(t));
                let value = eval.next_trace_mask();
                values.push(real.clone() * value.clone());
                reads.push((real, tensor.clone(), index, value));
            }
            combine_with_powers::<E>(&values, powers)
        };
        let row_a = side(&mut eval, Side::A, &self.powers.w);
        let row_b = side(&mut eval, Side::B, &self.powers.x);

        let keep = pre(&mut eval, "keep");
        let last = pre(&mut eval, "last");
        let product = group_product(&mut eval, &self.powers, keep, last, row_a, row_b);

        let start = pre(&mut eval, "start");
        let next = pre(&mut eval, "next");
        let sum_coordinates = running_product_sum(&mut eval, &self.powers, start, next, product);

        let end = pre(&mut eval, "end");
        let key = pre(&mut eval, "key");
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Read each element this row holds. Which element, and of which
        // tensor, is preprocessed.
        for (real, tensor, index, value) in reads {
            entries.add(E::EF::from(real), tensor, index, value);
        }
        // On an operation's last row, hand its sum to the rescale table.
        entries.claim(-E::EF::from(end), key, sum_coordinates);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

/// A run of table rows for each row of scores. With `s_j` the scores of a
/// run, `m` the claimed largest and `b_j` a selector for each:
///
/// * `(m - s_j, w_j)` is looked up in the operation's exponential table,
///   which has entries for distances 0 to 255 only. So `w_j` is the weight of
///   that distance, and `m` is at least every score;
/// * each `b_j` is a bit, and over the run the bits of the scores add up to
///   one;
/// * `sum_j b_j * (m - s_j) = 0` on every table row. Every term is a bit
///   times a value from 0 to 255, so each selected term is zero: `m` is the
///   selected score.
///
/// The second and third together say `m` is one of the scores. Without them
/// a prover could claim a larger one, and every weight would be another.
///
/// `m` is the same on all of a run's rows, and the bits and the weights are
/// added up along them. A cell past the end of a run reads nothing, looks
/// nothing up and counts for nothing.
#[derive(Clone)]
pub struct SoftmaxEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for SoftmaxEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Softmax { cols, padded, .. } = self.spec else {
            unreachable!("a SoftmaxEval is built from a Softmax spec")
        };
        let pre =
            |eval: &mut E, name: &str| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let keep = pre(&mut eval, "keep");
        let uses = pre(&mut eval, "uses");
        let run = pre(&mut eval, "run");
        let src = pre(&mut eval, "src");
        let weight_bus = pre(&mut eval, "weight_bus");
        let total_bus = pre(&mut eval, "total_bus");
        let exponential = pre(&mut eval, "exponential");
        let real: Vec<E::F> = (0..cols)
            .map(|t| pre(&mut eval, &real_column_name(t)))
            .collect();

        let score: Vec<E::F> = (0..cols).map(|_| eval.next_trace_mask()).collect();
        let weight: Vec<E::F> = (0..cols).map(|_| eval.next_trace_mask()).collect();
        let selector: Vec<E::F> = (0..cols).map(|_| eval.next_trace_mask()).collect();
        let [max_prev, max] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let [count_prev, count] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let [total_prev, total] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);

        // In a padded table a cell takes part where `on` says, and not
        // wherever it is real: see `PaddedCells`.
        let padding = padded.then(|| PaddedCells::<E>::read(&mut eval, &self.spec, cols));
        let on: Vec<E::F> = match &padding {
            Some(cells) => cells.on.clone(),
            None => real.clone(),
        };

        // Each selector is a bit. Left free, the sums below could be solved
        // for field-valued selectors whatever the largest score is.
        for b in &selector {
            eval.add_constraint(b.clone() * (b.clone() - constant::<E>(1)));
        }
        // A run has one largest score.
        eval.add_constraint(keep.clone() * (max.clone() - max_prev));
        // It is every selected score. `real` is in the sum, so that a cell
        // that reads nothing cannot cancel another's term.
        let mut selected = E::F::zero();
        let mut distance = E::F::zero();
        let mut weights = E::F::zero();
        for t in 0..cols as usize {
            let chosen = selector[t].clone() * on[t].clone();
            selected += chosen.clone();
            distance += chosen * (max.clone() - score[t].clone());
            weights += real[t].clone() * weight[t].clone();
        }
        if let Some(cells) = &padding {
            cells.constrain(&mut eval, &real, &weight);
        }
        eval.add_constraint(distance);
        // Over a run the selected scores are counted and the weights added.
        eval.add_constraint(count.clone() - keep.clone() * count_prev - selected);
        eval.add_constraint(total.clone() - keep * total_prev - weights);
        // On a run's last row, one score has been selected. `uses` is not
        // zero there.
        eval.add_constraint(uses.clone() * (count - constant::<E>(1)));

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        for (t, ((real, score), weight)) in real.into_iter().zip(score).zip(weight).enumerate() {
            let index = idx.clone() + constant::<E>(t as i64);
            let real = E::EF::from(real);
            entries.add(real.clone(), src.clone(), index.clone(), score.clone());
            // A cell that does not take part looks nothing up: its score
            // may be anything, and its weight is 0.
            entries.add(
                E::EF::from(on[t].clone()),
                exponential.clone(),
                max.clone() - score,
                weight.clone(),
            );
            if let Some(cells) = &padding {
                // Its key's bit, from the length table.
                entries.add(
                    real.clone(),
                    bus_id::<E>(bus::LIVE),
                    cells.key.clone() + constant::<E>(t as i64),
                    cells.live[t].clone(),
                );
            }
            // The weight, for the dot check table to read once.
            entries.add(-real, weight_bus.clone(), index, weight);
        }
        // The total, for every output it divides.
        entries.add(-E::EF::from(uses), total_bus, run, total);
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// A padded softmax table's columns beside a softmax table's: the key of a
/// row's first cell and, for each cell, whether its key is its query's own,
/// both preprocessed; and the key's bit `live`, read from the length table,
/// and `on`, both committed. For each cell:
///
/// * `on = real * live + own * (1 - live)`: a cell takes part where it is
///   real and its key is before the text's length, or where it is its query's
///   own key, which is only ever real;
/// * `(real - on) * weight = 0`: a cell that does not take part weighs 0, so
///   the total and the dot check, which read every real cell's weight, add
///   nothing for it.
///
/// `on` takes `real`'s place where a cell is chosen as the largest score and
/// as the multiplicity of its exponential lookup.
struct PaddedCells<E: EvalAtRow> {
    key: E::F,
    own: Vec<E::F>,
    live: Vec<E::F>,
    on: Vec<E::F>,
}

impl<E: EvalAtRow> PaddedCells<E> {
    fn read(eval: &mut E, spec: &TableSpec, cols: u32) -> Self {
        let key = eval.get_preprocessed_column(spec.column_id("key"));
        let own = (0..cols)
            .map(|t| eval.get_preprocessed_column(spec.column_id(&own_column_name(t))))
            .collect();
        let live = (0..cols).map(|_| eval.next_trace_mask()).collect();
        let on = (0..cols).map(|_| eval.next_trace_mask()).collect();
        Self { key, own, live, on }
    }

    fn constrain(&self, eval: &mut E, real: &[E::F], weight: &[E::F]) {
        for t in 0..self.on.len() {
            let (live, own, on) = (&self.live[t], &self.own[t], &self.on[t]);
            eval.add_constraint(
                on.clone()
                    - real[t].clone() * live.clone()
                    - own.clone() * (constant::<E>(1) - live.clone()),
            );
            eval.add_constraint((real[t].clone() - on.clone()) * weight[t].clone());
        }
    }
}

// ---------------------------------------------------------------------------
// Division
// ---------------------------------------------------------------------------

/// The limb plan of a division table's remainder and of its distance from
/// the divisor.
pub const fn division_limb_plan(limbs: u32) -> LimbPlan {
    LimbPlan::new(8 * limbs)
}

/// One row per output element, which divides a weighted sum `acc` by its
/// `total` and rounds to nearest, halves up:
///
/// ```text
/// 2 * acc + total = y_sat * 2 * total + r,    0 <= r < 2 * total
/// ```
///
/// `r` is made of byte limbs, and so is `2 * total - 1 - r`. Both are
/// therefore at least zero, which is the bound on `r`. The quotient is an
/// int8 because the activation table has entries for nothing else: an
/// average of int8 values is one, and there is nothing to saturate.
///
/// `total` is read from the softmax table. `acc` is tied to the dot check
/// table as a checked rescale table's accumulators are: by a running sum
/// against powers of the challenge, with no bias.
#[derive(Clone)]
pub struct DivisionEval {
    pub spec: TableSpec,
    pub relation: Bus,
    pub challenge: SecureField,
}

impl FrameworkEval for DivisionEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Division { limbs, .. } = self.spec else {
            unreachable!("a DivisionEval is built from a Division spec")
        };
        let plan = division_limb_plan(limbs);
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let out_idx = pre(&mut eval, "out_idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let step = pre(&mut eval, "step");
        let is_end = pre(&mut eval, "is_end");
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");
        let run = pre(&mut eval, "run");
        let total_bus = pre(&mut eval, "total_bus");

        let acc = eval.next_trace_mask();
        let total = eval.next_trace_mask();
        let r_limbs: Vec<E::F> = (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect();
        let gap_limbs: Vec<E::F> = (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect();
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        let r = recompose::<E>(&r_limbs);
        let gap = recompose::<E>(&gap_limbs);
        let divisor = total.clone() * m31(2);
        eval.add_constraint(
            acc.clone() * m31(2) + total.clone() - y_sat.clone() * divisor.clone() - r.clone(),
        );
        eval.add_constraint(r + gap + constant::<E>(1) - divisor);

        // Fold the sums by Horner's rule, as a checked rescale table does.
        let (sum_prev, sum, sum_coordinates) = running_column(&mut eval);
        eval.add_constraint(sum - E::EF::from(acc) - sum_prev * self.challenge * step);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real), total_bus, run, total);
        entries.range_limbs(&r_limbs, plan);
        entries.range_limbs(&gap_limbs, plan);
        // The activation, which is also the quotient's range check.
        entries.read(act, y_sat, y.clone());
        entries.add(-E::EF::from(read_count), tensor.clone(), out_idx, y);
        // On an operation's last row, take the dot check table's sum.
        entries.claim(E::EF::from(is_end), tensor, sum_coordinates);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Layer normalization
// ---------------------------------------------------------------------------

/// A run of rows for each position, one for each channel. With `x` the
/// channel's value, `a` its scale and `g` its gain:
///
/// * `a * x` and its square are added up along the run. On the last row the
///   two sums go on the bus with the divisor `d` the run claims, and the root
///   table proves that `d` is the one they give.
/// * The whole sum `m` is on every row too, because each row needs it before
///   the run has added it up. It is the same along the run and equal to the
///   running sum at its end. So is `d` the same along the run.
/// * The quotient of `num = (n * a * x - m) * g` by `d` is rounded to
///   nearest, halves up, and saturated.
///
/// The last needs no selector. With `y` the saturated quotient, an int8
/// because the activation table has nothing else, let
/// `rest = 2 * num + d - y * 2 * d`. The unsaturated quotient is `y` where
/// `0 <= rest < 2 * d`, above it where `rest` is larger, and below it where
/// `rest` is negative. So:
///
/// * unless `y` is -128, `rest` must be at least zero;
/// * unless `y` is 127, `rest` must be less than `2 * d`.
///
/// Each is a range check of a witness, and a product that lets the witness
/// be anything where `y` is the bound in question. A quotient past a bound
/// can then only be claimed as that bound, and a quotient within cannot be
/// claimed as one.
#[derive(Clone)]
pub struct LayerNormEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for LayerNormEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::LayerNorm { bits, wide, .. } = self.spec else {
            unreachable!("a LayerNormEval is built from a LayerNorm spec")
        };
        if wide {
            return self.evaluate_wide(eval, bits);
        }
        let plan = LimbPlan::new(bits);
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let keep = pre(&mut eval, "keep");
        let last = pre(&mut eval, "last");
        let run = pre(&mut eval, "run");
        let scale = pre(&mut eval, "scale");
        let scale_squared = pre(&mut eval, "scale_squared");
        let slope = pre(&mut eval, "slope");
        let gain = pre(&mut eval, "gain");
        let src = pre(&mut eval, "src");
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");
        let root_bus = pre(&mut eval, "root_bus");

        let x = eval.next_trace_mask();
        let mut running = || eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let [sum_so_far_prev, sum_so_far] = running();
        let [squares_prev, squares] = running();
        let [sum_prev, sum] = running();
        let [divisor_prev, divisor] = running();
        let above_limbs: Vec<E::F> = (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect();
        let below_limbs: Vec<E::F> = (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect();
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // The two sums, restarted on a position's first row.
        eval.add_constraint(
            sum_so_far.clone() - keep.clone() * sum_so_far_prev - scale * x.clone(),
        );
        eval.add_constraint(
            squares.clone() - keep.clone() * squares_prev - scale_squared * x.clone() * x.clone(),
        );
        // The whole sum and the divisor, the same for all of a position's
        // channels.
        eval.add_constraint(keep.clone() * (sum.clone() - sum_prev));
        eval.add_constraint(keep * (divisor.clone() - divisor_prev));
        eval.add_constraint(last.clone() * (sum_so_far - sum.clone()));

        // `slope` is n * a * g, so this is 2 * num + d - y * 2 * d.
        let two = m31(2);
        let rest = (slope * x.clone() - gain * sum.clone()) * two + divisor.clone()
            - y_sat.clone() * divisor.clone() * two;
        let above = recompose::<E>(&above_limbs);
        let below = recompose::<E>(&below_limbs);
        eval.add_constraint((y_sat.clone() + constant::<E>(128)) * (rest.clone() - above));
        eval.add_constraint(
            (y_sat.clone() - constant::<E>(127))
                * (divisor.clone() * two - constant::<E>(1) - rest - below),
        );

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real), src, idx.clone(), x);
        entries.root(-E::EF::from(last), root_bus, run, [sum, squares, divisor]);
        entries.range_limbs(&above_limbs, plan);
        entries.range_limbs(&below_limbs, plan);
        // The activation, which is also the quotient's range check.
        entries.read(act, y_sat, y.clone());
        entries.add(-E::EF::from(read_count), tensor, idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// The limb plans of a root table's columns: of the sum, the squares, the
/// root, and each of the two distances that bound it.
pub const ROOT_SUM_PLAN: LimbPlan = LimbPlan::new(8 * NORM_SUM_BYTES);
pub const ROOT_SQUARES_PLAN: LimbPlan = LimbPlan::new(NORM_SQUARES_BITS);
pub const ROOT_PLAN: LimbPlan = LimbPlan::new(NORM_ROOT_BITS);
pub const ROOT_DISTANCE_PLAN: LimbPlan = LimbPlan::new(24);
/// The carry of the equation modulo 256, as an unsigned number: it is
/// between -510 and 254.
pub const ROOT_CARRY_PLAN: LimbPlan = LimbPlan::new(16);
pub const ROOT_CARRY_OFFSET: i64 = 512;
/// What a sum is raised by to make it unsigned. A multiple of 256, so that
/// the sum's lowest byte is not changed.
pub const ROOT_SUM_OFFSET: i64 = 1 << (8 * NORM_SUM_BYTES - 1);

/// One row per position, which proves the divisor the position's two sums
/// give. With `n` channels, `m` the sum and `q` the squares':
///
/// ```text
/// n * q - m^2 = root^2 + above,     above >= 0,    2 * root - above >= 0
/// d = (root + 1) * 2^shift
/// ```
///
/// The two bounds say `root^2 <= n * q - m^2 < (root + 1)^2`, so `root` is
/// the square root rounded down.
///
/// The first equation is between numbers of up to 36 bits, and the field has
/// 31. Holding in the field, its two sides could differ by a multiple of the
/// modulus. So it is checked modulo 256 as well, on the lowest bytes of its
/// terms: their difference is 256 times a carry, and the carry is
/// range-checked, so that this one holds over the integers. Two sides that
/// agree modulo both differ by a multiple of `256 * (2^31 - 1)`, which is
/// almost 2^39. They cannot: `n * q` and `m^2` are below 2^36, because setup
/// refuses a normalization whose bounds are not, and so is `root^2`, because
/// `root` is range-checked to 18 bits.
#[derive(Clone)]
pub struct RootEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for RootEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Root { wide, .. } = self.spec else {
            unreachable!("a RootEval is built from a Root spec")
        };
        if wide {
            return self.evaluate_wide(eval);
        }
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let run = pre(&mut eval, "run");
        let is_real = pre(&mut eval, "is_real");
        let channels = pre(&mut eval, "channels");
        let channels_low = pre(&mut eval, "channels_low");
        let power = pre(&mut eval, "power");
        let root_bus = pre(&mut eval, "root_bus");

        let mut limbs = |plan: LimbPlan| -> Vec<E::F> {
            (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect()
        };
        let sum_limbs = limbs(ROOT_SUM_PLAN);
        let squares_limbs = limbs(ROOT_SQUARES_PLAN);
        let root_limbs = limbs(ROOT_PLAN);
        let above_limbs = limbs(ROOT_DISTANCE_PLAN);
        let below_limbs = limbs(ROOT_DISTANCE_PLAN);
        let carry_limbs = limbs(ROOT_CARRY_PLAN);
        let divisor = eval.next_trace_mask();

        let sum = recompose::<E>(&sum_limbs) - constant::<E>(ROOT_SUM_OFFSET);
        let squares = recompose::<E>(&squares_limbs);
        let root = recompose::<E>(&root_limbs);
        let above = recompose::<E>(&above_limbs);
        let below = recompose::<E>(&below_limbs);
        let carry = recompose::<E>(&carry_limbs) - constant::<E>(ROOT_CARRY_OFFSET);

        // The equation in the field.
        eval.add_constraint(
            channels * squares.clone()
                - sum.clone() * sum.clone()
                - root.clone() * root.clone()
                - above.clone(),
        );
        // The same modulo 256: each term by its lowest byte.
        let low = |limbs: &[E::F]| limbs[0].clone();
        eval.add_constraint(
            channels_low * low(&squares_limbs)
                - low(&sum_limbs) * low(&sum_limbs)
                - low(&root_limbs) * low(&root_limbs)
                - low(&above_limbs)
                - carry * m31(256),
        );
        eval.add_constraint(above + below - root.clone() * m31(2));
        eval.add_constraint(divisor.clone() - (root + constant::<E>(1)) * power);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.root(E::EF::from(is_real), root_bus, run, [sum, squares, divisor]);
        for (limbs, plan) in [
            (&sum_limbs, ROOT_SUM_PLAN),
            (&squares_limbs, ROOT_SQUARES_PLAN),
            (&root_limbs, ROOT_PLAN),
            (&above_limbs, ROOT_DISTANCE_PLAN),
            (&below_limbs, ROOT_DISTANCE_PLAN),
            (&carry_limbs, ROOT_CARRY_PLAN),
        ] {
            entries.range_limbs(limbs, plan);
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Layer normalization of a wide tensor (spec v1)
// ---------------------------------------------------------------------------

/// An element of a wide tensor is offset by this, so that it is from 0 to
/// 2^16 - 1, two bytes.
pub const WIDE_OFFSET: i64 = 1 << 15;
/// The shifted numerator `N'` is held as `N' + 2^18`, of 19 bits, and so is
/// `N' * 2^max(0, t - 9) + 2^18`, which bounds it by the shift.
pub const WIDE_NUMERATOR_OFFSET: i64 = 1 << 18;
pub const WIDE_NUMERATOR_PLAN: LimbPlan = LimbPlan::new(19);
/// A remainder of a shift by `t`, and it times `2^(15 - t)`, are below 2^15.
pub const WIDE_REMAINDER_PLAN: LimbPlan = LimbPlan::new(15);
/// A position's sums, of the offset elements and of their bytes' products,
/// and the distance of the variance from the root's square, and from the
/// next one's, are below 2^27 with up to 2,047 channels.
pub const WIDE_SUM_PLAN: LimbPlan = LimbPlan::new(27);
/// The root of a variance below 2^52.
pub const WIDE_ROOT_PLAN: LimbPlan = LimbPlan::new(26);
/// A column of the variance's equation, in bytes, carries out less than
/// 2^14 in size, held with this offset.
pub const WIDE_CARRY_PLAN: LimbPlan = LimbPlan::new(15);
pub const WIDE_CARRY_OFFSET: i64 = 1 << 14;
/// The equation has eight columns of bytes, and so seven carries.
pub const WIDE_COLUMNS: usize = 8;
/// A position's shift is one of these.
pub const WIDE_SHIFTS: usize = 16;
/// The shifted divisor is below 2^12, and at least 2^11 where it is
/// shifted; so is its distance from its least.
pub const WIDE_DIVISOR_PLAN: LimbPlan = LimbPlan::new(WIDE_NORM_DIVISOR_BITS);

/// What a position's shift `t` gives the layer norm table: `2^t`,
/// `2^max(0, t - 9)`, `floor(2^(t-1))`. And `2^(15 - t)`.
pub const fn wide_shift_values(t: u32) -> [i64; 4] {
    let half = (1i64 << t) >> 1;
    let scaled = 1i64 << t.saturating_sub(9);
    [1 << t, scaled, half, 1 << (15 - t)]
}

impl LayerNormEval {
    /// The layer norm table of wide tensors: see "The wide layer
    /// normalization's constraints" in docs/WIDER_NUMBERS.md.
    fn evaluate_wide<E: EvalAtRow>(&self, mut eval: E, bits: u32) -> E {
        let plan = LimbPlan::new(bits);
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let keep = pre(&mut eval, "keep");
        let last = pre(&mut eval, "last");
        let run = pre(&mut eval, "run");
        let channels = pre(&mut eval, "channels");
        let gain = pre(&mut eval, "gain");
        let src = pre(&mut eval, "src");
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");
        let root_bus = pre(&mut eval, "root_bus");
        let shift_bus = pre(&mut eval, "shift_bus");

        let x = eval.next_trace_mask();
        let z_lo = eval.next_trace_mask();
        let z_hi = eval.next_trace_mask();
        let mut running = || eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        // The position's sums so far: of the offset elements, and of the
        // products of their bytes, low by low, low by high, high by high.
        let [m_so_far_prev, m_so_far] = running();
        let [s0_prev, s0] = running();
        let [s1_prev, s1] = running();
        let [s2_prev, s2] = running();
        // The position's own values, on each of its rows.
        let [sum_prev, sum] = running();
        let [divisor_prev, divisor] = running();
        let [power_prev, power] = running();
        let [scaled_prev, scaled] = running();
        let [half_prev, half] = running();
        let complement = eval.next_trace_mask();
        let mut limbs = |plan: LimbPlan| -> Vec<E::F> {
            (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect()
        };
        let numerator_limbs = limbs(WIDE_NUMERATOR_PLAN);
        let bounded_limbs = limbs(WIDE_NUMERATOR_PLAN);
        let remainder_limbs = limbs(WIDE_REMAINDER_PLAN);
        let scaled_remainder_limbs = limbs(WIDE_REMAINDER_PLAN);
        let above_limbs = limbs(plan);
        let below_limbs = limbs(plan);
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // The element in two bytes.
        eval.add_constraint(
            x.clone() + constant::<E>(WIDE_OFFSET) - z_lo.clone() - z_hi.clone() * m31(256),
        );
        let z = z_lo.clone() + z_hi.clone() * m31(256);
        // The sums, restarted on a position's first row.
        eval.add_constraint(m_so_far.clone() - keep.clone() * m_so_far_prev - z.clone());
        eval.add_constraint(s0.clone() - keep.clone() * s0_prev - z_lo.clone() * z_lo.clone());
        eval.add_constraint(s1.clone() - keep.clone() * s1_prev - z_lo.clone() * z_hi.clone());
        eval.add_constraint(s2.clone() - keep.clone() * s2_prev - z_hi.clone() * z_hi.clone());
        // The position's values are the same on all its rows, and its sum is
        // what its rows add up to.
        for (now, before) in [
            (&sum, sum_prev),
            (&divisor, divisor_prev),
            (&power, power_prev),
            (&scaled, scaled_prev),
            (&half, half_prev),
        ] {
            eval.add_constraint(keep.clone() * (now.clone() - before));
        }
        eval.add_constraint(last.clone() * (m_so_far - sum.clone()));
        // 2^(15 - t), from 2^t: with 2^t a power of two up to 2^15, which
        // the root table sees to, this is the one value.
        eval.add_constraint(complement.clone() * power.clone() - constant::<E>(1 << 15));

        // The shifted numerator: n z - m + floor(2^(t-1)) = N' 2^t + r, with
        // r below 2^15 and r 2^(15 - t) below 2^15, which is r below 2^t;
        // N' of 19 bits, and N' 2^max(0, t-9) too, which is N' below
        // 2^min(18, 27 - t) in size.
        let numerator = recompose::<E>(&numerator_limbs) - constant::<E>(WIDE_NUMERATOR_OFFSET);
        let remainder = recompose::<E>(&remainder_limbs);
        eval.add_constraint(
            recompose::<E>(&bounded_limbs)
                - numerator.clone() * scaled.clone()
                - constant::<E>(WIDE_NUMERATOR_OFFSET),
        );
        eval.add_constraint(
            recompose::<E>(&scaled_remainder_limbs) - remainder.clone() * complement,
        );
        eval.add_constraint(
            channels * z - sum.clone() + half.clone()
                - numerator.clone() * power.clone()
                - remainder,
        );

        // The division, as for int8, of N' g by the shifted divisor.
        let two = m31(2);
        let rest = numerator * gain * two + divisor.clone() - y_sat.clone() * divisor.clone() * two;
        let above = recompose::<E>(&above_limbs);
        let below = recompose::<E>(&below_limbs);
        eval.add_constraint((y_sat.clone() + constant::<E>(128)) * (rest.clone() - above));
        eval.add_constraint(
            (y_sat.clone() - constant::<E>(127))
                * (divisor.clone() * two - constant::<E>(1) - rest - below),
        );

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real), src, idx.clone(), x);
        entries.tuple(
            -E::EF::from(last.clone()),
            &[root_bus, run.clone(), sum, s0, s1, s2],
        );
        entries.tuple(
            -E::EF::from(last),
            &[shift_bus, run, divisor, power, scaled, half],
        );
        entries.range(z_lo);
        entries.range(z_hi);
        entries.range_limbs(&numerator_limbs, WIDE_NUMERATOR_PLAN);
        entries.range_limbs(&bounded_limbs, WIDE_NUMERATOR_PLAN);
        entries.range_limbs(&remainder_limbs, WIDE_REMAINDER_PLAN);
        entries.range_limbs(&scaled_remainder_limbs, WIDE_REMAINDER_PLAN);
        entries.range_limbs(&above_limbs, plan);
        entries.range_limbs(&below_limbs, plan);
        // The activation, which is also the quotient's range check.
        entries.read(act, y_sat, y.clone());
        entries.add(-E::EF::from(read_count), tensor, idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

impl RootEval {
    /// The root table of wide tensors: see "The wide layer normalization's
    /// constraints" in docs/WIDER_NUMBERS.md.
    fn evaluate_wide<E: EvalAtRow>(&self, mut eval: E) -> E {
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let run = pre(&mut eval, "run");
        let is_real = pre(&mut eval, "is_real");
        let channels = pre(&mut eval, "channels");
        let power = pre(&mut eval, "power");
        let root_bus = pre(&mut eval, "root_bus");
        let shift_bus = pre(&mut eval, "shift_bus");

        let mut limbs = |plan: LimbPlan| -> Vec<E::F> {
            (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect()
        };
        let s0 = limbs(WIDE_SUM_PLAN);
        let s1 = limbs(WIDE_SUM_PLAN);
        let s2 = limbs(WIDE_SUM_PLAN);
        let sum = limbs(WIDE_SUM_PLAN);
        let root = limbs(WIDE_ROOT_PLAN);
        let above = limbs(WIDE_SUM_PLAN);
        let below = limbs(WIDE_SUM_PLAN);
        let carries: Vec<Vec<E::F>> = (1..WIDE_COLUMNS).map(|_| limbs(WIDE_CARRY_PLAN)).collect();
        let selectors: Vec<E::F> = (0..WIDE_SHIFTS).map(|_| eval.next_trace_mask()).collect();
        let mut limbs = |plan: LimbPlan| -> Vec<E::F> {
            (0..plan.n_limbs).map(|_| eval.next_trace_mask()).collect()
        };
        let shifted = limbs(WIDE_DIVISOR_PLAN);
        let remainder = limbs(WIDE_REMAINDER_PLAN);
        let scaled_remainder = limbs(WIDE_REMAINDER_PLAN);
        let least = limbs(WIDE_DIVISOR_PLAN);
        let divisor = eval.next_trace_mask();

        // n (S0 + 2^9 S1 + 2^16 S2) = m^2 + rho^2 + a, column by column of
        // bytes: the coefficient of 2^(8k), plus the carry into column k, is
        // 256 times the carry out of it. Each column is below 2^22 in size
        // and each carry below 2^14, so each equation holds over the
        // integers, and so does their sum.
        let byte = |limbs: &[E::F], i: isize| -> E::F {
            match usize::try_from(i).ok().and_then(|i| limbs.get(i)) {
                Some(limb) => limb.clone(),
                None => E::F::zero(),
            }
        };
        let carry = |k: usize| -> E::F {
            match k {
                0 | WIDE_COLUMNS => E::F::zero(),
                k => recompose::<E>(&carries[k - 1]) - constant::<E>(WIDE_CARRY_OFFSET),
            }
        };
        for k in 0..WIDE_COLUMNS {
            let at = k as isize;
            let mut column = channels.clone()
                * (byte(&s0, at) + byte(&s1, at - 1) * m31(2) + byte(&s2, at - 2))
                - byte(&above, at);
            for i in 0..=at {
                column = column
                    - byte(&sum, i) * byte(&sum, at - i)
                    - byte(&root, i) * byte(&root, at - i);
            }
            eval.add_constraint(column + carry(k) - carry(k + 1) * m31(256));
        }
        // 0 <= a <= 2 rho.
        let rho = recompose::<E>(&root);
        eval.add_constraint(recompose::<E>(&above) + recompose::<E>(&below) - rho.clone() * m31(2));

        // The shift t: one selector, each 0 or 1. A padding row selects 0.
        let mut one = E::F::zero();
        for h in &selectors {
            eval.add_constraint(h.clone() * (h.clone() - constant::<E>(1)));
            one += h.clone();
        }
        eval.add_constraint(one - constant::<E>(1));
        let of_shift = |which: usize| -> E::F {
            let mut value = E::F::zero();
            for (t, h) in selectors.iter().enumerate() {
                value += h.clone() * constant::<E>(wide_shift_values(t as u32)[which]);
            }
            value
        };
        let [shift_power, scaled, half, complement] = [0, 1, 2, 3].map(of_shift);
        // rho + 1 = sigma' 2^t + r, with r below 2^t, sigma' below 2^12, and
        // at least 2^11 where t > 0 and 1 where t = 0: sigma' is the divisor
        // shifted right by t, and t what brings it to 12 bits.
        let sigma = recompose::<E>(&shifted);
        let r = recompose::<E>(&remainder);
        eval.add_constraint(
            rho + constant::<E>(1) - sigma.clone() * shift_power.clone() - r.clone(),
        );
        eval.add_constraint(recompose::<E>(&scaled_remainder) - r * complement);
        let unshifted = selectors[0].clone();
        eval.add_constraint(
            recompose::<E>(&least) - sigma.clone()
                + constant::<E>(1)
                + (constant::<E>(1) - unshifted) * constant::<E>((1 << 11) - 1),
        );
        eval.add_constraint(divisor.clone() - sigma * power);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.tuple(
            E::EF::from(is_real.clone()),
            &[
                root_bus,
                run.clone(),
                recompose::<E>(&sum),
                recompose::<E>(&s0),
                recompose::<E>(&s1),
                recompose::<E>(&s2),
            ],
        );
        entries.tuple(
            E::EF::from(is_real),
            &[shift_bus, run, divisor, shift_power, scaled, half],
        );
        for (set, plan) in [
            (&s0, WIDE_SUM_PLAN),
            (&s1, WIDE_SUM_PLAN),
            (&s2, WIDE_SUM_PLAN),
            (&sum, WIDE_SUM_PLAN),
            (&root, WIDE_ROOT_PLAN),
            (&above, WIDE_SUM_PLAN),
            (&below, WIDE_SUM_PLAN),
        ] {
            entries.range_limbs(set, plan);
        }
        for set in &carries {
            entries.range_limbs(set, WIDE_CARRY_PLAN);
        }
        for (set, plan) in [
            (&shifted, WIDE_DIVISOR_PLAN),
            (&remainder, WIDE_REMAINDER_PLAN),
            (&scaled_remainder, WIDE_REMAINDER_PLAN),
            (&least, WIDE_DIVISOR_PLAN),
        ] {
            entries.range_limbs(set, plan);
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Rescale, saturate and activation
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct RescaleEval {
    pub spec: TableSpec,
    pub relation: Bus,
    /// The matmul challenge. Used when the spec says the table's layers are
    /// proved with the matmul check.
    pub challenge: SecureField,
}

impl RescaleEval {
    pub fn new(spec: TableSpec, challenges: &Challenges) -> Self {
        assert!(matches!(spec, TableSpec::Rescale { .. }));
        Self {
            spec,
            relation: challenges.relation.clone(),
            challenge: challenges.matmul,
        }
    }

    fn params(&self) -> (u32, u32, Matmul, u32) {
        let TableSpec::Rescale {
            shift,
            q_bits,
            matmul,
            bits,
            ..
        } = self.spec
        else {
            unreachable!("a RescaleEval is built from a Rescale spec")
        };
        (shift, q_bits, matmul, bits)
    }
}

/// The saturate gadget: `y_sat` is `q` clamped to the bounds of `bits` bits,
/// [-128, 127] for int8.
///
/// `b_hi` says q is above the upper bound, `b_lo` that it is below the lower
/// one, and `d` is how far past the bound it is. The caller range-checks `d`
/// and looks `(y_sat, y)` up in an activation table of the width; the gadget
/// is sound only with both.
fn saturate<E: EvalAtRow>(
    eval: &mut E,
    q: E::F,
    [b_lo, b_hi]: [E::F; 2],
    d: E::F,
    y_sat: E::F,
    bits: u32,
) {
    let (low, high) = bits_range(bits);
    // Each selector must be a bit. Left free, the two equations below could
    // be solved for field-valued "bits" that make y_sat anything at all.
    //
    // There is no constraint that they are not both 1: in that case the
    // equation for d gives low - high - 2, -257 for int8, whatever q is, and
    // d's range check rejects it.
    eval.add_constraint(b_lo.clone() * (b_lo.clone() - constant::<E>(1)));
    eval.add_constraint(b_hi.clone() * (b_hi.clone() - constant::<E>(1)));
    // y_sat = q when neither bit is set, high when b_hi, low when b_lo.
    eval.add_constraint(
        y_sat - q.clone() + (b_lo.clone() + b_hi.clone()) * q.clone()
            - b_hi.clone() * constant::<E>(high)
            - b_lo.clone() * constant::<E>(low),
    );
    // d = q - high - 1 when b_hi, low - 1 - q when b_lo, 0 otherwise. Its
    // range check is what forces a set bit to be justified. With both bits
    // clear, y_sat = q, and the activation lookup forces q into the width,
    // because an activation table has entries for inputs of its width only.
    eval.add_constraint(
        d - b_hi * (q.clone() - constant::<E>(high + 1)) - b_lo * (constant::<E>(low - 1) - q),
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
        let (shift, q_bits, matmul, bits) = self.params();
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

        saturate(&mut eval, q, [b_lo, b_hi], d, y_sat.clone(), bits);

        // Which tensor a row writes and which activation table it uses
        // differ from one layer of the table to the next.
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");

        // Where the accumulator comes from.
        let (acc_read, sum_read) = match matmul {
            // A multiply table hands it over the bus.
            Matmul::Rows => (
                Some((pre(&mut eval, "is_real"), pre(&mut eval, "acc_bus"))),
                None,
            ),
            // The matmul check: fold the accumulators, less their biases,
            // into a running sum by Horner's rule, so that the row of a
            // layer's last output holds sum_j r^(n_out - 1 - j) * (acc_j -
            // b_j). `step` is 1 on every row of a layer but its first, which
            // is what starts each layer's sum afresh and cuts the last one
            // off from the padding.
            Matmul::Check => {
                let bias = pre(&mut eval, "bias");
                let step = pre(&mut eval, "step");
                let is_end = pre(&mut eval, "is_end");
                let (sum_prev, sum, sum_coordinates) = running_column(&mut eval);
                eval.add_constraint(sum + (bias - acc.clone()) - sum_prev * self.challenge * step);
                (None, Some((is_end, sum_coordinates)))
            }
        };

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        if let Some((is_real, acc_bus)) = acc_read {
            entries.add(E::EF::from(is_real), acc_bus, out_idx.clone(), acc);
        }
        entries.range_limbs(&r_limbs, r_plan);
        entries.range_limbs(&q_limbs, q_plan);
        entries.range_limbs(&d_limbs, q_plan);
        // The activation: (y_sat, y) must be a row of the layer's table. This
        // is also y_sat's range check: no row has an input outside the
        // table's width, which is the table's.
        entries.read(act, y_sat, y.clone());
        // Emit the output element, as often as it is read.
        entries.add(-E::EF::from(read_count), tensor.clone(), out_idx, y);
        // On a layer's last row, take the matmul check table's sum for the
        // layer: the two tables must have arrived at the same one.
        if let Some((is_end, sum_coordinates)) = sum_read {
            entries.claim(E::EF::from(is_end), tensor, sum_coordinates);
        }
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Argmax
// ---------------------------------------------------------------------------

/// The limbs of a row's distance below its position's largest accumulator.
pub const fn argmax_distance_plan(d_bits: u32) -> LimbPlan {
    LimbPlan::new(d_bits)
}

/// A model's argmax. A position is a run of rows, one for each output in
/// order, and a row holds its output's accumulator `acc`.
///
/// * `s` is 1 on the row picked. It is a bit, and `c` counts the rows picked
///   so far in the position: `c` is 1 on the position's last row, so one row
///   is picked.
/// * `m` is the same on every row of a position, and is `acc` on the row
///   picked: the picked row's accumulator.
/// * `d = m - acc - (1 - c)` is at least 0, by the range check of its limbs.
///   From the picked row on `c` is 1, so `acc <= m`. Before it `c` is 0, so
///   `acc < m`: an output before the picked one is strictly less, which is
///   why the picked one is the lowest index among the largest.
/// * `k` adds up `s * id` over the position, so on the last row it is the
///   picked row's index. That row emits it as the position's output element.
///
/// The accumulators are a layer's sums by the matmul check, as a rescale
/// table's are: `acc - bias` is folded into a running sum by Horner's rule,
/// and the layer's last row reads the matmul check table's sum.
///
/// No value wraps. An accumulator is below 2^29 in size, which the model's
/// bound on the layer gives and the matmul check carries over to `acc`; `m`
/// is one of them. So `m - acc - 1` is above -2^30, and a negative one is a
/// field element of 2^30 or more, which no limbs of at most 30 bits add up
/// to.
///
/// A padding row has no flag set: it carries `m`, `c` and `k` on, and is
/// neither a position's first row nor its last, so nothing reads what it
/// holds.
#[derive(Clone)]
pub struct ArgmaxEval {
    pub spec: TableSpec,
    pub relation: Bus,
    /// The matmul challenge.
    pub challenge: SecureField,
}

impl ArgmaxEval {
    pub fn new(spec: TableSpec, challenges: &Challenges) -> Self {
        assert!(matches!(spec, TableSpec::Argmax { .. }));
        Self {
            spec,
            relation: challenges.relation.clone(),
            challenge: challenges.matmul,
        }
    }
}

impl FrameworkEval for ArgmaxEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Argmax { d_bits, .. } = self.spec else {
            unreachable!("an ArgmaxEval is built from an Argmax spec")
        };
        let d_plan = argmax_distance_plan(d_bits);
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let id = pre(&mut eval, "id");
        let first = pre(&mut eval, "first");
        let last = pre(&mut eval, "last");
        let position = pre(&mut eval, "position");
        let bias = pre(&mut eval, "bias");
        let step = pre(&mut eval, "step");
        let is_end = pre(&mut eval, "is_end");
        let tensor = pre(&mut eval, "tensor");

        let acc = eval.next_trace_mask();
        let [m_prev, m] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let s = eval.next_trace_mask();
        let [c_prev, c] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let [k_prev, k] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [-1, 0]);
        let d_limbs: Vec<E::F> = (0..d_plan.n_limbs)
            .map(|_| eval.next_trace_mask())
            .collect();
        let d = recompose::<E>(&d_limbs);
        // 1 on every row but a position's first: what carries a running
        // value on from the row before.
        let carry = constant::<E>(1) - first;

        // The selector is a bit. Left free, the count below could be made 1
        // by field-valued selectors on several rows.
        eval.add_constraint(s.clone() * (s.clone() - constant::<E>(1)));
        // How many rows are picked so far in the position, and on its last
        // row exactly one.
        eval.add_constraint(c.clone() - s.clone() - carry.clone() * c_prev);
        eval.add_constraint(last.clone() * (c.clone() - constant::<E>(1)));
        // A position has one largest.
        eval.add_constraint(carry.clone() * (m.clone() - m_prev));
        // It is the picked row's accumulator.
        eval.add_constraint(s.clone() * (m.clone() - acc.clone()));
        // No accumulator is above it, and none before the picked row is as
        // large: d is at least 0 by its limbs' lookups.
        eval.add_constraint(d - (m - acc.clone()) + constant::<E>(1) - c);
        // The index of the row picked, so far in the position.
        eval.add_constraint(k.clone() - s * id - carry * k_prev);

        // The matmul check, as a checked rescale table has it.
        let (sum_prev, sum, sum_coordinates) = running_column(&mut eval);
        eval.add_constraint(sum + (bias - acc) - sum_prev * self.challenge * step);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.range_limbs(&d_limbs, d_plan);
        // On a position's last row, emit the picked index as the position's
        // output element. The verifier reads it, and nothing else does.
        entries.add(-E::EF::from(last), tensor.clone(), position, k);
        // On the layer's last row, take the matmul check table's sum.
        entries.claim(E::EF::from(is_end), tensor, sum_coordinates);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Add
// ---------------------------------------------------------------------------

/// The limbs of an add's saturation distance. Two int8 values add up to at
/// most 254 and at least -256, which is past a bound by at most 127, one
/// byte. Two values of at most b bits are past a bound of 8 bits or more by
/// less than 2^b.
pub const fn add_distance_plan(distance_bits: u32) -> LimbPlan {
    LimbPlan::new(distance_bits)
}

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
            bits,
            distance_bits,
            ..
        } = self.spec
        else {
            unreachable!("an AddEval is built from an Add spec")
        };
        let d_plan = add_distance_plan(distance_bits);
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        // Which tensors a row reads and writes, and which activation table
        // it uses, differ from one add to the next.
        let tensor_a = pre(&mut eval, "a_tensor");
        let tensor_b = pre(&mut eval, "b_tensor");
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");

        let a = eval.next_trace_mask();
        let b = eval.next_trace_mask();
        let b_lo = eval.next_trace_mask();
        let b_hi = eval.next_trace_mask();
        let d_limbs: Vec<E::F> = (0..d_plan.n_limbs)
            .map(|_| eval.next_trace_mask())
            .collect();
        let y_sat = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // What is saturated is the sum itself. It is not a column: both
        // terms are of at most 16 bits, because they are read from tensors,
        // so the sum is the integer sum.
        saturate(
            &mut eval,
            a.clone() + b.clone(),
            [b_lo, b_hi],
            recompose::<E>(&d_limbs),
            y_sat.clone(),
            bits,
        );

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // Element i of the output reads element i of each input.
        entries.add(E::EF::from(is_real.clone()), tensor_a, idx.clone(), a);
        entries.add(E::EF::from(is_real), tensor_b, idx.clone(), b);
        entries.range_limbs(&d_limbs, d_plan);
        // The activation, which is also y_sat's range check.
        entries.read(act, y_sat, y.clone());
        // Emit the output element, as often as it is read.
        entries.add(-E::EF::from(read_count), tensor, idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Scaled add
// ---------------------------------------------------------------------------

/// One row per output element. The row reads `a` and `b` from their
/// tensors and puts `a * 2^shift_a + b * 2^shift_b` on the bus as the
/// element's accumulator. The add's rescale table reads it there and
/// proves the rescale, the saturation and the activation, exactly as it
/// does for a dense layer proved with a row per multiply.
///
/// There is no constraint besides the lookups: the sum is not a column but
/// an expression over the two values read. Each is of its tensor's width,
/// because it is read from it, and the shifts are small enough for those
/// widths that the sum is the integer sum (see `MAX_SHIFTED_BITS`).
#[derive(Clone)]
pub struct ScaledAddEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for ScaledAddEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::ScaledAdd {
            shift_a, shift_b, ..
        } = self.spec
        else {
            unreachable!("a ScaledAddEval is built from a ScaledAdd spec")
        };
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let tensor_a = pre(&mut eval, "a_tensor");
        let tensor_b = pre(&mut eval, "b_tensor");
        let acc_bus = pre(&mut eval, "acc_bus");

        let a = eval.next_trace_mask();
        let b = eval.next_trace_mask();
        let sum = a.clone() * m31(1 << shift_a) + b.clone() * m31(1 << shift_b);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real.clone()), tensor_a, idx.clone(), a);
        entries.add(E::EF::from(is_real.clone()), tensor_b, idx.clone(), b);
        // The accumulator, for the rescale table to read once.
        entries.add(-E::EF::from(is_real), acc_bus, idx, sum);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Product
// ---------------------------------------------------------------------------

/// One row per output element. The row reads `a` and `b` from their
/// tensors, commits to their product `acc`, and puts `acc` on the bus as the
/// element's accumulator. The product's rescale table reads it there and
/// proves the rescale, the saturation and the activation, as it does for a
/// scaled add.
///
/// The one constraint is `acc = a * b`. The product is a column rather than
/// an expression in the accumulator's tuple: a lookup's fraction pairs two
/// entries, and an entry of degree 2 would put the pair's constraint at a
/// degree above the framework's bound. Both values are int8, because they
/// are read from tensors, so the product is at most 2^14 in size and is the
/// integer product.
///
/// A padding row reads and emits nothing, and holds zeros, which the
/// constraint allows.
#[derive(Clone)]
pub struct ProductEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for ProductEval {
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
        let tensor_a = pre(&mut eval, "a_tensor");
        let tensor_b = pre(&mut eval, "b_tensor");
        let acc_bus = pre(&mut eval, "acc_bus");

        let a = eval.next_trace_mask();
        let b = eval.next_trace_mask();
        let acc = eval.next_trace_mask();
        eval.add_constraint(acc.clone() - a.clone() * b.clone());

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real.clone()), tensor_a, idx.clone(), a);
        entries.add(E::EF::from(is_real.clone()), tensor_b, idx.clone(), b);
        // The accumulator, for the rescale table to read once.
        entries.add(-E::EF::from(is_real), acc_bus, idx, acc);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Rotary
// ---------------------------------------------------------------------------

/// One row per output element. The row reads `a`, its own element, and `b`,
/// the element of the partner channel at the same position, both from the
/// one tensor and at preprocessed indices. It commits to
/// `acc = cos * a + sin * b`, with the row's two integers preprocessed, and
/// puts `acc` on the bus for the rotary's rescale table, as a product does.
///
/// The one constraint is that sum. A preprocessed integer times a value read
/// is of degree 2, so the sum is a column, for the reason a product's is.
/// Both values are int8 and the integers at most 2^15 in size, so the sum is
/// at most 2^23 and is the integer sum.
///
/// A padding row has every preprocessed column zero and holds zeros: it
/// reads and emits nothing, and the constraint holds.
#[derive(Clone)]
pub struct RotaryEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for RotaryEval {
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
        let partner = pre(&mut eval, "partner");
        let src = pre(&mut eval, "src");
        let cos = pre(&mut eval, "cos");
        let sin = pre(&mut eval, "sin");
        let acc_bus = pre(&mut eval, "acc_bus");

        let a = eval.next_trace_mask();
        let b = eval.next_trace_mask();
        let acc = eval.next_trace_mask();
        eval.add_constraint(acc.clone() - cos * a.clone() - sin * b.clone());

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real.clone()), src.clone(), idx.clone(), a);
        entries.add(E::EF::from(is_real.clone()), src, partner, b);
        // The accumulator, for the rescale table to read once.
        entries.add(-E::EF::from(is_real), acc_bus, idx, acc);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

/// One row per output element `(c, t)`. The row reads `id`, element `t` of
/// the token ids, and looks up `(base + id, value)` in the embedding's
/// entries, where `base = c * vocab` is preprocessed: so `value` is entry
/// `(id, c)`. It emits `value` as the output element.
///
/// There is no constraint besides the lookups. That the key names the entry
/// of this channel rests on `0 <= id < vocab`, and the ids are the model's
/// public input, which the verifier checks against the vocabulary's size in
/// the commitment. Only an embedding may read them.
#[derive(Clone)]
pub struct EmbeddingEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for EmbeddingEval {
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
        let token = pre(&mut eval, "token");
        let base = pre(&mut eval, "base");
        let src = pre(&mut eval, "src");
        let tensor = pre(&mut eval, "tensor");
        let entry_bus = pre(&mut eval, "entry_bus");

        let id = eval.next_trace_mask();
        let value = eval.next_trace_mask();

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real.clone()), src, token, id.clone());
        entries.add(E::EF::from(is_real), entry_bus, base + id, value.clone());
        entries.add(-E::EF::from(read_count), tensor, idx, value);
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// One embedding's table: a row for each entry, with its key and value
/// preprocessed, and how often it is looked up as a witness, as an
/// activation table's is. Rows past the last entry hold none: their
/// multiplicity must be zero, or a padding row's key and value of zero
/// would be an entry.
#[derive(Clone)]
pub struct EntriesEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for EntriesEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Entries { op, .. } = self.spec else {
            unreachable!("an EntriesEval is built from an Entries spec")
        };
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let key = pre(&mut eval, "key");
        let value = pre(&mut eval, "value");
        let is_real = pre(&mut eval, "is_real");
        let multiplicity = eval.next_trace_mask();
        eval.add_constraint(multiplicity.clone() * (constant::<E>(1) - is_real));
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(
            -E::EF::from(multiplicity),
            bus_id::<E>(bus::entry(op)),
            key,
            value,
        );
        eval.finalize_logup();
        eval
    }
}

// ---------------------------------------------------------------------------
// Max pooling
// ---------------------------------------------------------------------------

/// One row per output element. With `x_t` the elements of the row's window,
/// `m` the claimed maximum and `s_t` a selector for each element:
///
/// * `m - x_t` is looked up in the Range table for every `t`, so `m` is at
///   least every element;
/// * each `s_t` is a bit, and the bits of the elements that are read add up
///   to one on a real row, so exactly one element that is read is selected;
/// * `sum_t s_t * (m - x_t) = 0`. Every term is a bit times a value from 0
///   to 255, so each selected term is zero: `m` is the selected element.
///
/// So `m` is an element of the window and no element is larger.
///
/// An element that falls on padding is not read from the bus, and its cell
/// is the prover's to fill. That is harmless: the cell must still be at
/// most `m` to pass its range lookup, which it can always be, and it cannot
/// be the one element the second rule requires, because that one is read.
/// A selector set on such an element only adds the third rule's demand that
/// the cell equal `m`.
#[derive(Clone)]
pub struct MaxPoolEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for MaxPoolEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::MaxPool { window, .. } = self.spec else {
            unreachable!("a MaxPoolEval is built from a MaxPool spec")
        };
        let pre =
            |eval: &mut E, name: &str| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let src = pre(&mut eval, "src");
        let tensor = pre(&mut eval, "tensor");
        let act = pre(&mut eval, "act");
        let index: Vec<E::F> = (0..window)
            .map(|t| pre(&mut eval, &index_column_name(t)))
            .collect();
        let real: Vec<E::F> = (0..window)
            .map(|t| pre(&mut eval, &real_column_name(t)))
            .collect();

        let x: Vec<E::F> = (0..window).map(|_| eval.next_trace_mask()).collect();
        let selector: Vec<E::F> = (0..window).map(|_| eval.next_trace_mask()).collect();
        let max = eval.next_trace_mask();
        let y = eval.next_trace_mask();

        // Each selector is a bit. Left free, the two sums below could be
        // solved for field-valued selectors whatever the maximum is.
        for s in &selector {
            eval.add_constraint(s.clone() * (s.clone() - constant::<E>(1)));
        }
        // One element that is read is selected, on a real row.
        let selected = selector
            .iter()
            .zip(&real)
            .fold(E::F::zero(), |sum, (s, real)| {
                sum + s.clone() * real.clone()
            });
        eval.add_constraint(selected - is_real);
        // The maximum is every selected element.
        let distance = selector.iter().zip(&x).fold(E::F::zero(), |sum, (s, x)| {
            sum + s.clone() * (max.clone() - x.clone())
        });
        eval.add_constraint(distance);

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        // The elements of the window, where they are not padding.
        for ((x, index), real) in x.iter().zip(index).zip(real) {
            entries.add(E::EF::from(real), src.clone(), index, x.clone());
        }
        // The maximum is at least each of them.
        for x in x {
            entries.range(max.clone() - x);
        }
        // The activation. The maximum is int8 already: it is an element
        // read from a tensor.
        entries.read(act, max, y.clone());
        // Emit the output element, as often as it is read.
        entries.add(-E::EF::from(read_count), tensor, idx, y);
        eval.finalize_logup_in_pairs();
        eval
    }
}

// ---------------------------------------------------------------------------
// Copy and Constant
// ---------------------------------------------------------------------------

/// One row per output element. The row reads one element of one tensor and
/// emits the same value as an element of another, as often as it is read.
///
/// There is no constraint besides the two lookups, and one column: the value
/// is the one the row reads because it is the same cell. Which element of
/// which tensor a row reads is preprocessed, so it is part of the model.
#[derive(Clone)]
pub struct CopyEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for CopyEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        assert!(matches!(self.spec, TableSpec::Copy { .. }));
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let is_real = pre(&mut eval, "is_real");
        let read_count = pre(&mut eval, "read_count");
        let src = pre(&mut eval, "src");
        let src_idx = pre(&mut eval, "src_idx");
        let tensor = pre(&mut eval, "tensor");
        let value = eval.next_trace_mask();

        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(E::EF::from(is_real), src, src_idx, value.clone());
        entries.add(-E::EF::from(read_count), tensor, idx, value);
        eval.finalize_logup_in_pairs();
        eval
    }
}

/// One row per element of a tensor that is part of the model. Everything in
/// it is preprocessed, the values too, so there is nothing for a prover to
/// choose.
#[derive(Clone)]
pub struct ConstantEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for ConstantEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        assert!(matches!(self.spec, TableSpec::Constant { .. }));
        let pre = |eval: &mut E, name| eval.get_preprocessed_column(self.spec.column_id(name));
        let idx = pre(&mut eval, "idx");
        let read_count = pre(&mut eval, "read_count");
        let tensor = pre(&mut eval, "tensor");
        let value = pre(&mut eval, "value");
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(-E::EF::from(read_count), tensor, idx, value);
        eval.finalize_logup();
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
        let TableSpec::Activation { id, .. } = self.spec else {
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
        entries.add(
            -E::EF::from(multiplicity),
            bus_id::<E>(bus::activation(id)),
            x,
            y,
        );
        eval.finalize_logup();
        eval
    }
}

/// The weights of a softmax's scores: 256 entries, by distance from the
/// largest score.
#[derive(Clone)]
pub struct ExponentialEval {
    pub spec: TableSpec,
    pub relation: Bus,
}

impl FrameworkEval for ExponentialEval {
    fn log_size(&self) -> u32 {
        self.spec.log_size()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        self.spec.log_size() + 1
    }

    fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
        let TableSpec::Exponential { id } = self.spec else {
            unreachable!("an ExponentialEval is built from an Exponential spec")
        };
        let distance = eval.get_preprocessed_column(self.spec.column_id("distance"));
        let weight = eval.get_preprocessed_column(self.spec.column_id("weight"));
        // As for an activation table: how often an entry is used is a
        // witness, and the entries are not.
        let multiplicity = eval.next_trace_mask();
        let mut entries = Entries {
            eval: &mut eval,
            relation: &self.relation,
        };
        entries.add(
            -E::EF::from(multiplicity),
            bus_id::<E>(bus::exponential(id)),
            distance,
            weight,
        );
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
        entries.add(
            -E::EF::from(multiplicity),
            bus_id::<E>(bus::RANGE8),
            value,
            E::F::zero(),
        );
        eval.finalize_logup();
        eval
    }
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

pub enum TableComponent {
    Input(FrameworkComponent<InputEval>),
    Length(FrameworkComponent<LengthEval>),
    Mac(FrameworkComponent<MacEval>),
    MatmulCheck(FrameworkComponent<MatmulCheckEval>),
    DotCheck(FrameworkComponent<DotCheckEval>),
    Softmax(FrameworkComponent<SoftmaxEval>),
    Division(FrameworkComponent<DivisionEval>),
    LayerNorm(FrameworkComponent<LayerNormEval>),
    Root(FrameworkComponent<RootEval>),
    Rescale(FrameworkComponent<RescaleEval>),
    Argmax(FrameworkComponent<ArgmaxEval>),
    Add(FrameworkComponent<AddEval>),
    ScaledAdd(FrameworkComponent<ScaledAddEval>),
    Product(FrameworkComponent<ProductEval>),
    Rotary(FrameworkComponent<RotaryEval>),
    Embedding(FrameworkComponent<EmbeddingEval>),
    Entries(FrameworkComponent<EntriesEval>),
    MaxPool(FrameworkComponent<MaxPoolEval>),
    Copy(FrameworkComponent<CopyEval>),
    Constant(FrameworkComponent<ConstantEval>),
    Activation(FrameworkComponent<ActivationEval>),
    Exponential(FrameworkComponent<ExponentialEval>),
    Range(FrameworkComponent<RangeEval>),
}

impl TableComponent {
    /// How many entries this table puts on the bus, over all its rows.
    fn bus_entries(&self) -> u64 {
        let counts = match self {
            TableComponent::Input(c) => c.logup_counts(),
            TableComponent::Length(c) => c.logup_counts(),
            TableComponent::Mac(c) => c.logup_counts(),
            TableComponent::MatmulCheck(c) => c.logup_counts(),
            TableComponent::DotCheck(c) => c.logup_counts(),
            TableComponent::Softmax(c) => c.logup_counts(),
            TableComponent::Division(c) => c.logup_counts(),
            TableComponent::LayerNorm(c) => c.logup_counts(),
            TableComponent::Root(c) => c.logup_counts(),
            TableComponent::Exponential(c) => c.logup_counts(),
            TableComponent::Rescale(c) => c.logup_counts(),
            TableComponent::Argmax(c) => c.logup_counts(),
            TableComponent::Add(c) => c.logup_counts(),
            TableComponent::ScaledAdd(c) => c.logup_counts(),
            TableComponent::Product(c) => c.logup_counts(),
            TableComponent::Rotary(c) => c.logup_counts(),
            TableComponent::Embedding(c) => c.logup_counts(),
            TableComponent::Entries(c) => c.logup_counts(),
            TableComponent::MaxPool(c) => c.logup_counts(),
            TableComponent::Copy(c) => c.logup_counts(),
            TableComponent::Constant(c) => c.logup_counts(),
            TableComponent::Activation(c) => c.logup_counts(),
            TableComponent::Range(c) => c.logup_counts(),
        };
        counts.values().map(|&n| n as u64).sum()
    }

    pub fn as_component(&self) -> &dyn Component {
        match self {
            TableComponent::Input(c) => c,
            TableComponent::Length(c) => c,
            TableComponent::Mac(c) => c,
            TableComponent::MatmulCheck(c) => c,
            TableComponent::DotCheck(c) => c,
            TableComponent::Softmax(c) => c,
            TableComponent::Division(c) => c,
            TableComponent::LayerNorm(c) => c,
            TableComponent::Root(c) => c,
            TableComponent::Exponential(c) => c,
            TableComponent::Rescale(c) => c,
            TableComponent::Argmax(c) => c,
            TableComponent::Add(c) => c,
            TableComponent::ScaledAdd(c) => c,
            TableComponent::Product(c) => c,
            TableComponent::Rotary(c) => c,
            TableComponent::Embedding(c) => c,
            TableComponent::Entries(c) => c,
            TableComponent::MaxPool(c) => c,
            TableComponent::Copy(c) => c,
            TableComponent::Constant(c) => c,
            TableComponent::Activation(c) => c,
            TableComponent::Range(c) => c,
        }
    }

    /// The table's constraints as symbols, each on its own, with
    /// `claimed_sum` as the table's claimed sum: what the constraint kernels
    /// are written from, and what gives a kernel its parameters.
    #[cfg(feature = "tinygrad-backend")]
    pub fn recorded(&self, claimed_sum: SecureField) -> Vec<crate::symbols::Recorded> {
        match self {
            TableComponent::Input(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Length(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Mac(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::MatmulCheck(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::DotCheck(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Softmax(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Division(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::LayerNorm(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Root(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Exponential(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Rescale(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Argmax(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Add(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::ScaledAdd(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Product(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Rotary(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Embedding(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Entries(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::MaxPool(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Copy(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Constant(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Activation(c) => crate::symbols::record(&**c, claimed_sum),
            TableComponent::Range(c) => crate::symbols::record(&**c, claimed_sum),
        }
    }

    /// Holds the table's recorded constraints to the framework's own
    /// evaluation of them at a point, and returns how many there are.
    #[cfg(all(test, feature = "tinygrad-backend"))]
    pub fn held_to_the_framework(&self, claimed_sum: SecureField, seed: u32) -> usize {
        use crate::symbols::tests::held_to_the_framework;
        match self {
            TableComponent::Input(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Length(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Mac(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::MatmulCheck(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::DotCheck(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Softmax(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Division(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::LayerNorm(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Root(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Exponential(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Rescale(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Argmax(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Add(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::ScaledAdd(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Product(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Rotary(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Embedding(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Entries(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::MaxPool(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Copy(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Constant(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Activation(c) => held_to_the_framework(&**c, claimed_sum, seed),
            TableComponent::Range(c) => held_to_the_framework(&**c, claimed_sum, seed),
        }
    }

    /// The component, with the table's claimed sum, as something the
    /// backend `B` can evaluate the constraints of.
    #[cfg(feature = "prover")]
    pub fn as_prover<B: crate::backend::ProverBackend>(
        &self,
        claimed_sum: SecureField,
    ) -> Box<dyn stwo::prover::ComponentProver<B> + '_> {
        use crate::backend::Table;
        match self {
            TableComponent::Input(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Length(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Mac(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::MatmulCheck(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::DotCheck(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Softmax(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Division(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::LayerNorm(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Root(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Exponential(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Rescale(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Argmax(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Add(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::ScaledAdd(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Product(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Rotary(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Embedding(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Entries(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::MaxPool(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Copy(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Constant(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Activation(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
            TableComponent::Range(c) => B::component_prover(Table {
                component: c,
                claimed_sum,
            }),
        }
    }
}

/// The constraints of every table as symbols, as they are before any proof:
/// with challenges and claimed sums that stand in for a proof's. A table's
/// structure does not depend on them, and a constraint kernel is written
/// from a structure.
#[cfg(feature = "tinygrad-backend")]
pub fn model_symbols(tables: &[TableSpec]) -> Vec<crate::symbols::Recorded> {
    let sums = vec![SecureField::zero(); tables.len()];
    components(tables, &Challenges::dummy(), &sums)
        .iter()
        .flat_map(|component| component.recorded(SecureField::zero()))
        .collect()
}

/// Builds one component per table. The order of `tables` fixes the order of
/// columns inside the main and interaction trees.
pub fn components(
    tables: &[TableSpec],
    challenges: &Challenges,
    claimed_sums: &[SecureField],
) -> Vec<TableComponent> {
    assert_eq!(tables.len(), claimed_sums.len());
    let mut allocator =
        TraceLocationAllocator::new_with_preprocessed_columns(&preprocessed_ids(tables));
    tables
        .iter()
        .zip(claimed_sums)
        .map(|(spec, &sum)| {
            let spec = spec.clone();
            let relation = challenges.relation.clone();
            let a = &mut allocator;
            match spec {
                TableSpec::Input { .. } => TableComponent::Input(FrameworkComponent::new(
                    a,
                    InputEval { spec, relation },
                    sum,
                )),
                TableSpec::Length { .. } => TableComponent::Length(FrameworkComponent::new(
                    a,
                    LengthEval { spec, relation },
                    sum,
                )),
                TableSpec::Mac { .. } => {
                    TableComponent::Mac(FrameworkComponent::new(a, MacEval { spec, relation }, sum))
                }
                TableSpec::MatmulCheck { .. } => TableComponent::MatmulCheck(
                    FrameworkComponent::new(a, MatmulCheckEval::new(spec, challenges), sum),
                ),
                TableSpec::DotCheck { .. } => TableComponent::DotCheck(FrameworkComponent::new(
                    a,
                    DotCheckEval::new(spec, challenges),
                    sum,
                )),
                TableSpec::Softmax { .. } => TableComponent::Softmax(FrameworkComponent::new(
                    a,
                    SoftmaxEval { spec, relation },
                    sum,
                )),
                TableSpec::Division { .. } => TableComponent::Division(FrameworkComponent::new(
                    a,
                    DivisionEval {
                        spec,
                        relation,
                        challenge: challenges.matmul,
                    },
                    sum,
                )),
                TableSpec::LayerNorm { .. } => TableComponent::LayerNorm(FrameworkComponent::new(
                    a,
                    LayerNormEval { spec, relation },
                    sum,
                )),
                TableSpec::Root { .. } => TableComponent::Root(FrameworkComponent::new(
                    a,
                    RootEval { spec, relation },
                    sum,
                )),
                TableSpec::Exponential { .. } => TableComponent::Exponential(
                    FrameworkComponent::new(a, ExponentialEval { spec, relation }, sum),
                ),
                TableSpec::Rescale { .. } => TableComponent::Rescale(FrameworkComponent::new(
                    a,
                    RescaleEval::new(spec, challenges),
                    sum,
                )),
                TableSpec::Argmax { .. } => TableComponent::Argmax(FrameworkComponent::new(
                    a,
                    ArgmaxEval::new(spec, challenges),
                    sum,
                )),
                TableSpec::Add { .. } => {
                    TableComponent::Add(FrameworkComponent::new(a, AddEval { spec, relation }, sum))
                }
                TableSpec::ScaledAdd { .. } => TableComponent::ScaledAdd(FrameworkComponent::new(
                    a,
                    ScaledAddEval { spec, relation },
                    sum,
                )),
                TableSpec::Product { .. } => TableComponent::Product(FrameworkComponent::new(
                    a,
                    ProductEval { spec, relation },
                    sum,
                )),
                TableSpec::Rotary { .. } => TableComponent::Rotary(FrameworkComponent::new(
                    a,
                    RotaryEval { spec, relation },
                    sum,
                )),
                TableSpec::Embedding { .. } => TableComponent::Embedding(FrameworkComponent::new(
                    a,
                    EmbeddingEval { spec, relation },
                    sum,
                )),
                TableSpec::Entries { .. } => TableComponent::Entries(FrameworkComponent::new(
                    a,
                    EntriesEval { spec, relation },
                    sum,
                )),
                TableSpec::MaxPool { .. } => TableComponent::MaxPool(FrameworkComponent::new(
                    a,
                    MaxPoolEval { spec, relation },
                    sum,
                )),
                TableSpec::Copy { .. } => TableComponent::Copy(FrameworkComponent::new(
                    a,
                    CopyEval { spec, relation },
                    sum,
                )),
                TableSpec::Constant { .. } => TableComponent::Constant(FrameworkComponent::new(
                    a,
                    ConstantEval { spec, relation },
                    sum,
                )),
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
    let built = components(tables, &Challenges::dummy(), &zeros);
    let mut sizes = TreeVec::concat_cols(
        built
            .iter()
            .map(|c| c.as_component().trace_log_degree_bounds()),
    );
    sizes[0] = preprocessed_log_sizes(tables);
    sizes
}

/// How many entries all the tables put on the bus, reads and emissions
/// together: each table's entries a row times its rows. Counted from the
/// constraints themselves, so a new table cannot be left out.
pub fn bus_entries(tables: &[TableSpec]) -> u64 {
    let zeros = vec![SecureField::zero(); tables.len()];
    components(tables, &Challenges::dummy(), &zeros)
        .iter()
        .map(TableComponent::bus_entries)
        .sum()
}

/// The number of constraints over all tables.
pub fn constraint_count(tables: &[TableSpec]) -> usize {
    let zeros = vec![SecureField::zero(); tables.len()];
    components(tables, &Challenges::dummy(), &zeros)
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
                        ops: vec![0],
                        log_size: 4,
                        c_out: 9,
                        positions: 1,
                        w_cols: 9,
                        x_cols: 1,
                        by_position: false,
                    },
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 7,
                    q_bits: 12,
                    matmul,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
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
        // Rescale: 6 preprocessed.
        assert_eq!(rows.columns[0], 3 + 7 + 6 + 2 + 1);
        // Matmul check: 9 weight columns, an index and a real-row flag, and
        // the 5 columns that link a layer and its groups; one main column;
        // a running sum and one LogUp column. Rescale: 7 preprocessed, and
        // a running sum in place of a bus read.
        assert_eq!(check.columns[0], 3 + (9 + 2 + 5) + 7 + 2 + 1);
        assert_eq!(rows.columns[1] - check.columns[1], 1);
        // By rows: 2 * 64 cells in the multiply table's main trace. With
        // the check: 16.
        assert_eq!(rows.cells[1] - check.cells[1], 2 * 64 - 16);
        assert_eq!(
            rows.cells[0] - check.cells[0],
            (7 * 64 + 6 * 16) - (16 * 16 + 7 * 16)
        );
        // The rescale table has 11 bus entries either way, which is six
        // LogUp columns: by rows it reads its accumulator, with the check it
        // reads the layer's sum. With the check it also has its running sum.
        // The first table is one LogUp column over 64 rows by rows, against
        // a LogUp column and a running sum over 16.
        assert_eq!(
            check.cells[2] as i64 - rows.cells[2] as i64,
            (4 + 4) * 16 + 4 * 16 - 4 * 64
        );
    }

    /// A table's columns do not depend on how many operations it holds:
    /// that is the point of sharing.
    #[test]
    fn a_shared_table_has_the_columns_of_a_table_of_one_operation() {
        let tables = |ops: Vec<u32>, log_size: u32| {
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::MatmulCheck {
                    ops: ops.clone(),
                    log_size,
                    c_out: 3,
                    positions: 20,
                    w_cols: 1,
                    x_cols: 4,
                    by_position: false,
                },
                TableSpec::Rescale {
                    ops: ops.clone(),
                    log_size,
                    shift: 7,
                    q_bits: 12,
                    matmul: Matmul::Check,
                    bits: 8,
                },
                TableSpec::Add {
                    ops: ops.iter().map(|op| op + 10).collect(),
                    log_size,
                    bits: 8,
                    distance_bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        let one = size(&tables(vec![0], 8));
        let many = size(&tables(vec![0, 1, 2, 3, 4, 5, 6, 7], 8));
        assert_eq!(one, many);
        // Taller tables are more cells, of the same columns.
        let taller = size(&tables(vec![0, 1], 9));
        assert_eq!(taller.columns, one.columns);
        assert!(taller.cells[1] > one.cells[1]);
        // A layer of several rows to a group has the two group selectors and
        // the two running columns of a group; the names say which table.
        let names = tables(vec![0], 8)[1].preprocessed_names();
        assert_eq!(
            names,
            [
                "w0", "idx0", "idx1", "idx2", "idx3", "real0", "real1", "real2", "real3", "keep",
                "last", "src", "start", "next", "end", "key"
            ]
        );
        assert_eq!(tables(vec![0], 8)[1].column_id("w0").id, "op0/matmul/w0");
        assert_eq!(tables(vec![3, 5], 8)[1].column_id("w0").id, "op3/matmul/w0");
        assert_eq!(tables(vec![0], 8)[2].column_id("act").id, "op0/rescale/act");
        assert_eq!(tables(vec![0], 8)[3].column_id("idx").id, "op10/add/idx");
        assert_eq!(tables(vec![0], 8)[4].column_id("y").id, "activation0/y");
    }

    #[test]
    fn a_scaled_add_table_holds_two_values_and_no_constraint_of_its_own() {
        let tables = |ops: Vec<u32>, shifts: [u32; 2]| {
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::ScaledAdd {
                    ops,
                    log_size: 6,
                    shift_a: shifts[0],
                    shift_b: shifts[1],
                    bits_a: 8,
                    bits_b: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        let without = size(&[
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ]);
        let list = tables(vec![3], [1, 3]);
        let with = size(&list);
        let own: [usize; 3] =
            std::array::from_fn(|tree| with.columns[tree] - without.columns[tree]);
        // Five preprocessed columns, the two addends, and three bus entries
        // in two columns of four coordinates.
        assert_eq!(own, [5, 2, 8]);
        // Nothing but the two lookup columns' constraints.
        assert_eq!(
            constraint_count(&list) - constraint_count(&list[..1]) - 2,
            2
        );
        // The shifts are constants of the table: they change no column.
        assert_eq!(size(&tables(vec![3, 5, 8], [0, 21])), with);
        let table = &list[1];
        assert_eq!(
            table.preprocessed_names(),
            ["idx", "is_real", "a_tensor", "b_tensor", "acc_bus"]
        );
        assert_eq!(table.column_id("acc_bus").id, "op3/scaled_add/acc_bus");
        let json = serde_json::to_string(table).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"scaled_add","ops":[3],"log_size":6,"shift_a":1,"shift_b":3}"#
        );
        assert_eq!(serde_json::from_str::<TableSpec>(&json).unwrap(), *table);
        assert!(serde_json::from_str::<TableSpec>(
            r#"{"kind":"scaled_add","ops":[3],"log_size":6,"shift_a":1,"shift_b":3,"shift":2}"#
        )
        .is_err());
    }

    #[test]
    fn a_dot_check_table_has_two_kinds_of_reads_and_three_running_columns() {
        let tables = |ops: Vec<u32>, a_cols, b_cols| {
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::DotCheck {
                    ops,
                    log_size: 6,
                    a_positions: 7,
                    b_positions: 5,
                    a_cols,
                    b_cols,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        let without = size(&[
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ]);
        for (a, b) in [(1usize, 1usize), (3, 2), (7, 5)] {
            let list = tables(vec![3], a as u32, b as u32);
            let with = size(&list);
            let own: [usize; 3] =
                std::array::from_fn(|tree| with.columns[tree] - without.columns[tree]);
            // An index and a flag for each cell and eight more; the cells;
            // three running columns, and a lookup for each cell and one for
            // the sum, two to a column. A group of one row, as the last case
            // has, has the same columns.
            let lookups = (a + b + 1).div_ceil(2);
            assert_eq!(own, [2 * (a + b) + 8, a + b, 4 * (3 + lookups)]);
            assert_eq!(
                constraint_count(&list) - constraint_count(&list[..1]) - 2,
                3 + lookups
            );
            assert_eq!(size(&tables(vec![3, 5, 8], a as u32, b as u32)), with);
        }
        let table = &tables(vec![3, 5], 2, 1)[1];
        assert_eq!(
            table.preprocessed_names(),
            [
                "a_idx0", "a_idx1", "a_real0", "a_real1", "b_idx0", "b_real0", "keep", "last",
                "a_tensor", "b_tensor", "start", "next", "end", "key"
            ]
        );
        assert_eq!(table.column_id("b_idx0").id, "op3/dot/b_idx0");
        assert_eq!((table.check_shape(), table.ops()), (None, &[3, 5][..]));
        let json = serde_json::to_string(table).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"dot_check","ops":[3,5],"log_size":6,"a_positions":7,"b_positions":5,"a_cols":2,"b_cols":1}"#
        );
        assert_eq!(serde_json::from_str::<TableSpec>(&json).unwrap(), *table);
        assert!(serde_json::from_str::<TableSpec>(&json.replace("b_cols", "c_cols")).is_err());
    }

    #[test]
    fn a_softmaxs_tables_have_the_columns_they_need() {
        let base = [
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ];
        // What one more table adds: its columns by tree, and its constraints.
        let own = |table: &TableSpec| {
            let mut list = base.to_vec();
            list.insert(1, table.clone());
            let (with, without) = (size(&list), size(&base));
            let columns: [usize; 3] =
                std::array::from_fn(|tree| with.columns[tree] - without.columns[tree]);
            (columns, constraint_count(&list) - constraint_count(&base))
        };
        for cols in [1usize, 4, 5] {
            let table = TableSpec::Softmax {
                ops: vec![3],
                log_size: 6,
                cols: cols as u32,
                padded: false,
            };
            // Eight, and a flag for each cell. A score, a weight and a
            // selector for each, and the three that run along a row of
            // scores. Three lookups for each cell and one for the total.
            let lookups = (3 * cols + 1).div_ceil(2);
            let columns = [8 + cols, 3 * cols + 3, 4 * lookups];
            // A bit for each selector, the maximum's two, the count's two
            // and the total's one.
            assert_eq!(own(&table), (columns, cols + 5 + lookups));
            assert_eq!(table.column_id("uses").id, "op3/softmax/uses");
        }
        for limbs in [2usize, 3] {
            let table = TableSpec::Division {
                ops: vec![3],
                log_size: 6,
                limbs: limbs as u32,
            };
            // A lookup for the total, the limbs, the activation, the output
            // and the sum.
            let lookups = (4 + 2 * limbs).div_ceil(2);
            let columns = [9, 4 + 2 * limbs, 4 + 4 * lookups];
            assert_eq!(own(&table), (columns, 3 + lookups));
            assert_eq!(table.column_id("run").id, "op3/division/run");
        }
        let table = TableSpec::Exponential { id: 2 };
        assert_eq!(own(&table), ([2, 1, 4], 1));
        assert_eq!(table.column_id("weight").id, "exponential2/weight");
        for (table, json) in [
            (
                TableSpec::Softmax {
                    ops: vec![3],
                    log_size: 6,
                    cols: 4,
                    padded: false,
                },
                r#"{"kind":"softmax","ops":[3],"log_size":6,"cols":4}"#,
            ),
            (
                TableSpec::Division {
                    ops: vec![3],
                    log_size: 6,
                    limbs: 3,
                },
                r#"{"kind":"division","ops":[3],"log_size":6,"limbs":3}"#,
            ),
            (table, r#"{"kind":"exponential","id":2}"#),
        ] {
            assert_eq!(serde_json::to_string(&table).unwrap(), json);
            assert_eq!(serde_json::from_str::<TableSpec>(json).unwrap(), table);
            let extra = json.replace('}', r#","extra":1}"#);
            assert!(serde_json::from_str::<TableSpec>(&extra).is_err());
        }
    }

    #[test]
    fn a_layer_normalizations_tables_have_the_columns_they_need() {
        let base = [
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ];
        let own = |table: &TableSpec| {
            let mut list = base.to_vec();
            list.insert(1, table.clone());
            let (with, without) = (size(&list), size(&base));
            let columns: [usize; 3] =
                std::array::from_fn(|tree| with.columns[tree] - without.columns[tree]);
            (columns, constraint_count(&list) - constraint_count(&base))
        };
        for (bits, limbs, checks) in [(24, 3, 3), (29, 4, 5), (30, 4, 5)] {
            let table = TableSpec::LayerNorm {
                ops: vec![3],
                log_size: 6,
                bits,
                wide: false,
            };
            // The value, two running sums, the sum and the divisor; two sets
            // of limbs; the quotient and the output. Lookups: the read, the
            // root, the limbs, the activation and the output.
            let lookups = (4 + 2 * checks as usize).div_ceil(2);
            let columns = [14, 7 + 2 * limbs, 4 * lookups];
            // Five for the sums and the divisor, and the two bounds.
            assert_eq!(own(&table), (columns, 7 + lookups), "{bits} bits");
            assert_eq!(table.column_id("slope").id, "op3/layer_norm/slope");
        }
        let table = TableSpec::Root {
            ops: vec![3, 4],
            log_size: 6,
            wide: false,
        };
        // Limbs of the sum, the squares, the root, the two distances and the
        // carry, and the divisor. Two widths have a scaled lookup.
        let (limbs, lookups) = (3 + 4 + 3 + 3 + 3 + 2, (1usize + 18 + 2).div_ceil(2));
        assert_eq!(own(&table), ([6, limbs + 1, 4 * lookups], 4 + lookups));
        assert_eq!(table.column_id("power").id, "op3/root/power");
        for (table, json) in [
            (
                TableSpec::LayerNorm {
                    ops: vec![3],
                    log_size: 6,
                    bits: 29,
                    wide: false,
                },
                r#"{"kind":"layer_norm","ops":[3],"log_size":6,"bits":29}"#,
            ),
            (table, r#"{"kind":"root","ops":[3,4],"log_size":6}"#),
        ] {
            assert_eq!(serde_json::to_string(&table).unwrap(), json);
            assert_eq!(serde_json::from_str::<TableSpec>(json).unwrap(), table);
            let extra = json.replace('}', r#","extra":1}"#);
            assert!(serde_json::from_str::<TableSpec>(&extra).is_err());
        }
    }

    #[test]
    fn a_max_pooling_table_has_columns_for_each_element_of_its_window() {
        let tables = |ops: Vec<u32>, window: u32| {
            vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::MaxPool {
                    ops,
                    log_size: 6,
                    window,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        let without = size(&[
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ]);
        for window in [1usize, 2, 4, 6, 9] {
            let list = tables(vec![3], window as u32);
            let with = size(&list);
            let own: [usize; 3] =
                std::array::from_fn(|tree| with.columns[tree] - without.columns[tree]);
            // Preprocessed: six, and an index and a flag for each element.
            // Main: a cell and a selector for each element, the maximum
            // and the output. Interaction: a read and a range lookup for
            // each element, the activation and the emit, two to a column
            // of four coordinates.
            assert_eq!(own, [6 + 2 * window, 2 * window + 2, 4 * (window + 1)]);
            // A bit constraint for each selector, the two sums, and one
            // for each interaction column.
            assert_eq!(
                constraint_count(&list) - constraint_count(&list[..1]) - 2,
                window + 2 + (window + 1)
            );
            // Sharing does not change the columns.
            assert_eq!(size(&tables(vec![3, 5, 8], window as u32)), with);
        }
        let table = &tables(vec![3, 5], 2)[1];
        assert_eq!(
            table.preprocessed_names(),
            [
                "idx",
                "is_real",
                "read_count",
                "src",
                "tensor",
                "act",
                "idx0",
                "idx1",
                "real0",
                "real1"
            ]
        );
        assert_eq!(table.column_id("real1").id, "op3/max_pool/real1");
        assert_eq!(table.ops(), [3, 5]);
    }

    #[test]
    fn a_copy_table_has_one_witness_column_and_a_constant_table_none() {
        let without = [
            TableSpec::Input { log_size: 4 },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ];
        let (ops, log_size) = (vec![3, 5], 6);
        for (table, own, name) in [
            (
                TableSpec::Copy {
                    ops: ops.clone(),
                    log_size,
                },
                [6, 1, 4],
                r#"{"kind":"copy","ops":[3,5],"log_size":6}"#,
            ),
            (
                TableSpec::Constant { ops, log_size },
                [4, 0, 4],
                r#"{"kind":"constant","ops":[3,5],"log_size":6}"#,
            ),
        ] {
            let mut list = without.to_vec();
            list.insert(1, table.clone());
            let (with, before) = (size(&list), size(&without));
            let gained: [usize; 3] =
                std::array::from_fn(|tree| with.columns[tree] - before.columns[tree]);
            assert_eq!(gained, own, "{table:?}");
            // Nothing but the lookups.
            assert_eq!(constraint_count(&list) - constraint_count(&without), 1);
            assert_eq!(serde_json::to_string(&table).unwrap(), name);
            assert_eq!(serde_json::from_str::<TableSpec>(name).unwrap(), table);
            let extra = name.replace('}', r#","extra":1}"#);
            assert!(serde_json::from_str::<TableSpec>(&extra).is_err());
        }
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
        let mut ids = vec![bus::PUBLIC_INPUT, bus::RANGE8, bus::CLAIM];
        for k in 0..50 {
            ids.extend([bus::tensor(k), bus::accumulator(k), bus::activation(k)]);
            ids.extend([bus::weight(k), bus::total(k), bus::exponential(k)]);
            ids.push(bus::root(k));
            ids.push(bus::entry(k));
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
            TableSpec::MatmulCheck {
                ops: vec![1, 3],
                log_size: 4,
                c_out: 3,
                positions: 1,
                w_cols: 3,
                x_cols: 1,
                by_position: false,
            },
            TableSpec::Rescale {
                ops: vec![0],
                log_size: 4,
                shift: 4,
                q_bits: 12,
                matmul: Matmul::Rows,
                bits: 8,
            },
            TableSpec::Rescale {
                ops: vec![1, 3],
                log_size: 4,
                shift: 4,
                q_bits: 12,
                matmul: Matmul::Check,
                bits: 8,
            },
            TableSpec::Add {
                ops: vec![2],
                log_size: 4,
                bits: 8,
                distance_bits: 8,
            },
            TableSpec::MaxPool {
                ops: vec![4, 5],
                log_size: 5,
                window: 6,
            },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ];
        let json = serde_json::to_string(&tables).unwrap();
        assert!(json.contains(r#"{"kind":"max_pool","ops":[4,5],"log_size":5,"window":6}"#));
        assert!(json.contains(r#"{"kind":"mac","op":0,"input":0,"log_size":6}"#));
        assert!(json.contains(r#"{"kind":"add","ops":[2],"log_size":4}"#));
        assert!(json.contains(
            r#"{"kind":"rescale","ops":[0],"log_size":4,"shift":4,"q_bits":12,"matmul":"rows"}"#
        ));
        assert!(json.contains(
            r#"{"kind":"matmul_check","ops":[1,3],"log_size":4,"c_out":3,"positions":1,"w_cols":3,"x_cols":1}"#
        ));
        assert!(
            json.contains(r#""ops":[1,3],"log_size":4,"shift":4,"q_bits":12,"matmul":"check"}"#)
        );
        assert!(json.contains(r#"{"kind":"activation","id":0}"#));
        assert!(json.contains(r#"{"kind":"range"}"#));
        assert_eq!(
            serde_json::from_str::<Vec<TableSpec>>(&json).unwrap(),
            tables
        );
        // Unknown and missing fields are refused, and so are entries in the
        // shape they had before tables were shared.
        for refused in [
            r#"{"kind":"range","extra":1}"#,
            r#"{"kind":"activation","id":0,"x":1}"#,
            r#"{"kind":"activation","op":0}"#,
            r#"{"kind":"mac","op":0}"#,
            r#"{"kind":"add","op":2,"a":2,"b":1,"log_size":4}"#,
            r#"{"kind":"rescale","op":0,"log_size":4,"shift":4,"q_bits":12,"matmul":"rows"}"#,
            r#"{"kind":"matmul_check","ops":[1],"input":1,"log_size":4,"c_out":3,"positions":1,"w_cols":3,"x_cols":1}"#,
            r#"{"kind":"other"}"#,
        ] {
            assert!(
                serde_json::from_str::<TableSpec>(refused).is_err(),
                "{refused}"
            );
        }
    }

    #[test]
    fn every_accumulator_has_its_own_power_in_the_tables_order() {
        // The coefficient of output `o` at position `p`, as the matmul check
        // table gives it: the weight's slot folded over a group's rows, times
        // the value's. It must be the power the table that holds the
        // accumulators folds that row with: by Horner's rule over its rows,
        // `z^(rows - 1 - row)`.
        let z = SecureField::from_m31_array([3, 5, 7, 11].map(m31));
        for (c_out, positions, w_cols, x_cols) in
            [(5, 3, 2, 2), (4, 6, 4, 1), (7, 1, 3, 1), (2, 9, 1, 4)]
        {
            for by_position in [false, true] {
                let shape = CheckShape {
                    c_out,
                    positions,
                    w_cols,
                    x_cols,
                    by_position,
                };
                let powers = CheckPowers::new(z, shape);
                let rows = shape.rows_per_group();
                let of_slot = |slot: usize, cols: usize, per: &[SecureField], step: SecureField| {
                    per[slot % cols] * step.pow((rows - 1 - slot / cols) as u128)
                };
                let mut seen = Vec::new();
                for slot_w in 0..rows * w_cols {
                    let Some(o) = shape.output_of_slot(slot_w) else {
                        continue;
                    };
                    for slot_x in 0..rows * x_cols {
                        let Some(p) = shape.position_of_slot(slot_x) else {
                            continue;
                        };
                        let got = of_slot(slot_w, w_cols, &powers.w, powers.w_step)
                            * of_slot(slot_x, x_cols, &powers.x, powers.x_step);
                        // A rescale table's rows are output-major; an argmax
                        // table's are a position's outputs together.
                        let row = match by_position {
                            false => o * positions + p,
                            true => p * c_out + o,
                        };
                        assert_eq!(
                            got,
                            z.pow((c_out * positions - 1 - row) as u128),
                            "{shape:?} {o} {p}"
                        );
                        seen.push(got);
                    }
                }
                // As many powers as accumulators, and no two the same.
                assert_eq!(seen.len(), c_out * positions);
                for (i, a) in seen.iter().enumerate() {
                    assert!(seen[i + 1..].iter().all(|b| a != b), "{shape:?}");
                }
                // A group of a convolution takes up the same powers either way.
                assert_eq!(powers.group_step, z.pow((c_out * positions) as u128));
            }
        }
    }

    #[test]
    fn an_argmax_tables_columns_and_constraints() {
        // acc, m, s, c, k and the limbs of the distance: 20 bits is three.
        let tables = [TableSpec::Argmax {
            ops: vec![0],
            log_size: 6,
            d_bits: 20,
        }];
        let sizes = column_log_sizes(&tables);
        assert_eq!(sizes[0].len(), ARGMAX_PREPROCESSED.len());
        assert_eq!(sizes[1].len(), 5 + 3);
        // The bit, the count and its end, the largest twice, the distance,
        // the index, the running sum: eight, and the lookups' own.
        let lookups = argmax_distance_plan(20).n_lookups() + 2;
        assert_eq!(lookups, 6);
        assert_eq!(constraint_count(&tables), 8 + lookups.div_ceil(2));
        // A distance of a whole number of bytes has no scaled lookup.
        assert_eq!(argmax_distance_plan(24).n_lookups(), 3);
        assert_eq!(argmax_distance_plan(25).n_lookups(), 5);
    }
}
