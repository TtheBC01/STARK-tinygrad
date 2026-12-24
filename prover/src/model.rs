//! The model description and the witness, as read from disk.
//!
//! Everything is validated on the way in. A [`LinearOp`] that exists satisfies
//! the quantization spec's accumulator bound and has wiring that really is a
//! dense layer's, so the tables built from it mean what `model.json` says.
//!
//! Arrays live in uncompressed `.npz` archives, as `numpy.savez` writes them.
//! Each archive must hold exactly the arrays listed; an extra or missing
//! array is an error.
//!
//! ```text
//! <model dir>/model.json
//! <model dir>/weights.npz    <op>.weight        int8   (n_out, n_in)      int16 where the operation has weight_bits
//!                            <op>.bias          int32  (n_out,)
//! <model dir>/wiring.npz     <op>.weight_index  int64  (n_out * n_in,)
//!                            <op>.input_index   int64  (n_out * n_in,)
//!                            <op>.reset         uint8  (n_out * n_in,)
//! <run dir>/witness.npz      <model input>      int8   (n_in,)
//!                            <op's output>      int8   (n_out,)   one per operation; int16 if wide
//!                            <op>.pre           int8   (n_out,)   saturated, before the activation; int16 if wide
//!                            <op>.acc           int64  (n_out,)
//!                            <op>.q, .r         int64  (n_out,)   rescale hints
//!                            <op>.b_lo, .b_hi, .d  int64 (n_out,) saturate hints
//! <run dir>/io.npz           <model input>      int8              the public statement
//!                            <model output>     int8
//! ```
//!
//! The activation table is 256 integers in `model.json`, entry `x + 128` for
//! input `x`. A wide tensor, of 9 to 16 bits (quantization spec v1), has
//! `bits` in `model.json`, and what writes it has no table. A dense layer or
//! a convolution whose weights are of 9 to 16 bits (quantization spec v2)
//! has `weight_bits` in `model.json`.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::npy::{self, DType, Npz};

pub const SCHEMA_VERSION: u32 = 1;
/// Identifies the table layout. A verifier implements exactly one.
pub const ARITHMETIZER: &str = "tinystark-air/m27";
pub const FIELD: &str = "m31";
/// The spec of a model whose tensors are all int8. Its files are as they
/// were before spec v1.
pub const QUANTIZATION: &str = "tinystark-quant-v0";
/// The spec of a model with a wide tensor.
pub const QUANTIZATION_V1: &str = "tinystark-quant-v1";
/// The spec of a model with a weight wider than 8 bits.
pub const QUANTIZATION_V2: &str = "tinystark-quant-v2";

/// The width of an int8 tensor, and the narrowest a tensor may have.
pub const INT8_BITS: u32 = 8;
/// The widest a tensor may be: a wide tensor has 9 to 16 bits (spec v1).
pub const MAX_BITS: u32 = 16;
/// The lowest scale a tensor of spec v1 may have. One of v0 has none below 0.
pub const MIN_SCALE: i32 = -24;

/// A layer is accepted only if `q_bits + shift <= MAX_RESCALE_BITS`. See the
/// quantization spec in docs/DESIGN.md. This is the second implementation of
/// that rule; the first is `accumulator_bound` in the Python package, and a
/// test checks they agree.
pub const MAX_RESCALE_BITS: u32 = 30;

/// Largest table this crate will build, as a log2 row count.
pub const MAX_LOG_TABLE_SIZE: u32 = 26;

/// Most operations a model may have.
pub const MAX_OPS: usize = 1024;

/// The largest left shift an add may give an input. With it the sum of two
/// shifted int8 values is at most 2^29 in size, so that the rescale's
/// equation, whose other side is below 2^29 as well, cannot hold in the
/// field without holding over the integers.
pub const MAX_INPUT_SHIFT: u32 = 21;

/// An input of `b` bits that an add shifts left by `s` must have `b + s` at
/// most this, for the same reason: a shifted wide value is as large as an
/// int8 one shifted by as many bits more. For int8 it is the shift above.
pub const MAX_SHIFTED_BITS: u32 = INT8_BITS + MAX_INPUT_SHIFT;

/// Checks a tensor's width: 8 for int8, or 9 to 16 for a wide tensor.
pub fn check_bits(what: &str, bits: u32) -> Result<(), ModelError> {
    if !(INT8_BITS..=MAX_BITS).contains(&bits) {
        return err(format!(
            "{what}: a tensor is {INT8_BITS} to {MAX_BITS} bits wide, not {bits}"
        ));
    }
    Ok(())
}

/// The weights of a dense layer or a convolution: integers of `bits` bits,
/// from 8 to 16, each within that width. Int8 weights are of 8 bits, which
/// is what every weight was before quantization spec v2.
///
/// The width changes nothing in what is proved of a layer. A weight is a
/// field element in a column the commitment fixes, and the accumulator's
/// bound is computed from the weights as they are. The width is what the
/// model's files state, and what they are held to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub values: Vec<i16>,
    pub bits: u32,
}

impl Weights {
    /// Weights of `bits` bits. Whether each is within the width is checked
    /// when a layer is made of them.
    pub fn wide(values: Vec<i16>, bits: u32) -> Self {
        Self { values, bits }
    }

    fn check(&self, name: &str) -> Result<(), ModelError> {
        if !(INT8_BITS..=MAX_BITS).contains(&self.bits) {
            return err(format!(
                "{name}: weights are {INT8_BITS} to {MAX_BITS} bits wide, not {}",
                self.bits
            ));
        }
        let (low, high) = bits_range(self.bits);
        if let Some(&w) = self
            .values
            .iter()
            .find(|&&w| !(low..=high).contains(&(w as i64)))
        {
            return err(format!(
                "{name}: the weight {w} is outside its width of {} bits, {low} to {high}",
                self.bits
            ));
        }
        Ok(())
    }
}

impl From<Vec<i8>> for Weights {
    fn from(values: Vec<i8>) -> Self {
        Self {
            values: values.into_iter().map(i16::from).collect(),
            bits: INT8_BITS,
        }
    }
}

/// The bounds of a tensor of `bits` bits: -2^(bits-1) and 2^(bits-1) - 1.
pub const fn bits_range(bits: u32) -> (i64, i64) {
    (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
}

/// What an operation's saturated values go through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation<'a> {
    /// An int8 output's table: entry `x + 128` is the output for input `x`.
    Table(&'a [i8]),
    /// A wide output of this many bits. It has no activation, and is proved
    /// as a lookup in the identity on its width, which is also the output's
    /// range check.
    Wide(u32),
}

impl<'a> Activation<'a> {
    /// The width of what the activation reads and writes.
    pub fn bits(self) -> u32 {
        match self {
            Activation::Table(_) => INT8_BITS,
            Activation::Wide(bits) => bits,
        }
    }

    /// The output for a saturated value, which must be of the activation's
    /// width.
    pub fn apply(self, x: i64) -> i64 {
        match self {
            Activation::Table(table) => table[(x + 128) as usize] as i64,
            Activation::Wide(_) => x,
        }
    }

    /// Every input of the activation's width, least first, with its output.
    pub fn entries(self) -> impl Iterator<Item = (i64, i64)> + 'a {
        let (low, high) = bits_range(self.bits());
        (low..=high).map(move |x| (x, self.apply(x)))
    }
}

/// The most elements a max pooling's window may have. A max pooling table
/// has a handful of columns for each.
pub const MAX_POOL_WINDOW: usize = 256;

#[derive(Debug, PartialEq, Eq)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

impl From<npy::NpyError> for ModelError {
    fn from(e: npy::NpyError) -> Self {
        ModelError(e.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, ModelError> {
    Err(ModelError(msg.into()))
}

/// Static bounds for one linear layer, from its actual weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccumulatorBound {
    /// Bound on `|acc|`.
    pub abs_acc: u64,
    /// Bound on `|acc + 2^(shift-1)|`.
    pub abs_shifted: u64,
    /// Bound on `|q|`.
    pub abs_q: u64,
    /// The signed bit width `q` is range-checked to.
    pub q_bits: u32,
}

/// For each multiply row of a linear layer: which weight and which input
/// element it reads, and whether it starts a new output element.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MacWiring {
    pub weight_index: Vec<u32>,
    pub input_index: Vec<u32>,
    pub reset: Vec<bool>,
}

impl MacWiring {
    /// The wiring of a dense layer: output-major, inputs in order.
    pub fn dense(n_in: usize, n_out: usize) -> Self {
        let rows = n_in * n_out;
        Self {
            weight_index: (0..rows as u32).collect(),
            input_index: (0..rows).map(|t| (t % n_in) as u32).collect(),
            reset: (0..rows).map(|t| t % n_in == 0).collect(),
        }
    }

    pub fn n_rows(&self) -> usize {
        self.weight_index.len()
    }
}

/// How a linear layer's products are proved.
///
/// This is a choice of the proof system, not a property of the model: it is
/// not in `model.json`. It is made at setup and recorded in the commitment's
/// table list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Matmul {
    /// One table row per scalar multiply, with a running accumulator.
    #[default]
    Rows,
    /// The randomized check: one row per input element, and a random linear
    /// combination of the outputs compared with the same combination of the
    /// weights applied to the input.
    Check,
}

impl Matmul {
    pub const ALL: [Matmul; 2] = [Matmul::Rows, Matmul::Check];

    /// What `setup` uses when it is not told.
    pub const DEFAULT: Matmul = Matmul::Check;

    /// The name used on the command line and in `commitment.json`.
    pub const fn name(self) -> &'static str {
        match self {
            Matmul::Rows => "rows",
            Matmul::Check => "check",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// How a matmul check table lays a layer out: how many weights and how many
/// input values one row holds.
///
/// A layer is `c_out` outputs by `positions` positions, and each column of
/// its weight matrix is a group of rows in the table. A group needs room for
/// `c_out` weights and `positions` values, so it has
/// `max(ceil(c_out / w_cols), ceil(positions / x_cols))` rows.
///
/// This is a choice of the proof system, like [`Matmul`]: it is recorded in
/// the commitment's table list and is not in `model.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckLayout {
    pub w_cols: usize,
    pub x_cols: usize,
}

impl CheckLayout {
    /// Input values per row, when a layer has that many positions.
    pub const X_COLS: usize = 16;
    /// The most weight columns a table is given. Every column is opened at
    /// every query, so a very wide table makes a large proof.
    pub const MAX_W_COLS: usize = 256;

    /// The layout used unless another is asked for. A dense layer of up to
    /// [`Self::MAX_W_COLS`] outputs gets one row per input element.
    pub fn for_layer(c_out: usize, positions: usize) -> Self {
        let rows = positions
            .div_ceil(Self::X_COLS)
            .max(c_out.div_ceil(Self::MAX_W_COLS));
        Self {
            w_cols: c_out.div_ceil(rows),
            x_cols: positions.div_ceil(rows),
        }
    }

    pub fn rows_per_group(&self, c_out: usize, positions: usize) -> usize {
        c_out
            .div_ceil(self.w_cols)
            .max(positions.div_ceil(self.x_cols))
    }
}

/// The shape of a 2-D convolution with zero padding and no dilation, over a
/// (channels, height, width) tensor. Its groups are not here: they do not
/// change which input element a window element reads, only which weights
/// multiply it. See [`LinearOp::grouped_conv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvShape {
    pub c_in: usize,
    pub h: usize,
    pub w: usize,
    pub c_out: usize,
    /// Kernel height and width.
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// Zero padding on both sides of the height and of the width.
    pub padding: [usize; 2],
}

impl ConvShape {
    fn check(&self) -> Result<(), ModelError> {
        let sizes = [
            self.c_in,
            self.h,
            self.w,
            self.c_out,
            self.kernel[0],
            self.kernel[1],
            self.stride[0],
            self.stride[1],
        ];
        let limit = 1usize << MAX_LOG_TABLE_SIZE;
        if sizes.iter().any(|&n| n == 0 || n > limit) || self.padding.iter().any(|&p| p > limit) {
            return err("a convolution's sizes must be at least 1 and not absurdly large");
        }
        if self.h + 2 * self.padding[0] < self.kernel[0]
            || self.w + 2 * self.padding[1] < self.kernel[1]
        {
            return err("the kernel is larger than the padded input");
        }
        Ok(())
    }

    /// The output's height and width.
    pub fn output_hw(&self) -> Result<[usize; 2], ModelError> {
        self.check()?;
        Ok([
            (self.h + 2 * self.padding[0] - self.kernel[0]) / self.stride[0] + 1,
            (self.w + 2 * self.padding[1] - self.kernel[1]) / self.stride[1] + 1,
        ])
    }

    /// The number of elements in one window: the columns of the weight matrix.
    pub fn groups(&self) -> usize {
        self.c_in * self.kernel[0] * self.kernel[1]
    }

    /// For each element `k` of a window and each output position `p`, at
    /// `k * positions + p`: the input element read, or -1 for padding.
    ///
    /// This is the definition of the convolution's wiring, computed from its
    /// shape alone. The exporter derives the same array a different way, by
    /// pushing element indices through tinygrad's movement operations, and
    /// loading a model requires the two to agree.
    pub fn unfold_index(&self) -> Result<Vec<i32>, ModelError> {
        let [oh, ow] = self.output_hw()?;
        let too_large = || ModelError("layer is too large".into());
        let limit = 1usize << MAX_LOG_TABLE_SIZE;
        let n_in = [self.c_in, self.h, self.w]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|&n| n <= limit))
            .ok_or_else(too_large)?;
        let len = [self.groups(), oh, ow]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|&n| n <= limit))
            .ok_or_else(too_large)?;
        debug_assert!(n_in <= limit);
        let mut index = Vec::with_capacity(len);
        for c in 0..self.c_in {
            for ky in 0..self.kernel[0] {
                for kx in 0..self.kernel[1] {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            // Where this kernel element lands in the input,
                            // before the padding is taken off.
                            let y = oy * self.stride[0] + ky;
                            let x = ox * self.stride[1] + kx;
                            let inside = y >= self.padding[0]
                                && y - self.padding[0] < self.h
                                && x >= self.padding[1]
                                && x - self.padding[1] < self.w;
                            index.push(if inside {
                                let (y, x) = (y - self.padding[0], x - self.padding[1]);
                                (c * self.h * self.w + y * self.w + x) as i32
                            } else {
                                -1
                            });
                        }
                    }
                }
            }
        }
        Ok(index)
    }
}

/// One linear layer or convolution, then a rescale by `shift`.
///
/// Both are a matrix product over an unfolded input. With `u[k][p]` the
/// input element that element `k` of a window reads at position `p` (zero
/// where it reads padding):
///
/// `acc[o * positions + p] = bias[o] + sum_k weight[o][k] * u[k][p]`
///
/// A dense layer has one position, and its unfold is the input itself.
///
/// A convolution with groups is the same with a weight matrix in blocks:
/// with `g` groups, the rows and the columns are each cut into `g` equal
/// runs, and row `o` has weights only in the columns of its own run. Only
/// those weights are held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearOp {
    pub name: String,
    pub input: String,
    pub output: String,
    /// Elements of the tensor read.
    pub n_in: usize,
    /// Elements of the tensor written: `c_out * positions`.
    pub n_out: usize,
    /// Rows of the weight matrix: outputs of a dense layer, output channels
    /// of a convolution.
    pub c_out: usize,
    /// Columns of the weight matrix: inputs of a dense layer, elements of a
    /// convolution's window.
    pub groups: usize,
    /// Output positions: 1 for a dense layer.
    pub positions: usize,
    /// A convolution's groups: how many blocks the weight matrix is in. 1
    /// for a dense layer and for a convolution without groups.
    pub conv_groups: usize,
    pub shift: u32,
    /// Row-major, `c_out` rows of `groups / conv_groups`: for each row, the
    /// weights of the columns of its own group. Each is within `weight_bits`.
    pub weight: Vec<i16>,
    /// The width of the weights: 8 for int8.
    pub weight_bits: u32,
    /// One per row of the weight matrix.
    pub bias: Vec<i32>,
    /// `unfold[k * positions + p]`: the input element read, or -1 for
    /// padding.
    pub unfold: Vec<i32>,
    /// The order of a dense layer's multiplies, for a table with a row per
    /// multiply. Empty for a convolution, which is never proved that way.
    pub wiring: MacWiring,
    /// A convolution's shape. None for a dense layer.
    pub conv: Option<ConvShape>,
    /// The activation table: entry `x + 128` is the output for input `x`.
    /// Empty for a wide output, which has none.
    pub table: Vec<i8>,
    pub bound: AccumulatorBound,
    /// The width of the tensor read, and of the tensor written: 8 for int8.
    pub input_bits: u32,
    pub bits: u32,
    /// How this layer's products are proved. `Rows` for a dense layer until
    /// changed; always `Check` for a convolution.
    pub matmul: Matmul,
    /// How a matmul check table lays this layer out.
    pub layout: CheckLayout,
    /// Whether the layer's accumulators are proved in order of position and
    /// then output, where every other layer's are in order of output and
    /// then position. True for the layer of an argmax alone: see
    /// [`ArgmaxOp`].
    pub by_position: bool,
}

pub const ACTIVATION_TABLE_SIZE: usize = 256;

/// The ReLU table.
pub fn relu_table() -> Vec<i8> {
    (-128i16..128).map(|x| x.max(0) as i8).collect()
}

/// The table of a layer with no activation.
pub fn identity_table() -> Vec<i8> {
    (-128i16..128).map(|x| x as i8).collect()
}

fn check_table(table: &[i8]) -> Result<(), ModelError> {
    if table.len() != ACTIVATION_TABLE_SIZE {
        return err(format!(
            "activation table has {} entries, expected {ACTIVATION_TABLE_SIZE}",
            table.len()
        ));
    }
    Ok(())
}

impl LinearOp {
    /// A dense layer of int8 weights.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        n_in: usize,
        n_out: usize,
        shift: u32,
        weight: Vec<i8>,
        bias: Vec<i32>,
        wiring: MacWiring,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        let weight = weight.into();
        Self::new_wide(
            name, input, output, n_in, n_out, shift, weight, bias, wiring, table,
        )
    }

    /// A dense layer whose weights are of a stated width.
    #[allow(clippy::too_many_arguments)]
    pub fn new_wide(
        name: &str,
        input: &str,
        output: &str,
        n_in: usize,
        n_out: usize,
        shift: u32,
        weight: Weights,
        bias: Vec<i32>,
        wiring: MacWiring,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        weight.check(name)?;
        let Weights {
            values: weight,
            bits: weight_bits,
        } = weight;
        if n_in == 0 || n_out == 0 {
            return err("a linear layer needs at least one input and one output");
        }
        let rows = n_in
            .checked_mul(n_out)
            .filter(|&rows| rows <= 1 << MAX_LOG_TABLE_SIZE)
            .ok_or_else(|| ModelError("layer is too large".into()))?;
        if weight.len() != rows {
            return err(format!(
                "weight has {} elements, expected {rows}",
                weight.len()
            ));
        }
        if bias.len() != n_out {
            return err(format!(
                "bias has {} elements, expected {n_out}",
                bias.len()
            ));
        }
        check_dense_wiring(&wiring, n_in, n_out)?;
        check_table(&table)?;
        let bound = accumulator_bound(&weight, &bias, n_in, shift)?;
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            n_in,
            n_out,
            c_out: n_out,
            groups: n_in,
            positions: 1,
            conv_groups: 1,
            shift,
            weight,
            weight_bits,
            bias,
            unfold: (0..n_in as i32).collect(),
            wiring,
            conv: None,
            table,
            bound,
            input_bits: INT8_BITS,
            bits: INT8_BITS,
            matmul: Matmul::Rows,
            layout: CheckLayout::for_layer(n_out, 1),
            by_position: false,
        })
    }

    /// A convolution. `weight` is row-major, `c_out` rows of
    /// `c_in * kernel height * kernel width`, the window's elements in
    /// (channel, row, column) order.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        name: &str,
        input: &str,
        output: &str,
        shape: ConvShape,
        shift: u32,
        weight: Vec<i8>,
        bias: Vec<i32>,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        Self::grouped_conv(name, input, output, shape, 1, shift, weight, bias, table)
    }

    /// A convolution with `conv_groups` groups. The input channels and the
    /// output channels are each cut into that many equal runs, and an output
    /// channel reads only the input channels of its own run. `weight` is
    /// row-major, `c_out` rows of
    /// `c_in / conv_groups * kernel height * kernel width`.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_conv(
        name: &str,
        input: &str,
        output: &str,
        shape: ConvShape,
        conv_groups: usize,
        shift: u32,
        weight: Vec<i8>,
        bias: Vec<i32>,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        let weight = weight.into();
        Self::grouped_conv_wide(
            name,
            input,
            output,
            shape,
            conv_groups,
            shift,
            weight,
            bias,
            table,
        )
    }

    /// A convolution with `conv_groups` groups whose weights are of a
    /// stated width: [`LinearOp::grouped_conv`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_conv_wide(
        name: &str,
        input: &str,
        output: &str,
        shape: ConvShape,
        conv_groups: usize,
        shift: u32,
        weight: Weights,
        bias: Vec<i32>,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        let mut conv = Self::conv_layer(name, input, output, shape, conv_groups, weight, bias)?;
        check_table(&table)?;
        // Padding only removes terms, so the bound over a whole window holds
        // at the borders too. An output's window is its own group's.
        conv.bound = accumulator_bound(&conv.weight, &conv.bias, conv.window(), shift)?;
        (conv.shift, conv.table) = (shift, table);
        Ok(conv)
    }

    /// A convolution's weights and wiring, with no rescale: its shift is 0,
    /// it has no table, and its bound is empty. What makes it a layer, or
    /// the layer of an argmax, is added by whoever calls this.
    fn conv_layer(
        name: &str,
        input: &str,
        output: &str,
        shape: ConvShape,
        conv_groups: usize,
        weight: Weights,
        bias: Vec<i32>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        weight.check(name)?;
        let Weights {
            values: weight,
            bits: weight_bits,
        } = weight;
        let [oh, ow] = shape.output_hw()?;
        if conv_groups == 0
            || !shape.c_in.is_multiple_of(conv_groups)
            || !shape.c_out.is_multiple_of(conv_groups)
        {
            return err(format!(
                "{name}: a convolution's groups must divide its {} input channels and its {} \
                 output channels, and {conv_groups} does not",
                shape.c_in, shape.c_out
            ));
        }
        let unfold = shape.unfold_index()?;
        let (groups, positions) = (shape.groups(), oh * ow);
        // The columns of one group's block of the weight matrix.
        let window = groups / conv_groups;
        let too_large = || ModelError("layer is too large".into());
        let n_out = shape
            .c_out
            .checked_mul(positions)
            .filter(|&n| n <= 1 << MAX_LOG_TABLE_SIZE)
            .ok_or_else(too_large)?;
        let weights = shape
            .c_out
            .checked_mul(window)
            .filter(|&n| n <= 1 << MAX_LOG_TABLE_SIZE)
            .ok_or_else(too_large)?;
        if weight.len() != weights {
            return err(format!(
                "weight has {} elements, expected {weights}",
                weight.len()
            ));
        }
        if bias.len() != shape.c_out {
            return err(format!(
                "bias has {} elements, expected {}",
                bias.len(),
                shape.c_out
            ));
        }
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            n_in: shape.c_in * shape.h * shape.w,
            n_out,
            c_out: shape.c_out,
            groups,
            positions,
            conv_groups,
            shift: 0,
            weight,
            weight_bits,
            bias,
            unfold,
            wiring: MacWiring::default(),
            conv: Some(shape),
            table: Vec::new(),
            bound: AccumulatorBound {
                abs_acc: 0,
                abs_shifted: 0,
                abs_q: 0,
                q_bits: 0,
            },
            input_bits: INT8_BITS,
            bits: INT8_BITS,
            matmul: Matmul::Check,
            layout: CheckLayout::for_layer(shape.c_out / conv_groups, positions),
            by_position: false,
        })
    }

    /// Columns of one group's block of the weight matrix: the elements of
    /// the window an output reads.
    pub fn window(&self) -> usize {
        self.groups / self.conv_groups
    }

    /// Rows of one group's block of the weight matrix.
    pub fn group_outputs(&self) -> usize {
        self.c_out / self.conv_groups
    }

    /// The group that column `k` of the weight matrix is in.
    pub fn group_of_column(&self, k: usize) -> usize {
        k / self.window()
    }

    /// The weight in column `k` of the weight matrix and row `o` of that
    /// column's own group: every weight the column has.
    pub fn group_weight(&self, k: usize, o: usize) -> i16 {
        let (window, group) = (self.window(), self.group_of_column(k));
        self.weight[(group * self.group_outputs() + o) * window + (k - group * window)]
    }

    /// The weight in row `o`, column `k` of the whole weight matrix, which
    /// is zero outside the row's own group.
    pub fn weight_at(&self, o: usize, k: usize) -> i16 {
        let group = self.group_of_column(k);
        match o / self.group_outputs() == group {
            true => self.weight[o * self.window() + (k - group * self.window())],
            false => 0,
        }
    }

    /// The weights with their width, as a layer is made of them.
    pub fn weights(&self) -> Weights {
        Weights::wide(self.weight.clone(), self.weight_bits)
    }

    /// The bias of output element `j`.
    pub fn bias_of(&self, j: usize) -> i32 {
        self.bias[j / self.positions]
    }

    /// The input element that window element `k` reads at position `p`, if
    /// it is not padding.
    pub fn read_at(&self, k: usize, p: usize) -> Option<usize> {
        usize::try_from(self.unfold[k * self.positions + p]).ok()
    }

    /// Every accumulator, as the quantization spec defines it.
    pub fn accumulate<T: Copy + Into<i64>>(&self, x: &[T]) -> Vec<i64> {
        assert_eq!(x.len(), self.n_in);
        let mut acc: Vec<i64> = (0..self.n_out).map(|j| self.bias_of(j) as i64).collect();
        let (window, outputs) = (self.window(), self.group_outputs());
        for o in 0..self.c_out {
            // The columns of the row's own group.
            let first = o / outputs * window;
            for k in first..first + window {
                let w = self.weight[o * window + (k - first)] as i64;
                for p in 0..self.positions {
                    if let Some(i) = self.read_at(k, p) {
                        acc[o * self.positions + p] += w * x[i].into();
                    }
                }
            }
        }
        acc
    }

    /// The activation's output for a saturated value, for an int8 output.
    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }

    /// The same layer reading a tensor of `input_bits` bits and writing one
    /// of `bits`. Its bound is taken again for the input's width, and a wide
    /// output has no activation, so its table goes.
    pub fn with_widths(mut self, input_bits: u32, bits: u32) -> Result<Self, ModelError> {
        check_bits(&self.name, input_bits)?;
        check_bits(&self.name, bits)?;
        let window = self.window();
        self.bound =
            accumulator_bound_of(&self.weight, &self.bias, window, self.shift, input_bits)?;
        (self.input_bits, self.bits) = (input_bits, bits);
        if bits > INT8_BITS {
            self.table = Vec::new();
        }
        Ok(self)
    }

    /// What the layer's saturated values go through.
    pub fn activation(&self) -> Activation<'_> {
        match self.bits {
            INT8_BITS => Activation::Table(&self.table),
            bits => Activation::Wide(bits),
        }
    }

    /// A dense layer with the standard wiring. Convenient for tests.
    pub fn dense(
        name: &str,
        n_in: usize,
        n_out: usize,
        shift: u32,
        weight: Vec<i8>,
        bias: Vec<i32>,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        Self::new(
            name,
            "x",
            "y",
            n_in,
            n_out,
            shift,
            weight,
            bias,
            MacWiring::dense(n_in, n_out),
            table,
        )
    }
}

/// A model's last operation, where its output is a choice: a dense layer at
/// each position of a (channels, height, width) tensor, and for each position
/// the index of the largest of its accumulators, the lowest among equals.
///
/// `acc[o * positions + p] = bias[o] + sum_c weight[o][c] * x[c * positions + p]`
/// `y[p] = min { o : acc[o][p] >= acc[o'][p] for every o' }`
///
/// The accumulators are compared as they are: there is no rescale, no
/// saturation and no activation. What is written is ids, from 0 to
/// `choices - 1`, one for each position, which nothing in the model reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgmaxOp {
    /// The dense layer: a convolution of one by one. It is never rescaled,
    /// so its `shift` is 0, its `table` is empty and of its `bound` only
    /// `abs_acc` is filled. Its accumulators are proved in order of position
    /// and then output (`by_position`), which is the order of the argmax
    /// table's rows.
    pub layer: LinearOp,
    /// The width a row's difference from its position's largest is checked
    /// to: the bits of twice the bound on an accumulator.
    pub d_bits: u32,
}

impl ArgmaxOp {
    /// `weight` is row-major, `choices` rows of `channels`. The tensor read
    /// is (channels, height, width), of `input_bits` bits.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        [channels, h, w]: [usize; 3],
        choices: usize,
        weight: Weights,
        bias: Vec<i32>,
        input_bits: u32,
    ) -> Result<Self, ModelError> {
        check_bits(name, input_bits)?;
        if choices < 2 {
            return err(format!(
                "{name}: an argmax chooses among two outputs or more"
            ));
        }
        let shape = ConvShape {
            c_in: channels,
            h,
            w,
            c_out: choices,
            kernel: [1, 1],
            stride: [1, 1],
            padding: [0, 0],
        };
        let mut layer = LinearOp::conv_layer(name, input, output, shape, 1, weight, bias)?;
        // The bound every accumulator has, with no rescale's rounding to
        // leave room for: |acc| stays below 2^29. Two accumulators then
        // differ by less than 2^30, and their difference is the same number
        // in the 31-bit field as over the integers.
        let abs_acc = layer
            .weight
            .chunks_exact(channels)
            .zip(&layer.bias)
            .map(|(row, &b)| {
                let sum_abs_w: u64 = row.iter().map(|&w| w.unsigned_abs() as u64).sum();
                (sum_abs_w << (input_bits - 1)) + b.unsigned_abs() as u64
            })
            .max()
            .unwrap_or(0);
        if abs_acc >= 1 << (MAX_RESCALE_BITS - 1) {
            return err(format!(
                "{name}: an argmax cannot be proved: |acc| can reach {abs_acc}, and it must stay \
                 below 2^{}",
                MAX_RESCALE_BITS - 1
            ));
        }
        layer.bound.abs_acc = abs_acc;
        layer.input_bits = input_bits;
        layer.by_position = true;
        let d_bits = (u64::BITS - (2 * abs_acc).leading_zeros()).max(1);
        Ok(Self { layer, d_bits })
    }

    /// How many it chooses among at each position.
    pub fn choices(&self) -> usize {
        self.layer.c_out
    }

    pub fn positions(&self) -> usize {
        self.layer.positions
    }

    /// Every accumulator, at `o * positions + p`, as the quantization spec
    /// defines it.
    pub fn accumulate<T: Copy + Into<i64>>(&self, x: &[T]) -> Vec<i64> {
        self.layer.accumulate(x)
    }

    /// For each position, the lowest index among its largest accumulators.
    pub fn choose(&self, acc: &[i64]) -> Vec<i64> {
        let (choices, positions) = (self.choices(), self.positions());
        assert_eq!(acc.len(), choices * positions);
        (0..positions)
            .map(|p| {
                let at = |o: usize| acc[o * positions + p];
                let largest = (0..choices).map(at).max().expect("two outputs or more");
                (0..choices)
                    .find(|&o| at(o) == largest)
                    .expect("the largest is one of them") as i64
            })
            .collect()
    }
}

/// An elementwise add of two tensors of the same length, then a table
/// activation.
///
/// With no shifts: `y[i] = table[saturate(a[i] + b[i])]`, for two tensors
/// at one scale.
///
/// With shifts, for tensors at different scales or an output at another:
/// `acc[i] = a[i] * 2^shift_a + b[i] * 2^shift_b`, which is rescaled by
/// `shift`, saturated and passed through the table as a layer's
/// accumulator is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddOp {
    pub name: String,
    pub a: String,
    pub b: String,
    pub output: String,
    /// Elements of each tensor.
    pub n: usize,
    /// How far each input is shifted left before the two are added.
    pub input_shifts: [u32; 2],
    /// The rescale shift. 0 when there is no rescale, which is only when
    /// both input shifts are 0 too.
    pub shift: u32,
    /// The bounds of the rescale. None when there is none.
    pub bound: Option<AccumulatorBound>,
    /// The activation table: entry `x + 128` is the output for input `x`.
    /// Empty for a wide output, which has none.
    pub table: Vec<i8>,
    /// The widths of the two tensors read, and of the tensor written.
    pub input_bits: [u32; 2],
    pub bits: u32,
}

impl AddOp {
    /// An add of two tensors at one scale, with no rescale.
    pub fn new(
        name: &str,
        a: &str,
        b: &str,
        output: &str,
        n: usize,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        Self::scaled(name, a, b, output, n, [0, 0], 0, table)
    }

    /// An add with shifts. All three zero is the add with no rescale;
    /// otherwise `shift` must be at least 1.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled(
        name: &str,
        a: &str,
        b: &str,
        output: &str,
        n: usize,
        input_shifts: [u32; 2],
        shift: u32,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [
            ("operation", name),
            ("tensor", a),
            ("tensor", b),
            ("tensor", output),
        ] {
            check_name(what, text)?;
        }
        if n == 0 || n > 1 << MAX_LOG_TABLE_SIZE {
            return err("an add needs at least one element and not absurdly many");
        }
        check_table(&table)?;
        let bound = if input_shifts == [0, 0] && shift == 0 {
            None
        } else {
            if input_shifts.iter().any(|&s| s > MAX_INPUT_SHIFT) {
                return err(format!(
                    "{name}: an add's input shifts are at most {MAX_INPUT_SHIFT}"
                ));
            }
            if shift == 0 {
                return err(format!(
                    "{name}: an add that shifts an input must rescale by a shift of at least 1"
                ));
            }
            // Each input is an int8, at most 128 in size.
            let abs_acc = 128 * ((1u64 << input_shifts[0]) + (1u64 << input_shifts[1]));
            Some(rescale_bound(abs_acc, shift)?)
        };
        Ok(Self {
            name: name.into(),
            a: a.into(),
            b: b.into(),
            output: output.into(),
            n,
            input_shifts,
            shift,
            bound,
            table,
            input_bits: [INT8_BITS; 2],
            bits: INT8_BITS,
        })
    }

    /// The same add reading tensors of `input_bits` bits and writing one of
    /// `bits`. Its bound is taken again for the inputs' widths, and a wide
    /// output has no activation, so its table goes.
    pub fn with_widths(mut self, input_bits: [u32; 2], bits: u32) -> Result<Self, ModelError> {
        for b in input_bits.into_iter().chain([bits]) {
            check_bits(&self.name, b)?;
        }
        if let Some(bound) = &mut self.bound {
            let mut abs_acc = 0u64;
            for (b, s) in input_bits.into_iter().zip(self.input_shifts) {
                if b + s > MAX_SHIFTED_BITS {
                    return err(format!(
                        "{}: an add shifts an input of {b} bits by at most {}",
                        self.name,
                        MAX_SHIFTED_BITS - b
                    ));
                }
                abs_acc += 1u64 << (b - 1 + s);
            }
            *bound = rescale_bound(abs_acc, self.shift)?;
        }
        (self.input_bits, self.bits) = (input_bits, bits);
        if bits > INT8_BITS {
            self.table = Vec::new();
        }
        Ok(self)
    }

    /// What the add's saturated values go through.
    pub fn activation(&self) -> Activation<'_> {
        match self.bits {
            INT8_BITS => Activation::Table(&self.table),
            bits => Activation::Wide(bits),
        }
    }

    /// The width a plain add's saturation distance is checked to: that of
    /// its wider input. A sum of a and b is past a bound of the output by
    /// less than 2^(that width).
    pub fn distance_bits(&self) -> u32 {
        self.input_bits[0].max(self.input_bits[1])
    }

    /// Whether the add shifts and rescales.
    pub fn is_scaled(&self) -> bool {
        self.bound.is_some()
    }

    /// The value before any rescale: the sum of the two shifted inputs.
    pub fn sum<T: Into<i64>>(&self, a: T, b: T) -> i64 {
        (a.into() << self.input_shifts[0]) + (b.into() << self.input_shifts[1])
    }

    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }
}

/// The product of two tensors of the same length, element by element:
/// `acc[i] = a[i] * b[i]`, which is rescaled by `shift`, saturated and passed
/// through the table as a layer's accumulator is. A gated feed-forward
/// layer's gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductOp {
    pub name: String,
    pub a: String,
    pub b: String,
    pub output: String,
    /// Elements of each tensor.
    pub n: usize,
    /// The rescale shift, at least 1.
    pub shift: u32,
    pub bound: AccumulatorBound,
    /// The activation table: entry `x + 128` is the output for input `x`.
    /// Empty for a wide output, which has none.
    pub table: Vec<i8>,
    /// The width of the tensor written. Both tensors read are int8.
    pub bits: u32,
}

impl ProductOp {
    pub fn new(
        name: &str,
        a: &str,
        b: &str,
        output: &str,
        n: usize,
        shift: u32,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [
            ("operation", name),
            ("tensor", a),
            ("tensor", b),
            ("tensor", output),
        ] {
            check_name(what, text)?;
        }
        if n == 0 || n > 1 << MAX_LOG_TABLE_SIZE {
            return err("a product needs at least one element and not absurdly many");
        }
        check_table(&table)?;
        if shift == 0 {
            return err(format!(
                "{name}: a product must rescale by a shift of at least 1"
            ));
        }
        // Neither side is fixed by the model, so both are taken at their
        // largest: two int8 values of -128.
        let bound = rescale_bound(128 * 128, shift)?;
        Ok(Self {
            name: name.into(),
            a: a.into(),
            b: b.into(),
            output: output.into(),
            n,
            shift,
            bound,
            table,
            bits: INT8_BITS,
        })
    }

    /// The same product writing a tensor of `bits` bits. A wide output has
    /// no activation, so its table goes.
    pub fn with_bits(mut self, bits: u32) -> Result<Self, ModelError> {
        check_bits(&self.name, bits)?;
        self.bits = bits;
        if bits > INT8_BITS {
            self.table = Vec::new();
        }
        Ok(self)
    }

    /// What the product's saturated values go through.
    pub fn activation(&self) -> Activation<'_> {
        match self.bits {
            INT8_BITS => Activation::Table(&self.table),
            bits => Activation::Wide(bits),
        }
    }

    /// The value before the rescale.
    pub fn product(a: i8, b: i8) -> i64 {
        a as i64 * b as i64
    }

    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }
}

/// The largest size of a rotary's integers: 15 bits and a sign.
pub const ROTARY_MAX: i32 = (1 << 15) - 1;

/// Rotary position encoding: each channel paired with another and turned by
/// an angle for each position.
///
/// ```text
/// acc[c, p] = cos[c, p] * x[c, p] + sin[c, p] * x[partner(c), p]
/// ```
///
/// rescaled by `shift`, saturated and passed through the table as a layer's
/// accumulator is. Channels are paired in runs of `2 * half`: channel `i` of
/// a run with channel `i + half`. `cos` and `sin` are part of the model, as
/// weights are, one for each element, at most [`ROTARY_MAX`] in size. For a
/// rotation the first of a pair has the sine's negative; nothing here
/// requires them to be a rotation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RotaryOp {
    pub name: String,
    pub input: String,
    pub output: String,
    pub channels: usize,
    pub positions: usize,
    pub half: usize,
    pub shift: u32,
    pub cos: Vec<i32>,
    pub sin: Vec<i32>,
    pub bound: AccumulatorBound,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
}

impl RotaryOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        [channels, positions]: [usize; 2],
        half: usize,
        shift: u32,
        [cos, sin]: [Vec<i32>; 2],
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        let n = channels
            .checked_mul(positions)
            .filter(|&n| n > 0 && n <= 1 << MAX_LOG_TABLE_SIZE)
            .ok_or_else(|| {
                ModelError(format!(
                    "{name}: a rotary needs at least one element and not absurdly many"
                ))
            })?;
        if half == 0 || !channels.is_multiple_of(2 * half) {
            return err(format!(
                "{name}: a rotary pairs runs of {} channels, and has {channels}",
                2 * half
            ));
        }
        if cos.len() != n || sin.len() != n {
            return err(format!(
                "{name}: a rotary has a cos and a sin for each of its {n} elements"
            ));
        }
        if cos
            .iter()
            .chain(&sin)
            .any(|v| v.unsigned_abs() > ROTARY_MAX as u32)
        {
            return err(format!(
                "{name}: a rotary's integers are at most {ROTARY_MAX} in size"
            ));
        }
        check_table(&table)?;
        if shift == 0 {
            return err(format!(
                "{name}: a rotary must rescale by a shift of at least 1"
            ));
        }
        // Each input is an int8, at most 128 in size.
        let largest = cos
            .iter()
            .zip(&sin)
            .map(|(c, s)| c.unsigned_abs() as u64 + s.unsigned_abs() as u64)
            .max()
            .unwrap_or(0);
        let bound = rescale_bound(128 * largest, shift)?;
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            channels,
            positions,
            half,
            shift,
            cos,
            sin,
            bound,
            table,
        })
    }

    pub fn n(&self) -> usize {
        self.channels * self.positions
    }

    /// The channel `channel` is paired with.
    pub fn partner_channel(&self, channel: usize) -> usize {
        match channel % (2 * self.half) < self.half {
            true => channel + self.half,
            false => channel - self.half,
        }
    }

    /// The element element `at` is paired with: the same position of the
    /// partner channel.
    pub fn partner(&self, at: usize) -> usize {
        let (channel, position) = (at / self.positions, at % self.positions);
        self.partner_channel(channel) * self.positions + position
    }

    /// The accumulators, before the rescale.
    pub fn accumulate(&self, x: &[i8]) -> Vec<i64> {
        assert_eq!(x.len(), self.n());
        (0..self.n())
            .map(|at| {
                self.cos[at] as i64 * x[at] as i64
                    + self.sin[at] as i64 * x[self.partner(at)] as i64
            })
            .collect()
    }

    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }
}

/// An embedding: the rows of a table, named by token ids.
///
/// ```text
/// y[c, t] = rows[ids[t], c]
/// ```
///
/// for ids of `tokens` elements and an output of (channels, 1, tokens). It
/// computes nothing, as a constant does: its table is part of the model. It
/// reads the model's input, which is then token ids, each below `vocab`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingOp {
    pub name: String,
    pub input: String,
    pub output: String,
    pub vocab: usize,
    pub channels: usize,
    pub tokens: usize,
    /// int8, vocabulary by channels, row by row.
    pub rows: Vec<i8>,
    /// The padding token, in a padded model: the text is the ids before the
    /// first one, and every id from there on is one. None in another.
    pub pad: Option<usize>,
}

impl EmbeddingOp {
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        [vocab, channels]: [usize; 2],
        tokens: usize,
        rows: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        let limit = 1usize << MAX_LOG_TABLE_SIZE;
        let entries = vocab.checked_mul(channels).filter(|&n| n > 0 && n <= limit);
        if entries.is_none() || rows.len() != vocab * channels {
            return err(format!(
                "{name}: an embedding has 1 to {limit} entries, vocabulary by channels, and \
                 {} for its {vocab} by {channels}",
                rows.len()
            ));
        }
        // A key is `channel * vocab + id`, below 2^26: far below the field.
        let outputs = channels
            .checked_mul(tokens)
            .filter(|&n| n > 0 && n <= limit);
        if outputs.is_none() {
            return err(format!(
                "{name}: an embedding reads at least one token and writes not absurdly many \
                 elements"
            ));
        }
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            vocab,
            channels,
            tokens,
            rows,
            pad: None,
        })
    }

    /// The same embedding in a padded model, whose padding token is `pad`.
    pub fn with_pad(mut self, pad: usize) -> Result<Self, ModelError> {
        if pad >= self.vocab {
            return err(format!(
                "{}: the padding token {pad} is not in the vocabulary of {}",
                self.name, self.vocab
            ));
        }
        self.pad = Some(pad);
        Ok(self)
    }

    pub fn n_out(&self) -> usize {
        self.channels * self.tokens
    }

    /// The key of entry (`id`, `channel`) in the embedding's table of entries:
    /// a channel's entries are consecutive, so a key is a channel's base plus
    /// the id.
    pub fn key(&self, id: usize, channel: usize) -> usize {
        channel * self.vocab + id
    }

    /// The value of the entry with key `key`.
    pub fn entry(&self, key: usize) -> i8 {
        let (channel, id) = (key / self.vocab, key % self.vocab);
        self.rows[id * self.channels + channel]
    }

    /// The rows the ids name. Each id must be below the vocabulary's size.
    pub fn gather(&self, ids: &[i64]) -> Vec<i64> {
        assert_eq!(ids.len(), self.tokens);
        (0..self.n_out())
            .map(|at| {
                let (channel, token) = (at / self.tokens, at % self.tokens);
                let id = usize::try_from(ids[token]).expect("an id is not negative");
                self.rows[id * self.channels + channel] as i64
            })
            .collect()
    }
}

/// A max pooling over a (channels, height, width) tensor, then a table
/// activation: `y[c][p] = table[max of the window of channel c at p]`.
///
/// A window element that falls on padding does not count. Padding is
/// smaller than the kernel, so every window has an element that does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaxPoolOp {
    pub name: String,
    pub input: String,
    pub output: String,
    /// The pooling's shape. `c_out` is `c_in`: a channel is pooled on its
    /// own.
    pub shape: ConvShape,
    pub n_in: usize,
    pub n_out: usize,
    /// Output positions of one channel.
    pub positions: usize,
    /// Elements of one window: kernel height times kernel width.
    pub window: usize,
    /// [`ConvShape::unfold_index`] of the shape: for channel `c`, window
    /// element `t` and position `p`, at `(c * window + t) * positions + p`,
    /// the input element read, or -1 for padding.
    pub unfold: Vec<i32>,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
}

impl MaxPoolOp {
    /// `shape.c_out` is ignored and set to `shape.c_in`.
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        shape: ConvShape,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        let shape = ConvShape {
            c_out: shape.c_in,
            ..shape
        };
        let [oh, ow] = shape.output_hw()?;
        // With padding as large as the kernel a window could lie wholly on
        // padding, and its maximum would be over nothing.
        if shape.padding[0] >= shape.kernel[0] || shape.padding[1] >= shape.kernel[1] {
            return err(format!(
                "{name}: a max pooling's padding must be smaller than its kernel"
            ));
        }
        let window = shape.kernel[0] * shape.kernel[1];
        if window > MAX_POOL_WINDOW {
            return err(format!(
                "{name}: a max pooling's window has at most {MAX_POOL_WINDOW} elements"
            ));
        }
        check_table(&table)?;
        let unfold = shape.unfold_index()?;
        let positions = oh * ow;
        let op = Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            shape,
            n_in: shape.c_in * shape.h * shape.w,
            n_out: shape.c_in * positions,
            positions,
            window,
            unfold,
            table,
        };
        debug_assert!((0..op.n_out).all(|j| (0..window).any(|t| op.read_at(j, t).is_some())));
        Ok(op)
    }

    /// The input element that element `t` of output element `j`'s window
    /// reads, or None where it falls on padding.
    pub fn read_at(&self, j: usize, t: usize) -> Option<usize> {
        let (c, p) = (j / self.positions, j % self.positions);
        usize::try_from(self.unfold[(c * self.window + t) * self.positions + p]).ok()
    }

    /// For each output element: the largest element of its window, and the
    /// first window element that holds it.
    pub fn pool(&self, x: &[i8]) -> (Vec<i64>, Vec<i64>) {
        assert_eq!(x.len(), self.n_in);
        (0..self.n_out)
            .map(|j| {
                let mut best: Option<(i8, usize)> = None;
                for t in 0..self.window {
                    if let Some(input) = self.read_at(j, t) {
                        if best.is_none_or(|(max, _)| x[input] > max) {
                            best = Some((x[input], t));
                        }
                    }
                }
                let (max, arg) = best.expect("a window has an element off the padding");
                (max as i64, arg as i64)
            })
            .unzip()
    }

    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }
}

/// The dot product, over the channels, of every position of one computed
/// tensor with every position of another, then a rescale by `shift` and a
/// table activation. In a transformer these are the attention scores.
///
/// Both tensors have the same number of channels, and each channel's
/// positions are consecutive elements. With `groups` groups, which in a
/// transformer are the attention heads, the channels are cut into that many
/// equal runs, and each has a block of scores of its own:
///
/// `acc[(g * a_positions + i) * b_positions + j] =
///     sum over the channels k of group g of a[k][i] * b[k][j]`
///
/// This is the matrix product a [`LinearOp`] computes, with `a` in the place
/// of the weights and no bias. The two may be the same tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DotOp {
    pub name: String,
    pub a: String,
    pub b: String,
    pub output: String,
    /// Channels of each tensor read.
    pub channels: usize,
    /// How many runs the channels are cut into.
    pub groups: usize,
    /// Positions of each channel of `a` and of `b`.
    pub a_positions: usize,
    pub b_positions: usize,
    /// Elements written: `groups * a_positions * b_positions`.
    pub n_out: usize,
    pub shift: u32,
    pub bound: AccumulatorBound,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
    /// How many elements of `a` and of `b` one row of a dot check table
    /// holds.
    pub layout: DotLayout,
}

/// How a dot check table lays an operation out: how many elements of each
/// tensor one row holds. Like [`CheckLayout`], a choice of the proof system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotLayout {
    pub a_cols: usize,
    pub b_cols: usize,
}

impl DotLayout {
    /// The most elements of either tensor a row holds.
    ///
    /// Each element is a cell and a lookup wherever it sits, so this moves
    /// cells between width and height. Measured at milestone 18 at the shape
    /// of DeiT-Tiny's attention scores, proving takes the same time with 4,
    /// 8, 16 and 32, and the proof is smallest with 4. The table is far
    /// shorter than the scores' rescale table even so.
    pub const MAX_COLS: usize = 4;

    /// The layout used unless another is asked for: as few rows to a channel
    /// as the longer side needs, and no more columns than that takes.
    pub fn for_positions(a_positions: usize, b_positions: usize) -> Self {
        let rows = a_positions.max(b_positions).div_ceil(Self::MAX_COLS);
        Self {
            a_cols: a_positions.div_ceil(rows),
            b_cols: b_positions.div_ceil(rows),
        }
    }
}

impl DotOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        a: &str,
        b: &str,
        output: &str,
        channels: usize,
        groups: usize,
        [a_positions, b_positions]: [usize; 2],
        shift: u32,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [
            ("operation", name),
            ("tensor", a),
            ("tensor", b),
            ("tensor", output),
        ] {
            check_name(what, text)?;
        }
        if groups == 0 || channels == 0 || !channels.is_multiple_of(groups) {
            return err(format!(
                "{name}: a channel dot's groups must divide its {channels} channels, and {groups} \
                 does not"
            ));
        }
        if a_positions == 0 || b_positions == 0 {
            return err(format!(
                "{name}: a channel dot's tensors must have at least one position"
            ));
        }
        let limit = 1usize << MAX_LOG_TABLE_SIZE;
        let elements = |sizes: &[usize]| {
            sizes
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|&n| n <= limit))
                .ok_or_else(|| ModelError("layer is too large".into()))
        };
        elements(&[channels, a_positions])?;
        elements(&[channels, b_positions])?;
        let n_out = elements(&[groups, a_positions, b_positions])?;
        check_table(&table)?;
        Ok(Self {
            name: name.into(),
            a: a.into(),
            b: b.into(),
            output: output.into(),
            channels,
            groups,
            a_positions,
            b_positions,
            n_out,
            shift,
            bound: dot_bound(channels / groups, shift)?,
            table,
            layout: DotLayout::for_positions(a_positions, b_positions),
        })
    }

    /// Channels of one group: the terms of one output element's sum.
    pub fn group_channels(&self) -> usize {
        self.channels / self.groups
    }

    /// Every accumulator, as the quantization spec defines it.
    pub fn accumulate(&self, a: &[i8], b: &[i8]) -> Vec<i64> {
        let (pa, pb, terms) = (self.a_positions, self.b_positions, self.group_channels());
        assert_eq!(a.len(), self.channels * pa);
        assert_eq!(b.len(), self.channels * pb);
        let mut acc = Vec::with_capacity(self.n_out);
        for group in 0..self.groups {
            for i in 0..pa {
                for j in 0..pb {
                    let channels = group * terms..(group + 1) * terms;
                    acc.push(
                        channels
                            .map(|k| a[k * pa + i] as i64 * b[k * pb + j] as i64)
                            .sum(),
                    );
                }
            }
        }
        acc
    }

    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
    }
}

/// Softmax and the product after it, as one operation: an average of values,
/// weighted by the exponentials of scores.
///
/// It reads a tensor of scores, `groups` blocks of `queries` rows of `keys`
/// scores each, and a tensor of values with `channels` channels of `keys`
/// positions. The channels are cut into `groups` equal runs, and the values
/// of a run are weighted by the scores of the block with its number. For
/// channel `k` of group `g` and row `i`:
///
/// ```text
/// max   = the largest score of row i of block g
/// w_j   = weights[max - score_j]
/// total = sum_j w_j
/// acc   = sum_j w_j * value[k][j]
/// y     = table[floor((2 * acc + total) / (2 * total))]
/// ```
///
/// The quotient is the average rounded to nearest, halves up. An average of
/// int8 values is an int8, so nothing is saturated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoftmaxOp {
    pub name: String,
    pub scores: String,
    pub values: String,
    pub output: String,
    /// Channels of the values and of the output.
    pub channels: usize,
    pub groups: usize,
    /// Rows of a block of scores: positions of the output.
    pub queries: usize,
    /// Scores in a row: positions of the values.
    pub keys: usize,
    /// The weight of a score by its distance below the row's largest: 256
    /// entries, the first at least 1.
    pub weights: Vec<u8>,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
    /// How the weighted sums are laid out in a dot check table, whose first
    /// side is the values and whose second the weights.
    pub layout: DotLayout,
    /// Scores held by one row of a softmax table.
    pub score_cols: usize,
    /// Which keys each query takes, queries by keys, 1 for a key it takes.
    /// None for a softmax over every key. Every query takes at least one.
    /// It is the same for every group.
    pub mask: Option<Vec<u8>>,
    /// Whether it is padded: it then also leaves out the keys at or after the
    /// text's length, but each query's own. See [`SoftmaxOp::takes`].
    pub padded: bool,
}

/// Entries of a softmax's weight table: one for each distance between two
/// int8 scores.
pub const SOFTMAX_WEIGHTS: usize = 256;

/// The most scores in a row of a softmax.
///
/// The division is proved by `2 * acc + total = y * 2 * total + r`. With
/// weights up to 255 and values up to 128 in size the left side is at most
/// 65,535 for each score and the right 65,280, plus a remainder of at most
/// three bytes. With this many scores the two together stay below the field's
/// modulus, so the equation cannot hold in the field without holding over the
/// integers. The weighted sum itself is below 2^28.
pub const MAX_SOFTMAX_KEYS: usize = 1 << 13;

/// Byte limbs of a softmax's remainder, for rows of `keys` scores. The
/// remainder is below twice the total, which is at most 510 for each score.
pub const fn softmax_limbs(keys: usize) -> u32 {
    if 2 * 255 * keys <= 1 << 16 {
        2
    } else {
        3
    }
}

impl SoftmaxOp {
    /// Scores held by one row of a softmax table, where a row of scores has
    /// as many.
    pub const SCORE_COLS: usize = 4;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        [scores, values]: [&str; 2],
        output: &str,
        channels: usize,
        groups: usize,
        [queries, keys]: [usize; 2],
        weights: Vec<u8>,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [
            ("operation", name),
            ("tensor", scores),
            ("tensor", values),
            ("tensor", output),
        ] {
            check_name(what, text)?;
        }
        if groups == 0 || channels == 0 || !channels.is_multiple_of(groups) {
            return err(format!(
                "{name}: a softmax's groups must divide its values' {channels} channels, and \
                 {groups} does not"
            ));
        }
        if queries == 0 || keys == 0 || keys > MAX_SOFTMAX_KEYS {
            return err(format!(
                "{name}: a softmax has at least one row, of 1 to {MAX_SOFTMAX_KEYS} scores"
            ));
        }
        let limit = 1usize << MAX_LOG_TABLE_SIZE;
        for sizes in [
            [groups, queries, keys],
            [channels, keys, 1],
            [channels, queries, 1],
        ] {
            sizes
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|&n| n <= limit))
                .ok_or_else(|| ModelError("layer is too large".into()))?;
        }
        if weights.len() != SOFTMAX_WEIGHTS {
            return err(format!(
                "{name}: a softmax has {SOFTMAX_WEIGHTS} weights, not {}",
                weights.len()
            ));
        }
        // The largest score of a row has the first weight, so the total is
        // never zero.
        if weights[0] == 0 {
            return err(format!(
                "{name}: the weight of a row's largest score must be at least 1"
            ));
        }
        check_table(&table)?;
        Ok(Self {
            name: name.into(),
            scores: scores.into(),
            values: values.into(),
            output: output.into(),
            channels,
            groups,
            queries,
            keys,
            weights,
            table,
            layout: DotLayout::for_positions(channels / groups, queries),
            score_cols: keys.min(Self::SCORE_COLS),
            mask: None,
            padded: false,
        })
    }

    /// The same softmax, padded. Its queries are its keys, the positions of
    /// a text, and its mask, if it has one, keeps each query's own key.
    pub fn with_padding(mut self) -> Result<Self, ModelError> {
        let name = &self.name;
        if self.queries != self.keys {
            return err(format!(
                "{name}: a padded softmax has a query for each key, not {} for {}",
                self.queries, self.keys
            ));
        }
        if let Some(query) = (0..self.queries).find(|&q| !self.keeps(q, q)) {
            return err(format!(
                "{name}: a padded softmax's mask keeps each query's own key, and not query \
                 {query}'s"
            ));
        }
        self.padded = true;
        Ok(self)
    }

    /// Whether `query` takes `key` in a text of `length` tokens: where the
    /// mask keeps it, and in a padded softmax where it is before the
    /// length or is the query's own. A padded softmax must be given the
    /// length; another ignores it.
    pub fn takes(&self, query: usize, key: usize, length: Option<usize>) -> bool {
        if !self.keeps(query, key) {
            return false;
        }
        if !self.padded {
            return true;
        }
        let length = length.expect("a padded softmax is given the text's length");
        key < length || key == query
    }

    /// [`Self::takes`] for the score at `index` of the scores tensor.
    pub fn takes_score(&self, index: usize, length: Option<usize>) -> bool {
        let (run, key) = (index / self.keys, index % self.keys);
        self.takes(run % self.queries, key, length)
    }

    /// The same softmax over the keys `mask` keeps: queries by keys, row by
    /// row, each entry 0 or 1, and at least one 1 in every row.
    pub fn with_mask(mut self, mask: Vec<u8>) -> Result<Self, ModelError> {
        let name = &self.name;
        if mask.len() != self.queries * self.keys {
            return err(format!(
                "{name}: a mask has an entry for each of {} queries and {} keys, not {}",
                self.queries,
                self.keys,
                mask.len()
            ));
        }
        if mask.iter().any(|&m| m > 1) {
            return err(format!("{name}: a mask holds only 0 and 1"));
        }
        if let Some(query) =
            (0..self.queries).find(|&q| !mask[q * self.keys..(q + 1) * self.keys].contains(&1))
        {
            return err(format!(
                "{name}: a mask must keep at least one key for every query, and keeps none \
                 for query {query}"
            ));
        }
        self.mask = Some(mask);
        Ok(self)
    }

    /// Whether `query` takes `key`.
    pub fn keeps(&self, query: usize, key: usize) -> bool {
        self.mask
            .as_ref()
            .is_none_or(|mask| mask[query * self.keys + key] == 1)
    }

    /// Whether the score at `index` of the scores tensor is taken: its row is
    /// a query of some group.
    pub fn keeps_score(&self, index: usize) -> bool {
        let (run, key) = (index / self.keys, index % self.keys);
        self.keeps(run % self.queries, key)
    }

    /// Channels of one group.
    pub fn group_channels(&self) -> usize {
        self.channels / self.groups
    }

    /// Rows of scores, over all the groups.
    pub fn runs(&self) -> usize {
        self.groups * self.queries
    }

    /// Elements of the tensor written.
    pub fn n_out(&self) -> usize {
        self.channels * self.queries
    }

    /// The row of scores that weights output element `out`.
    pub fn run_of(&self, out: usize) -> usize {
        let (channel, query) = (out / self.queries, out % self.queries);
        channel / self.group_channels() * self.queries + query
    }

    /// The weighted sums for given weights, one for each score.
    pub fn accumulate(&self, weight: &[i64], values: &[i8]) -> Vec<i64> {
        (0..self.n_out())
            .map(|out| {
                let (channel, run) = (out / self.queries, self.run_of(out));
                (0..self.keys)
                    .map(|j| weight[run * self.keys + j] * values[channel * self.keys + j] as i64)
                    .sum()
            })
            .collect()
    }
}

/// Layer normalization over the channels of each position, with an integer
/// for each channel on the way in and one on the way out.
///
/// For the channels `x[k]` of one position, `n` of them:
///
/// ```text
/// m    = sum_k scale[k] * x[k]
/// q    = sum_k (scale[k] * x[k])^2
/// v    = n * q - m^2                      n^2 times the variance
/// s    = isqrt(v) + 1                     the root of v, rounded up
/// num  = (n * scale[k] * x[k] - m) * gain[k]
/// y[k] = table[saturate(floor((2 * num + d) / (2 * d)))],   d = s * 2^shift
/// ```
///
/// `v` is never negative and `s` never zero, so a position whose channels
/// are all the same is not a special case: its numerators are zero.
///
/// `scale` is what each channel's integers are to be multiplied by to be at
/// one scale. `gain` over `2^shift` is the model's own gain at the output's
/// scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormOp {
    pub name: String,
    pub input: String,
    pub output: String,
    pub channels: usize,
    pub positions: usize,
    /// One for each channel, at least 1.
    pub scale: Vec<i32>,
    pub gain: Vec<i32>,
    pub shift: u32,
    pub bound: NormBound,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
    /// The width of the tensor read: 8 for int8. A layer normalization of a
    /// wide tensor has every scale 1, and shifts each position's divisor and
    /// numerators right to bring the divisor below 2^12.
    pub input_bits: u32,
}

/// What a layer normalization's values can reach, for any int8 input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormBound {
    /// Bound on `isqrt(v)`.
    pub root: u64,
    /// Bound on `|num|`.
    pub numerator: u64,
    /// The width the division's remainder and its distance from the divisor
    /// are range-checked to.
    pub bits: u32,
}

/// Bits of a layer normalization's root. With fewer than 2^18 for the root,
/// and `n * q` and `m^2` below 2^36, the equation that defines it cannot be
/// off by a multiple of both the field's modulus and 256 without being exact.
pub const NORM_ROOT_BITS: u32 = 18;
/// Bits of the sum of squares.
pub const NORM_SQUARES_BITS: u32 = 30;
/// Bytes of the sum, as a signed number.
pub const NORM_SUM_BYTES: u32 = 3;
/// `n * q` is below two to this.
const NORM_VARIANCE_BITS: u32 = 2 * NORM_ROOT_BITS;

/// A layer normalization of a wide tensor brings each position's divisor
/// below two to this, shifting the numerators right with it (spec v1).
pub const WIDE_NORM_DIVISOR_BITS: u32 = 12;
/// For a wide tensor, `n * q - m^2` is below two to this. It is wider than
/// the field: the prover holds it in bytes.
pub const WIDE_NORM_VARIANCE_BITS: u32 = 52;
/// The largest the division's two sides may be, for any layer normalization.
const NORM_DIVISION_MAX: u64 = (1 << 30) - 2;

/// The bounds of a layer normalization of a tensor of `input_bits` bits, or
/// an error if it cannot be proved: `quant.wide_layer_norm_bound`.
///
/// With `n` channels each at most `2^(b-1)` in size, `n * q - m^2` is at most
/// `n^2 * 2^(2b-2)`. A channel is no further from the mean than `sqrt(n - 1)`
/// standard deviations, so after the position's shift a numerator is below
/// `sqrt(n - 1) * 2^12 + 1`, whatever the input.
pub fn wide_norm_bound(gain: &[i32], shift: u32, input_bits: u32) -> Result<NormBound, ModelError> {
    check_bits("a layer normalization", input_bits)?;
    let n = gain.len() as u64;
    if n == 0 {
        return err("a layer normalization has a gain for each of its channels");
    }
    if shift >= MAX_RESCALE_BITS {
        return err(format!(
            "a layer normalization's shift is below {MAX_RESCALE_BITS}, not {shift}"
        ));
    }
    let top = 1u128 << (input_bits - 1);
    let variance = (n as u128) * (n as u128) * top * top;
    if variance >= 1 << WIDE_NORM_VARIANCE_BITS {
        return err(format!(
            "a layer normalization of {n} channels of {input_bits} bits cannot be proved: its \
             variance can need more than {WIDE_NORM_VARIANCE_BITS} bits"
        ));
    }
    let root = (variance as u64).isqrt();
    let per_gain = ((n - 1) << (2 * WIDE_NORM_DIVISOR_BITS)).isqrt() + 2;
    let largest = gain
        .iter()
        .map(|g| g.unsigned_abs() as u64)
        .max()
        .unwrap_or(0);
    let numerator = largest.saturating_mul(per_gain);
    let reach = numerator
        .saturating_mul(2)
        .saturating_add(258 * ((1u64 << WIDE_NORM_DIVISOR_BITS) << shift));
    if reach > NORM_DIVISION_MAX {
        return err(format!(
            "a layer normalization cannot be proved: its division can reach {reach}, more than \
             {NORM_DIVISION_MAX}. Reduce the gains and the shift together"
        ));
    }
    Ok(NormBound {
        root,
        numerator,
        bits: u64::BITS - reach.leading_zeros(),
    })
}

/// How far a position of a wide layer normalization is shifted right: by as
/// many bits as its divisor, `root + 1`, has past twelve.
pub fn wide_position_shift(root: i64) -> u32 {
    (u64::BITS - ((root + 1) as u64).leading_zeros()).saturating_sub(WIDE_NORM_DIVISOR_BITS)
}

/// The bounds of a layer normalization, or an error if it cannot be proved.
///
/// The remainder of the division is `2 * num + d - y * 2 * d` with `y` an
/// int8, and its distance from the divisor `2 * d - 1` less that. Both are at
/// most `2 * |num| + 258 * d` in size. That is kept below 2^30, and both are
/// range-checked to at most 30 bits, so neither equation can hold in the
/// field without holding over the integers.
pub fn norm_bound(scale: &[i32], gain: &[i32], shift: u32) -> Result<NormBound, ModelError> {
    let n = scale.len() as u64;
    if n == 0 || gain.len() != scale.len() {
        return err("a layer normalization has a scale and a gain for each of its channels");
    }
    if scale.iter().any(|&a| !(1..1 << 16).contains(&a)) {
        return err("a layer normalization's scales are between 1 and 65535");
    }
    if shift >= MAX_RESCALE_BITS {
        return err(format!(
            "a layer normalization's shift is below {MAX_RESCALE_BITS}, not {shift}"
        ));
    }
    let sum: u64 = scale.iter().map(|&a| a as u64).sum();
    let squares: u64 = scale.iter().map(|&a| (a as u64).pow(2)).sum();
    // An int8 is at most 2^7 in size, so its square at most 2^14.
    let largest = squares
        .checked_mul(1 << 14)
        .filter(|&q| q < 1 << NORM_SQUARES_BITS)
        .and_then(|q| q.checked_mul(n))
        .filter(|&v| v < 1 << NORM_VARIANCE_BITS);
    // The sum follows: it is at most 2^7 times the squares' root.
    let Some(largest) = largest.filter(|_| 128 * sum < 1 << (8 * NORM_SUM_BYTES - 1)) else {
        return err(format!(
            "a layer normalization of {n} channels whose scales' squares add up to {squares} \
             cannot be proved: the squares may add up to 65535, and to {} over the channels",
            (1u64 << (NORM_VARIANCE_BITS - 14)) / n
        ));
    };
    let root = largest.isqrt();
    // |n * a_k * x_k - m|, where channel k is in m too.
    let numerator = scale
        .iter()
        .zip(gain)
        .map(|(&a, &g)| {
            let deviation = 128 * (n * a as u64 + sum - 2 * a as u64);
            (g.unsigned_abs() as u64).saturating_mul(deviation)
        })
        .max()
        .unwrap_or(0);
    let limit = (1u64 << 30) - 2;
    let reach = numerator
        .saturating_mul(2)
        .saturating_add(258 * ((root + 1) << shift));
    if reach > limit {
        return err(format!(
            "a layer normalization cannot be proved: its division can reach {reach}, more than \
             {limit}. Reduce the gains and the shift together"
        ));
    }
    Ok(NormBound {
        root,
        numerator,
        bits: u64::BITS - reach.leading_zeros(),
    })
}

/// What one position of a layer normalization leads to: its sum, its sum of
/// squares, and the root of `n * q - m^2`, rounded down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormSums {
    pub sum: i64,
    pub squares: i64,
    pub root: i64,
}

impl NormOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        input: &str,
        output: &str,
        positions: usize,
        scale: Vec<i32>,
        gain: Vec<i32>,
        shift: u32,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        let bound =
            norm_bound(&scale, &gain, shift).map_err(|e| ModelError(format!("{name}: {e}")))?;
        Self::with_bound(
            name,
            [input, output],
            positions,
            scale,
            gain,
            shift,
            bound,
            table,
        )
    }

    /// The operation with its bound, which is checked to hold.
    #[allow(clippy::too_many_arguments)]
    fn with_bound(
        name: &str,
        [input, output]: [&str; 2],
        positions: usize,
        scale: Vec<i32>,
        gain: Vec<i32>,
        shift: u32,
        bound: NormBound,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
        let channels = scale.len();
        if positions == 0
            || channels
                .checked_mul(positions)
                .is_none_or(|n| n > 1 << MAX_LOG_TABLE_SIZE)
        {
            return err(format!(
                "{name}: a layer normalization needs at least one position and not absurdly many"
            ));
        }
        check_table(&table)?;
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            channels,
            positions,
            scale,
            gain,
            shift,
            bound,
            table,
            input_bits: INT8_BITS,
        })
    }

    /// A layer normalization of a tensor of `input_bits` bits, 9 to 16: every
    /// scale 1, and its bound the one for that width.
    #[allow(clippy::too_many_arguments)]
    pub fn wide(
        name: &str,
        input: &str,
        output: &str,
        positions: usize,
        gain: Vec<i32>,
        shift: u32,
        input_bits: u32,
        table: Vec<i8>,
    ) -> Result<Self, ModelError> {
        if input_bits <= INT8_BITS {
            return err(format!(
                "{name}: a layer normalization of a wide tensor reads 9 to 16 bits, not {input_bits}"
            ));
        }
        let bound = wide_norm_bound(&gain, shift, input_bits)
            .map_err(|e| ModelError(format!("{name}: {e}")))?;
        let scale = vec![1; gain.len()];
        let mut op = Self::with_bound(
            name,
            [input, output],
            positions,
            scale,
            gain,
            shift,
            bound,
            table,
        )?;
        op.input_bits = input_bits;
        Ok(op)
    }

    /// Whether it reads a wide tensor.
    pub fn is_wide(&self) -> bool {
        self.input_bits > INT8_BITS
    }

    /// Elements of the tensor read, and of the tensor written.
    pub fn n(&self) -> usize {
        self.channels * self.positions
    }

    /// The sums of one position.
    pub fn sums<T: Copy + Into<i64>>(&self, x: &[T], position: usize) -> NormSums {
        let scaled = (0..self.channels)
            .map(|k| self.scale[k] as i64 * x[k * self.positions + position].into());
        let (sum, squares) = scaled.fold((0, 0), |(m, q), v| (m + v, q + v * v));
        let variance = (self.channels as i128 * squares as i128 - (sum as i128).pow(2)) as u64;
        NormSums {
            sum,
            squares,
            root: variance.isqrt() as i64,
        }
    }

    /// How far a position whose root is `root` is shifted right: 0 for
    /// int8, and for a wide tensor as far as its divisor has bits past 12.
    pub fn position_shift(&self, root: i64) -> u32 {
        match self.is_wide() {
            true => wide_position_shift(root),
            false => 0,
        }
    }

    /// The deviation channel `k` holding `x` has in a position of sum `sum`
    /// and root `root`: `n * a_k * x - m`, shifted right by the position's
    /// shift and rounded to nearest, halves up, for a wide tensor.
    pub fn deviation(&self, k: usize, x: i64, sum: i64, root: i64) -> i64 {
        let whole = self.channels as i64 * self.scale[k] as i64 * x - sum;
        let t = self.position_shift(root);
        (whole + ((1i64 << t) >> 1)) >> t
    }

    /// The numerator for channel `k` holding `x`, where the position's sum
    /// is `sum`, for an int8 tensor. See [`Self::deviation`] for either.
    pub fn numerator(&self, k: usize, x: i64, sum: i64) -> i64 {
        (self.channels as i64 * self.scale[k] as i64 * x - sum) * self.gain[k] as i64
    }

    /// The divisor for a position whose root is `root`, after its shift.
    pub fn divisor(&self, root: i64) -> i64 {
        ((root + 1) >> self.position_shift(root)) << self.shift
    }
}

/// Which of the two operations that move elements about a [`CopyOp`] is. The
/// prover does not treat them differently: what each output element is a copy
/// of says everything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    Concat,
    Take,
}

/// A tensor whose elements are elements of other tensors, unchanged: several
/// tensors joined, or a part of one.
///
/// There is no arithmetic and no activation in it. A tensor's shape has no
/// meaning here either: elements are counted in row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub name: String,
    pub kind: CopyKind,
    /// The tensors read, and how many elements each has.
    pub inputs: Vec<String>,
    pub input_lens: Vec<usize>,
    pub output: String,
    /// For each output element, which input it is from and which element of
    /// it.
    pub sources: Vec<(usize, usize)>,
}

/// Which way tensors are joined or cut: by channels, or by positions. A
/// (channels, height, width) tensor is a matrix of channels by positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    Channels,
    Positions,
}

impl CopyOp {
    fn new(
        name: &str,
        kind: CopyKind,
        inputs: &[&str],
        input_lens: Vec<usize>,
        output: &str,
        sources: Vec<(usize, usize)>,
    ) -> Result<Self, ModelError> {
        check_name("operation", name)?;
        for tensor in inputs.iter().chain([&output]) {
            check_name("tensor", tensor)?;
        }
        debug_assert!(sources.iter().all(|&(i, at)| at < input_lens[i]));
        Ok(Self {
            name: name.into(),
            kind,
            inputs: inputs.iter().map(|&tensor| tensor.into()).collect(),
            input_lens,
            output: output.into(),
            sources,
        })
    }

    /// Two or more tensors joined along `axis`, in order. Each is given by
    /// its name, channels and positions; they must agree in the other one.
    pub fn concat(
        name: &str,
        inputs: &[(&str, usize, usize)],
        output: &str,
        axis: Axis,
    ) -> Result<Self, ModelError> {
        if inputs.len() < 2 {
            return err(format!("{name}: a join reads two tensors or more"));
        }
        let (_, channels, positions) = inputs[0];
        let agree = inputs.iter().all(|&(_, c, p)| match axis {
            Axis::Channels => p == positions,
            Axis::Positions => c == channels,
        });
        if !agree {
            return err(format!(
                "{name}: tensors joined along one axis must be alike in the other"
            ));
        }
        let lens = inputs
            .iter()
            .map(|&(_, c, p)| check_tensor_len(name, c, p))
            .collect::<Result<Vec<_>, _>>()?;
        check_tensor_len(name, lens.iter().sum(), 1)?;
        let sources = match axis {
            // Channels are whole runs of elements, one after another.
            Axis::Channels => (0..inputs.len())
                .flat_map(|i| (0..lens[i]).map(move |at| (i, at)))
                .collect(),
            // Each channel has its positions from every tensor in turn.
            Axis::Positions => (0..channels)
                .flat_map(|c| {
                    inputs
                        .iter()
                        .enumerate()
                        .flat_map(move |(i, &(_, _, p))| (0..p).map(move |at| (i, c * p + at)))
                })
                .collect(),
        };
        let names: Vec<&str> = inputs.iter().map(|&(tensor, _, _)| tensor).collect();
        Self::new(name, CopyKind::Concat, &names, lens, output, sources)
    }

    /// The channels, or the positions, from `range.start` up to but not
    /// including `range.end` of one tensor of `channels` by `positions`.
    pub fn take(
        name: &str,
        input: &str,
        [channels, positions]: [usize; 2],
        output: &str,
        axis: Axis,
        range: std::ops::Range<usize>,
    ) -> Result<Self, ModelError> {
        let len = check_tensor_len(name, channels, positions)?;
        let whole = match axis {
            Axis::Channels => channels,
            Axis::Positions => positions,
        };
        if range.is_empty() || range.end > whole {
            return err(format!(
                "{name}: cannot take from {} up to {} of {whole}",
                range.start, range.end
            ));
        }
        let sources = match axis {
            Axis::Channels => (range.start * positions..range.end * positions)
                .map(|at| (0, at))
                .collect(),
            Axis::Positions => (0..channels)
                .flat_map(|c| range.clone().map(move |p| (0, c * positions + p)))
                .collect(),
        };
        Self::new(name, CopyKind::Take, &[input], vec![len], output, sources)
    }
}

/// How many elements a tensor has, if it has some and not absurdly many.
fn check_tensor_len(name: &str, channels: usize, positions: usize) -> Result<usize, ModelError> {
    channels
        .checked_mul(positions)
        .filter(|&n| (1..=1 << MAX_LOG_TABLE_SIZE).contains(&n))
        .ok_or_else(|| {
            ModelError(format!(
                "{name}: a tensor needs at least one element and not absurdly many"
            ))
        })
}

/// A tensor that is the same for every input: part of the model, like a
/// weight, but read by other operations as a computed tensor is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstantOp {
    pub name: String,
    pub output: String,
    pub values: Vec<i8>,
}

impl ConstantOp {
    pub fn new(name: &str, output: &str, values: Vec<i8>) -> Result<Self, ModelError> {
        check_name("operation", name)?;
        check_name("tensor", output)?;
        check_tensor_len(name, values.len(), 1)?;
        Ok(Self {
            name: name.into(),
            output: output.into(),
            values,
        })
    }
}

/// One operation of a model.
// A model has at most a few dozen of these, so the layers are held inline.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// A dense layer or a convolution.
    Linear(LinearOp),
    Add(AddOp),
    /// Two tensors multiplied element by element.
    Product(ProductOp),
    /// Rotary position encoding.
    Rotary(RotaryOp),
    /// The rows token ids name.
    Embedding(EmbeddingOp),
    MaxPool(MaxPoolOp),
    Dot(DotOp),
    Softmax(SoftmaxOp),
    Norm(NormOp),
    /// Tensors joined, or a part of one.
    Copy(CopyOp),
    Constant(ConstantOp),
    /// A model's last operation, where its output is a choice.
    Argmax(ArgmaxOp),
}

impl From<ArgmaxOp> for Op {
    fn from(op: ArgmaxOp) -> Self {
        Op::Argmax(op)
    }
}

impl From<CopyOp> for Op {
    fn from(op: CopyOp) -> Self {
        Op::Copy(op)
    }
}

impl From<ConstantOp> for Op {
    fn from(op: ConstantOp) -> Self {
        Op::Constant(op)
    }
}

impl From<LinearOp> for Op {
    fn from(op: LinearOp) -> Self {
        Op::Linear(op)
    }
}

impl From<AddOp> for Op {
    fn from(op: AddOp) -> Self {
        Op::Add(op)
    }
}

impl From<ProductOp> for Op {
    fn from(op: ProductOp) -> Self {
        Op::Product(op)
    }
}

impl From<RotaryOp> for Op {
    fn from(op: RotaryOp) -> Self {
        Op::Rotary(op)
    }
}

impl From<EmbeddingOp> for Op {
    fn from(op: EmbeddingOp) -> Self {
        Op::Embedding(op)
    }
}

impl From<MaxPoolOp> for Op {
    fn from(op: MaxPoolOp) -> Self {
        Op::MaxPool(op)
    }
}

impl From<DotOp> for Op {
    fn from(op: DotOp) -> Self {
        Op::Dot(op)
    }
}

impl From<SoftmaxOp> for Op {
    fn from(op: SoftmaxOp) -> Self {
        Op::Softmax(op)
    }
}

impl From<NormOp> for Op {
    fn from(op: NormOp) -> Self {
        Op::Norm(op)
    }
}

impl Op {
    pub fn name(&self) -> &str {
        match self {
            Op::Linear(op) => &op.name,
            Op::Add(op) => &op.name,
            Op::Product(op) => &op.name,
            Op::Rotary(op) => &op.name,
            Op::Embedding(op) => &op.name,
            Op::MaxPool(op) => &op.name,
            Op::Dot(op) => &op.name,
            Op::Softmax(op) => &op.name,
            Op::Norm(op) => &op.name,
            Op::Copy(op) => &op.name,
            Op::Constant(op) => &op.name,
            Op::Argmax(op) => &op.layer.name,
        }
    }

    pub fn output(&self) -> &str {
        match self {
            Op::Linear(op) => &op.output,
            Op::Add(op) => &op.output,
            Op::Product(op) => &op.output,
            Op::Rotary(op) => &op.output,
            Op::Embedding(op) => &op.output,
            Op::MaxPool(op) => &op.output,
            Op::Dot(op) => &op.output,
            Op::Softmax(op) => &op.output,
            Op::Norm(op) => &op.output,
            Op::Copy(op) => &op.output,
            Op::Constant(op) => &op.output,
            Op::Argmax(op) => &op.layer.output,
        }
    }

    /// The tensors read, in order. A constant reads none.
    pub fn input_names(&self) -> Vec<&str> {
        match self {
            Op::Linear(op) => vec![&op.input],
            Op::Add(op) => vec![&op.a, &op.b],
            Op::Product(op) => vec![&op.a, &op.b],
            Op::Rotary(op) => vec![&op.input],
            Op::Embedding(op) => vec![&op.input],
            Op::MaxPool(op) => vec![&op.input],
            Op::Dot(op) => vec![&op.a, &op.b],
            Op::Softmax(op) => vec![&op.scores, &op.values],
            Op::Norm(op) => vec![&op.input],
            Op::Copy(op) => op.inputs.iter().map(String::as_str).collect(),
            Op::Constant(_) => vec![],
            Op::Argmax(op) => vec![&op.layer.input],
        }
    }

    /// Elements of each tensor read, in the order of [`Self::input_names`].
    pub fn input_lens(&self) -> Vec<usize> {
        match self {
            Op::Linear(op) => vec![op.n_in],
            Op::Add(op) => vec![op.n, op.n],
            Op::Product(op) => vec![op.n, op.n],
            Op::Rotary(op) => vec![op.n()],
            Op::Embedding(op) => vec![op.tokens],
            Op::MaxPool(op) => vec![op.n_in],
            Op::Dot(op) => vec![op.channels * op.a_positions, op.channels * op.b_positions],
            Op::Softmax(op) => vec![op.runs() * op.keys, op.channels * op.keys],
            Op::Norm(op) => vec![op.n()],
            Op::Copy(op) => op.input_lens.clone(),
            Op::Constant(_) => vec![],
            Op::Argmax(op) => vec![op.layer.n_in],
        }
    }

    /// Elements of the tensor written.
    pub fn n_out(&self) -> usize {
        match self {
            Op::Linear(op) => op.n_out,
            Op::Add(op) => op.n,
            Op::Product(op) => op.n,
            Op::Rotary(op) => op.n(),
            Op::Embedding(op) => op.n_out(),
            Op::MaxPool(op) => op.n_out,
            Op::Dot(op) => op.n_out,
            Op::Softmax(op) => op.n_out(),
            Op::Norm(op) => op.n(),
            Op::Copy(op) => op.sources.len(),
            Op::Constant(op) => op.values.len(),
            // An id for each position.
            Op::Argmax(op) => op.positions(),
        }
    }

    /// What the operation's saturated values go through: an int8 table, or
    /// for a wide output the identity on its width. None for an operation
    /// that computes nothing: a join, a part, a constant, or an embedding;
    /// and for an argmax, which saturates nothing.
    pub fn activation(&self) -> Option<Activation<'_>> {
        match self {
            Op::Linear(op) => Some(op.activation()),
            Op::Add(op) => Some(op.activation()),
            Op::Product(op) => Some(op.activation()),
            Op::Rotary(op) => Some(Activation::Table(&op.table)),
            Op::MaxPool(op) => Some(Activation::Table(&op.table)),
            Op::Dot(op) => Some(Activation::Table(&op.table)),
            Op::Softmax(op) => Some(Activation::Table(&op.table)),
            Op::Norm(op) => Some(Activation::Table(&op.table)),
            Op::Copy(_) | Op::Constant(_) | Op::Embedding(_) | Op::Argmax(_) => None,
        }
    }

    /// The int8 activation table. None for an operation with a wide output,
    /// and for one with no activation.
    pub fn table(&self) -> Option<&[i8]> {
        match self.activation()? {
            Activation::Table(table) => Some(table),
            Activation::Wide(_) => None,
        }
    }

    /// The activation's output for a saturated value. Panics for an
    /// operation with no activation.
    pub fn activate(&self, x: i64) -> i64 {
        self.activation()
            .expect("an operation with an activation")
            .apply(x)
    }

    /// The width of the tensor written. None for a join or a part, whose
    /// output is as wide as what it reads. An argmax's ids are counted as 8,
    /// as token ids read are: they are not a tensor of a width, and nothing
    /// reads them.
    pub fn bits(&self) -> Option<u32> {
        match self {
            Op::Linear(op) => Some(op.bits),
            Op::Add(op) => Some(op.bits),
            Op::Product(op) => Some(op.bits),
            Op::Copy(_) => None,
            Op::Rotary(_)
            | Op::Embedding(_)
            | Op::MaxPool(_)
            | Op::Dot(_)
            | Op::Softmax(_)
            | Op::Norm(_)
            | Op::Constant(_)
            | Op::Argmax(_) => Some(INT8_BITS),
        }
    }

    /// The width each tensor read must have, in the order of
    /// [`Self::input_names`]. None for a join's or a part's, which may be of
    /// any width, but one width for all.
    pub fn input_bits(&self) -> Vec<Option<u32>> {
        match self {
            Op::Linear(op) => vec![Some(op.input_bits)],
            Op::Add(op) => op.input_bits.map(Some).to_vec(),
            Op::Norm(op) => vec![Some(op.input_bits)],
            Op::Argmax(op) => vec![Some(op.layer.input_bits)],
            Op::Copy(op) => vec![None; op.inputs.len()],
            _ => vec![Some(INT8_BITS); self.input_names().len()],
        }
    }

    /// The rescale shift and quotient width of an operation that rescales:
    /// a dense layer, a convolution, an add with shifts, a product, a rotary,
    /// or a channel dot.
    pub fn rescale(&self) -> Option<(u32, u32)> {
        match self {
            Op::Linear(op) => Some((op.shift, op.bound.q_bits)),
            Op::Add(op) => op.bound.map(|bound| (op.shift, bound.q_bits)),
            Op::Product(op) => Some((op.shift, op.bound.q_bits)),
            Op::Rotary(op) => Some((op.shift, op.bound.q_bits)),
            Op::MaxPool(_)
            | Op::Softmax(_)
            | Op::Norm(_)
            | Op::Copy(_)
            | Op::Constant(_)
            | Op::Embedding(_)
            | Op::Argmax(_) => None,
            Op::Dot(op) => Some((op.shift, op.bound.q_bits)),
        }
    }

    pub fn as_linear(&self) -> Option<&LinearOp> {
        match self {
            Op::Linear(op) => Some(op),
            _ => None,
        }
    }

    pub fn as_linear_mut(&mut self) -> Option<&mut LinearOp> {
        match self {
            Op::Linear(op) => Some(op),
            _ => None,
        }
    }

    /// The dense layer or convolution this is. Panics for any other
    /// operation.
    pub fn linear(&self) -> &LinearOp {
        self.as_linear().expect("a dense layer or a convolution")
    }

    pub fn linear_mut(&mut self) -> &mut LinearOp {
        self.as_linear_mut()
            .expect("a dense layer or a convolution")
    }

    /// The layer whose products a matmul check table proves: a dense layer
    /// or a convolution proved that way, or the layer of an argmax. None for
    /// any other operation.
    pub fn checked_layer(&self) -> Option<&LinearOp> {
        match self {
            Op::Linear(op) if op.matmul == Matmul::Check => Some(op),
            Op::Argmax(op) => Some(&op.layer),
            _ => None,
        }
    }
}

/// Names become file names and column identifiers, so they are restricted to
/// characters that cannot escape a directory.
fn check_name(what: &str, name: &str) -> Result<(), ModelError> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if ok {
        Ok(())
    } else {
        err(format!(
            "{what} name {name:?} must be 1 to 64 characters from A-Z, a-z, 0-9, '_' and '-'"
        ))
    }
}

/// Computes the layer's static bounds, or refuses the layer.
///
/// `A = 128 * sum|w| + |b|` bounds `|acc|`; `T = A + 2^(s-1)`;
/// `Q = ceil(T / 2^s)` bounds `|q|`; `B_q = bit_length(Q) + 1`. The layer is
/// refused unless `B_q + s <= 30`. The weights are taken as they are, so a
/// wider weight is a larger number in the same sum.
pub fn accumulator_bound(
    weight: &[i16],
    bias: &[i32],
    n_in: usize,
    shift: u32,
) -> Result<AccumulatorBound, ModelError> {
    accumulator_bound_of(weight, bias, n_in, shift, INT8_BITS)
}

/// [`accumulator_bound`] for an input of `input_bits` bits: `2^(b-1)` in
/// place of 128.
pub fn accumulator_bound_of(
    weight: &[i16],
    bias: &[i32],
    n_in: usize,
    shift: u32,
    input_bits: u32,
) -> Result<AccumulatorBound, ModelError> {
    if !(1..MAX_RESCALE_BITS).contains(&shift) {
        return err(format!(
            "shift must be between 1 and {}, got {shift}",
            MAX_RESCALE_BITS - 1
        ));
    }
    let abs_acc = weight
        .chunks_exact(n_in)
        .zip(bias)
        .map(|(row, &b)| {
            let sum_abs_w: u64 = row.iter().map(|&w| w.unsigned_abs() as u64).sum();
            (sum_abs_w << (input_bits - 1)) + b.unsigned_abs() as u64
        })
        .max()
        .unwrap_or(0);
    rescale_bound(abs_acc, shift)
}

/// The bounds of a rescale by `shift` of a value of size at most `abs_acc`,
/// or an error if it cannot be proved.
pub fn rescale_bound(abs_acc: u64, shift: u32) -> Result<AccumulatorBound, ModelError> {
    if !(1..MAX_RESCALE_BITS).contains(&shift) {
        return err(format!(
            "shift must be between 1 and {}, got {shift}",
            MAX_RESCALE_BITS - 1
        ));
    }
    let abs_shifted = abs_acc + (1u64 << (shift - 1));
    let abs_q = abs_shifted.div_ceil(1u64 << shift);
    let q_bits = (u64::BITS - abs_q.leading_zeros()) + 1;
    if q_bits + shift > MAX_RESCALE_BITS {
        return err(format!(
            "layer cannot be proved: q needs {q_bits} signed bits and the shift is {shift}, \
             total {} > {MAX_RESCALE_BITS}; |acc| can reach {abs_acc}",
            q_bits + shift
        ));
    }
    Ok(AccumulatorBound {
        abs_acc,
        abs_shifted,
        abs_q,
        q_bits,
    })
}

/// The bounds of a channel dot with `terms` channels to a group. Neither
/// side is fixed by the model, so each product is taken at its largest:
/// 128 * 128.
pub fn dot_bound(terms: usize, shift: u32) -> Result<AccumulatorBound, ModelError> {
    rescale_bound(128 * 128 * terms as u64, shift)
}

/// Checks that the wiring is a dense layer's: output element `j` reads each
/// input `i` exactly once, paired with weight `(j, i)`.
///
/// The preprocessed columns are built from the wiring arrays, so without this
/// a description could say "linear" and commit to something else.
fn check_dense_wiring(wiring: &MacWiring, n_in: usize, n_out: usize) -> Result<(), ModelError> {
    let rows = n_in * n_out;
    if wiring.weight_index.len() != rows
        || wiring.input_index.len() != rows
        || wiring.reset.len() != rows
    {
        return err(format!("wiring arrays must each have {rows} rows"));
    }
    let mut seen = vec![false; n_in];
    for group in 0..n_out {
        seen.fill(false);
        for offset in 0..n_in {
            let row = group * n_in + offset;
            if wiring.reset[row] != (offset == 0) {
                return err(format!(
                    "wiring row {row}: reset flag is wrong for a dense layer"
                ));
            }
            let input = wiring.input_index[row] as usize;
            if input >= n_in {
                return err(format!(
                    "wiring row {row}: input index {input} is out of range"
                ));
            }
            if std::mem::replace(&mut seen[input], true) {
                return err(format!(
                    "wiring row {row}: output {group} reads input {input} twice"
                ));
            }
            if wiring.weight_index[row] as usize != group * n_in + input {
                return err(format!(
                    "wiring row {row}: weight index does not pair output {group} with input {input}"
                ));
            }
        }
    }
    Ok(())
}

/// The model's input and its length: the first tensor read that no operation
/// has written. That is what the first operation reads, unless it is a
/// constant.
fn input_of(ops: &[Op]) -> Option<(&str, usize)> {
    let mut written: Vec<&str> = Vec::new();
    for op in ops {
        let mut reads = op.input_names().into_iter().zip(op.input_lens());
        if let Some(found) = reads.find(|(name, _)| !written.contains(name)) {
            return Some(found);
        }
        written.push(op.output());
    }
    None
}

/// The model: operations in the order they run. Each reads the model's input
/// or the output of an earlier operation, a tensor may be read more than
/// once, and the last operation's output is the model's.
///
/// Tensors are numbered: 0 is the model's input and `k + 1` is the output of
/// operation `k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub ops: Vec<Op>,
    /// The tensors each operation reads, by number.
    inputs: Vec<Vec<usize>>,
    /// The element count of each tensor.
    tensor_lens: Vec<usize>,
    /// The width of each tensor: 8 for int8, 9 to 16 for a wide tensor. The
    /// input and output of a whole model are int8, or the input is token ids;
    /// a segment of a chain may begin or end at a wide tensor.
    tensor_bits: Vec<u32>,
    /// The name of tensor 0.
    input_name: String,
    /// For a model whose input is token ids, the vocabulary's size. None for
    /// a model whose input is int8.
    vocab: Option<usize>,
    /// For a padded model, its padding token. None for another.
    pad: Option<usize>,
    /// For a part of a padded model that does not read the ids, a segment of
    /// a chain: the number of the text's positions. Its statement then gives
    /// the text's length. None for another.
    tokens: Option<usize>,
}

impl Model {
    /// Checks that the operations form a model, whose input is int8 or
    /// token ids.
    pub fn new<T: Into<Op>>(ops: Vec<T>) -> Result<Self, ModelError> {
        Self::reading(ops, INT8_BITS)
    }

    /// Checks that the operations form a model whose input is `input_bits`
    /// bits wide: 8, or 9 to 16 for a segment of a chain that begins at a
    /// wide tensor.
    pub fn reading<T: Into<Op>>(ops: Vec<T>, input_bits: u32) -> Result<Self, ModelError> {
        Self::checked(ops, input_bits, false)
    }

    /// [`Self::reading`] for a part of a padded model that does not read its
    /// ids: a segment of a chain after the first, with a padded softmax. Its
    /// statement gives the text's length.
    pub fn part_of_text<T: Into<Op>>(ops: Vec<T>, input_bits: u32) -> Result<Self, ModelError> {
        Self::checked(ops, input_bits, true)
    }

    fn checked<T: Into<Op>>(
        ops: Vec<T>,
        input_bits: u32,
        part_of_text: bool,
    ) -> Result<Self, ModelError> {
        check_bits("the model's input", input_bits)?;
        let ops: Vec<Op> = ops.into_iter().map(Into::into).collect();
        if ops.is_empty() || ops.len() > MAX_OPS {
            return err(format!("a model has between 1 and {MAX_OPS} operations"));
        }
        let Some((input_name, input_len)) = input_of(&ops) else {
            return err("a model must read its input");
        };
        // A model that only moves elements about proves nothing worth a
        // proof. An argmax computes something, with no activation.
        if ops
            .iter()
            .all(|op| op.activation().is_none() && !matches!(op, Op::Argmax(_)))
        {
            return err("a model needs an operation that computes something");
        }
        // An argmax writes ids, which nothing in a model reads: it is the
        // last operation.
        if let Some(op) = ops[..ops.len() - 1]
            .iter()
            .find(|op| matches!(op, Op::Argmax(_)))
        {
            return err(format!(
                "operation {:?} is an argmax, which is a model's last operation",
                op.name()
            ));
        }
        let mut names: Vec<&str> = vec![input_name];
        let mut tensor_lens = vec![input_len];
        let mut tensor_bits = vec![input_bits];
        let mut inputs = Vec::with_capacity(ops.len());
        let mut read = vec![false; ops.len() + 1];
        for op in &ops {
            let mut numbers = Vec::new();
            let mut widths = Vec::new();
            for ((name, len), want) in op
                .input_names()
                .into_iter()
                .zip(op.input_lens())
                .zip(op.input_bits())
            {
                let Some(number) = names.iter().position(|known| *known == name) else {
                    return err(format!(
                        "operation {:?} must read the model's input or the output of an \
                         operation before it, not {name:?}",
                        op.name()
                    ));
                };
                if tensor_lens[number] != len {
                    return err(format!(
                        "operation {:?} reads {len} elements but {name:?} has {}",
                        op.name(),
                        tensor_lens[number]
                    ));
                }
                // Each operation's bounds hold for the widths it was made
                // for, and only a dense layer, a convolution, an add, a join
                // and a part may read a wide tensor.
                let bits = tensor_bits[number];
                match want {
                    Some(want) if want != bits => {
                        return err(format!(
                            "operation {:?} reads {name:?}, a tensor of {bits} bits, and is \
                             made for one of {want}{}",
                            op.name(),
                            match bits > INT8_BITS
                                && !matches!(
                                    op,
                                    Op::Linear(_) | Op::Add(_) | Op::Norm(_) | Op::Argmax(_)
                                ) {
                                true => ": it reads int8 alone",
                                false => "",
                            }
                        ))
                    }
                    _ => {}
                }
                widths.push(bits);
                read[number] = true;
                numbers.push(number);
            }
            // A join's tensors are of one width, and so is what it writes.
            let bits = match op.bits() {
                Some(bits) => bits,
                None => {
                    if widths.windows(2).any(|pair| pair[0] != pair[1]) {
                        return err(format!(
                            "operation {:?} joins tensors of {widths:?} bits: they must be of \
                             one width",
                            op.name()
                        ));
                    }
                    widths[0]
                }
            };
            inputs.push(numbers);
            names.push(op.output());
            tensor_lens.push(op.n_out());
            tensor_bits.push(bits);
        }
        let mut op_names: Vec<&str> = ops.iter().map(Op::name).collect();
        for list in [&mut names.clone(), &mut op_names] {
            list.sort_unstable();
            if list.windows(2).any(|pair| pair[0] == pair[1]) {
                return err("operation names and tensor names must each be distinct");
            }
        }
        // A tensor nothing reads would be produced with a read count of
        // zero, and nothing would tie it to the statement.
        if let Some(unread) = read[..ops.len()].iter().position(|&r| !r) {
            return err(format!(
                "tensor {:?} is never read; every tensor but the model's output must be",
                names[unread]
            ));
        }
        // Token ids are read by embeddings alone, and embeddings read
        // nothing else: every other operation's bound assumes int8, and an
        // embedding's key assumes an id below the vocabulary's size, which
        // only the verifier's check of the public input ensures.
        let mut vocab = None;
        for (op, numbers) in ops.iter().zip(&inputs) {
            let Op::Embedding(embedding) = op else {
                continue;
            };
            if numbers != &[0] {
                return err(format!(
                    "embedding {:?} must read the model's input, token ids",
                    op.name()
                ));
            }
            if vocab
                .replace(embedding.vocab)
                .is_some_and(|v| v != embedding.vocab)
            {
                return err("every embedding of a model has the same vocabulary");
            }
        }
        if vocab.is_some() {
            for (op, numbers) in ops.iter().zip(&inputs) {
                if !matches!(op, Op::Embedding(_)) && numbers.contains(&0) {
                    return err(format!(
                        "operation {:?} cannot read token ids: only an embedding can",
                        op.name()
                    ));
                }
            }
        }
        let (pad, tokens) = check_padding(&ops, &inputs, &tensor_lens, part_of_text)?;
        let input_name = input_name.to_string();
        Ok(Self {
            ops,
            inputs,
            tensor_lens,
            tensor_bits,
            input_name,
            vocab,
            pad,
            tokens: tokens.filter(|_| part_of_text),
        })
    }

    /// For a part of a padded model that does not read the ids, the number of
    /// the text's positions; its statement gives the text's length. None for
    /// another model.
    pub fn text_tokens(&self) -> Option<usize> {
        self.tokens
    }

    /// The number of a padded model's positions, or of a part of one's: what
    /// its length table has a row for. None for a model that is not padded.
    pub fn text_positions(&self) -> Option<usize> {
        match (self.pad, self.tokens) {
            (Some(_), _) => Some(self.n_in()),
            (None, tokens) => tokens,
        }
    }

    /// For a padded model, its padding token. None for another.
    pub fn pad(&self) -> Option<usize> {
        self.pad
    }

    /// The length of the text the input `x` holds, in a padded model: the
    /// number of ids before the first padding token. None for a model that
    /// is not padded, and for ids that are not a padded text: a padding
    /// token first, or another token after one.
    pub fn text_length(&self, x: &[i64]) -> Option<usize> {
        text_length(x, self.pad?)
    }

    /// For each position of a padded model's text, how many cells of its
    /// softmax tables read the position's bit: every score whose key it is
    /// and whose mask keeps it, in every group.
    pub fn length_reads(&self) -> Vec<u32> {
        let mut reads = vec![0u32; self.text_positions().unwrap_or(0)];
        for op in &self.ops {
            let Op::Softmax(softmax) = op else { continue };
            for query in 0..softmax.queries {
                for (key, count) in reads.iter_mut().enumerate().take(softmax.keys) {
                    if softmax.keeps(query, key) {
                        *count += softmax.groups as u32;
                    }
                }
            }
        }
        reads
    }

    /// The width of tensor `t`: 8 for int8, 9 to 16 for a wide tensor.
    pub fn tensor_bits(&self, t: usize) -> u32 {
        self.tensor_bits[t]
    }

    /// Whether any tensor is wide, which makes the model one of spec v1.
    pub fn is_wide(&self) -> bool {
        self.tensor_bits.iter().any(|&bits| bits > INT8_BITS)
    }

    /// Whether a layer's weights are wider than 8 bits, which makes the
    /// model one of spec v2.
    pub fn has_wide_weights(&self) -> bool {
        self.ops.iter().any(|op| match op {
            Op::Linear(layer) => layer.weight_bits > INT8_BITS,
            Op::Argmax(argmax) => argmax.layer.weight_bits > INT8_BITS,
            _ => false,
        })
    }

    /// For a model that ends in an argmax, how many it chooses among: its
    /// output is ids below this. None for a model whose output is a tensor.
    pub fn choices(&self) -> Option<usize> {
        match &self.ops[self.ops.len() - 1] {
            Op::Argmax(argmax) => Some(argmax.choices()),
            _ => None,
        }
    }

    /// The quantization spec the model is of: v2 with a weight wider than 8
    /// bits; without one, v1 with a wide tensor and v0 with none.
    pub fn quantization(&self) -> &'static str {
        match (self.has_wide_weights(), self.is_wide()) {
            (true, _) => QUANTIZATION_V2,
            (false, true) => QUANTIZATION_V1,
            (false, false) => QUANTIZATION,
        }
    }

    /// For a model whose input is token ids, the vocabulary's size: each id
    /// is below it. None for a model whose input is int8.
    pub fn vocab(&self) -> Option<usize> {
        self.vocab
    }

    /// A model of one layer. Convenient for tests.
    pub fn single(op: LinearOp) -> Self {
        Self::new(vec![op]).expect("one layer is a model")
    }

    /// The same model with every dense layer's products proved the given
    /// way. A convolution is always proved with the matmul check.
    pub fn with_matmul(mut self, matmul: Matmul) -> Self {
        for op in &mut self.ops {
            if let Op::Linear(op) = op {
                if op.conv.is_none() {
                    op.matmul = matmul;
                }
            }
        }
        self
    }

    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    pub fn output_name(&self) -> &str {
        self.ops[self.ops.len() - 1].output()
    }

    pub fn n_in(&self) -> usize {
        self.tensor_lens[0]
    }

    /// The width of the model's input: 8, or more for a segment that begins
    /// at a wide tensor. Token ids are counted as 8.
    pub fn input_bits(&self) -> u32 {
        self.tensor_bits[0]
    }

    /// The width of the model's output: 8, or more for a segment that ends
    /// at a wide tensor.
    pub fn output_bits(&self) -> u32 {
        self.tensor_bits[self.ops.len()]
    }

    /// How the model's public values are read.
    pub fn widths(&self) -> crate::commitment::PublicWidths {
        crate::commitment::PublicWidths {
            vocab: self.vocab,
            pad: self.pad,
            tokens: self.tokens,
            input_bits: self.input_bits(),
            output_bits: self.output_bits(),
            output_vocab: self.choices(),
        }
    }

    pub fn n_out(&self) -> usize {
        self.tensor_lens[self.ops.len()]
    }

    /// The tensors operation `k` reads, by number.
    pub fn inputs(&self, k: usize) -> &[usize] {
        &self.inputs[k]
    }

    /// The element count of tensor `t`.
    pub fn tensor_len(&self, t: usize) -> usize {
        self.tensor_lens[t]
    }

    /// The name of tensor `t`.
    pub fn tensor_name(&self, t: usize) -> &str {
        match t {
            0 => self.input_name(),
            _ => self.ops[t - 1].output(),
        }
    }

    /// How often each element of tensor `t` is read, by every operation
    /// that reads it. A table with a row per multiply reads an element once
    /// per multiply; a matmul check table reads it once for every place it
    /// has in the layer's unfold; an add or a product reads it once, a rotary
    /// twice, and so does each side
    /// of a channel dot or of a softmax, and a layer normalization; a max
    /// pooling reads it once for every window it is in; a join or a part reads
    /// it once for every copy it makes of it, which may be none. The last tensor is the model's
    /// output, read once per element by the verifier.
    pub fn read_counts(&self, tensor: usize) -> Vec<u32> {
        let mut counts = vec![0u32; self.tensor_lens[tensor]];
        for (op, inputs) in self.ops.iter().zip(&self.inputs) {
            for (which, _) in inputs.iter().enumerate().filter(|(_, &t)| t == tensor) {
                match op {
                    Op::Linear(op) if op.matmul == Matmul::Rows => {
                        for &input in &op.wiring.input_index {
                            counts[input as usize] += 1;
                        }
                    }
                    Op::Linear(LinearOp { unfold, .. })
                    | Op::Argmax(ArgmaxOp {
                        layer: LinearOp { unfold, .. },
                        ..
                    }) => {
                        for &input in unfold {
                            if let Ok(input) = usize::try_from(input) {
                                counts[input] += 1;
                            }
                        }
                    }
                    // Each element is read at its own row and at its partner's.
                    Op::Rotary(_) => counts.iter_mut().for_each(|c| *c += 2),
                    // A token's id is read once for each channel of its row.
                    Op::Embedding(op) => counts.iter_mut().for_each(|c| *c += op.channels as u32),
                    // A masked score is not read.
                    Op::Softmax(op) if which == 0 => {
                        for (at, count) in counts.iter_mut().enumerate() {
                            *count += op.keeps_score(at) as u32;
                        }
                    }
                    Op::Add(_) | Op::Product(_) | Op::Dot(_) | Op::Softmax(_) | Op::Norm(_) => {
                        counts.iter_mut().for_each(|c| *c += 1)
                    }
                    Op::Copy(op) => {
                        for &(_, at) in op.sources.iter().filter(|&&(i, _)| i == which) {
                            counts[at] += 1;
                        }
                    }
                    Op::Constant(_) => unreachable!("a constant reads nothing"),
                    Op::MaxPool(op) => {
                        for &input in &op.unfold {
                            if let Ok(input) = usize::try_from(input) {
                                counts[input] += 1;
                            }
                        }
                    }
                }
            }
        }
        if tensor == self.ops.len() {
            counts.iter_mut().for_each(|c| *c += 1);
        }
        counts
    }
}

/// The length of a padded text of token ids whose padding token is `pad`:
/// the number of ids before the first padding token. None where the first id
/// is the padding token, or another follows one.
pub fn text_length(ids: &[i64], pad: usize) -> Option<usize> {
    let pad = pad as i64;
    let length = ids.iter().position(|&id| id == pad).unwrap_or(ids.len());
    (length >= 1 && ids[length..].iter().all(|&id| id == pad)).then_some(length)
}

/// The padding token of a padded model, after checking that the model may
/// be padded: its embeddings have the token, every softmax is padded over the
/// text's positions, and nothing else mixes positions, so that the outputs at
/// the text's positions are what the model gives for the text alone. A model
/// that is not padded has no padded softmax.
fn check_padding(
    ops: &[Op],
    inputs: &[Vec<usize>],
    tensor_lens: &[usize],
    part_of_text: bool,
) -> Result<(Option<usize>, Option<usize>), ModelError> {
    let mut pad = None;
    let mut tokens = 0;
    for op in ops {
        if let Op::Embedding(embedding) = op {
            if pad.is_some() && pad != embedding.pad {
                return err("every embedding of a model has the same padding token");
            }
            pad = embedding.pad;
            tokens = embedding.tokens;
        }
    }
    let padded_softmax = ops
        .iter()
        .find(|op| matches!(op, Op::Softmax(s) if s.padded));
    if part_of_text {
        // A segment after the first: no ids, and the text's positions are
        // its padded softmaxes' keys.
        let Some(Op::Softmax(first)) = padded_softmax else {
            return err(
                "a part of a padded model that is given the text's length has a padded softmax",
            );
        };
        if ops.iter().any(|op| matches!(op, Op::Embedding(_))) {
            return err("a part of a padded model that reads the ids finds the length from them");
        }
        tokens = first.keys;
    } else if pad.is_none() {
        if let Some(op) = padded_softmax {
            return err(format!(
                "{}: a softmax is padded only in a model whose embedding has a padding token, \
                 or in a part of a padded model",
                op.name()
            ));
        }
        return Ok((None, None));
    }
    for (k, op) in ops.iter().enumerate() {
        let name = op.name();
        let mixes = |why: &str| {
            err(format!(
                "{name}: in a padded model positions meet only in attention, and {why}"
            ))
        };
        match op {
            Op::Softmax(softmax) if !softmax.padded => {
                return err(format!("{name}: a padded model's softmaxes are all padded"));
            }
            Op::Softmax(softmax) if softmax.keys != tokens => {
                return err(format!(
                    "{name}: a padded softmax is over the text's {tokens} positions, not {}",
                    softmax.keys
                ));
            }
            Op::Dot(_) => {
                // Read by softmaxes alone, as their scores.
                let read_otherwise = ops.iter().zip(inputs).any(|(reader, read)| {
                    read.iter().enumerate().any(|(which, &t)| {
                        t == k + 1 && !(matches!(reader, Op::Softmax(_)) && which == 0)
                    })
                });
                if read_otherwise || k + 1 == ops.len() {
                    return mixes("a channel dot's scores are read by softmaxes alone");
                }
            }
            Op::Linear(linear) => match &linear.conv {
                Some(conv)
                    if conv.kernel == [1, 1]
                        && conv.stride == [1, 1]
                        && conv.padding == [0, 0]
                        && conv.h * conv.w == tokens => {}
                Some(_) => return mixes("its convolutions are 1 x 1, of a stride of 1"),
                None => return mixes("a dense layer mixes them"),
            },
            Op::MaxPool(_) => return mixes("a pooling mixes them"),
            Op::Copy(copy) => {
                // Each element is from one at the same position.
                let lens = inputs[k].iter().map(|&t| tensor_lens[t]);
                let whole = lens.chain([op.n_out()]).all(|n| n % tokens == 0);
                let kept = copy
                    .sources
                    .iter()
                    .enumerate()
                    .all(|(at, &(_, from))| at % tokens == from % tokens);
                if !whole || !kept {
                    return mixes("a join or a part keeps each element's position");
                }
            }
            _ => {}
        }
    }
    Ok((pad, Some(tokens)))
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelJson {
    schema_version: u32,
    arithmetizer: String,
    field: String,
    quantization: String,
    tensors: Vec<TensorJson>,
    operations: Vec<OperationJson>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorJson {
    name: String,
    shape: Vec<usize>,
    /// Spec v1 allows a scale down to `MIN_SCALE`, and v0 none below 0.
    /// Every tensor has one but what an argmax writes, which is ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<i32>,
    /// On what an argmax writes, and only there: how many it chooses among.
    /// That tensor is ids below this, and has no scale and no width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    choices: Option<usize>,
    /// A wide tensor's width, from 9 to 16 bits. An int8 tensor has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bits: Option<u32>,
    /// The vocabulary's size, on the input of a model whose input is token
    /// ids, and only there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vocab: Option<usize>,
    /// On the input of a part of a padded model that does not read the ids,
    /// and only there: its statement gives the text's length.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    padded: bool,
}

/// One operation of `model.json`. `table` is 256 int8 values: entry
/// `x + 128` is the activation's output for `x`. An operation that may
/// write a wide tensor has a table where its output is int8, and none where
/// it is wide.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum OperationJson {
    Linear {
        name: String,
        input: String,
        output: String,
        shift: u32,
        /// The width of the weights, where they are wider than int8.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_bits: Option<u32>,
        #[serde(default)]
        table: Option<Vec<i64>>,
    },
    Conv2d {
        name: String,
        input: String,
        output: String,
        shift: u32,
        /// The width of the weights, where they are wider than int8.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_bits: Option<u32>,
        #[serde(default)]
        table: Option<Vec<i64>>,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
    },
    Add {
        name: String,
        inputs: [String; 2],
        output: String,
        #[serde(default)]
        table: Option<Vec<i64>>,
        input_shifts: [u32; 2],
        shift: u32,
    },
    Product {
        name: String,
        inputs: [String; 2],
        output: String,
        shift: u32,
        #[serde(default)]
        table: Option<Vec<i64>>,
    },
    Rotary {
        name: String,
        input: String,
        output: String,
        shift: u32,
        half: usize,
        table: Vec<i64>,
    },
    Embedding {
        name: String,
        input: String,
        output: String,
        /// The padding token, in a padded model.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pad: Option<usize>,
    },
    MaxPool2d {
        name: String,
        input: String,
        output: String,
        table: Vec<i64>,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    ChannelDot {
        name: String,
        inputs: [String; 2],
        output: String,
        shift: u32,
        table: Vec<i64>,
        groups: usize,
    },
    SoftmaxAverage {
        name: String,
        inputs: [String; 2],
        output: String,
        weights: Vec<u8>,
        table: Vec<i64>,
        /// Whether `weights.npz` holds a mask for it.
        #[serde(default)]
        mask: bool,
        /// Whether it is padded, in a padded model.
        #[serde(default)]
        padded: bool,
    },
    LayerNorm {
        name: String,
        input: String,
        output: String,
        shift: u32,
        table: Vec<i64>,
    },
    Concat {
        name: String,
        inputs: Vec<String>,
        output: String,
        axis: Axis,
    },
    Take {
        name: String,
        input: String,
        output: String,
        axis: Axis,
        start: usize,
        stop: usize,
    },
    Constant {
        name: String,
        output: String,
    },
    /// A model's last operation: it has weights and a bias as a convolution
    /// of one by one has, and no shift and no table.
    Argmax {
        name: String,
        input: String,
        output: String,
        /// The width of the weights, where they are wider than int8.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_bits: Option<u32>,
    },
}

impl OperationJson {
    fn name(&self) -> &str {
        match self {
            OperationJson::Linear { name, .. }
            | OperationJson::Conv2d { name, .. }
            | OperationJson::Add { name, .. }
            | OperationJson::Product { name, .. }
            | OperationJson::Rotary { name, .. }
            | OperationJson::Embedding { name, .. }
            | OperationJson::MaxPool2d { name, .. }
            | OperationJson::ChannelDot { name, .. }
            | OperationJson::SoftmaxAverage { name, .. }
            | OperationJson::LayerNorm { name, .. }
            | OperationJson::Concat { name, .. }
            | OperationJson::Take { name, .. }
            | OperationJson::Constant { name, .. }
            | OperationJson::Argmax { name, .. } => name,
        }
    }
}

fn to_u32_indices(what: &str, data: &[i64], bound: usize) -> Result<Vec<u32>, ModelError> {
    data.iter()
        .map(|&v| {
            usize::try_from(v)
                .ok()
                .filter(|&i| i < bound)
                .map(|i| i as u32)
                .ok_or_else(|| ModelError(format!("{what} {v} is out of range")))
        })
        .collect()
}

/// The table of an operation that may write a wide tensor: one for an int8
/// output, and none for a wide one, which stands in the identity until the
/// operation is given its widths.
fn table_for(name: &str, table: &Option<Vec<i64>>, bits: u32) -> Result<Vec<i8>, ModelError> {
    match (table, bits) {
        (Some(table), INT8_BITS) => int8_table(table),
        (None, INT8_BITS) => err(format!("{name}: an int8 output has an activation table")),
        (Some(_), _) => err(format!(
            "{name}: a wide output has no activation, and no table"
        )),
        (None, _) => Ok(identity_table()),
    }
}

fn int8_table(table: &[i64]) -> Result<Vec<i8>, ModelError> {
    table
        .iter()
        .map(|&v| {
            i8::try_from(v)
                .map_err(|_| ModelError(format!("activation table entry {v} is not int8")))
        })
        .collect()
}

const THREE_AXES: &str = "reads (channels, height, width) tensors";

/// The shape an output is declared with, where an operation says only how
/// many positions it has. How they are arranged is for its readers.
fn arranged(
    name: &str,
    declared: &[usize],
    channels: usize,
    positions: usize,
) -> Result<Vec<usize>, ModelError> {
    match *declared {
        [_, h, w] if h.checked_mul(w) == Some(positions) => Ok(vec![channels, h, w]),
        _ => err(format!(
            "{name}: the output must be declared with {positions} positions"
        )),
    }
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self, ModelError> {
        let path = dir.join("model.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| ModelError(format!("{}: {e}", path.display())))?;
        let json: ModelJson = serde_json::from_str(&text)
            .map_err(|e| ModelError(format!("{}: {e}", path.display())))?;

        if json.schema_version != SCHEMA_VERSION {
            return err(format!(
                "model.json has schema_version {}, this prover reads {SCHEMA_VERSION}",
                json.schema_version
            ));
        }
        for (what, got, want) in [
            ("arithmetizer", &json.arithmetizer, ARITHMETIZER),
            ("field", &json.field, FIELD),
        ] {
            if got != want {
                return err(format!(
                    "model.json has {what} {got:?}, this prover needs {want:?}"
                ));
            }
        }
        if ![QUANTIZATION, QUANTIZATION_V1, QUANTIZATION_V2].contains(&json.quantization.as_str()) {
            return err(format!(
                "model.json has quantization {:?}, this prover reads {QUANTIZATION:?}, \
                 {QUANTIZATION_V1:?} and {QUANTIZATION_V2:?}",
                json.quantization
            ));
        }
        // A model of v2 may have what one of v1 has: wide tensors, and
        // scales below zero.
        let v2 = json.quantization == QUANTIZATION_V2;
        let v1 = v2 || json.quantization == QUANTIZATION_V1;
        // The width of a layer's weights, as its operation states it: 8
        // where it says nothing, and 9 to 16 where it does, in a model of v2.
        let stated_weight_bits = |name: &str, bits: Option<u32>| -> Result<u32, ModelError> {
            match bits {
                None => Ok(INT8_BITS),
                Some(_) if !v2 => err(format!(
                    "{name}: weights wider than 8 bits are of {QUANTIZATION_V2:?}, and the model \
                     is of {:?}",
                    json.quantization
                )),
                Some(bits) if !(INT8_BITS + 1..=MAX_BITS).contains(&bits) => err(format!(
                    "{name}: weight_bits is {} to {MAX_BITS}, not {bits}; int8 weights have none",
                    INT8_BITS + 1
                )),
                Some(bits) => Ok(bits),
            }
        };
        // How weights of a width are held in `weights.npz`.
        let weight_dtype = |bits: u32| match bits {
            INT8_BITS => DType::I8,
            _ => DType::I16,
        };
        for tensor in &json.tensors {
            let name = &tensor.name;
            match tensor.bits {
                // Only a wide tensor says its width.
                Some(bits) if !(INT8_BITS + 1..=MAX_BITS).contains(&bits) => {
                    return err(format!(
                        "tensor {name:?}: a wide tensor is {} to {MAX_BITS} bits, not {bits}",
                        INT8_BITS + 1
                    ))
                }
                Some(_) if !v1 => {
                    return err(format!(
                        "tensor {name:?} is wide, and a model of {QUANTIZATION:?} has none"
                    ))
                }
                _ => {}
            }
            let lowest = if v1 { MIN_SCALE } else { 0 };
            match (tensor.scale, tensor.choices) {
                (Some(scale), None) if scale < lowest => {
                    return err(format!(
                        "tensor {name:?} has scale {scale}, below the spec's {lowest}"
                    ))
                }
                (Some(_), None) => {}
                // Ids, as an argmax writes them: no scale and no width.
                (None, Some(_)) if tensor.bits.is_none() => {}
                (None, None) => return err(format!("tensor {name:?} has no scale")),
                _ => {
                    return err(format!(
                        "tensor {name:?}: what an argmax writes has choices, and no scale or \
                         width"
                    ))
                }
            }
        }
        if json.operations.is_empty() || json.operations.len() > MAX_OPS {
            return err(format!("a model has between 1 and {MAX_OPS} operations"));
        }
        for op in &json.operations {
            check_name("operation", op.name())?;
        }
        for tensor in &json.tensors {
            check_name("tensor", &tensor.name)?;
        }
        let shape_of = |name: &str| -> Result<&[usize], ModelError> {
            json.tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.as_slice())
                .ok_or_else(|| ModelError(format!("tensor {name:?} is not declared")))
        };
        // The width a tensor is declared with. That it is the width its
        // operations give it is checked once the model is built.
        let bits_of = |name: &str| -> u32 {
            json.tensors
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.bits)
                .unwrap_or(INT8_BITS)
        };

        // Each archive holds exactly the arrays of every operation.
        let mut weight_keys = Vec::new();
        let mut wiring_keys = Vec::new();
        for op in &json.operations {
            let name = op.name();
            let parts: &[&str] = match op {
                OperationJson::Linear { .. } => &["weight_index", "input_index", "reset"],
                OperationJson::Conv2d { .. } => &["unfold_index"],
                // Weights, and wiring that is its shapes' alone.
                OperationJson::Argmax { .. } => &[],
                // None of these has weights, or wiring that is not its
                // shapes'.
                OperationJson::Add { .. }
                | OperationJson::Product { .. }
                | OperationJson::ChannelDot { .. }
                | OperationJson::SoftmaxAverage { mask: false, .. }
                | OperationJson::Concat { .. }
                | OperationJson::Take { .. } => continue,
                // A mask is model data, as weights are.
                OperationJson::SoftmaxAverage { mask: true, .. } => {
                    weight_keys.push(format!("{name}.mask"));
                    continue;
                }
                // A constant is its values.
                OperationJson::Constant { .. } => {
                    weight_keys.push(format!("{name}.value"));
                    continue;
                }
                // Its rows, and nothing else.
                OperationJson::Embedding { .. } => {
                    weight_keys.push(format!("{name}.rows"));
                    continue;
                }
                // No wiring either, but two integers for each element.
                OperationJson::Rotary { .. } => {
                    weight_keys.extend(["cos", "sin"].map(|part| format!("{name}.{part}")));
                    continue;
                }
                // No wiring either, but two integers for each channel. A
                // wide tensor's has every scale 1, and none is written.
                OperationJson::LayerNorm { input, .. } => {
                    let parts: &[&str] = match bits_of(input) {
                        INT8_BITS => &["scale", "gain"],
                        _ => &["gain"],
                    };
                    weight_keys.extend(parts.iter().map(|part| format!("{name}.{part}")));
                    continue;
                }
                // A max pooling has wiring and no weights.
                OperationJson::MaxPool2d { .. } => {
                    wiring_keys.push(format!("{name}.unfold_index"));
                    continue;
                }
            };
            weight_keys.extend(["weight", "bias"].map(|part| format!("{name}.{part}")));
            wiring_keys.extend(parts.iter().map(|part| format!("{name}.{part}")));
        }
        let mut weights = Npz::open(&dir.join("weights.npz"))?;
        weights.require_keys(&weight_keys)?;
        let mut wiring = Npz::open(&dir.join("wiring.npz"))?;
        wiring.require_keys(&wiring_keys)?;

        let mut ops: Vec<Op> = Vec::with_capacity(json.operations.len());
        // The shape each operation's output must be declared with.
        let mut output_shapes: Vec<Vec<usize>> = Vec::with_capacity(json.operations.len());
        for op in &json.operations {
            let key = |part: &str| format!("{}.{part}", op.name());
            match op {
                OperationJson::Linear {
                    name,
                    input,
                    output,
                    shift,
                    weight_bits,
                    table,
                } => {
                    let weight_bits = stated_weight_bits(name, *weight_bits)?;
                    let weight = weights.array(&key("weight"), weight_dtype(weight_bits))?;
                    let [n_out, n_in] = weight.shape[..] else {
                        return err(format!("{name}: weight must have shape (n_out, n_in)"));
                    };
                    let bias = weights.array(&key("bias"), DType::I32)?;
                    if bias.shape != [n_out] {
                        return err(format!("{name}: bias must have shape (n_out,)"));
                    }
                    let rows = n_in
                        .checked_mul(n_out)
                        .ok_or_else(|| ModelError("layer is too large".into()))?;

                    let mut read_wiring = |part: &str, dtype| -> Result<Vec<i64>, ModelError> {
                        let array = wiring.array(&key(part), dtype)?;
                        if array.shape != [rows] {
                            return err(format!("{name}: wiring {part} must have shape ({rows},)"));
                        }
                        Ok(array.data)
                    };
                    let weight_index = to_u32_indices(
                        "weight_index",
                        &read_wiring("weight_index", DType::I64)?,
                        rows,
                    )?;
                    let input_index = to_u32_indices(
                        "input_index",
                        &read_wiring("input_index", DType::I64)?,
                        n_in,
                    )?;
                    let reset = read_wiring("reset", DType::U8)?
                        .into_iter()
                        .map(|v| match v {
                            0 => Ok(false),
                            1 => Ok(true),
                            other => err(format!("reset flag must be 0 or 1, got {other}")),
                        })
                        .collect::<Result<Vec<bool>, _>>()?;

                    ops.push(
                        LinearOp::new_wide(
                            name,
                            input,
                            output,
                            n_in,
                            n_out,
                            *shift,
                            // The array's type holds each value in an i16;
                            // the layer checks each against its width.
                            Weights::wide(
                                weight.data.iter().map(|&v| v as i16).collect(),
                                weight_bits,
                            ),
                            bias.data.iter().map(|&v| v as i32).collect(),
                            MacWiring {
                                weight_index,
                                input_index,
                                reset,
                            },
                            table_for(name, table, bits_of(output))?,
                        )?
                        .with_widths(bits_of(input), bits_of(output))?
                        .into(),
                    );
                    output_shapes.push(vec![n_out]);
                }
                OperationJson::Conv2d {
                    name,
                    input,
                    output,
                    shift,
                    weight_bits,
                    table,
                    kernel,
                    stride,
                    padding,
                    groups,
                } => {
                    let [c_in, h, w] = shape_of(input)?[..] else {
                        return err(format!(
                            "{name}: a convolution reads a (channels, height, width) tensor"
                        ));
                    };
                    let weight_bits = stated_weight_bits(name, *weight_bits)?;
                    let weight = weights.array(&key("weight"), weight_dtype(weight_bits))?;
                    let [c_out, weight_c_in, kh, kw] = weight.shape[..] else {
                        return err(format!(
                            "{name}: weight must have shape (c_out, c_in, kernel height, \
                             kernel width)"
                        ));
                    };
                    // The weight holds, for each output channel, the input
                    // channels of its own group.
                    if weight_c_in.checked_mul(*groups) != Some(c_in) || [kh, kw] != *kernel {
                        return err(format!(
                            "{name}: the weight's shape does not match the input's channels, \
                             the declared groups and the declared kernel"
                        ));
                    }
                    let bias = weights.array(&key("bias"), DType::I32)?;
                    if bias.shape != [c_out] {
                        return err(format!("{name}: bias must have shape (c_out,)"));
                    }
                    let shape = ConvShape {
                        c_in,
                        h,
                        w,
                        c_out,
                        kernel: *kernel,
                        stride: *stride,
                        padding: *padding,
                    };
                    let [oh, ow] = shape.output_hw()?;
                    let conv = LinearOp::grouped_conv_wide(
                        name,
                        input,
                        output,
                        shape,
                        *groups,
                        *shift,
                        Weights::wide(weight.data.iter().map(|&v| v as i16).collect(), weight_bits),
                        bias.data.iter().map(|&v| v as i32).collect(),
                        table_for(name, table, bits_of(output))?,
                    )?
                    .with_widths(bits_of(input), bits_of(output))?;
                    // The exporter's wiring, derived from tinygrad's own
                    // movement operations, must be the convolution the
                    // description declares. Without this a description could
                    // say "conv2d" and commit to something else.
                    let exported = wiring.array(&key("unfold_index"), DType::I64)?;
                    if exported.shape != [conv.unfold.len()]
                        || exported
                            .data
                            .iter()
                            .zip(&conv.unfold)
                            .any(|(&got, &want)| got != want as i64)
                    {
                        return err(format!(
                            "{name}: wiring unfold_index is not the wiring of the declared \
                             convolution"
                        ));
                    }
                    ops.push(conv.into());
                    output_shapes.push(vec![c_out, oh, ow]);
                }
                OperationJson::Add {
                    name,
                    inputs: [a, b],
                    output,
                    table,
                    input_shifts,
                    shift,
                } => {
                    let shape = shape_of(a)?;
                    if shape_of(b)? != shape {
                        return err(format!(
                            "{name}: an add needs two tensors of the same shape"
                        ));
                    }
                    let n = shape
                        .iter()
                        .try_fold(1usize, |n, &d| n.checked_mul(d))
                        .ok_or_else(|| ModelError("tensor is too large".into()))?;
                    let table = table_for(name, table, bits_of(output))?;
                    ops.push(
                        AddOp::scaled(name, a, b, output, n, *input_shifts, *shift, table)?
                            .with_widths([bits_of(a), bits_of(b)], bits_of(output))?
                            .into(),
                    );
                    output_shapes.push(shape.to_vec());
                }
                OperationJson::Product {
                    name,
                    inputs: [a, b],
                    output,
                    shift,
                    table,
                } => {
                    let shape = shape_of(a)?;
                    if shape_of(b)? != shape {
                        return err(format!(
                            "{name}: a product needs two tensors of the same shape"
                        ));
                    }
                    let n = shape
                        .iter()
                        .try_fold(1usize, |n, &d| n.checked_mul(d))
                        .ok_or_else(|| ModelError("tensor is too large".into()))?;
                    let table = table_for(name, table, bits_of(output))?;
                    ops.push(
                        ProductOp::new(name, a, b, output, n, *shift, table)?
                            .with_bits(bits_of(output))?
                            .into(),
                    );
                    output_shapes.push(shape.to_vec());
                }
                OperationJson::Embedding {
                    name,
                    input,
                    output,
                    pad,
                } => {
                    let &[tokens] = shape_of(input)? else {
                        return err(format!("{name}: an embedding reads ids of shape (tokens,)"));
                    };
                    let rows = weights.array(&key("rows"), DType::I8)?;
                    let [vocab, channels] = rows.shape[..] else {
                        return err(format!(
                            "{name}: its rows must have shape (vocabulary, channels)"
                        ));
                    };
                    let rows = rows.data.iter().map(|&v| v as i8).collect();
                    let mut embedding =
                        EmbeddingOp::new(name, input, output, [vocab, channels], tokens, rows)?;
                    if let Some(pad) = *pad {
                        embedding = embedding.with_pad(pad)?;
                    }
                    ops.push(embedding.into());
                    output_shapes.push(vec![channels, 1, tokens]);
                }
                OperationJson::Rotary {
                    name,
                    input,
                    output,
                    shift,
                    half,
                    table,
                } => {
                    let [channels, h, w] = shape_of(input)?[..] else {
                        return err(format!(
                            "{name}: a rotary reads a (channels, height, width) tensor"
                        ));
                    };
                    let positions = h
                        .checked_mul(w)
                        .ok_or_else(|| ModelError("tensor is too large".into()))?;
                    let mut read = |part: &str| -> Result<Vec<i32>, ModelError> {
                        let array = weights.array(&key(part), DType::I32)?;
                        if array.shape != [channels, h, w] {
                            return err(format!(
                                "{name}: its {part} must have the input's shape ({channels}, {h}, \
                                 {w})"
                            ));
                        }
                        Ok(array.data.iter().map(|&v| v as i32).collect())
                    };
                    let (cos, sin) = (read("cos")?, read("sin")?);
                    ops.push(
                        RotaryOp::new(
                            name,
                            input,
                            output,
                            [channels, positions],
                            *half,
                            *shift,
                            [cos, sin],
                            int8_table(table)?,
                        )?
                        .into(),
                    );
                    output_shapes.push(vec![channels, h, w]);
                }
                OperationJson::MaxPool2d {
                    name,
                    input,
                    output,
                    table,
                    kernel,
                    stride,
                    padding,
                } => {
                    let [c, h, w] = shape_of(input)?[..] else {
                        return err(format!(
                            "{name}: a max pooling reads a (channels, height, width) tensor"
                        ));
                    };
                    let shape = ConvShape {
                        c_in: c,
                        h,
                        w,
                        c_out: c,
                        kernel: *kernel,
                        stride: *stride,
                        padding: *padding,
                    };
                    let [oh, ow] = shape.output_hw()?;
                    let pool = MaxPoolOp::new(name, input, output, shape, int8_table(table)?)?;
                    // As for a convolution: the exporter's wiring must be
                    // the pooling the description declares.
                    let exported = wiring.array(&key("unfold_index"), DType::I64)?;
                    if exported.shape != [pool.unfold.len()]
                        || exported
                            .data
                            .iter()
                            .zip(&pool.unfold)
                            .any(|(&got, &want)| got != want as i64)
                    {
                        return err(format!(
                            "{name}: wiring unfold_index is not the wiring of the declared \
                             max pooling"
                        ));
                    }
                    ops.push(pool.into());
                    output_shapes.push(vec![c, oh, ow]);
                }
                OperationJson::ChannelDot {
                    name,
                    inputs: [a, b],
                    output,
                    shift,
                    table,
                    groups,
                } => {
                    let sides = [shape_of(a)?, shape_of(b)?];
                    let [&[c_a, h_a, w_a], &[c_b, h_b, w_b]] = sides else {
                        return err(format!(
                            "{name}: a channel dot reads two (channels, height, width) tensors"
                        ));
                    };
                    if c_a != c_b {
                        return err(format!(
                            "{name}: a channel dot needs two tensors with the same channels, not \
                             {c_a} and {c_b}"
                        ));
                    }
                    let (Some(p_a), Some(p_b)) = (h_a.checked_mul(w_a), h_b.checked_mul(w_b))
                    else {
                        return err("tensor is too large");
                    };
                    let table = int8_table(table)?;
                    let positions = [p_a, p_b];
                    ops.push(
                        DotOp::new(name, a, b, output, c_a, *groups, positions, *shift, table)?
                            .into(),
                    );
                    output_shapes.push(vec![*groups, p_a, p_b]);
                }
                OperationJson::SoftmaxAverage {
                    name,
                    inputs: [scores, values],
                    output,
                    weights: exponential,
                    table,
                    mask,
                    padded,
                } => {
                    let sides = [shape_of(scores)?, shape_of(values)?, shape_of(output)?];
                    let [&[groups, queries, keys], &[channels, h, w], &[_, oh, ow]] = sides else {
                        return err(format!(
                            "{name}: a softmax reads scores of shape (groups, queries, keys) and \
                             values of shape (channels, height, width), and writes a tensor of \
                             shape (channels, height, width)"
                        ));
                    };
                    if h.checked_mul(w) != Some(keys) {
                        return err(format!(
                            "{name}: a softmax over {keys} scores needs values at as many \
                             positions"
                        ));
                    }
                    // How the output's positions are arranged is for its
                    // readers; here only their number matters.
                    if oh.checked_mul(ow) != Some(queries) {
                        return err(format!(
                            "{name}: a softmax with {queries} rows of scores writes as many \
                             positions"
                        ));
                    }
                    let mut softmax = SoftmaxOp::new(
                        name,
                        [scores, values],
                        output,
                        channels,
                        groups,
                        [queries, keys],
                        exponential.clone(),
                        int8_table(table)?,
                    )?;
                    if *mask {
                        let mask = weights.array(&key("mask"), DType::U8)?;
                        if mask.shape != [queries, keys] {
                            return err(format!(
                                "{name}: its mask must have shape ({queries}, {keys})"
                            ));
                        }
                        softmax =
                            softmax.with_mask(mask.data.iter().map(|&m| m as u8).collect())?;
                    }
                    if *padded {
                        softmax = softmax.with_padding()?;
                    }
                    ops.push(softmax.into());
                    output_shapes.push(vec![channels, oh, ow]);
                }
                OperationJson::LayerNorm {
                    name,
                    input,
                    output,
                    shift,
                    table,
                } => {
                    let [channels, h, w] = shape_of(input)?[..] else {
                        return err(format!(
                            "{name}: a layer normalization reads a (channels, height, width) tensor"
                        ));
                    };
                    let Some(positions) = h.checked_mul(w) else {
                        return err("tensor is too large");
                    };
                    let mut read = |part: &str| -> Result<Vec<i32>, ModelError> {
                        let array = weights.array(&key(part), DType::I32)?;
                        if array.shape != [channels] {
                            return err(format!("{name}: {part} must have shape ({channels},)"));
                        }
                        Ok(array.data.iter().map(|&v| v as i32).collect())
                    };
                    let table = int8_table(table)?;
                    let norm = match bits_of(input) {
                        INT8_BITS => {
                            let (scale, gain) = (read("scale")?, read("gain")?);
                            NormOp::new(name, input, output, positions, scale, gain, *shift, table)?
                        }
                        bits => {
                            let gain = read("gain")?;
                            NormOp::wide(name, input, output, positions, gain, *shift, bits, table)?
                        }
                    };
                    ops.push(norm.into());
                    output_shapes.push(vec![channels, h, w]);
                }
                OperationJson::Concat {
                    name,
                    inputs,
                    output,
                    axis,
                } => {
                    let sides = inputs
                        .iter()
                        .map(|input| match shape_of(input)? {
                            &[c, h, w] => Ok([c, h, w]),
                            _ => err(format!("{name}: a join {THREE_AXES}")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let matrices = inputs
                        .iter()
                        .zip(&sides)
                        .map(|(input, &[c, h, w])| {
                            let positions = check_tensor_len(name, h, w)?;
                            Ok((input.as_str(), c, positions))
                        })
                        .collect::<Result<Vec<_>, ModelError>>()?;
                    let copy = CopyOp::concat(name, &matrices, output, *axis)?;
                    let shape = match axis {
                        // The positions stay as they are, so they must be
                        // arranged alike.
                        Axis::Channels => {
                            let [_, h, w] = sides[0];
                            if sides.iter().any(|side| side[1..] != [h, w]) {
                                return err(format!(
                                    "{name}: tensors joined by their channels must have one \
                                     height and width"
                                ));
                            }
                            vec![sides.iter().map(|side| side[0]).sum(), h, w]
                        }
                        Axis::Positions => {
                            let positions = matrices.iter().map(|&(_, _, p)| p).sum();
                            arranged(name, shape_of(output)?, sides[0][0], positions)?
                        }
                    };
                    ops.push(copy.into());
                    output_shapes.push(shape);
                }
                OperationJson::Take {
                    name,
                    input,
                    output,
                    axis,
                    start,
                    stop,
                } => {
                    let [c, h, w] = shape_of(input)?[..] else {
                        return err(format!("{name}: taking a part {THREE_AXES}"));
                    };
                    let matrix = [c, check_tensor_len(name, h, w)?];
                    let copy = CopyOp::take(name, input, matrix, output, *axis, *start..*stop)?;
                    let taken = stop - start;
                    let shape = match axis {
                        Axis::Channels => vec![taken, h, w],
                        Axis::Positions => arranged(name, shape_of(output)?, c, taken)?,
                    };
                    ops.push(copy.into());
                    output_shapes.push(shape);
                }
                OperationJson::Argmax {
                    name,
                    input,
                    output,
                    weight_bits,
                } => {
                    let [channels, h, w] = shape_of(input)?[..] else {
                        return err(format!(
                            "{name}: an argmax reads a (channels, height, width) tensor"
                        ));
                    };
                    let weight_bits = stated_weight_bits(name, *weight_bits)?;
                    let weight = weights.array(&key("weight"), weight_dtype(weight_bits))?;
                    let [choices, weight_channels] = weight.shape[..] else {
                        return err(format!(
                            "{name}: weight must have shape (choices, channels)"
                        ));
                    };
                    if weight_channels != channels {
                        return err(format!(
                            "{name}: the weight's shape does not match the input's channels"
                        ));
                    }
                    let bias = weights.array(&key("bias"), DType::I32)?;
                    if bias.shape != [choices] {
                        return err(format!("{name}: bias must have shape (choices,)"));
                    }
                    let argmax = ArgmaxOp::new(
                        name,
                        input,
                        output,
                        [channels, h, w],
                        choices,
                        Weights::wide(weight.data.iter().map(|&v| v as i16).collect(), weight_bits),
                        bias.data.iter().map(|&v| v as i32).collect(),
                        bits_of(input),
                    )?;
                    ops.push(argmax.into());
                    // An id for each place, in the shape of what it read
                    // less the channels.
                    output_shapes.push(vec![h, w]);
                }
                OperationJson::Constant { name, output } => {
                    let value = weights.array(&key("value"), DType::I8)?;
                    if value.shape.len() != 3 {
                        return err(format!(
                            "{name}: a constant has shape (channels, height, width)"
                        ));
                    }
                    let values = value.data.iter().map(|&v| v as i8).collect();
                    ops.push(ConstantOp::new(name, output, values)?.into());
                    output_shapes.push(value.shape.clone());
                }
            }
        }
        // A segment of a chain may begin at a wide tensor, and says so.
        let input_bits = input_of(&ops).map_or(INT8_BITS, |(name, _)| bits_of(name));
        if json.tensors.iter().skip(1).any(|tensor| tensor.padded) {
            return err("only a model's input says it is a part of a padded text");
        }
        let model = match json.tensors.first().is_some_and(|tensor| tensor.padded) {
            true => Self::part_of_text(ops, input_bits)?,
            false => Self::reading(ops, input_bits)?,
        };

        // The tensor list must declare exactly the model's tensors, each
        // with the shape its operation gives it.
        if json.tensors.len() != model.ops.len() + 1 {
            return err(format!(
                "model.json declares {} tensors, the operations use {}",
                json.tensors.len(),
                model.ops.len() + 1
            ));
        }
        let input_shape = shape_of(model.input_name())?;
        let input_len = input_shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d));
        if input_len != Some(model.n_in()) || !matches!(input_shape.len(), 1 | 3) {
            return err(format!(
                "tensor {:?} must have {} elements, in one dimension or three",
                model.input_name(),
                model.n_in()
            ));
        }
        for (op, shape) in model.ops.iter().zip(&output_shapes) {
            if shape_of(op.output())? != shape {
                return err(format!(
                    "tensor {:?} must have shape {shape:?}",
                    op.output()
                ));
            }
        }
        // Each tensor is declared with the width its operation writes, which
        // is the width its readers were made for.
        for t in 0..=model.ops.len() {
            let (name, bits) = (model.tensor_name(t), model.tensor_bits(t));
            if bits_of(name) != bits {
                return err(format!(
                    "tensor {name:?} is declared {} bits wide, and is written {bits} bits wide",
                    bits_of(name)
                ));
            }
        }
        if json.quantization != model.quantization() {
            return err(format!(
                "model.json has quantization {:?}, and a model {} wide tensors and {} a weight \
                 wider than 8 bits is of {:?}",
                json.quantization,
                if model.is_wide() { "with" } else { "without" },
                if model.has_wide_weights() {
                    "with"
                } else {
                    "without"
                },
                model.quantization()
            ));
        }
        // The output says how many it was chosen among exactly when the model
        // ends in an argmax, and no other tensor says so.
        for tensor in &json.tensors {
            let want = (tensor.name == model.output_name())
                .then_some(model.choices())
                .flatten();
            if tensor.choices != want {
                return err(format!(
                    "tensor {:?} must declare choices of {want:?}, as the model's argmax writes \
                     it, not {:?}",
                    tensor.name, tensor.choices
                ));
            }
        }
        // The input says it is token ids, and of which vocabulary, exactly
        // when the model's embeddings read it.
        for tensor in &json.tensors {
            let want = (tensor.name == model.input_name())
                .then_some(model.vocab())
                .flatten();
            if tensor.vocab != want {
                return err(format!(
                    "tensor {:?} must declare a vocabulary of {want:?}, as the model's \
                     embeddings read it, not {:?}",
                    tensor.name, tensor.vocab
                ));
            }
        }
        Ok(model)
    }
}

/// The public statement of one inference: the model's input and the output
/// the prover claims for it. The input is int8 values, or token ids for a
/// model whose input is ids. A segment of a chain may begin or end at a wide
/// tensor, whose values are of its width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicIo {
    pub input: Vec<i32>,
    pub output: Vec<i32>,
    /// For a part of a padded model that does not read the ids, the text's
    /// length, which its statement gives. None for every other model: one
    /// that reads ids finds the length from them.
    pub length: Option<usize>,
}

impl PublicIo {
    /// Reads `io.npz`. A tensor of 8 bits must be int8 by element type, which
    /// is the range check on it, and one of 9 to 16 bits int16 and inside its
    /// width; unless `vocab` says the input is token ids: then it is int32,
    /// each id at least 0 and below `vocab`. Both must have the given lengths.
    pub fn load(
        path: &Path,
        input: (&str, usize, Option<usize>, u32),
        output: (&str, usize, u32),
    ) -> Result<Self, ModelError> {
        Self::load_text(path, input, output, None)
    }

    /// [`Self::load`] for a statement read as `widths` says: its output is
    /// ids where `widths.output_vocab` says so, and it gives a text's length
    /// where `widths.tokens` does.
    pub fn load_as(
        path: &Path,
        (input, input_len): (&str, usize),
        (output, output_len): (&str, usize),
        widths: crate::commitment::PublicWidths,
    ) -> Result<Self, ModelError> {
        Self::load_ids(
            path,
            (input, input_len, widths.vocab, widths.input_bits),
            (output, output_len, widths.output_bits),
            widths.tokens,
            widths.output_vocab,
        )
    }

    /// [`Self::load`] for a part of a padded model of `tokens` positions,
    /// whose statement gives the text's length: `io.npz` then also holds
    /// `length`, int32 of shape (1,), from 1 to `tokens`.
    pub fn load_text(
        path: &Path,
        input: (&str, usize, Option<usize>, u32),
        output: (&str, usize, u32),
        tokens: Option<usize>,
    ) -> Result<Self, ModelError> {
        Self::load_ids(path, input, output, tokens, None)
    }

    /// [`Self::load_text`] for a model that may end in an argmax among
    /// `choices`: its output is then ids, int32, each at least 0 and below
    /// `choices`, as an input of token ids is.
    pub fn load_ids(
        path: &Path,
        (input, input_len, vocab, input_bits): (&str, usize, Option<usize>, u32),
        (output, output_len, output_bits): (&str, usize, u32),
        tokens: Option<usize>,
        choices: Option<usize>,
    ) -> Result<Self, ModelError> {
        let mut io = Npz::open(path)?;
        let mut keys = vec![input.to_string(), output.to_string()];
        if tokens.is_some() {
            keys.push(LENGTH_KEY.to_string());
        }
        io.require_keys(&keys)?;
        let length = match tokens {
            None => None,
            Some(tokens) => {
                let array = io.array(LENGTH_KEY, DType::I32)?;
                match (array.shape.as_slice(), array.data.as_slice()) {
                    ([1], &[n]) if (1..=tokens as i64).contains(&n) => Some(n as usize),
                    _ => {
                        return err(format!(
                            "{LENGTH_KEY} is the text's length, one int32 from 1 to {tokens}"
                        ))
                    }
                }
            }
        };
        let mut read = |name: &str, len: usize, dtype| -> Result<Vec<i64>, ModelError> {
            let array = io.array(name, dtype)?;
            if array.shape != [len] {
                return err(format!("public tensor {name:?} must have shape ({len},)"));
            }
            Ok(array.data)
        };
        // A tensor of 8 bits is int8, which is its range check, and a wide
        // one int16, checked against its width.
        let dtype = |bits: u32| match bits {
            INT8_BITS => DType::I8,
            _ => DType::I16,
        };
        let within = |name: &str, bits: u32, values: Vec<i64>| -> Result<Vec<i64>, ModelError> {
            let (low, high) = bits_range(bits);
            if let Some(v) = values.iter().find(|&&v| !(low..=high).contains(&v)) {
                return err(format!(
                    "public tensor {name:?} is {bits} bits wide, and holds {v}"
                ));
            }
            Ok(values)
        };
        check_bits(input, input_bits)?;
        check_bits(output, output_bits)?;
        let input = match vocab {
            Some(vocab) => {
                let ids = read(input, input_len, DType::I32)?;
                if let Some(id) = ids.iter().find(|&&id| !(0..vocab as i64).contains(&id)) {
                    return err(format!(
                        "token id {id} is outside the vocabulary of {vocab} tokens"
                    ));
                }
                ids
            }
            None => within(
                input,
                input_bits,
                read(input, input_len, dtype(input_bits))?,
            )?,
        };
        let output = match choices {
            Some(choices) => {
                let ids = read(output, output_len, DType::I32)?;
                if let Some(id) = ids.iter().find(|&&id| !(0..choices as i64).contains(&id)) {
                    return err(format!(
                        "id {id} is not one of the {choices} an argmax chooses among"
                    ));
                }
                ids
            }
            None => within(
                output,
                output_bits,
                read(output, output_len, dtype(output_bits))?,
            )?,
        };
        let narrow = |values: Vec<i64>| values.into_iter().map(|v| v as i32).collect();
        Ok(Self {
            input: narrow(input),
            output: narrow(output),
            length,
        })
    }
}

/// The values one inference supplies for one operation, one entry per
/// output element.
///
/// Everything here is taken as given. The prover does not recompute any of
/// it, so a wrong value reaches the constraints instead of being silently
/// repaired.
///
/// An add has no accumulator and no rescale: its `acc`, `q` and `r` are
/// empty. What it saturates is the sum of its inputs, which is not a value
/// the prover supplies. A join, a part and a constant have `y` and nothing
/// else.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerWitness {
    /// The accumulators.
    pub acc: Vec<i64>,
    /// Rescale hints: `acc + 2^(s-1) = q * 2^s + r`.
    pub q: Vec<i64>,
    pub r: Vec<i64>,
    /// Saturate hints: 1 where the value is below -128, 1 where it is above
    /// 127, and how far past the bound it is. For a wide output, the bounds
    /// of its width.
    pub b_lo: Vec<i64>,
    pub b_hi: Vec<i64>,
    pub d: Vec<i64>,
    /// The value the activation is applied to: the saturated value, or a
    /// max pooling's maximum.
    pub pre: Vec<i64>,
    /// The operation's output tensor, after the activation.
    pub y: Vec<i64>,
    /// A max pooling's hint: which element of its window each maximum is,
    /// counted along the kernel's rows. Where several elements hold the
    /// maximum, any of them will do. A softmax's likewise: which score of
    /// its row each maximum is, one for each row of scores. Empty for any
    /// other operation.
    pub arg: Vec<i64>,
    /// A softmax's, and empty for any other operation: the largest score of
    /// each row, the weight of every score, and the sum of each row's
    /// weights.
    ///
    /// A softmax's `acc` is its weighted sums, `pre` the rounded averages
    /// and `r` the remainders of the division:
    /// `2 * acc + total = pre * 2 * total + r`. Its `q` is empty, because
    /// the average is the quotient.
    pub max: Vec<i64>,
    pub weight: Vec<i64>,
    pub total: Vec<i64>,
    /// A layer normalization's, one for each position, and empty for any
    /// other operation: the sum of its scaled channels, the sum of their
    /// squares, and the root of the variance they give, rounded down.
    ///
    /// Its `pre` is the saturated quotient. The remainder follows from the
    /// rest, and is not a hint.
    pub sum: Vec<i64>,
    pub squares: Vec<i64>,
    pub root: Vec<i64>,
}

/// The saturate hints and the saturated value for a value `q`, saturated at
/// the bounds of `bits` bits.
fn saturate_hints(q: i64, bits: u32) -> (i64, i64, i64, i64) {
    let (low, high) = bits_range(bits);
    let d = match q {
        q if q > high => q - high - 1,
        q if q < low => low - 1 - q,
        _ => 0,
    };
    ((q < low) as i64, (q > high) as i64, d, q.clamp(low, high))
}

/// Values that are int8, as an operation that reads int8 alone takes them.
fn int8_values(values: &[i64]) -> Vec<i8> {
    values.iter().map(|&v| v as i8).collect()
}

impl LayerWitness {
    fn from_values(op: &Op, acc: Vec<i64>, q: Vec<i64>, r: Vec<i64>, sums: &[i64]) -> Self {
        let bits = op.activation().expect("an operation that saturates").bits();
        let hints: Vec<_> = sums.iter().map(|&q| saturate_hints(q, bits)).collect();
        let pre: Vec<i64> = hints.iter().map(|h| h.3).collect();
        Self {
            acc,
            q,
            r,
            b_lo: hints.iter().map(|h| h.0).collect(),
            b_hi: hints.iter().map(|h| h.1).collect(),
            d: hints.iter().map(|h| h.2).collect(),
            y: pre.iter().map(|&v| op.activate(v)).collect(),
            pre,
            ..Self::default()
        }
    }

    /// Everything that follows from an operation's accumulators: the
    /// rescale, the saturation and the activation.
    pub fn from_accumulators(op: &Op, acc: Vec<i64>) -> Self {
        let (shift, _) = op.rescale().expect("an operation that rescales");
        let (half, scale) = (1i64 << (shift - 1), 1i64 << shift);
        // Euclidean division by a positive number floors, as the spec does.
        let q: Vec<i64> = acc.iter().map(|&a| (a + half).div_euclid(scale)).collect();
        let r: Vec<i64> = acc.iter().map(|&a| (a + half).rem_euclid(scale)).collect();
        Self::from_values(op, acc, q.clone(), r, &q)
    }

    /// Everything that follows from a softmax's weights: the totals, the
    /// weighted sums, the division and the activation.
    pub fn from_softmax_weights(
        op: &SoftmaxOp,
        values: &[i8],
        max: Vec<i64>,
        arg: Vec<i64>,
        weight: Vec<i64>,
    ) -> Self {
        let total: Vec<i64> = weight
            .chunks_exact(op.keys)
            .map(|w| w.iter().sum())
            .collect();
        let acc = op.accumulate(&weight, values);
        let (pre, r): (Vec<i64>, Vec<i64>) = acc
            .iter()
            .enumerate()
            .map(|(out, &acc)| {
                let total = total[op.run_of(out)];
                let (dividend, divisor) = (2 * acc + total, 2 * total);
                (dividend.div_euclid(divisor), dividend.rem_euclid(divisor))
            })
            .unzip();
        Self {
            acc,
            r,
            y: pre
                .iter()
                .map(|&v| op.table[(v + 128) as usize] as i64)
                .collect(),
            pre,
            max,
            arg,
            weight,
            total,
            ..Self::default()
        }
    }

    /// Everything that follows from the sums and roots of a layer
    /// normalization's positions: the division, the saturation and the
    /// activation.
    pub fn from_norm_sums(op: &NormOp, x: &[i64], sums: Vec<NormSums>) -> Self {
        assert_eq!((x.len(), sums.len()), (op.n(), op.positions));
        let pre: Vec<i64> = x
            .iter()
            .enumerate()
            .map(|(at, &x)| {
                let (k, position) = (at / op.positions, at % op.positions);
                let NormSums { sum, root, .. } = sums[position];
                let divisor = op.divisor(root);
                let numerator = op.deviation(k, x, sum, root) * op.gain[k] as i64;
                (2 * numerator + divisor)
                    .div_euclid(2 * divisor)
                    .clamp(-128, 127)
            })
            .collect();
        Self {
            y: pre
                .iter()
                .map(|&v| op.table[(v + 128) as usize] as i64)
                .collect(),
            pre,
            sum: sums.iter().map(|s| s.sum).collect(),
            squares: sums.iter().map(|s| s.squares).collect(),
            root: sums.iter().map(|s| s.root).collect(),
            ..Self::default()
        }
    }

    /// What the quantization spec defines for this operation on the tensors
    /// it reads, in the order it reads them. Each must be of the width the
    /// operation reads.
    pub fn honest<T: Copy + Into<i64>>(op: &Op, inputs: &[&[T]]) -> Self {
        Self::honest_in(op, inputs, None)
    }

    /// [`Self::honest`] in a padded model, whose text is `length` tokens: a
    /// padded softmax needs it.
    pub fn honest_in<T: Copy + Into<i64>>(op: &Op, inputs: &[&[T]], length: Option<usize>) -> Self {
        let wide: Vec<Vec<i64>> = inputs
            .iter()
            .map(|input| input.iter().map(|&v| v.into()).collect())
            .collect();
        let int8: Vec<Vec<i8>> = wide.iter().map(|input| int8_values(input)).collect();
        let (inputs, wide) = (&int8, &wide);
        match op {
            Op::Linear(linear) => Self::from_accumulators(op, linear.accumulate(&wide[0])),
            Op::Add(add) => {
                assert!(wide[0].len() == add.n && wide[1].len() == add.n);
                let sums: Vec<i64> = wide[0]
                    .iter()
                    .zip(&wide[1])
                    .map(|(&a, &b)| add.sum(a, b))
                    .collect();
                if !add.is_scaled() {
                    return Self::from_values(op, vec![], vec![], vec![], &sums);
                }
                // The sum is an accumulator, rescaled as a layer's is.
                Self::from_accumulators(op, sums)
            }
            Op::Dot(dot) => Self::from_accumulators(op, dot.accumulate(&inputs[0], &inputs[1])),
            Op::Rotary(rotary) => Self::from_accumulators(op, rotary.accumulate(&inputs[0])),
            Op::Embedding(_) => unreachable!("an embedding reads token ids: see ModelWitness"),
            Op::Product(product) => {
                assert!(inputs[0].len() == product.n && inputs[1].len() == product.n);
                let products = inputs[0]
                    .iter()
                    .zip(&inputs[1])
                    .map(|(&a, &b)| ProductOp::product(a, b))
                    .collect();
                Self::from_accumulators(op, products)
            }
            Op::MaxPool(pool) => {
                let (pre, arg) = pool.pool(&inputs[0]);
                Self {
                    y: pre.iter().map(|&v| op.activate(v)).collect(),
                    pre,
                    arg,
                    ..Self::default()
                }
            }
            Op::Softmax(softmax) => {
                // Over the keys the mask keeps: the largest score, the first
                // kept key that has it, and the weights. A key it drops has
                // weight 0.
                let (max, arg): (Vec<i64>, Vec<i64>) = inputs[0]
                    .chunks_exact(softmax.keys)
                    .enumerate()
                    .map(|(run, row)| {
                        let query = run % softmax.queries;
                        let kept =
                            || (0..softmax.keys).filter(move |&j| softmax.takes(query, j, length));
                        let max = kept().map(|j| row[j]).max().expect("a query keeps a key");
                        let arg = kept().find(|&j| row[j] == max).unwrap();
                        (max as i64, arg as i64)
                    })
                    .unzip();
                let weight = inputs[0]
                    .iter()
                    .enumerate()
                    .map(|(at, &s)| {
                        if !softmax.takes_score(at, length) {
                            return 0;
                        }
                        let distance = max[at / softmax.keys] - s as i64;
                        softmax.weights[distance as usize] as i64
                    })
                    .collect();
                Self::from_softmax_weights(softmax, &inputs[1], max, arg, weight)
            }
            Op::Norm(norm) => {
                let sums = (0..norm.positions)
                    .map(|position| norm.sums(&wide[0], position))
                    .collect();
                Self::from_norm_sums(norm, &wide[0], sums)
            }
            // A join or a part copies values of any width.
            Op::Copy(copy) => Self {
                y: copy
                    .sources
                    .iter()
                    .map(|&(input, at)| wide[input][at])
                    .collect(),
                ..Self::default()
            },
            Op::Constant(constant) => Self {
                y: constant.values.iter().map(|&v| v as i64).collect(),
                ..Self::default()
            },
            // Its accumulators, and the ids it picks: nothing is rescaled.
            Op::Argmax(argmax) => {
                let acc = argmax.accumulate(&wide[0]);
                Self {
                    y: argmax.choose(&acc),
                    acc,
                    ..Self::default()
                }
            }
        }
    }
}

/// The values one inference supplies: the model's input and every
/// operation's witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelWitness {
    /// The model's input tensor.
    pub x: Vec<i64>,
    pub layers: Vec<LayerWitness>,
    /// For a part of a padded model that does not read the ids, the text's
    /// length. None for every other model.
    pub length: Option<usize>,
}

/// The key of a text's length in the `io.npz` of a part of a padded model.
pub const LENGTH_KEY: &str = "length";

impl ModelWitness {
    /// The witness the quantization spec defines for input `x`.
    pub fn honest(model: &Model, x: &[i8]) -> Self {
        Self::honest_from(model, x, 0, &[])
    }

    /// The same for a model whose input is token ids.
    pub fn honest_ids(model: &Model, ids: &[i64]) -> Self {
        Self::honest_from_input(model, ids.to_vec(), 0, &[])
    }

    /// The same, with the first `from` operations' witnesses given and the
    /// rest computed honestly from what those say their outputs are.
    pub fn honest_from(model: &Model, x: &[i8], from: usize, given: &[LayerWitness]) -> Self {
        let x = x.iter().map(|&v| v as i64).collect();
        Self::honest_from_input(model, x, from, given)
    }

    /// [`Self::honest_from`] for an input of either kind: int8 values, or
    /// token ids, which only embeddings read.
    pub fn honest_from_input(
        model: &Model,
        x: Vec<i64>,
        from: usize,
        given: &[LayerWitness],
    ) -> Self {
        Self::honest_from_text(model, x, from, given, None)
    }

    /// [`Self::honest_from_input`] for a part of a padded model that does
    /// not read the ids, given the text's `length`.
    pub fn honest_from_text(
        model: &Model,
        x: Vec<i64>,
        from: usize,
        given: &[LayerWitness],
        given_length: Option<usize>,
    ) -> Self {
        assert_eq!(given.len(), from);
        let length = model.text_length(&x).or(given_length);
        let mut tensors: Vec<Vec<i64>> = vec![x.clone()];
        let mut layers = given.to_vec();
        tensors.extend(given.iter().map(|layer| layer.y.clone()));
        for (k, op) in model.ops.iter().enumerate().skip(from) {
            let layer = match op {
                Op::Embedding(embedding) => LayerWitness {
                    y: embedding.gather(&x),
                    ..LayerWitness::default()
                },
                _ => {
                    let inputs: Vec<&[i64]> = model
                        .inputs(k)
                        .iter()
                        .map(|&t| tensors[t].as_slice())
                        .collect();
                    LayerWitness::honest_in(op, &inputs, length)
                }
            };
            tensors.push(layer.y.clone());
            layers.push(layer);
        }
        Self {
            x,
            layers,
            length: given_length,
        }
    }

    /// Tensor `t` as this witness has it: the model input, or the output of
    /// operation `t - 1`.
    pub fn tensor(&self, t: usize) -> &[i64] {
        match t {
            0 => &self.x,
            _ => &self.layers[t - 1].y,
        }
    }

    /// The public statement this witness supports.
    pub fn public_io(&self) -> PublicIo {
        let last = &self.layers[self.layers.len() - 1];
        PublicIo {
            input: self.x.iter().map(|&v| v as i32).collect(),
            output: last.y.iter().map(|&v| v as i32).collect(),
            length: self.length,
        }
    }

    pub fn load(dir: &Path, model: &Model) -> Result<Self, ModelError> {
        const LINEAR_HINTS: [&str; 6] = ["acc", "q", "r", "b_lo", "b_hi", "d"];
        const ADD_HINTS: [&str; 3] = ["b_lo", "b_hi", "d"];
        const MAX_POOL_HINTS: [&str; 1] = ["arg"];
        const SOFTMAX_HINTS: [&str; 6] = ["acc", "r", "max", "arg", "weight", "total"];
        const NORM_HINTS: [&str; 3] = ["sum", "squares", "root"];
        const ARGMAX_HINTS: [&str; 1] = ["acc"];
        let hints = |op: &Op| -> &'static [&'static str] {
            match op {
                Op::Argmax(_) => &ARGMAX_HINTS,
                Op::Linear(_) | Op::Dot(_) | Op::Product(_) | Op::Rotary(_) => &LINEAR_HINTS,
                // An add with shifts has an accumulator and a rescale.
                Op::Add(add) if add.is_scaled() => &LINEAR_HINTS,
                Op::Add(_) => &ADD_HINTS,
                Op::MaxPool(_) => &MAX_POOL_HINTS,
                Op::Softmax(_) => &SOFTMAX_HINTS,
                Op::Norm(_) => &NORM_HINTS,
                Op::Copy(_) | Op::Constant(_) | Op::Embedding(_) => &[],
            }
        };
        // A hint has an entry for each output element, but for some of a
        // softmax's and for a layer normalization's.
        let len = |op: &Op, part: &str| match (op, part) {
            (Op::Softmax(op), "max" | "arg" | "total") => op.runs(),
            (Op::Softmax(op), "weight") => op.runs() * op.keys,
            (Op::Norm(op), _) => op.positions,
            // An accumulator for each output at each position.
            (Op::Argmax(op), _) => op.layer.n_out,
            _ => op.n_out(),
        };
        let mut witness = Npz::open(&dir.join("witness.npz"))?;
        let mut expected = vec![model.input_name().to_string()];
        for op in &model.ops {
            expected.push(op.output().to_string());
            // What an activation reads, for an operation that has one.
            if op.activation().is_some() {
                expected.push(format!("{}.pre", op.name()));
            }
            expected.extend(hints(op).iter().map(|part| format!("{}.{part}", op.name())));
        }
        witness.require_keys(&expected)?;
        let mut read = |key: String, dtype, len: usize| -> Result<Vec<i64>, ModelError> {
            let array = witness.array(&key, dtype)?;
            if array.shape != [len] {
                return err(format!("witness array {key:?} must have shape ({len},)"));
            }
            Ok(array.data)
        };
        // Token ids are int32, int8 values int8, and a wide input int16.
        let input_type = match (model.vocab(), model.input_bits()) {
            (Some(_), _) => DType::I32,
            (None, INT8_BITS) => DType::I8,
            (None, _) => DType::I16,
        };
        let x = read(model.input_name().to_string(), input_type, model.n_in())?;
        let mut layers = Vec::with_capacity(model.ops.len());
        for (k, op) in model.ops.iter().enumerate() {
            // A wide tensor is int16, and so is what its writer saturates.
            // An argmax's ids are int32.
            let values = match (op, model.tensor_bits(k + 1)) {
                (Op::Argmax(_), _) => DType::I32,
                (_, INT8_BITS) => DType::I8,
                _ => DType::I16,
            };
            let n = op.n_out();
            let key = |part: &str| format!("{}.{part}", op.name());
            let mut hint = |part: &str| -> Result<Vec<i64>, ModelError> {
                if hints(op).contains(&part) {
                    read(key(part), DType::I64, len(op, part))
                } else {
                    Ok(vec![])
                }
            };
            let (acc, q, r) = (hint("acc")?, hint("q")?, hint("r")?);
            let (b_lo, b_hi, d) = (hint("b_lo")?, hint("b_hi")?, hint("d")?);
            let arg = hint("arg")?;
            let (max, weight, total) = (hint("max")?, hint("weight")?, hint("total")?);
            let (sum, squares, root) = (hint("sum")?, hint("squares")?, hint("root")?);
            layers.push(LayerWitness {
                y: read(op.output().to_string(), values, n)?,
                pre: match op.activation() {
                    Some(_) => read(key("pre"), values, n)?,
                    None => vec![],
                },
                acc,
                q,
                r,
                b_lo,
                b_hi,
                d,
                arg,
                max,
                weight,
                total,
                sum,
                squares,
                root,
            });
        }
        Ok(Self {
            x,
            layers,
            length: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(n_in: usize, n_out: usize, shift: u32, w: i8, b: i32) -> Result<LinearOp, ModelError> {
        LinearOp::dense(
            "fc",
            n_in,
            n_out,
            shift,
            vec![w; n_in * n_out],
            vec![b; n_out],
            relu_table(),
        )
    }

    #[test]
    fn bound_on_a_hand_worked_layer() {
        // The same layer as tests/test_quant.py::test_bound_formula_on_a_hand_worked_layer.
        let bound = accumulator_bound(&[3, -4, 100, 0], &[10, -50], 2, 3).unwrap();
        assert_eq!(bound.abs_acc, 12850);
        assert_eq!(bound.abs_shifted, 12854);
        assert_eq!(bound.abs_q, 1607);
        assert_eq!(bound.q_bits, 12);
    }

    #[test]
    fn bound_accepts_exactly_up_to_the_limit() {
        // Worst-case weights, no bias, shift 4: the largest accepted fan-in is 32767.
        let accepted = op(32767, 1, 4, -128, 0).unwrap();
        assert_eq!(accepted.bound.q_bits + 4, 30);
        assert!(op(32768, 1, 4, -128, 0).is_err());
    }

    // ---- weights wider than int8: quantization spec v2 --------------------

    /// A dense layer of `n_in` weights `w`, stated to be of `bits` bits.
    fn wide_op(n_in: usize, shift: u32, w: i16, bits: u32) -> Result<LinearOp, ModelError> {
        LinearOp::new_wide(
            "fc",
            "x",
            "y",
            n_in,
            1,
            shift,
            Weights::wide(vec![w; n_in], bits),
            vec![0],
            MacWiring::dense(n_in, 1),
            relu_table(),
        )
    }

    #[test]
    fn weights_are_within_the_width_they_state() {
        // Both ends of 12 bits are weights of 12 bits.
        for w in [2047, -2048] {
            assert_eq!(wide_op(4, 13, w, 12).unwrap().weight_bits, 12);
        }
        // One past either end is not, though an i16 holds it.
        for w in [2048, -2049] {
            let refused = wide_op(4, 13, w, 12).unwrap_err().0;
            assert!(
                refused.contains("outside its width of 12 bits"),
                "{refused}"
            );
        }
        // The same weights are of 13 bits.
        wide_op(4, 14, 2048, 13).unwrap();
        // And int8's ends hold for a layer stated to be of 8.
        for w in [128, -129] {
            let refused = wide_op(4, 13, w, 8).unwrap_err().0;
            assert!(refused.contains("outside its width of 8 bits"), "{refused}");
        }
        // A width is 8 to 16 bits.
        for bits in [0, 7, 17, 32] {
            let refused = wide_op(4, 13, 1, bits).unwrap_err().0;
            assert!(refused.contains("8 to 16 bits wide"), "{refused}");
        }
        // A convolution is held to its width too.
        let shape = ConvShape {
            c_in: 1,
            h: 2,
            w: 2,
            c_out: 1,
            kernel: [1, 1],
            stride: [1, 1],
            padding: [0, 0],
        };
        let conv = |w: i16| {
            let weight = Weights::wide(vec![w], 12);
            LinearOp::grouped_conv_wide("c", "x", "y", shape, 1, 13, weight, vec![0], relu_table())
        };
        assert_eq!(conv(-2048).unwrap().weight_bits, 12);
        assert!(conv(2048).unwrap_err().0.contains("outside its width"));
        // A layer made of int8 weights is one of 8 bits, with those weights.
        let narrow = op(3, 2, 5, -128, 7).unwrap();
        assert_eq!(narrow.weight_bits, 8);
        assert_eq!(narrow.weights(), Weights::from(vec![-128i8; 6]));
    }

    #[test]
    fn the_bound_takes_wide_weights_as_they_are() {
        // 128 * (2047 + 2047): the int8 formula with larger numbers.
        let layer = wide_op(2, 13, 2047, 12).unwrap();
        assert_eq!(layer.bound.abs_acc, 128 * 2 * 2047);
        // Weights and input share the one bound. 32 weights of 2,047 read
        // int8, 2^23, and not 16 bits, 2^31.
        let layer = wide_op(32, 20, 2047, 12).unwrap();
        assert!(layer.with_widths(16, 8).is_err());
        // The same layer in int8 has room for that input: 2^27.
        op(32, 1, 20, 127, 0).unwrap().with_widths(16, 8).unwrap();
        // The limit is where it was, counted in what the weights add up to:
        // 127 weights of -32768 at shift 4, as 32767 of -128.
        let accepted = wide_op(127, 4, -32768, 16).unwrap();
        assert_eq!(accepted.bound.q_bits + 4, 30);
        assert!(wide_op(128, 4, -32768, 16).is_err());
    }

    #[test]
    fn a_model_with_a_wide_weight_is_of_v2() {
        let narrow = Model::single(op(3, 2, 5, 1, 0).unwrap());
        assert!(!narrow.has_wide_weights());
        assert_eq!(narrow.quantization(), QUANTIZATION);
        let wide = Model::single(wide_op(3, 13, 2047, 12).unwrap());
        assert!(wide.has_wide_weights());
        assert_eq!(wide.quantization(), QUANTIZATION_V2);
        // Weights of 9 bits are wide; a width stated as 8 is int8.
        let least = Model::single(wide_op(3, 13, 255, 9).unwrap());
        assert_eq!(least.quantization(), QUANTIZATION_V2);
        let stated = Model::single(wide_op(3, 13, 127, 8).unwrap());
        assert_eq!(stated.quantization(), QUANTIZATION);
    }

    #[test]
    fn bound_counts_the_bias_and_handles_the_most_negative_values() {
        assert_eq!(op(4, 1, 1, 0, 1 << 28).unwrap().bound.abs_acc, 1 << 28);
        assert!(op(4, 1, 1, 0, 1 << 29).is_err());
        assert!(op(4, 1, 1, 0, i32::MIN).is_err());
        // |-128| is 128, not 127.
        assert_eq!(op(1, 1, 1, -128, 0).unwrap().bound.abs_acc, 128 * 128);
    }

    #[test]
    fn shift_must_be_in_range() {
        assert!(op(2, 2, 0, 1, 0).is_err());
        assert!(op(2, 2, 30, 1, 0).is_err());
        assert!(op(2, 2, 1, 1, 0).is_ok());
    }

    #[test]
    fn shapes_must_agree() {
        assert!(LinearOp::dense("fc", 3, 2, 1, vec![0; 5], vec![0; 2], relu_table()).is_err());
        assert!(LinearOp::dense("fc", 3, 2, 1, vec![0; 6], vec![0; 3], relu_table()).is_err());
        assert!(LinearOp::dense("fc", 0, 2, 1, vec![], vec![0; 2], relu_table()).is_err());
        assert!(LinearOp::dense("fc", 3, 0, 1, vec![], vec![], relu_table()).is_err());
    }

    #[test]
    fn activation_table_must_have_256_entries() {
        for len in [0, 255, 257] {
            assert!(
                LinearOp::dense("fc", 1, 1, 1, vec![0], vec![0], vec![0i8; len]).is_err(),
                "{len}"
            );
        }
        let op = LinearOp::dense("fc", 1, 1, 1, vec![0], vec![0], relu_table()).unwrap();
        assert_eq!(
            [
                op.activate(-128),
                op.activate(-1),
                op.activate(0),
                op.activate(127)
            ],
            [0, 0, 0, 127]
        );
        assert_eq!(identity_table()[0], -128);
        assert_eq!(identity_table()[255], 127);
    }

    #[test]
    fn names_cannot_escape_a_directory() {
        for bad in ["", "../x", "a/b", "a b", "a.b", "é", &"x".repeat(65)] {
            assert!(
                LinearOp::dense(bad, 1, 1, 1, vec![0], vec![0], relu_table()).is_err(),
                "{bad:?}"
            );
        }
        assert!(LinearOp::dense("fc_0-a", 1, 1, 1, vec![0], vec![0], relu_table()).is_ok());
    }

    fn with_wiring(edit: impl FnOnce(&mut MacWiring)) -> Result<LinearOp, ModelError> {
        let (n_in, n_out) = (3, 2);
        let mut wiring = MacWiring::dense(n_in, n_out);
        edit(&mut wiring);
        LinearOp::new(
            "fc",
            "x",
            "y",
            n_in,
            n_out,
            1,
            vec![1; 6],
            vec![0; 2],
            wiring,
            relu_table(),
        )
    }

    #[test]
    fn dense_wiring_is_accepted_in_any_order_within_an_output() {
        assert!(with_wiring(|_| {}).is_ok());
        // Output 1 reads its inputs in the order 2, 0, 1.
        assert!(with_wiring(|w| {
            w.input_index[3..].copy_from_slice(&[2, 0, 1]);
            w.weight_index[3..].copy_from_slice(&[5, 3, 4]);
        })
        .is_ok());
    }

    #[test]
    fn wiring_that_is_not_a_dense_layer_is_refused() {
        // Reads an input twice.
        assert!(with_wiring(|w| w.input_index[1] = 0).is_err());
        // Pairs an input with another input's weight.
        assert!(with_wiring(|w| w.weight_index[1] = 2).is_err());
        // Uses another output's weight.
        assert!(with_wiring(|w| w.weight_index[1] = 4).is_err());
        // Input index out of range.
        assert!(with_wiring(|w| w.input_index[1] = 3).is_err());
        // Reset in the wrong place, missing, or extra.
        assert!(with_wiring(|w| w.reset[0] = false).is_err());
        assert!(with_wiring(|w| w.reset[1] = true).is_err());
        assert!(with_wiring(|w| w.reset[3] = false).is_err());
        // Wrong number of rows.
        assert!(with_wiring(|w| w.reset.push(false)).is_err());
        assert!(with_wiring(|w| {
            w.weight_index.pop();
        })
        .is_err());
    }

    #[test]
    fn honest_witness_follows_the_spec() {
        // acc = 10 + 3*5 + (-4)*(-7) = 53 and -50 + 100*5 = 450; shift 3.
        let op = LinearOp::dense(
            "fc",
            2,
            2,
            3,
            vec![3, -4, 100, 0],
            vec![10, -50],
            relu_table(),
        )
        .unwrap();
        let w = LayerWitness::honest(&op.into(), &[&[5, -7]]);
        assert_eq!(w.acc, vec![53, 450]);
        assert_eq!(w.q, vec![(53 + 4) / 8, (450 + 4) / 8]);
        assert_eq!(w.r, vec![(53 + 4) % 8, (450 + 4) % 8]);

        // Negative accumulators floor; they do not truncate.
        let op =
            LinearOp::dense("fc", 1, 3, 1, vec![1, 1, 1], vec![-3, -1, -2], relu_table()).unwrap();
        let w = LayerWitness::honest(&op.into(), &[&[0]]);
        assert_eq!(w.acc, vec![-3, -1, -2]);
        assert_eq!(w.q, vec![-1, 0, -1]); // -1.5 -> -1, -0.5 -> 0, -1.0 -> -1
        assert_eq!(w.r, vec![0, 0, 1]);
        for ((acc, q), r) in w.acc.iter().zip(&w.q).zip(&w.r) {
            assert_eq!(acc + 1, q * 2 + r);
            assert!((0..2).contains(r));
        }
    }

    fn layer(name: &str, input: &str, output: &str, n_in: usize, n_out: usize) -> LinearOp {
        LinearOp::new(
            name,
            input,
            output,
            n_in,
            n_out,
            3,
            vec![1; n_in * n_out],
            vec![0; n_out],
            MacWiring::dense(n_in, n_out),
            relu_table(),
        )
        .unwrap()
    }

    #[test]
    fn a_model_is_a_chain_of_operations() {
        let chain = vec![
            layer("a", "t0", "t1", 4, 3),
            layer("b", "t1", "t2", 3, 5),
            layer("c", "t2", "t3", 5, 2),
        ];
        let model = Model::new(chain.clone()).unwrap();
        assert_eq!((model.input_name(), model.output_name()), ("t0", "t3"));
        assert_eq!((model.n_in(), model.n_out()), (4, 2));
        // Each element of a tensor is read once per output of the operation
        // that reads it.
        assert_eq!(model.read_counts(0), vec![3; 4]);
        assert_eq!(model.read_counts(1), vec![5; 3]);
        assert_eq!(model.read_counts(2), vec![2; 5]);
        // The model's output is read once per element, by the verifier.
        assert_eq!(model.read_counts(3), vec![1; 2]);

        assert!(Model::new(Vec::<LinearOp>::new()).is_err());
        // Reads a tensor other than the previous output.
        let mut broken = chain.clone();
        broken[1] = layer("b", "t0", "t2", 3, 5);
        assert!(Model::new(broken).is_err());
        // Width does not match the previous output.
        let mut broken = chain.clone();
        broken[1] = layer("b", "t1", "t2", 4, 5);
        assert!(Model::new(broken).is_err());
        // Repeated operation name, and a tensor written twice.
        let mut broken = chain.clone();
        broken[2] = layer("a", "t2", "t3", 5, 2);
        assert!(Model::new(broken).is_err());
        let mut broken = chain.clone();
        broken[2] = layer("c", "t2", "t1", 5, 2);
        assert!(Model::new(broken).is_err());
        // Too many operations.
        let long: Vec<LinearOp> = (0..=MAX_OPS)
            .map(|k| {
                layer(
                    &format!("op{k}"),
                    &format!("t{k}"),
                    &format!("t{}", k + 1),
                    2,
                    2,
                )
            })
            .collect();
        assert!(Model::new(long).is_err());
    }

    #[test]
    fn honest_model_witness_feeds_each_layer_the_previous_output() {
        let model = Model::new(vec![
            layer("a", "t0", "t1", 4, 3),
            layer("b", "t1", "t2", 3, 5),
        ])
        .unwrap();
        let w = ModelWitness::honest(&model, &[10, -20, 30, 40]);
        assert_eq!(w.layers.len(), 2);
        assert_eq!(w.tensor(0), &[10, -20, 30, 40]);
        assert_eq!(w.tensor(1), w.layers[0].y.as_slice());
        // Layer a: every weight is 1, so each acc is the input's sum, 60.
        assert_eq!(w.layers[0].acc, vec![60; 3]);
        let second = LayerWitness::honest(
            &model.ops[1],
            &[&w.layers[0].y.iter().map(|&v| v as i8).collect::<Vec<_>>()],
        );
        assert_eq!(w.layers[1], second);
        assert_eq!(w.public_io().output.len(), 5);
    }
    // ---- convolution -------------------------------------------------------

    fn shape(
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

    #[test]
    fn a_convolutions_wiring_by_hand() {
        // One channel of 2 by 3, a 2 by 2 kernel, stride 1, no padding:
        // two output positions, and four window elements.
        //   input      0 1 2
        //              3 4 5
        let s = shape(1, [2, 3], 1, [2, 2], [1, 1], [0, 0]);
        assert_eq!(s.output_hw().unwrap(), [1, 2]);
        assert_eq!(s.groups(), 4);
        assert_eq!(
            s.unfold_index().unwrap(),
            vec![
                0, 1, // top left of each window
                1, 2, // top right
                3, 4, // bottom left
                4, 5, // bottom right
            ]
        );
        // The same with padding 1 on the width only: four positions, and the
        // outer windows read padding.
        let s = shape(1, [2, 3], 1, [2, 2], [1, 1], [0, 1]);
        assert_eq!(s.output_hw().unwrap(), [1, 4]);
        assert_eq!(
            s.unfold_index().unwrap(),
            vec![-1, 0, 1, 2, 0, 1, 2, -1, -1, 3, 4, 5, 3, 4, 5, -1]
        );
        // Stride 2 on a 1 by 5 row with a 1 by 3 kernel: windows at 0 and 2.
        let s = shape(1, [1, 5], 1, [1, 3], [1, 2], [0, 0]);
        assert_eq!(s.unfold_index().unwrap(), vec![0, 2, 1, 3, 2, 4]);
        // A second channel's elements follow the first's.
        let s = shape(2, [1, 2], 1, [1, 1], [1, 1], [0, 0]);
        assert_eq!(s.unfold_index().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_convolutions_wiring_reads_each_element_once_per_window_it_is_in() {
        let s = shape(2, [5, 4], 3, [3, 3], [1, 1], [1, 1]);
        let index = s.unfold_index().unwrap();
        let [oh, ow] = s.output_hw().unwrap();
        assert_eq!([oh, ow], [5, 4]);
        assert_eq!(index.len(), s.groups() * oh * ow);
        let mut counts = vec![0; 2 * 5 * 4];
        for &i in index.iter().filter(|&&i| i >= 0) {
            counts[i as usize] += 1;
        }
        // Corner, edge and interior of each channel.
        assert_eq!((counts[0], counts[1], counts[5]), (4, 6, 9));
        assert_eq!(counts[..20], counts[20..]);
        // Each window element reads padding where it hangs over the border.
        let padding = index.iter().filter(|&&i| i < 0).count();
        assert_eq!(padding, 2 * (9 * 20) - counts.iter().sum::<usize>());
    }

    #[test]
    fn convolution_shapes_are_checked() {
        let good = shape(1, [4, 4], 2, [3, 3], [1, 1], [1, 1]);
        good.unfold_index().unwrap();
        for bad in [
            ConvShape { c_in: 0, ..good },
            ConvShape { c_out: 0, ..good },
            ConvShape { h: 0, ..good },
            ConvShape {
                kernel: [0, 3],
                ..good
            },
            ConvShape {
                stride: [1, 0],
                ..good
            },
            // A kernel larger than the padded input.
            ConvShape {
                kernel: [7, 3],
                ..good
            },
            ConvShape {
                h: 1 << 20,
                w: 1 << 20,
                ..good
            },
        ] {
            assert!(bad.unfold_index().is_err(), "{bad:?}");
        }
        let op = |weights: usize, biases: usize| {
            LinearOp::conv(
                "c",
                "x",
                "y",
                good,
                5,
                vec![1; weights],
                vec![0; biases],
                relu_table(),
            )
        };
        let conv = op(18, 2).unwrap();
        assert_eq!((conv.n_in, conv.n_out), (16, 32));
        assert_eq!((conv.c_out, conv.groups, conv.positions), (2, 9, 16));
        assert_eq!(conv.matmul, Matmul::Check);
        assert!(op(17, 2).is_err());
        assert!(op(18, 3).is_err());
        // The bound is the dense layer's, over one window.
        assert_eq!(
            conv.bound,
            accumulator_bound(&[1; 18], &[0; 2], 9, 5).unwrap()
        );
    }

    #[test]
    fn a_convolutions_accumulators_by_hand() {
        // The 2 by 3 input above, kernel [[1, 2], [3, 4]], bias 10.
        let s = shape(1, [2, 3], 1, [2, 2], [1, 1], [0, 0]);
        let conv = LinearOp::conv(
            "c",
            "x",
            "y",
            s,
            1,
            vec![1, 2, 3, 4],
            vec![10],
            relu_table(),
        )
        .unwrap();
        let x = [1i8, -2, 3, 4, 5, -6];
        // 10 + 1*1 + 2*(-2) + 3*4 + 4*5, and 10 + 1*(-2) + 2*3 + 3*5 + 4*(-6).
        assert_eq!(conv.accumulate(&x), vec![39, 5]);
        // With padding, a window over the border leaves those terms out.
        let s = shape(1, [2, 3], 1, [2, 2], [1, 1], [0, 1]);
        let conv = LinearOp::conv(
            "c",
            "x",
            "y",
            s,
            1,
            vec![1, 2, 3, 4],
            vec![10],
            relu_table(),
        )
        .unwrap();
        assert_eq!(conv.accumulate(&x)[0], 10 + 2 + 4 * 4);
        assert_eq!(conv.bias_of(3), 10);
    }

    #[test]
    fn check_layouts() {
        // A dense layer of up to 256 outputs: one row per input element.
        let l = CheckLayout::for_layer(128, 1);
        assert_eq!((l.w_cols, l.x_cols, l.rows_per_group(128, 1)), (128, 1, 1));
        let l = CheckLayout::for_layer(256, 1);
        assert_eq!(l.rows_per_group(256, 1), 1);
        // Wider than that, the weights are split over rows.
        let l = CheckLayout::for_layer(1024, 1);
        assert_eq!((l.w_cols, l.x_cols, l.rows_per_group(1024, 1)), (256, 1, 4));
        let l = CheckLayout::for_layer(257, 1);
        assert_eq!((l.w_cols, l.rows_per_group(257, 1)), (129, 2));
        // A convolution: 16 positions to a row.
        let l = CheckLayout::for_layer(8, 256);
        assert_eq!((l.w_cols, l.x_cols, l.rows_per_group(8, 256)), (1, 16, 16));
        let l = CheckLayout::for_layer(64, 100);
        assert_eq!((l.w_cols, l.x_cols, l.rows_per_group(64, 100)), (10, 15, 7));
        let l = CheckLayout::for_layer(4, 9);
        assert_eq!((l.w_cols, l.x_cols, l.rows_per_group(4, 9)), (4, 9, 1));
        // Every layout has room for the whole layer.
        for (c_out, positions) in [(1, 1), (3, 17), (300, 5), (1000, 1000), (7, 16)] {
            let l = CheckLayout::for_layer(c_out, positions);
            let rows = l.rows_per_group(c_out, positions);
            assert!(rows * l.w_cols >= c_out && rows * l.x_cols >= positions);
            assert!(l.w_cols <= CheckLayout::MAX_W_COLS && l.x_cols <= CheckLayout::X_COLS);
        }
    }

    // ---- graphs of operations ----------------------------------------------

    fn add(name: &str, a: &str, b: &str, output: &str, n: usize) -> AddOp {
        AddOp::new(name, a, b, output, n, identity_table()).unwrap()
    }

    #[test]
    fn a_model_is_a_graph_of_operations() {
        // x -> a -> t1 -> b -> t2, then t2 + t1.
        let ops = |third: AddOp| -> Vec<Op> {
            vec![
                layer("a", "x", "t1", 4, 3).into(),
                layer("b", "t1", "t2", 3, 3).into(),
                third.into(),
            ]
        };
        let model = Model::new(ops(add("s", "t2", "t1", "t3", 3))).unwrap();
        assert_eq!(model.inputs(0), &[0]);
        assert_eq!(model.inputs(2), &[2, 1]);
        assert_eq!((model.n_in(), model.n_out()), (4, 3));
        assert_eq!((model.tensor_name(0), model.tensor_name(3)), ("x", "t3"));
        assert_eq!(model.tensor_len(1), 3);
        // t1 is read by b, three times an element by rows, and once by the add.
        assert_eq!(model.read_counts(1), vec![4; 3]);
        assert_eq!(model.read_counts(2), vec![1; 3]);
        assert_eq!(model.read_counts(3), vec![1; 3]);
        let checked = model.clone().with_matmul(Matmul::Check);
        assert_eq!(checked.read_counts(1), vec![2; 3]);
        // An add of a tensor to itself reads it twice.
        let doubled = Model::new(vec![add("s", "x", "x", "y", 5)]).unwrap();
        assert_eq!(doubled.read_counts(0), vec![2; 5]);
        assert_eq!(doubled.read_counts(1), vec![1; 5]);

        // What is not a model.
        for (what, third) in [
            ("reads its own output", add("s", "t2", "t3", "t3", 3)),
            (
                "reads a tensor that does not exist",
                add("s", "t2", "t9", "t3", 3),
            ),
            ("another element count", add("s", "t2", "t1", "t3", 4)),
            (
                "reads tensors of different lengths",
                add("s", "t2", "x", "t3", 3),
            ),
            ("leaves t2 unread", add("s", "t1", "t1", "t3", 3)),
            (
                "an output named like another",
                add("s", "t2", "t1", "t1", 3),
            ),
            (
                "an operation named like another",
                add("a", "t2", "t1", "t3", 3),
            ),
        ] {
            assert!(Model::new(ops(third)).is_err(), "{what}");
        }
        // The model's input is what the first operation reads, so a first
        // add of two different tensors has no model input to read.
        assert!(Model::new(vec![add("s", "x", "z", "y", 5)]).is_err());
        assert!(AddOp::new("s", "x", "x", "y", 0, identity_table()).is_err());
        assert!(AddOp::new("s", "x", "x", "y", 3, vec![0; 255]).is_err());
        assert!(AddOp::new("s", "x", "../x", "y", 3, identity_table()).is_err());
    }

    #[test]
    fn honest_witness_of_an_add_follows_the_spec() {
        let op: Op = add("s", "a", "b", "y", 6).into();
        let a = [100i8, -100, 5, 127, -128, 63];
        let b = [100i8, -100, -7, 127, -128, 63];
        let w = LayerWitness::honest(&op, &[&a, &b]);
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
        assert_eq!(w.pre, vec![127, -128, -2, 127, -128, 126]);
        assert_eq!(w.y, w.pre);
        assert_eq!(w.b_hi, vec![1, 0, 0, 1, 0, 0]);
        assert_eq!(w.b_lo, vec![0, 1, 0, 0, 1, 0]);
        // How far past the bound: 200 - 128, -129 + 200, 254 - 128, -129 + 256.
        assert_eq!(w.d, vec![72, 71, 0, 126, 127, 0]);
    }

    #[test]
    fn a_witness_can_be_completed_from_given_layers() {
        let ops: Vec<Op> = vec![
            layer("a", "x", "t1", 4, 3).into(),
            layer("b", "t1", "t2", 3, 3).into(),
            add("s", "t2", "t1", "t3", 3).into(),
        ];
        let model = Model::new(ops).unwrap();
        let x = [10i8, -20, 30, 40];
        let honest = ModelWitness::honest(&model, &x);
        assert_eq!(
            ModelWitness::honest_from(&model, &x, 2, &honest.layers[..2]),
            honest
        );
        // With the first layer's output altered, everything after follows
        // from the altered tensor.
        let mut first = honest.layers[0].clone();
        first.y[0] += 1;
        let forged = ModelWitness::honest_from(&model, &x, 1, &[first.clone()]);
        assert_eq!(forged.layers[0], first);
        assert_ne!(forged.layers[1], honest.layers[1]);
        let t1: Vec<i8> = first.y.iter().map(|&v| v as i8).collect();
        let t2: Vec<i8> = forged.layers[1].y.iter().map(|&v| v as i8).collect();
        assert_eq!(
            forged.layers[2],
            LayerWitness::honest(&model.ops[2], &[&t2, &t1])
        );
    }

    // ---- max pooling -----------------------------------------------------

    fn pool_shape(
        c: usize,
        hw: [usize; 2],
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ConvShape {
        ConvShape {
            c_in: c,
            h: hw[0],
            w: hw[1],
            c_out: c,
            kernel,
            stride,
            padding,
        }
    }

    fn pool(shape: ConvShape) -> Result<MaxPoolOp, ModelError> {
        MaxPoolOp::new("pool", "x", "y", shape, identity_table())
    }

    #[test]
    fn a_max_pooling_by_hand() {
        //  1  -3    5
        // -8  -2   -9
        //  4   0 -128
        let x = [1i8, -3, 5, -8, -2, -9, 4, 0, -128];
        let op = pool(pool_shape(1, [3, 3], [2, 2], [1, 1], [0, 0])).unwrap();
        assert_eq!((op.n_in, op.n_out, op.positions, op.window), (9, 4, 4, 4));
        assert_eq!(op.pool(&x), (vec![1, 5, 4, 0], vec![0, 1, 2, 2]));
        // With padding of one and a stride of two, the corner windows hold
        // one element, two, two and four. What is on padding does not
        // count: the first maximum is 1 and not anything the padding holds.
        let op = pool(pool_shape(1, [3, 3], [2, 2], [2, 2], [1, 1])).unwrap();
        assert_eq!(op.n_out, 4);
        assert_eq!(op.pool(&x), (vec![1, 5, 4, 0], vec![3, 3, 3, 2]));
        let reads: Vec<Vec<Option<usize>>> = (0..4)
            .map(|j| (0..4).map(|t| op.read_at(j, t)).collect())
            .collect();
        assert_eq!(reads[0], vec![None, None, None, Some(0)]);
        assert_eq!(reads[1], vec![None, None, Some(1), Some(2)]);
        assert_eq!(reads[2], vec![None, Some(3), None, Some(6)]);
        assert_eq!(reads[3], vec![Some(4), Some(5), Some(7), Some(8)]);
        // A window of negative elements beside padding has a negative
        // maximum: padding is not a zero.
        let op = pool(pool_shape(1, [1, 1], [2, 2], [1, 1], [1, 1])).unwrap();
        assert_eq!(op.pool(&[-5]), (vec![-5; 4], vec![3, 2, 1, 0]));
        // Where several elements hold the maximum, the first is named.
        let op = pool(pool_shape(1, [2, 2], [2, 2], [2, 2], [0, 0])).unwrap();
        assert_eq!(op.pool(&[-7, 3, 3, 3]), (vec![3], vec![1]));
        // Channels are pooled apart.
        let op = pool(pool_shape(2, [1, 2], [1, 2], [1, 1], [0, 0])).unwrap();
        assert_eq!(op.pool(&[1, 2, -4, -3]), (vec![2, -3], vec![1, 1]));
    }

    #[test]
    fn a_max_poolings_witness_follows_the_spec() {
        let x = [1i8, -3, 5, -8, -2, -9, 4, 0, -128];
        let shape = pool_shape(1, [3, 3], [2, 2], [1, 1], [0, 0]);
        let op: Op = MaxPoolOp::new("pool", "x", "y", shape, relu_table())
            .unwrap()
            .into();
        let w = LayerWitness::honest(&op, &[&x]);
        assert_eq!(w.pre, vec![1, 5, 4, 0]);
        assert_eq!(w.arg, vec![0, 1, 2, 2]);
        assert_eq!(w.y, vec![1, 5, 4, 0]);
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
        assert!(w.b_lo.is_empty() && w.b_hi.is_empty() && w.d.is_empty());
        // The activation follows the maximum.
        let x = [-1i8, -3, -5, -8, -2, -9, -4, -6, -128];
        let w = LayerWitness::honest(&op, &[&x]);
        assert_eq!(w.pre, vec![-1, -2, -2, -2]);
        assert_eq!(w.y, vec![0; 4]);
    }

    #[test]
    fn max_pooling_shapes_are_checked() {
        let good = pool_shape(2, [4, 5], [2, 3], [2, 2], [1, 1]);
        let op = pool(good).unwrap();
        assert_eq!((op.n_in, op.n_out, op.window), (40, 18, 6));
        // Whatever the shape says of output channels, a channel is pooled
        // on its own.
        let odd = ConvShape { c_out: 7, ..good };
        assert_eq!(pool(odd).unwrap(), op);
        type Edit = fn(&mut ConvShape);
        let bad: [(&str, Edit); 7] = [
            // A window could lie wholly on padding.
            ("padding as large as the kernel", |s| s.padding = [2, 1]),
            ("padding as large as the kernel", |s| s.padding = [1, 3]),
            ("a kernel larger than the input", |s| s.kernel = [7, 3]),
            ("a stride of zero", |s| s.stride = [0, 1]),
            ("no channels", |s| s.c_in = 0),
            ("a window of 289", |s| {
                s.kernel = [17, 17];
                s.h = 20;
                s.w = 20;
            }),
            ("a kernel of zero", |s| s.kernel = [0, 3]),
        ];
        for (what, edit) in bad {
            let mut shape = good;
            edit(&mut shape);
            assert!(pool(shape).is_err(), "{what} was accepted");
        }
        // The largest window allowed.
        let mut shape = pool_shape(1, [16, 16], [16, 16], [1, 1], [0, 0]);
        assert_eq!(pool(shape).unwrap().window, MAX_POOL_WINDOW);
        shape.kernel = [1, 1];
        assert_eq!(pool(shape).unwrap().n_out, 256);
        assert!(MaxPoolOp::new("../pool", "x", "y", good, identity_table()).is_err());
        assert!(MaxPoolOp::new("pool", "x", "y", good, vec![0; 255]).is_err());
    }

    #[test]
    fn a_max_pooling_reads_an_element_once_for_each_window_it_is_in() {
        // 4 x 4, kernel 2, stride 1: a corner is in one window, an edge in
        // two and the middle in four.
        let shape = pool_shape(1, [4, 4], [2, 2], [1, 1], [0, 0]);
        let ops: Vec<Op> = vec![pool(shape).unwrap().into()];
        let model = Model::new(ops).unwrap();
        assert_eq!((model.n_in(), model.n_out()), (16, 9));
        assert_eq!(
            model.read_counts(0),
            vec![1, 2, 2, 1, 2, 4, 4, 2, 2, 4, 4, 2, 1, 2, 2, 1]
        );
        // A stride that skips elements reads them not at all.
        let shape = pool_shape(1, [4, 4], [1, 1], [2, 2], [0, 0]);
        let ops: Vec<Op> = vec![pool(shape).unwrap().into()];
        let model = Model::new(ops).unwrap();
        assert_eq!(
            model.read_counts(0),
            vec![1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0]
        );
        // A max pooling must read a tensor of its own input's size.
        let ops: Vec<Op> = vec![
            layer("a", "x", "t1", 4, 15).into(),
            MaxPoolOp::new("pool", "t1", "t2", shape, identity_table())
                .unwrap()
                .into(),
        ];
        assert!(Model::new(ops).is_err());
    }

    // ---- convolution with groups -----------------------------------------

    /// The same convolution without groups: the whole weight matrix, with a
    /// zero wherever a row would read a column of another group.
    fn ungrouped(op: &LinearOp) -> LinearOp {
        let weight = (0..op.c_out)
            .flat_map(|o| (0..op.groups).map(move |k| op.weight_at(o, k) as i8))
            .collect();
        LinearOp::conv(
            &op.name,
            &op.input,
            &op.output,
            op.conv.unwrap(),
            op.shift,
            weight,
            op.bias.clone(),
            op.table.clone(),
        )
        .unwrap()
    }

    #[test]
    fn a_grouped_convolution_by_hand() {
        // Two channels of two elements, a 1 x 1 kernel, two groups: each
        // output channel is its own input channel times its own weight.
        let s = shape(2, [1, 2], 2, [1, 1], [1, 1], [0, 0]);
        let conv = LinearOp::grouped_conv(
            "dw",
            "x",
            "y",
            s,
            2,
            1,
            vec![3, -5],
            vec![10, 20],
            identity_table(),
        )
        .unwrap();
        assert_eq!((conv.c_out, conv.groups, conv.conv_groups), (2, 2, 2));
        assert_eq!((conv.window(), conv.group_outputs()), (1, 1));
        assert_eq!(
            conv.accumulate(&[1, 2, 7, -8]),
            vec![10 + 3, 10 + 6, 20 - 35, 20 + 40]
        );
        // The whole matrix has a zero where a row is not in a column's group.
        let whole: Vec<i16> = (0..2)
            .flat_map(|o| (0..2).map(move |k| (o, k)))
            .map(|(o, k)| conv.weight_at(o, k))
            .collect();
        assert_eq!(whole, vec![3, 0, 0, -5]);

        // Four input channels and four output channels in two groups, a
        // 1 x 2 kernel on a 1 x 2 image: one position. Output o reads the
        // two channels of its group, two elements each.
        let s = shape(4, [1, 2], 4, [1, 2], [1, 1], [0, 0]);
        let weight: Vec<i8> = vec![
            1, 2, 3, 4, // output 0: channels 0 and 1
            -1, 0, 0, 1, // output 1: channels 0 and 1
            5, 0, 0, 0, // output 2: channels 2 and 3
            1, 1, 1, 1, // output 3: channels 2 and 3
        ];
        let conv = LinearOp::grouped_conv(
            "g",
            "x",
            "y",
            s,
            2,
            1,
            weight,
            vec![0, 0, 0, 100],
            identity_table(),
        )
        .unwrap();
        assert_eq!((conv.window(), conv.group_outputs()), (4, 2));
        let x = [10i8, 20, 30, 40, 1, 2, 3, 4];
        assert_eq!(
            conv.accumulate(&x),
            vec![10 + 40 + 90 + 160, -10 + 40, 5, 100 + 1 + 2 + 3 + 4]
        );
        // Each column has the weights of its own group's rows.
        let columns: Vec<[i16; 2]> = (0..8)
            .map(|k| [conv.group_weight(k, 0), conv.group_weight(k, 1)])
            .collect();
        assert_eq!(
            columns,
            [
                [1, -1],
                [2, 0],
                [3, 0],
                [4, 1],
                [5, 1],
                [0, 1],
                [0, 1],
                [0, 1]
            ]
        );
        assert_eq!(
            (0..8).map(|k| conv.group_of_column(k)).collect::<Vec<_>>(),
            [0, 0, 0, 0, 1, 1, 1, 1]
        );
    }

    #[test]
    fn a_grouped_convolution_is_the_convolution_with_zeros_outside_its_groups() {
        let mut state = 99u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i64
        };
        // (shape, groups)
        let cases = [
            (shape(4, [5, 5], 6, [3, 3], [1, 1], [1, 1]), 2),
            (shape(6, [4, 4], 6, [3, 3], [2, 2], [1, 1]), 6),
            (shape(6, [4, 5], 3, [2, 3], [1, 2], [0, 1]), 3),
            (shape(3, [3, 3], 9, [1, 1], [1, 1], [0, 0]), 3),
            (shape(2, [4, 4], 4, [3, 3], [1, 1], [1, 1]), 1),
        ];
        for (s, groups) in cases {
            let window = s.groups() / groups;
            let weight: Vec<i8> = (0..s.c_out * window)
                .map(|_| (next() % 256) as u8 as i8)
                .collect();
            let bias: Vec<i32> = (0..s.c_out)
                .map(|_| (next() % 2001) as i32 - 1000)
                .collect();
            let x: Vec<i8> = (0..s.c_in * s.h * s.w)
                .map(|_| (next() % 256) as u8 as i8)
                .collect();
            let grouped =
                LinearOp::grouped_conv("g", "x", "y", s, groups, 9, weight, bias, relu_table())
                    .unwrap();
            let whole = ungrouped(&grouped);
            assert_eq!(whole.weight.len(), grouped.weight.len() * groups);
            assert_eq!(grouped.accumulate(&x), whole.accumulate(&x), "{s:?}");
            // The bound is over an output's own window, which has the same
            // weights that are not zero.
            assert_eq!(grouped.bound, whole.bound);
            assert_eq!((grouped.n_in, grouped.n_out), (whole.n_in, whole.n_out));
            assert_eq!(grouped.unfold, whole.unfold);
            // The table is laid out for one group's outputs.
            assert_eq!(
                grouped.layout,
                CheckLayout::for_layer(s.c_out / groups, grouped.positions)
            );
            let (a, b): (Op, Op) = (grouped.into(), whole.into());
            assert_eq!(
                LayerWitness::honest(&a, &[&x]),
                LayerWitness::honest(&b, &[&x])
            );
        }
    }

    #[test]
    fn a_convolutions_groups_are_checked() {
        let s = shape(4, [3, 3], 6, [1, 1], [1, 1], [0, 0]);
        let build = |groups: usize, weights: usize| {
            LinearOp::grouped_conv(
                "g",
                "x",
                "y",
                s,
                groups,
                4,
                vec![1; weights],
                vec![0; 6],
                identity_table(),
            )
        };
        assert!(build(1, 24).is_ok());
        assert!(build(2, 12).is_ok());
        // No groups at all; groups that do not divide the input channels;
        // groups that do not divide the output channels.
        assert!(build(0, 24).is_err());
        assert!(build(3, 8).is_err());
        assert!(build(4, 6).is_err());
        assert!(build(8, 3).is_err());
        // Three groups divide the six output channels and not the four
        // input channels, whatever the number of weights.
        for weights in [6, 8, 12, 24] {
            assert!(build(3, weights).is_err());
        }
        // The weights of another number of groups.
        assert!(build(2, 24).is_err());
        assert!(build(1, 12).is_err());
    }

    // ---- add with shifts ---------------------------------------------------

    fn dot(
        channels: usize,
        groups: usize,
        positions: [usize; 2],
        shift: u32,
    ) -> Result<DotOp, ModelError> {
        let table = identity_table();
        DotOp::new(
            "d", "a", "b", "y", channels, groups, positions, shift, table,
        )
    }

    #[test]
    fn a_channel_dot_by_hand() {
        // Two channels; two positions of a, three of b.
        let (a, b) = ([1i8, 2, 10, -20], [3i8, 4, 5, -6, 7, 100]);
        let one: Op = dot(2, 1, [2, 3], 2).unwrap().into();
        let w = LayerWitness::honest(&one, &[&a, &b]);
        // 1*3 + 10*-6, 1*4 + 10*7, 1*5 + 10*100; 2*3 + -20*-6, ...
        assert_eq!(w.acc, vec![-57, 74, 1005, 126, -132, -1990]);
        // Over 4: -14.25, 18.5, 251.25, 31.5, -33, -497.5.
        assert_eq!(w.q, vec![-14, 19, 251, 32, -33, -497]);
        assert_eq!(w.y, vec![-14, 19, 127, 32, -33, -128]);
        assert_eq!(one.input_lens(), vec![4, 6]);
        assert_eq!((one.n_out(), one.rescale()), (6, Some((2, 15))));
        // A group for each channel: the two products apart.
        let two: Op = dot(2, 2, [2, 3], 2).unwrap().into();
        let w = LayerWitness::honest(&two, &[&a, &b]);
        assert_eq!(w.acc[..6], [3, 4, 5, 6, 8, 10]);
        assert_eq!(w.acc[6..], [-60, 70, 1000, 120, -140, -2000]);
    }

    #[test]
    fn a_channel_dots_shape_and_bound_are_checked() {
        assert!(dot(6, 3, [4, 5], 8).is_ok());
        for (channels, groups, positions, shift) in [
            (0, 1, [1, 1], 8),
            (6, 0, [1, 1], 8),
            (6, 4, [1, 1], 8),
            (6, 12, [1, 1], 8),
            (6, 3, [0, 1], 8),
            (6, 3, [1, 0], 8),
            (6, 3, [1, 1], 0),
            (6, 3, [1, 1], 30),
            (1 << 13, 1 << 13, [1 << 7, 1 << 7], 8),
            (usize::MAX, 1, [2, 1], 8),
        ] {
            assert!(
                dot(channels, groups, positions, shift).is_err(),
                "{channels} channels, {groups} groups, {positions:?}, shift {shift}"
            );
        }
        // Both sides at their largest: 2^14 for each of a group's channels.
        assert_eq!(dot(6, 3, [1, 1], 8).unwrap().bound.abs_acc, 2 << 14);
        assert_eq!(dot(6, 1, [1, 1], 8).unwrap().bound.abs_acc, 6 << 14);
        // The last that fits, and one more channel. With a shift of 8 the
        // bound on q must fit 22 bits, so it is below 2^21.
        let last = (1 << 15) - 1;
        assert_eq!(dot(last, 1, [1, 1], 8).unwrap().bound.q_bits + 8, 30);
        assert!(dot(last + 1, 1, [1, 1], 8).is_err());
    }

    fn softmax(
        channels: usize,
        groups: usize,
        rows: [usize; 2],
        weights: Vec<u8>,
    ) -> Result<SoftmaxOp, ModelError> {
        let table = identity_table();
        SoftmaxOp::new("s", ["a", "b"], "y", channels, groups, rows, weights, table)
    }

    /// 100 for the largest score, one less for each step below it, and
    /// nothing from 100 down.
    fn linear_weights() -> Vec<u8> {
        (0..256).map(|d| 100u8.saturating_sub(d as u8)).collect()
    }

    #[test]
    fn a_softmax_by_hand() {
        // One group, two rows of three scores; two channels of three values.
        let op: Op = softmax(2, 1, [2, 3], linear_weights()).unwrap().into();
        let scores = [5i8, -35, 5, -128, 127, 100];
        let values = [10i8, 20, -31, 100, -128, 127];
        let w = LayerWitness::honest(&op, &[&scores, &values]);
        assert_eq!((w.max.clone(), w.arg.clone()), (vec![5, 127], vec![0, 1]));
        // Distances 0, 40, 0 and 255, 0, 27.
        assert_eq!(w.weight, vec![100, 60, 100, 0, 100, 73]);
        assert_eq!(w.total, vec![260, 173]);
        // 1000 + 1200 - 3100, 2000 - 31 * 73; then
        // 10000 - 7680 + 12700, -12800 + 127 * 73.
        assert_eq!(w.acc, vec![-900, -263, 15020, -3529]);
        // -3.46, -1.52, 57.77, -20.40.
        assert_eq!(w.y, vec![-3, -2, 58, -20]);
        assert_eq!(w.pre, w.y);
        for out in 0..4 {
            let total = w.total[out % 2];
            assert_eq!(2 * w.acc[out] + total, w.pre[out] * 2 * total + w.r[out]);
            assert!((0..2 * total).contains(&w.r[out]));
        }
        assert!(w.q.is_empty() && w.d.is_empty());
        assert_eq!((op.input_lens(), op.n_out()), (vec![6, 6], 4));
        assert_eq!(op.rescale(), None);

        // Halves round up, for either sign: two equal weights on 0 and 1,
        // and on 0 and -1.
        let op: Op = softmax(2, 1, [1, 2], linear_weights()).unwrap().into();
        let w = LayerWitness::honest(&op, &[&[7, 7], &[0, 1, 0, -1]]);
        assert_eq!(w.y, vec![1, 0]);

        // A group for each channel: each has rows of scores of its own.
        let op: Op = softmax(2, 2, [1, 3], linear_weights()).unwrap().into();
        let w = LayerWitness::honest(&op, &[&scores, &values]);
        assert_eq!(w.acc, vec![-900, -3529]);
        assert_eq!(w.y, vec![-3, -20]);
    }

    #[test]
    fn a_softmaxs_shape_and_weights_are_checked() {
        assert!(softmax(6, 3, [4, 5], linear_weights()).is_ok());
        for (channels, groups, rows) in [
            (0, 1, [1, 1]),
            (6, 0, [1, 1]),
            (6, 4, [1, 1]),
            (6, 3, [0, 1]),
            (6, 3, [1, 0]),
            (6, 3, [1, MAX_SOFTMAX_KEYS + 1]),
            (6, 3, [1 << 14, MAX_SOFTMAX_KEYS]),
            (1 << 14, 1, [1, MAX_SOFTMAX_KEYS]),
            (1 << 14, 1, [1 << 13, 1]),
        ] {
            assert!(
                softmax(channels, groups, rows, linear_weights()).is_err(),
                "{channels} channels, {groups} groups, {rows:?}"
            );
        }
        for weights in [vec![], vec![1; 255], vec![1; 257], vec![0; 256]] {
            assert!(softmax(6, 3, [4, 5], weights).is_err());
        }
        // Only the first weight must not be zero.
        let mut weights = vec![0; 256];
        weights[0] = 1;
        assert!(softmax(6, 3, [4, 5], weights).is_ok());
        assert_eq!(MAX_SOFTMAX_KEYS, 8192);
    }

    /// The sizes that keep a softmax's division from wrapping in the field:
    /// both sides of its equation, for the largest rows.
    #[test]
    fn a_softmaxs_division_cannot_wrap() {
        let p = (1i64 << 31) - 1;
        for keys in [1, 128, 129, MAX_SOFTMAX_KEYS] {
            let total = 255 * keys as i64;
            let limbs = softmax_limbs(keys);
            // Every remainder fits its limbs.
            assert!(2 * total <= 1 << (8 * limbs));
            let left = 2 * 128 * total + total;
            let right = 128 * 2 * total + (1 << (8 * limbs));
            assert!(left + right < p, "{keys}");
            // The remainder and its distance from the divisor, likewise.
            assert!(2 * (1 << (8 * limbs)) + 2 * total < p);
        }
        assert_eq!((softmax_limbs(128), softmax_limbs(129)), (2, 3));
        assert_eq!((softmax_limbs(1), softmax_limbs(MAX_SOFTMAX_KEYS)), (2, 3));
    }

    #[test]
    fn a_layer_normalization_by_hand() {
        // Two channels, scaled by 1 and 2, at three positions.
        let op = |shift| {
            let (scale, gain, table) = (vec![1, 2], vec![10, -3], identity_table());
            NormOp::new("n", "x", "y", 3, scale, gain, shift, table).unwrap()
        };
        let x = [5i8, 100, 0, 2, -50, 0];
        // Scaled: 5 and 4, 100 and -100, 0 and 0.
        assert_eq!(
            [0, 1, 2].map(|p| op(0).sums(&x, p)),
            [(9, 41, 1), (0, 20000, 200), (0, 0, 0)].map(|(sum, squares, root)| NormSums {
                sum,
                squares,
                root
            })
        );
        // Deviations 1 and -1, times 10 and -3, over 2: 5 and 1.5. Then 200
        // and -200, over 201: 9.95 and 2.99. Then nothing over 1.
        let w = LayerWitness::honest(&op(0).into(), &[&x]);
        assert_eq!(w.pre, vec![5, 10, 0, 2, 3, 0]);
        // Over twice as much: 2.5, 4.98, 0.75, 1.49. Halves round up.
        let w = LayerWitness::honest(&op(1).into(), &[&x]);
        assert_eq!(w.pre, vec![3, 5, 0, 1, 1, 0]);
        assert_eq!(
            (w.sum, w.squares, w.root),
            (vec![9, 0, 0], vec![41, 20000, 0], vec![1, 200, 0])
        );
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
    }

    #[test]
    fn a_layer_normalizations_bounds() {
        // 192 channels, as DeiT-Tiny has: n q is at most 192^2 * 2^14.
        let bound = norm_bound(&[1; 192], &[1000; 192], 5).unwrap();
        assert_eq!(bound.root, 192 * 128);
        // 128 * (190 + 192) is how far one channel can be from the rest.
        assert_eq!(bound.numerator, 1000 * 128 * (192 + 190));
        assert_eq!(bound.bits, 29);
        // One channel of scale 4 raises both.
        let mut scale = [1; 192];
        scale[7] = 4;
        let wider = norm_bound(&scale, &[1000; 192], 5).unwrap();
        assert_eq!(wider.numerator, 1000 * 128 * (190 * 4 + 195));
        assert_eq!(wider.root, ((192u64 * 207) << 14).isqrt());
        // The bounds are reached, or nearly: the worst input for a channel.
        let op = |scale: Vec<i32>, gain: Vec<i32>, shift| {
            NormOp::new("n", "x", "y", 1, scale, gain, shift, identity_table()).unwrap()
        };
        let one = op(scale.to_vec(), vec![1000; 192], 5);
        let mut x = vec![127i8; 192];
        x[7] = -128;
        let sums = one.sums(&x, 0);
        let reached = one.numerator(7, -128, sums.sum).unsigned_abs();
        assert!(reached <= wider.numerator && reached * 100 > wider.numerator * 99);
        let halves: Vec<i8> = (0..192)
            .map(|k| if k % 2 == 0 { -128 } else { 127 })
            .collect();
        let root = one.sums(&halves, 0).root as u64;
        assert!(root <= wider.root && root * 100 > wider.root * 98);

        // What is refused. The squares of the scales, over all the channels.
        assert!(norm_bound(&[1; 2047], &[1; 2047], 0).is_ok());
        assert!(norm_bound(&[1; 2048], &[1; 2048], 0).is_err());
        assert!(norm_bound(&[4; 511], &[1; 511], 0).is_ok());
        assert!(norm_bound(&[4; 512], &[1; 512], 0).is_err());
        // The squares alone, where there are few channels.
        assert!(norm_bound(&[255], &[1], 0).is_ok());
        assert!(norm_bound(&[256], &[1], 0).is_err());
        // The division: the gains, and the shift.
        assert!(norm_bound(&[1; 192], &[8000; 192], 5).is_ok());
        assert!(norm_bound(&[1; 192], &[11000; 192], 5).is_err());
        assert!(norm_bound(&[1; 192], &[1; 192], 7).is_ok());
        assert!(norm_bound(&[1; 192], &[1; 192], 8).is_err());
        for (scale, gain, shift) in [
            (vec![], vec![], 0),
            (vec![1, 1], vec![1], 0),
            (vec![1, 0], vec![1, 1], 0),
            (vec![1, -1], vec![1, 1], 0),
            (vec![1, 1 << 16], vec![1, 1], 0),
            (vec![1, 1], vec![i32::MIN, 1], 0),
            (vec![1, 1], vec![1, 1], 30),
        ] {
            assert!(
                norm_bound(&scale, &gain, shift).is_err(),
                "{scale:?} {gain:?} {shift}"
            );
        }
        let table = identity_table();
        assert!(NormOp::new("n", "x", "y", 0, vec![1], vec![1], 0, table).is_err());
    }

    /// What the two equations of a root's row rest on: that their sides
    /// cannot differ by the product of the two moduli.
    #[test]
    fn a_layer_normalizations_root_cannot_wrap() {
        let p = (1i64 << 31) - 1;
        let variance = 1i64 << (2 * NORM_ROOT_BITS);
        let root = 1i64 << NORM_ROOT_BITS;
        // n q and m^2 below 2^36, the root below 2^18, a distance of 24 bits.
        let (high, low) = (variance, -(variance + root * root + (1 << 24)));
        assert!(high < 256 * p && -low < 256 * p);
        // The low bytes' equation, with its carry, holds over the integers.
        assert!(255 * 255 * 3 + 255 + 256 * (1 << 16) < p);
        // The carry of an honest row is in range.
        let least: i64 = -(2 * 255 * 255 + 255);
        assert!(least.div_euclid(256) + 512 >= 0);
        // The division's two range checks, at their widest.
        assert!((1i64 << 30) - 2 + (1 << 30) < p);
    }

    #[test]
    fn dot_layouts() {
        for (positions, want) in [
            ([1, 1], (1, 1)),
            ([4, 4], (4, 4)),
            ([5, 5], (3, 3)),
            ([64, 64], (4, 4)),
            ([64, 3], (4, 1)),
            ([3, 64], (1, 4)),
            ([197, 197], (4, 4)),
        ] {
            let layout = DotLayout::for_positions(positions[0], positions[1]);
            assert_eq!((layout.a_cols, layout.b_cols), want, "{positions:?}");
        }
    }

    #[test]
    fn a_channel_dot_reads_two_tensors_of_different_lengths() {
        let q = op_between("q", "x", "a", 12, 4);
        let k = op_between("k", "x", "b", 12, 6);
        let model = Model::new::<Op>(vec![
            q.clone().into(),
            k.clone().into(),
            dot(2, 1, [2, 3], 4).unwrap().into(),
        ])
        .unwrap();
        assert_eq!(model.inputs(2), [1, 2]);
        assert_eq!(model.read_counts(1), vec![1; 4]);
        assert_eq!(model.read_counts(2), vec![1; 6]);
        // The sides the other way round do not fit the tensors.
        let wrong: Vec<Op> = vec![q.into(), k.into(), dot(2, 1, [3, 2], 4).unwrap().into()];
        assert!(Model::new(wrong).is_err());
    }

    fn op_between(name: &str, input: &str, output: &str, n_in: usize, n_out: usize) -> LinearOp {
        let mut op = layer(name, input, output, n_in, n_out);
        op.matmul = Matmul::Check;
        op
    }

    fn scaled(input_shifts: [u32; 2], shift: u32) -> Result<AddOp, ModelError> {
        AddOp::scaled("s", "a", "b", "y", 4, input_shifts, shift, identity_table())
    }

    #[test]
    fn a_scaled_add_by_hand() {
        // a + 4 b, then a shift of 3: a rounded eighth of it.
        let op: Op = scaled([0, 2], 3).unwrap().into();
        let (a, b) = ([10i8, -7, 127, -128], [3i8, 5, 127, -128]);
        let w = LayerWitness::honest(&op, &[&a, &b]);
        assert_eq!(w.acc, vec![22, 13, 635, -640]);
        // 22/8 = 2.75, 13/8 = 1.625, 635/8 = 79.375, -640/8 = -80.
        assert_eq!(w.q, vec![3, 2, 79, -80]);
        assert_eq!(w.r, vec![2, 1, 7, 4]);
        assert_eq!((w.pre.clone(), w.y.clone()), (w.q.clone(), w.q.clone()));
        assert_eq!(w.d, vec![0; 4]);
        for (j, &acc) in w.acc.iter().enumerate() {
            assert_eq!(acc + 4, w.q[j] * 8 + w.r[j]);
        }
        // A half rounds up, for either sign: 20/8 = 2.5 and -20/8 = -2.5.
        let w = LayerWitness::honest(&op, &[&[20, -20, 0, 0], &[0, 0, 5, -5]]);
        assert_eq!(w.acc, vec![20, -20, 20, -20]);
        assert_eq!(w.q, vec![3, -2, 3, -2]);
        // Saturation: 8 a + b, halved.
        let op: Op = scaled([3, 0], 1).unwrap().into();
        let w = LayerWitness::honest(&op, &[&[127, -128, 1, 0], &[127, -128, -9, 1]]);
        assert_eq!(w.acc, vec![1143, -1152, -1, 1]);
        assert_eq!(w.q, vec![572, -576, 0, 1]);
        assert_eq!(w.pre, vec![127, -128, 0, 1]);
        assert_eq!(
            (w.b_hi.clone(), w.b_lo.clone()),
            (vec![1, 0, 0, 0], vec![0, 1, 0, 0])
        );
        assert_eq!(w.d, vec![572 - 128, -129 + 576, 0, 0]);
        // Two tensors at one scale and an output at half of it.
        let op: Op = scaled([0, 0], 1).unwrap().into();
        let w = LayerWitness::honest(&op, &[&[127, -128, 1, 0], &[127, -128, 0, -1]]);
        assert_eq!(w.pre, vec![127, -128, 1, 0]);
        assert_eq!(op.rescale(), Some((1, 9)));
    }

    #[test]
    fn a_product_by_hand() {
        let product = |shift| ProductOp::new("p", "a", "b", "y", 4, shift, identity_table());
        // The bound takes both sides at -128.
        let op = product(7).unwrap();
        assert_eq!(op.bound.abs_acc, 128 * 128);
        assert_eq!((op.bound.abs_q, op.bound.q_bits), (129, 9));
        let op: Op = op.into();
        assert_eq!(op.rescale(), Some((7, 9)));
        assert_eq!(op.input_lens(), vec![4, 4]);
        let w = LayerWitness::honest(&op, &[&[100, -128, 127, -3], &[100, -128, -127, 50]]);
        assert_eq!(w.acc, vec![10000, 16384, -16129, -150]);
        // 78.125, 128 (saturated), -126.008 and -1.17.
        assert_eq!(w.q, vec![78, 128, -126, -1]);
        assert_eq!(w.pre, vec![78, 127, -126, -1]);
        for (j, &acc) in w.acc.iter().enumerate() {
            assert_eq!(acc + 64, w.q[j] * 128 + w.r[j]);
        }
        // A half rounds up: 64/128 and -64/128.
        let w = LayerWitness::honest(&op, &[&[8, -8, 0, 1], &[8, 8, 0, 1]]);
        assert_eq!(w.q, vec![1, 0, 0, 0]);
        // Every int8 value against a few others.
        let every: Vec<i8> = (-128..=127).collect();
        let wide: Op = ProductOp::new("p", "a", "b", "y", 256, 7, identity_table())
            .unwrap()
            .into();
        for b in [-128i8, -7, -1, 0, 1, 3, 127] {
            let w = LayerWitness::honest(&wide, &[&every, &[b; 256]]);
            let want: Vec<i64> = every.iter().map(|&a| a as i64 * b as i64).collect();
            assert_eq!(w.acc, want, "{b}");
        }
        // A shift of 0 does not rescale, and one the quotient's bits do not
        // fit beside is outside the spec.
        assert!(product(0).is_err());
        assert!(product(28).is_ok());
        assert!(product(29).is_err());
        assert!(ProductOp::new("p", "a", "b", "y", 0, 7, identity_table()).is_err());
        assert!(ProductOp::new("p", "a", "b", "y", 4, 7, vec![0; 3]).is_err());
        assert!(ProductOp::new("p", "a", "b", "", 4, 7, identity_table()).is_err());
    }

    #[test]
    fn a_rotary_by_hand() {
        // Two pairs of channels, (0, 1) and (2, 3), at two positions.
        let rotary = |half, shift, cos: Vec<i32>, sin: Vec<i32>| {
            RotaryOp::new(
                "r",
                "x",
                "y",
                [4, 2],
                half,
                shift,
                [cos, sin],
                identity_table(),
            )
        };
        let one = 1 << 14;
        // A quarter turn: the first of a pair takes minus its partner, the
        // second its partner.
        let op = rotary(
            1,
            14,
            vec![0; 8],
            vec![-one, -one, one, one, -one, -one, one, one],
        )
        .unwrap();
        assert_eq!((op.partner(0), op.partner(2), op.partner(5)), (2, 0, 7));
        assert_eq!(op.bound.abs_acc, 128 * one as u64);
        let op: Op = op.into();
        assert_eq!(op.input_lens(), vec![8]);
        let x = [10i8, -20, 30, 40, -128, 5, 127, -6];
        let w = LayerWitness::honest(&op, &[&x]);
        assert_eq!(
            w.acc.iter().map(|a| a / one as i64).collect::<Vec<_>>(),
            [-30, -40, 10, -20, -127, 6, -128, 5]
        );
        assert_eq!(w.pre, vec![-30, -40, 10, -20, -127, 6, -128, 5]);
        // Halves of a channel's runs: with half 2, channel 0 pairs with 2
        // and 1 with 3, as with half 1 for four channels in a run of two
        // runs; with four channels and half 2 the partners are c + 2 and
        // c - 2.
        let op = rotary(2, 14, vec![one; 8], vec![0; 8]).unwrap();
        assert_eq!(
            (0..4).map(|c| op.partner_channel(c)).collect::<Vec<_>>(),
            [2, 3, 0, 1]
        );
        let op = rotary(1, 14, vec![one; 8], vec![0; 8]).unwrap();
        assert_eq!(
            (0..4).map(|c| op.partner_channel(c)).collect::<Vec<_>>(),
            [1, 0, 3, 2]
        );
        // Rounding: (3 * 5 + 1 * 7) / 4 = 5.5, up to 6.
        let op: Op = rotary(1, 2, vec![3; 8], vec![1; 8]).unwrap().into();
        let w = LayerWitness::honest(&op, &[&[5, 0, 7, 0, 0, 0, 0, 0]]);
        assert_eq!((w.acc[0], w.q[0]), (22, 6));
        // Refusals: no pairs, pairs that do not fill the channels, integers
        // too large, too few of them, no rescale, and a rescale the quotient
        // does not fit beside.
        assert!(rotary(0, 14, vec![0; 8], vec![0; 8]).is_err());
        assert!(RotaryOp::new(
            "r",
            "x",
            "y",
            [6, 2],
            2,
            14,
            [vec![0; 12], vec![0; 12]],
            identity_table()
        )
        .is_err());
        assert!(rotary(1, 14, vec![ROTARY_MAX; 8], vec![-ROTARY_MAX; 8]).is_ok());
        assert!(rotary(1, 14, vec![ROTARY_MAX + 1; 8], vec![0; 8]).is_err());
        assert!(rotary(1, 14, vec![0; 8], vec![-ROTARY_MAX - 1; 8]).is_err());
        assert!(rotary(1, 14, vec![0; 7], vec![0; 8]).is_err());
        assert!(rotary(1, 0, vec![one; 8], vec![0; 8]).is_err());
        assert!(rotary(1, 22, vec![ROTARY_MAX; 8], vec![ROTARY_MAX; 8]).is_ok());
        assert!(rotary(1, 29, vec![ROTARY_MAX; 8], vec![ROTARY_MAX; 8]).is_err());
    }

    #[test]
    fn an_add_with_no_shifts_is_the_add_without_a_rescale() {
        let plain = AddOp::new("s", "a", "b", "y", 4, identity_table()).unwrap();
        assert_eq!(scaled([0, 0], 0).unwrap(), plain);
        assert!(!plain.is_scaled() && plain.bound.is_none());
        let op: Op = plain.into();
        assert_eq!(op.rescale(), None);
        let w = LayerWitness::honest(&op, &[&[100, -100, 1, 0], &[100, -100, 2, 0]]);
        assert!(w.acc.is_empty() && w.q.is_empty() && w.r.is_empty());
        assert_eq!(w.pre, vec![127, -128, 3, 0]);
    }

    #[test]
    fn a_scaled_adds_shifts_are_checked() {
        // The bound is the layer's, for two inputs of size up to 128.
        let op = scaled([1, 3], 2).unwrap();
        let bound = op.bound.unwrap();
        assert_eq!(bound.abs_acc, 128 * (2 + 8));
        assert_eq!(bound.abs_shifted, 1282);
        assert_eq!((bound.abs_q, bound.q_bits), (321, 10));
        assert!(op.is_scaled());
        // An add that shifts an input must rescale.
        assert!(scaled([1, 0], 0).is_err());
        assert!(scaled([0, 3], 0).is_err());
        // The largest input shift, and one more.
        assert!(scaled([MAX_INPUT_SHIFT, 0], 5).is_ok());
        assert!(scaled([MAX_INPUT_SHIFT + 1, 0], 5).is_err());
        assert!(scaled([0, MAX_INPUT_SHIFT + 1], 5).is_err());
        assert!(scaled([0, 40], 5).is_err());
        // Two inputs at the largest shift pass the accumulator bound.
        assert!(scaled([MAX_INPUT_SHIFT, MAX_INPUT_SHIFT], 5).is_err());
        assert!(scaled([20, 20], 5).is_ok());
        // A rescale shift outside the spec: the quotient takes two bits at
        // the least, and the two together at most thirty.
        assert!(scaled([0, 0], 30).is_err());
        assert!(scaled([0, 0], 29).is_err());
        assert!(scaled([0, 0], 28).is_ok());
        assert!(AddOp::scaled("s", "a", "b", "y", 0, [0, 1], 1, identity_table()).is_err());
        assert!(AddOp::scaled("s", "a", "b", "y", 4, [0, 1], 1, vec![0; 3]).is_err());
    }

    #[test]
    fn joins_and_parts_by_hand() {
        let concat = |inputs: &[(&str, usize, usize)], axis| {
            CopyOp::concat("join", inputs, "y", axis).map(|op| op.sources)
        };
        // Two channels, of one and two positions.
        assert_eq!(
            concat(&[("a", 2, 1), ("b", 2, 2)], Axis::Positions).unwrap(),
            [(0, 0), (1, 0), (1, 1), (0, 1), (1, 2), (1, 3)]
        );
        assert_eq!(
            concat(&[("a", 1, 2), ("b", 2, 2)], Axis::Channels).unwrap(),
            [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3)]
        );
        let huge = 1 << MAX_LOG_TABLE_SIZE;
        for (inputs, axis) in [
            (vec![("a", 2, 1)], Axis::Positions),
            (vec![], Axis::Channels),
            (vec![("a", 2, 1), ("b", 3, 1)], Axis::Positions),
            (vec![("a", 2, 1), ("b", 2, 2)], Axis::Channels),
            (vec![("a", 2, 0), ("b", 2, 1)], Axis::Positions),
            (vec![("a", 1, huge), ("b", 1, 1)], Axis::Positions),
            (vec![("a", usize::MAX, 2), ("b", 1, 2)], Axis::Channels),
            (vec![("a/b", 2, 1), ("b", 2, 1)], Axis::Positions),
        ] {
            assert!(concat(&inputs, axis).is_err(), "{inputs:?}");
        }

        let take =
            |range, axis| CopyOp::take("part", "x", [2, 3], "y", axis, range).map(|op| op.sources);
        assert_eq!(
            take(1..3, Axis::Positions).unwrap(),
            [(0, 1), (0, 2), (0, 4), (0, 5)]
        );
        assert_eq!(
            take(1..2, Axis::Channels).unwrap(),
            [(0, 3), (0, 4), (0, 5)]
        );
        assert_eq!(take(0..2, Axis::Channels).unwrap().len(), 6);
        #[allow(clippy::reversed_empty_ranges)]
        for (range, axis) in [
            (0..4, Axis::Positions),
            (0..3, Axis::Channels),
            (1..1, Axis::Positions),
            (2..1, Axis::Positions),
            (3..usize::MAX, Axis::Positions),
        ] {
            assert!(take(range.clone(), axis).is_err(), "{range:?}");
        }
        assert!(ConstantOp::new("c", "y", vec![]).is_err());
    }

    #[test]
    fn a_model_may_begin_with_constants() {
        let constant = |name: &str, output: &str| -> Op {
            ConstantOp::new(name, output, vec![1, 2]).unwrap().into()
        };
        let add = |name: &str, a: &str, b: &str, output: &str| -> Op {
            AddOp::new(name, a, b, output, 2, identity_table())
                .unwrap()
                .into()
        };
        let ops = vec![
            constant("a", "p"),
            constant("b", "q"),
            add("first", "p", "q", "r"),
            add("second", "r", "x", "y"),
        ];
        let model = Model::new(ops).unwrap();
        assert_eq!(model.input_name(), "x");
        assert_eq!((model.inputs(0), model.inputs(3)), (&[][..], &[3, 0][..]));
        assert_eq!(model.tensor_name(0), "x");
        let witness = ModelWitness::honest(&model, &[10, 20]);
        assert_eq!(witness.layers[3].y, [12, 24]);
        // No input; a constant nothing reads; a tensor read before it is
        // written; and a model that only moves its input about.
        let part = || -> Op {
            CopyOp::take("part", "x", [1, 2], "y", Axis::Positions, 0..1)
                .unwrap()
                .into()
        };
        for bad in [
            vec![constant("a", "p")],
            vec![constant("a", "p"), add("first", "p", "p", "y")],
            vec![constant("a", "p"), add("first", "x", "x", "y")],
            vec![add("first", "x", "p", "y"), constant("a", "p")],
            vec![part()],
        ] {
            assert!(Model::new(bad.clone()).is_err(), "{bad:?}");
        }
    }

    /// How often an element is read depends on how often it is copied, which
    /// may be never.
    #[test]
    fn copies_count_as_reads() {
        let ops: Vec<Op> = vec![
            CopyOp::take("part", "x", [2, 3], "p", Axis::Positions, 1..2)
                .unwrap()
                .into(),
            CopyOp::concat(
                "join",
                &[("p", 2, 1), ("x", 2, 3), ("p", 2, 1)],
                "j",
                Axis::Positions,
            )
            .unwrap()
            .into(),
            CopyOp::take("end", "j", [2, 5], "e", Axis::Positions, 3..5)
                .unwrap()
                .into(),
            AddOp::new("add", "e", "e", "y", 4, identity_table())
                .unwrap()
                .into(),
        ];
        let model = Model::new(ops).unwrap();
        assert_eq!(model.read_counts(0), [1, 2, 1, 1, 2, 1]);
        assert_eq!(model.read_counts(1), [2, 2]);
        assert_eq!(model.read_counts(2), [0, 0, 0, 1, 1, 0, 0, 0, 1, 1]);
        assert_eq!(model.read_counts(3), [2; 4]);
    }

    /// `io.npz` holds each public tensor at its width: int8 for 8 bits,
    /// int16 inside the width for 9 to 16, int32 for token ids.
    #[test]
    fn public_values_are_read_at_their_widths() {
        use crate::npy::testing::{encode_ints, encode_npz};
        let dir = std::env::temp_dir().join(format!("tinystark-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("io.npz");
        let write = |x: (DType, &[i64]), y: (DType, &[i64])| {
            let bytes = encode_npz(
                &[
                    ("x", encode_ints(x.0, &[x.1.len()], x.1)),
                    ("y", encode_ints(y.0, &[y.1.len()], y.1)),
                ],
                zip::CompressionMethod::Stored,
            );
            std::fs::write(&path, bytes).unwrap();
        };
        let load = |input_bits, output_bits| {
            PublicIo::load(&path, ("x", 3, None, input_bits), ("y", 2, output_bits))
        };
        // A wide input and a wide output, at the edges of their widths.
        write(
            (DType::I16, &[-2048, 2047, 5]),
            (DType::I16, &[-32768, 32767]),
        );
        let io = load(12, 16).unwrap();
        assert_eq!(
            (io.input, io.output),
            (vec![-2048, 2047, 5], vec![-32768, 32767])
        );
        // Past a width.
        assert!(load(11, 16)
            .unwrap_err()
            .0
            .contains("11 bits wide, and holds -2048"));
        write((DType::I16, &[1, 2, 3]), (DType::I16, &[-4097, 0]));
        assert!(load(12, 13).unwrap_err().0.contains("holds -4097"));
        assert!(load(12, 14).is_ok());
        // Int8 values where a tensor is wide, and int16 where it is int8.
        write((DType::I8, &[1, 2, 3]), (DType::I16, &[0, 0]));
        assert!(load(12, 12).is_err());
        assert!(load(8, 12).is_ok());
        write((DType::I16, &[1, 2, 3]), (DType::I8, &[0, 0]));
        assert!(load(12, 12).is_err());
        assert!(load(8, 8).is_err());
        assert!(load(12, 8).is_ok());
        // A width outside the spec.
        assert!(load(17, 8).unwrap_err().0.contains("bits wide"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ---- the argmax ---------------------------------------------------------

    fn argmax_of(
        weight: Vec<i16>,
        bias: Vec<i32>,
        channels: usize,
        bits: [u32; 2],
    ) -> Result<ArgmaxOp, ModelError> {
        let choices = bias.len();
        ArgmaxOp::new(
            "pick",
            "x",
            "ids",
            [channels, 1, 2],
            choices,
            Weights::wide(weight, bits[1]),
            bias,
            bits[0],
        )
    }

    #[test]
    fn an_argmaxs_bound_is_its_accumulators_alone() {
        // The same layer as tests/test_argmax.py::test_the_bound_is_the_accumulators_alone.
        let small = argmax_of(vec![3, -4, 1, 2], vec![10, -50], 2, [8, 8]).unwrap();
        assert_eq!(small.layer.bound.abs_acc, 128 * 7 + 10);
        assert_eq!(small.d_bits, 11);
        assert_eq!((small.choices(), small.positions()), (2, 2));
        // Nothing of a rescale: no shift, no table, and its own order.
        assert_eq!((small.layer.shift, small.layer.table.len()), (0, 0));
        assert!(small.layer.by_position);
        // 128 * 127 * 33026 is 2^29 less 256: below 2^29, with no rescale's
        // rounding to leave room for.
        let fits = argmax_of(vec![127; 2 * 33026], vec![0, 0], 33026, [8, 8]).unwrap();
        assert_eq!(fits.layer.bound.abs_acc, (1 << 29) - 256);
        assert_eq!(fits.d_bits, 30);
        for refused in [
            argmax_of(vec![127; 2 * 33027], vec![0, 0], 33027, [8, 8]),
            // The bias counts, and so do the two widths.
            argmax_of(vec![1; 8], vec![1 << 29, 0], 4, [8, 8]),
            argmax_of(vec![127; 2 * 600], vec![0, 0], 600, [16, 8]),
            argmax_of(vec![2047; 2 * 4096], vec![0, 0], 4096, [8, 12]),
        ] {
            let refused = refused.unwrap_err().0;
            assert!(refused.contains("must stay below 2^29"), "{refused}");
        }
        // It chooses among two or more, of weights inside their width.
        let refused = argmax_of(vec![1, 1], vec![0], 2, [8, 8]).unwrap_err().0;
        assert!(refused.contains("two outputs or more"), "{refused}");
        let refused = argmax_of(vec![128, 1, 1, 1], vec![0, 0], 2, [8, 8])
            .unwrap_err()
            .0;
        assert!(refused.contains("outside its width of 8 bits"), "{refused}");
        assert!(argmax_of(vec![1; 4], vec![0, 0], 2, [7, 8]).is_err());
    }

    #[test]
    fn an_argmax_picks_the_lowest_index_among_the_largest() {
        let op = argmax_of(vec![1, 0, 1, 0, 0, 1], vec![0, 0, 5], 2, [8, 8]).unwrap();
        // (channels 2, positions 2): x[c * 2 + p].
        let acc = op.accumulate(&[7i8, -3, 2, 9]);
        // Output-major: outputs 0 and 1 are alike, output 2 is x[1][p] + 5.
        assert_eq!(acc, [7, -3, 7, -3, 7, 14]);
        assert_eq!(op.choose(&acc), [0, 2]);
        assert_eq!(op.choose(&[1, 1, 1, 1, 1, 1]), [0, 0]);
        assert_eq!(op.choose(&[1, 3, 2, 3, 2, 3]), [1, 0]);
        let witness = LayerWitness::honest(&Op::from(op), &[&[7i8, -3, 2, 9][..]]);
        assert_eq!((witness.acc, witness.y), (acc, vec![0, 2]));
        assert!(witness.q.is_empty() && witness.pre.is_empty());
    }

    #[test]
    fn an_argmax_is_a_models_last_operation() {
        let argmax = |input: &str, output: &str| {
            let mut op = argmax_of(vec![3, -4, 1, 2], vec![10, -50], 2, [8, 8]).unwrap();
            (op.layer.input, op.layer.output) = (input.into(), output.into());
            Op::from(op)
        };
        // Alone it is a model: it computes something, with no activation.
        let model = Model::new(vec![argmax("x", "ids")]).unwrap();
        assert_eq!((model.choices(), model.n_out()), (Some(2), 2));
        assert_eq!(model.widths().output_vocab, Some(2));
        // Each element is read once: a convolution of one by one.
        assert_eq!(model.read_counts(0), [1, 1, 1, 1]);
        assert_eq!(model.quantization(), QUANTIZATION);
        // Wide weights make it a model of v2, as a layer's do.
        let wide = argmax_of(vec![3, -4, 1, 2000], vec![10, -50], 2, [8, 12]).unwrap();
        assert_eq!(
            Model::new(vec![Op::from(wide)]).unwrap().quantization(),
            QUANTIZATION_V2
        );
        // Nothing comes after it, whatever that reads.
        let dense = |input: &str, output: &str, n_in: usize| {
            let op = LinearOp::new(
                "fc",
                input,
                output,
                n_in,
                1,
                3,
                vec![1; n_in],
                vec![0],
                MacWiring::dense(n_in, 1),
                relu_table(),
            );
            Op::from(op.unwrap())
        };
        for ops in [
            vec![argmax("x", "ids"), dense("ids", "y", 2)],
            vec![argmax("x", "ids"), dense("x", "y", 4)],
        ] {
            let refused = Model::new(ops).unwrap_err().0;
            assert!(
                refused.contains("which is a model's last operation"),
                "{refused}"
            );
        }
        // A model with no argmax has no choices.
        let plain = Model::new(vec![dense("x", "y", 4)]).unwrap();
        assert_eq!((plain.choices(), plain.widths().output_vocab), (None, None));
    }
}
