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
//! <model dir>/weights.npz    <op>.weight        int8   (n_out, n_in)
//!                            <op>.bias          int32  (n_out,)
//! <model dir>/wiring.npz     <op>.weight_index  int64  (n_out * n_in,)
//!                            <op>.input_index   int64  (n_out * n_in,)
//!                            <op>.reset         uint8  (n_out * n_in,)
//! <run dir>/witness.npz      <model input>      int8   (n_in,)
//!                            <op's output>      int8   (n_out,)   one per operation
//!                            <op>.pre           int8   (n_out,)   saturated, before the activation
//!                            <op>.acc           int64  (n_out,)
//!                            <op>.q, .r         int64  (n_out,)   rescale hints
//!                            <op>.b_lo, .b_hi, .d  int64 (n_out,) saturate hints
//! <run dir>/io.npz           <model input>      int8              the public statement
//!                            <model output>     int8
//! ```
//!
//! The activation table is 256 integers in `model.json`, entry `x + 128` for
//! input `x`.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::npy::{self, DType, Npz};

pub const SCHEMA_VERSION: u32 = 1;
/// Identifies the table layout. A verifier implements exactly one.
pub const ARITHMETIZER: &str = "stark-tinygrad-air/m5";
pub const FIELD: &str = "m31";
pub const QUANTIZATION: &str = "stark-tinygrad-quant-v0";

/// A layer is accepted only if `q_bits + shift <= MAX_RESCALE_BITS`. See the
/// quantization spec in docs/DESIGN.md. This is the second implementation of
/// that rule; the first is `accumulator_bound` in the Python package, and a
/// test checks they agree.
pub const MAX_RESCALE_BITS: u32 = 30;

/// Largest table this crate will build, as a log2 row count.
pub const MAX_LOG_TABLE_SIZE: u32 = 26;

/// Most operations a model may have.
pub const MAX_OPS: usize = 64;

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
#[derive(Clone, Debug, PartialEq, Eq)]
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

/// One linear layer: `acc_j = bias_j + sum_i weight[j][i] * x[i]`, then a
/// rescale by `shift`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearOp {
    pub name: String,
    pub input: String,
    pub output: String,
    pub n_in: usize,
    pub n_out: usize,
    pub shift: u32,
    /// Row-major, `n_out` rows of `n_in`.
    pub weight: Vec<i8>,
    pub bias: Vec<i32>,
    pub wiring: MacWiring,
    /// The activation table: entry `x + 128` is the output for input `x`.
    pub table: Vec<i8>,
    pub bound: AccumulatorBound,
    /// How this layer's products are proved. `Rows` until changed.
    pub matmul: Matmul,
}

pub const ACTIVATION_TABLE_SIZE: usize = 256;

/// T[x + 128] = max(x, 0).
pub fn relu_table() -> Vec<i8> {
    (-128i16..128).map(|x| x.max(0) as i8).collect()
}

/// T[x + 128] = x: a layer with no activation.
pub fn identity_table() -> Vec<i8> {
    (-128i16..128).map(|x| x as i8).collect()
}

impl LinearOp {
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
        for (what, text) in [("operation", name), ("tensor", input), ("tensor", output)] {
            check_name(what, text)?;
        }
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
        if table.len() != ACTIVATION_TABLE_SIZE {
            return err(format!(
                "activation table has {} entries, expected {ACTIVATION_TABLE_SIZE}",
                table.len()
            ));
        }
        let bound = accumulator_bound(&weight, &bias, n_in, shift)?;
        Ok(Self {
            name: name.into(),
            input: input.into(),
            output: output.into(),
            n_in,
            n_out,
            shift,
            weight,
            bias,
            wiring,
            table,
            bound,
            matmul: Matmul::Rows,
        })
    }

    /// The weight that multiplies input `i` in output `j`.
    pub fn weight_at(&self, j: usize, i: usize) -> i8 {
        self.weight[j * self.n_in + i]
    }

    /// The activation's output for a saturated value.
    pub fn activate(&self, x: i8) -> i8 {
        self.table[(x as i16 + 128) as usize]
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
/// refused unless `B_q + s <= 30`.
pub fn accumulator_bound(
    weight: &[i8],
    bias: &[i32],
    n_in: usize,
    shift: u32,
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
            128 * sum_abs_w + b.unsigned_abs() as u64
        })
        .max()
        .unwrap_or(0);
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

/// The model: a chain of dense layers. The first reads the model's input,
/// each later one reads the previous one's output, and the last one's output
/// is the model's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub ops: Vec<LinearOp>,
}

impl Model {
    /// Checks that the operations form a chain.
    pub fn new(ops: Vec<LinearOp>) -> Result<Self, ModelError> {
        if ops.is_empty() || ops.len() > MAX_OPS {
            return err(format!("a model has between 1 and {MAX_OPS} operations"));
        }
        let mut names: Vec<&str> = vec![&ops[0].input];
        for (k, op) in ops.iter().enumerate() {
            if k > 0 {
                let prev = &ops[k - 1];
                if op.input != prev.output {
                    return err(format!(
                        "operation {:?} must read {:?}, the output of the operation before it",
                        op.name, prev.output
                    ));
                }
                if op.n_in != prev.n_out {
                    return err(format!(
                        "operation {:?} reads {} elements but {:?} has {}",
                        op.name, op.n_in, prev.output, prev.n_out
                    ));
                }
            }
            names.push(&op.output);
        }
        let mut op_names: Vec<&str> = ops.iter().map(|op| op.name.as_str()).collect();
        for list in [&mut names, &mut op_names] {
            list.sort_unstable();
            if list.windows(2).any(|pair| pair[0] == pair[1]) {
                return err("operation names and tensor names must each be distinct");
            }
        }
        Ok(Self { ops })
    }

    /// A model of one layer. Convenient for tests.
    pub fn single(op: LinearOp) -> Self {
        Self { ops: vec![op] }
    }

    /// The same model with every layer's products proved the given way.
    pub fn with_matmul(mut self, matmul: Matmul) -> Self {
        for op in &mut self.ops {
            op.matmul = matmul;
        }
        self
    }

    pub fn input_name(&self) -> &str {
        &self.ops[0].input
    }

    pub fn output_name(&self) -> &str {
        &self.ops[self.ops.len() - 1].output
    }

    pub fn n_in(&self) -> usize {
        self.ops[0].n_in
    }

    pub fn n_out(&self) -> usize {
        self.ops[self.ops.len() - 1].n_out
    }

    /// How often each element of tensor `t` is read. Tensor `t` is the input
    /// of operation `t`. With one row per multiply the operation's wiring
    /// fixes the counts; the randomized check reads each element once. The
    /// last tensor is the model's output, read once per element by the
    /// verifier.
    pub fn read_counts(&self, tensor: usize) -> Vec<u32> {
        match self.ops.get(tensor) {
            Some(op) if op.matmul == Matmul::Check => vec![1; op.n_in],
            Some(op) => {
                let mut counts = vec![0u32; op.n_in];
                for &input in &op.wiring.input_index {
                    counts[input as usize] += 1;
                }
                counts
            }
            None => vec![1; self.n_out()],
        }
    }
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
    scale: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperationJson {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    input: String,
    output: String,
    shift: u32,
    /// 256 int8 values: entry `x + 128` is the activation's output for `x`.
    table: Vec<i64>,
}

fn to_u32_indices(what: &str, data: &[i64], bound: usize) -> Result<Vec<u32>, ModelError> {
    data.iter()
        .map(|&v| {
            if v >= 0 && (v as u64) < bound as u64 {
                Ok(v as u32)
            } else {
                err(format!("{what}: index {v} is out of range"))
            }
        })
        .collect()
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
            ("quantization", &json.quantization, QUANTIZATION),
        ] {
            if got != want {
                return err(format!(
                    "model.json has {what} {got:?}, this prover needs {want:?}"
                ));
            }
        }
        if json.operations.is_empty() || json.operations.len() > MAX_OPS {
            return err(format!("a model has between 1 and {MAX_OPS} operations"));
        }
        for op in &json.operations {
            if op.kind != "linear" {
                return err(format!("unsupported operation type {:?}", op.kind));
            }
            check_name("operation", &op.name)?;
            check_name("tensor", &op.input)?;
            check_name("tensor", &op.output)?;
        }

        // Each archive holds exactly the arrays of every operation.
        let keys = |parts: &[&str]| -> Vec<String> {
            json.operations
                .iter()
                .flat_map(|op| parts.iter().map(move |part| format!("{}.{part}", op.name)))
                .collect()
        };
        let mut weights = Npz::open(&dir.join("weights.npz"))?;
        weights.require_keys(&keys(&["weight", "bias"]))?;
        let mut wiring = Npz::open(&dir.join("wiring.npz"))?;
        wiring.require_keys(&keys(&["weight_index", "input_index", "reset"]))?;

        let mut ops = Vec::with_capacity(json.operations.len());
        for op in &json.operations {
            let key = |part: &str| format!("{}.{part}", op.name);
            let weight = weights.array(&key("weight"), DType::I8)?;
            let [n_out, n_in] = weight.shape[..] else {
                return err(format!("{}: weight must have shape (n_out, n_in)", op.name));
            };
            let bias = weights.array(&key("bias"), DType::I32)?;
            if bias.shape != [n_out] {
                return err(format!("{}: bias must have shape (n_out,)", op.name));
            }
            let rows = n_in
                .checked_mul(n_out)
                .ok_or_else(|| ModelError("layer is too large".into()))?;

            let mut read_wiring = |part: &str, dtype| -> Result<Vec<i64>, ModelError> {
                let array = wiring.array(&key(part), dtype)?;
                if array.shape != [rows] {
                    return err(format!(
                        "{}: wiring {part} must have shape ({rows},)",
                        op.name
                    ));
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

            ops.push(LinearOp::new(
                &op.name,
                &op.input,
                &op.output,
                n_in,
                n_out,
                op.shift,
                weight.data.iter().map(|&v| v as i8).collect(),
                bias.data.iter().map(|&v| v as i32).collect(),
                MacWiring {
                    weight_index,
                    input_index,
                    reset,
                },
                op.table
                    .iter()
                    .map(|&v| {
                        i8::try_from(v).map_err(|_| {
                            ModelError(format!("activation table entry {v} is not int8"))
                        })
                    })
                    .collect::<Result<Vec<i8>, _>>()?,
            )?);
        }
        let model = Self::new(ops)?;

        // The tensor list must declare exactly the model's tensors.
        let mut expected: Vec<(&str, usize)> = vec![(model.input_name(), model.n_in())];
        expected.extend(model.ops.iter().map(|op| (op.output.as_str(), op.n_out)));
        if json.tensors.len() != expected.len() {
            return err(format!(
                "model.json declares {} tensors, the operations use {}",
                json.tensors.len(),
                expected.len()
            ));
        }
        for (name, len) in expected {
            let tensor = json
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| ModelError(format!("tensor {name:?} is not declared")))?;
            if tensor.shape != [len] {
                return err(format!("tensor {name:?} must have shape ({len},)"));
            }
        }
        Ok(model)
    }
}

/// The public statement of one inference: the model's input and the output
/// the prover claims for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicIo {
    pub input: Vec<i8>,
    pub output: Vec<i8>,
}

impl PublicIo {
    /// Reads `io.npz`. Both arrays must be int8 by element type, which is the
    /// range check on the public values, and must have the given lengths.
    pub fn load(
        path: &Path,
        input: (&str, usize),
        output: (&str, usize),
    ) -> Result<Self, ModelError> {
        let mut io = Npz::open(path)?;
        io.require_keys(&[input.0.to_string(), output.0.to_string()])?;
        let mut read = |(name, len): (&str, usize)| -> Result<Vec<i8>, ModelError> {
            let array = io.array(name, DType::I8)?;
            if array.shape != [len] {
                return err(format!("public tensor {name:?} must have shape ({len},)"));
            }
            Ok(array.data.iter().map(|&v| v as i8).collect())
        };
        Ok(Self {
            input: read(input)?,
            output: read(output)?,
        })
    }
}

/// The values one inference supplies for one dense layer, one entry per
/// output element.
///
/// Everything here is taken as given. The prover does not recompute any of
/// it, so a wrong value reaches the constraints instead of being silently
/// repaired.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerWitness {
    /// The accumulators.
    pub acc: Vec<i64>,
    /// Rescale hints: `acc + 2^(s-1) = q * 2^s + r`.
    pub q: Vec<i64>,
    pub r: Vec<i64>,
    /// Saturate hints: 1 where q is below -128, 1 where q is above 127, and
    /// how far past the bound q is.
    pub b_lo: Vec<i64>,
    pub b_hi: Vec<i64>,
    pub d: Vec<i64>,
    /// The saturated value, before the activation.
    pub pre: Vec<i64>,
    /// The layer's output tensor, after the activation.
    pub y: Vec<i64>,
}

impl LayerWitness {
    /// What the quantization spec defines for this layer on input `x`.
    pub fn honest(op: &LinearOp, x: &[i8]) -> Self {
        assert_eq!(x.len(), op.n_in);
        let half = 1i64 << (op.shift - 1);
        let scale = 1i64 << op.shift;
        let acc: Vec<i64> = op
            .weight
            .chunks_exact(op.n_in)
            .zip(&op.bias)
            .map(|(row, &b)| {
                b as i64
                    + row
                        .iter()
                        .zip(x)
                        .map(|(&w, &xi)| w as i64 * xi as i64)
                        .sum::<i64>()
            })
            .collect();
        // Euclidean division by a positive number floors, as the spec does.
        let q: Vec<i64> = acc.iter().map(|&a| (a + half).div_euclid(scale)).collect();
        let r: Vec<i64> = acc.iter().map(|&a| (a + half).rem_euclid(scale)).collect();
        let b_hi: Vec<i64> = q.iter().map(|&q| (q > 127) as i64).collect();
        let b_lo: Vec<i64> = q.iter().map(|&q| (q < -128) as i64).collect();
        let d: Vec<i64> = q
            .iter()
            .map(|&q| match q {
                q if q > 127 => q - 128,
                q if q < -128 => -129 - q,
                _ => 0,
            })
            .collect();
        let pre: Vec<i64> = q.iter().map(|&q| q.clamp(-128, 127)).collect();
        let y: Vec<i64> = pre.iter().map(|&v| op.activate(v as i8) as i64).collect();
        Self {
            acc,
            q,
            r,
            b_lo,
            b_hi,
            d,
            pre,
            y,
        }
    }
}

/// The values one inference supplies: the model's input and every layer's
/// witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelWitness {
    /// The model's input tensor.
    pub x: Vec<i64>,
    pub layers: Vec<LayerWitness>,
}

impl ModelWitness {
    /// The witness the quantization spec defines for input `x`.
    pub fn honest(model: &Model, x: &[i8]) -> Self {
        let mut layers = Vec::with_capacity(model.ops.len());
        let mut current: Vec<i8> = x.to_vec();
        for op in &model.ops {
            let layer = LayerWitness::honest(op, &current);
            current = layer.y.iter().map(|&v| v as i8).collect();
            layers.push(layer);
        }
        Self {
            x: x.iter().map(|&v| v as i64).collect(),
            layers,
        }
    }

    /// The tensor that operation `k` reads: the model input, or the output
    /// of the operation before it.
    pub fn input_of(&self, k: usize) -> &[i64] {
        match k {
            0 => &self.x,
            _ => &self.layers[k - 1].y,
        }
    }

    /// The public statement this witness supports.
    pub fn public_io(&self) -> PublicIo {
        let last = &self.layers[self.layers.len() - 1];
        PublicIo {
            input: self.x.iter().map(|&v| v as i8).collect(),
            output: last.y.iter().map(|&v| v as i8).collect(),
        }
    }

    pub fn load(dir: &Path, model: &Model) -> Result<Self, ModelError> {
        const HINTS: [&str; 6] = ["acc", "q", "r", "b_lo", "b_hi", "d"];
        let mut witness = Npz::open(&dir.join("witness.npz"))?;
        let mut expected = vec![model.input_name().to_string()];
        for op in &model.ops {
            expected.push(op.output.clone());
            expected.push(format!("{}.pre", op.name));
            expected.extend(HINTS.iter().map(|part| format!("{}.{part}", op.name)));
        }
        witness.require_keys(&expected)?;
        let mut read = |key: String, dtype, len: usize| -> Result<Vec<i64>, ModelError> {
            let array = witness.array(&key, dtype)?;
            if array.shape != [len] {
                return err(format!("witness array {key:?} must have shape ({len},)"));
            }
            Ok(array.data)
        };
        let x = read(model.input_name().to_string(), DType::I8, model.n_in())?;
        let mut layers = Vec::with_capacity(model.ops.len());
        for op in &model.ops {
            let key = |part: &str| format!("{}.{part}", op.name);
            layers.push(LayerWitness {
                y: read(op.output.clone(), DType::I8, op.n_out)?,
                pre: read(key("pre"), DType::I8, op.n_out)?,
                acc: read(key("acc"), DType::I64, op.n_out)?,
                q: read(key("q"), DType::I64, op.n_out)?,
                r: read(key("r"), DType::I64, op.n_out)?,
                b_lo: read(key("b_lo"), DType::I64, op.n_out)?,
                b_hi: read(key("b_hi"), DType::I64, op.n_out)?,
                d: read(key("d"), DType::I64, op.n_out)?,
            });
        }
        Ok(Self { x, layers })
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
        let w = LayerWitness::honest(&op, &[5, -7]);
        assert_eq!(w.acc, vec![53, 450]);
        assert_eq!(w.q, vec![(53 + 4) / 8, (450 + 4) / 8]);
        assert_eq!(w.r, vec![(53 + 4) % 8, (450 + 4) % 8]);

        // Negative accumulators floor; they do not truncate.
        let op =
            LinearOp::dense("fc", 1, 3, 1, vec![1, 1, 1], vec![-3, -1, -2], relu_table()).unwrap();
        let w = LayerWitness::honest(&op, &[0]);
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

        assert!(Model::new(vec![]).is_err());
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
        assert_eq!(w.input_of(0), &[10, -20, 30, 40]);
        assert_eq!(w.input_of(1), w.layers[0].y.as_slice());
        // Layer a: every weight is 1, so each acc is the input's sum, 60.
        assert_eq!(w.layers[0].acc, vec![60; 3]);
        let second = LayerWitness::honest(
            &model.ops[1],
            &w.layers[0].y.iter().map(|&v| v as i8).collect::<Vec<_>>(),
        );
        assert_eq!(w.layers[1], second);
        assert_eq!(w.public_io().output.len(), 5);
    }
}
