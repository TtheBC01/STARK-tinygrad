//! The model commitment: everything a verifier holds about a model.

use serde::{Deserialize, Serialize};
use stwo::core::fields::m31::P;
use stwo::core::pcs::PcsConfig;
use stwo::core::vcs::blake2_hash::Blake2sHash;

use crate::air::{bus_entries, int8_bits, is_int8_bits, TableSpec, ENTRIES_LOG_PART};
use crate::model::{
    Matmul, ARITHMETIZER, FIELD, INT8_BITS, MAX_BITS, MAX_INPUT_SHIFT, MAX_LOG_TABLE_SIZE, MAX_OPS,
    MAX_POOL_WINDOW, MAX_RESCALE_BITS, MAX_SHIFTED_BITS, MAX_SOFTMAX_KEYS, QUANTIZATION,
    QUANTIZATION_V1, QUANTIZATION_V2, SCHEMA_VERSION,
};
use crate::util::{insecure_test_pcs_config, unreviewed_draft_1_pcs_config};

pub const HASH: &str = "blake2s";

/// What an accepted proof states: the committed model, on the public input,
/// produces the public output.
pub const STATEMENT: &str = "inference";

/// INSECURE: for tests.
pub const PARAMETERS_INSECURE_TEST: &str = "insecure-test";

/// A first draft of real parameters. UNREVIEWED: sized by arithmetic nobody
/// has checked, and claimed to give no particular security level.
pub const PARAMETERS_UNREVIEWED_DRAFT_1: &str = "unreviewed-draft-1";

/// Every parameter set, by name.
pub const PARAMETER_NAMES: [&str; 2] = [PARAMETERS_INSECURE_TEST, PARAMETERS_UNREVIEWED_DRAFT_1];

/// Proof parameters are chosen by name, never supplied as numbers, so a
/// commitment cannot carry parameters nobody reviewed.
pub fn named_parameters(name: &str) -> Option<PcsConfig> {
    match name {
        PARAMETERS_INSECURE_TEST => Some(insecure_test_pcs_config()),
        PARAMETERS_UNREVIEWED_DRAFT_1 => Some(unreviewed_draft_1_pcs_config()),
        _ => None,
    }
}

/// A public tensor: its key in `io.npz` and its length.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicTensor {
    pub name: String,
    pub len: usize,
    /// For a model whose input is token ids, on its public input: the
    /// vocabulary's size. The verifier accepts each id only from 0 to one
    /// less. On the public output of a model that ends in an argmax: how
    /// many the argmax chooses among, and the output is ids below it. Left
    /// out for a tensor's values, which the input and the output otherwise
    /// are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab: Option<usize>,
    /// For a padded model, on its public input of token ids: the padding
    /// token. The text is the ids before the first one, every id from there
    /// on must be one, and the verifier gives the length table each
    /// position's bit from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad: Option<usize>,
    /// For a part of a padded model that does not read the ids, a segment of
    /// a chain, on its public input: the number of the text's positions. Its
    /// statement gives the text's length, from 1 to this, and the verifier
    /// gives the length table each position's bit from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<usize>,
    /// Its width: 8, which is left out, or 9 to 16 for the input or output
    /// of a segment of a chain that begins or ends at a wide tensor. The
    /// verifier accepts each value only inside it.
    #[serde(default = "int8_bits", skip_serializing_if = "is_int8_bits")]
    pub bits: u32,
}

/// Facts about an operation, for people reading the file. Verification does
/// not use them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpInfo {
    pub name: String,
    /// `linear`, `conv2d`, `add`, `max_pool2d`, `channel_dot`,
    /// `softmax_average`, `layer_norm`, `concat`, `take`, `constant` or
    /// `argmax`. An add that shifts its inputs is an `add` with a rescale.
    pub kind: String,
    /// Elements of the tensor read, of either tensor an add reads, of the
    /// first a channel dot or a softmax reads, or of all that a `concat` joins.
    /// A constant reads none.
    pub n_in: usize,
    /// Elements of the second tensor a channel dot or a softmax reads, which
    /// may have another number of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_in_b: Option<usize>,
    /// Elements of the tensor written.
    pub n_out: usize,
    /// The rescale shift and quotient width. A max pooling, a softmax
    /// and a layer normalization have neither, nor has an add that does not shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_bits: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Commitment {
    pub schema_version: u32,
    pub arithmetizer: String,
    pub field: String,
    pub hash: String,
    pub quantization: String,
    pub statement: String,
    pub parameters: String,
    pub config: PcsConfig,
    #[serde(with = "hex_root")]
    pub preprocessed_root: Blake2sHash,
    pub public_input: PublicTensor,
    pub public_output: PublicTensor,
    pub tables: Vec<TableSpec>,
    pub info: Vec<OpInfo>,
}

impl Commitment {
    /// Checks that this verifier can interpret the commitment at all.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "schema_version is {}, this verifier reads {SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        for (what, got, want) in [
            ("arithmetizer", &self.arithmetizer, ARITHMETIZER),
            ("field", &self.field, FIELD),
            ("hash", &self.hash, HASH),
            ("statement", &self.statement, STATEMENT),
        ] {
            if got != want {
                return Err(format!("{what} is {got:?}, this verifier needs {want:?}"));
            }
        }
        match named_parameters(&self.parameters) {
            None => return Err(format!("unknown proof parameters {:?}", self.parameters)),
            Some(config) if config != self.config => {
                return Err(format!(
                    "config does not match the parameter set {:?}",
                    self.parameters
                ))
            }
            Some(_) => {}
        }
        for tensor in [&self.public_input, &self.public_output] {
            if tensor.len == 0 || tensor.len > 1 << MAX_LOG_TABLE_SIZE {
                return Err(format!("public tensor {:?} has a bad length", tensor.name));
            }
            if !(INT8_BITS..=MAX_BITS).contains(&tensor.bits) {
                return Err(format!(
                    "public tensor {:?} is {INT8_BITS} to {MAX_BITS} bits wide, not {}",
                    tensor.name, tensor.bits
                ));
            }
        }
        if self.public_input.vocab.is_some() && self.public_input.bits != INT8_BITS {
            return Err("token ids are not a wide tensor".into());
        }
        if self.public_input.name == self.public_output.name {
            return Err("the public input and output must have different names".into());
        }
        // An embedding's key is a channel's base plus an id, and keys are
        // below 2^26.
        if self
            .public_input
            .vocab
            .is_some_and(|vocab| vocab == 0 || vocab > 1 << MAX_LOG_TABLE_SIZE)
        {
            return Err("the vocabulary's size is outside the spec".into());
        }
        if self.public_output.pad.is_some() || self.public_output.tokens.is_some() {
            return Err("a model's output is not a text: it has no padding and no length".into());
        }
        if let Some(pad) = self.public_input.pad {
            if self.public_input.vocab.is_none_or(|vocab| pad >= vocab) {
                return Err("a padding token is one of the vocabulary's ids".into());
            }
        }
        validate_tables(&self.tables)?;
        // The output is ids exactly where the model ends in an argmax: one
        // for each position, each below the number the argmax chooses among.
        // Both numbers are the shape of the argmax's matmul check table.
        match (argmax_shape(&self.tables)?, self.public_output.vocab) {
            (None, None) => {}
            (Some(shape), Some(vocab))
                if vocab == shape.c_out
                    && self.public_output.len == shape.positions
                    && self.public_output.bits == INT8_BITS => {}
            _ => {
                return Err(
                    "a model's output is ids where it ends in an argmax, and only there: one \
                     for each of its positions, below the number it chooses among"
                        .into(),
                )
            }
        }
        // The length table and padded softmax tables are of a padded model,
        // and its padding token says how to find each position's bit; or of a
        // part of one, whose statement gives the length.
        let length = self.tables.get(1).is_some_and(TableSpec::is_length);
        let padded = self.tables.iter().any(TableSpec::is_padded);
        let (pad, tokens) = (self.public_input.pad, self.public_input.tokens);
        if length != padded || (length && pad.is_none() && tokens.is_none()) {
            return Err(
                "a padded softmax table needs the length table, and both a padding token or the \
                 text's positions"
                    .into(),
            );
        }
        if let Some(tokens) = tokens {
            if !length || pad.is_some() || self.public_input.vocab.is_some() || tokens == 0 {
                return Err(
                    "a statement gives the text's length only for a part of a padded model that \
                     does not read its ids, with a length table"
                        .into(),
                );
            }
        }
        if let Some(TableSpec::Length { log_size }) = self.tables.get(1) {
            let positions = tokens.unwrap_or(self.public_input.len);
            if 1usize << log_size < positions {
                return Err("the length table has a row for each position of the text".into());
            }
        }
        // The tables and the public tensors say whether the model is of v0
        // or of v1. A weight's width is in neither: a weight is a number in
        // a committed column. So a commitment may also be of v2, the spec of
        // a model with a weight wider than 8 bits, whatever its tables are.
        // Which it is goes into every proof's transcript, as it says it.
        let want = statement_quantization(&self.tables, self.widths());
        if self.quantization != want && self.quantization != QUANTIZATION_V2 {
            return Err(format!(
                "quantization is {:?}, and these tables and public tensors are of {want:?} or \
                 of {QUANTIZATION_V2:?}",
                self.quantization
            ));
        }
        // The verifier adds each public value, and a padded model's bit for
        // each position.
        let bits = match length {
            true => tokens.unwrap_or(self.public_input.len),
            false => 0,
        };
        validate_bus_entries(
            &self.tables,
            self.public_input.len + self.public_output.len + bits,
        )
    }
}

impl Commitment {
    /// How the statement's public values are read.
    pub fn widths(&self) -> PublicWidths {
        PublicWidths {
            vocab: self.public_input.vocab,
            pad: self.public_input.pad,
            tokens: self.public_input.tokens,
            input_bits: self.public_input.bits,
            output_bits: self.public_output.bits,
            output_vocab: self.public_output.vocab,
        }
    }
}

/// How a statement's public values are read: whether the input is token
/// ids, of which vocabulary, and the width of each of the two tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicWidths {
    pub vocab: Option<usize>,
    /// For a padded model, its padding token.
    pub pad: Option<usize>,
    /// For a part of one that does not read the ids, the text's positions.
    pub tokens: Option<usize>,
    pub input_bits: u32,
    pub output_bits: u32,
    /// For a model that ends in an argmax, how many it chooses among: the
    /// output is ids below this.
    pub output_vocab: Option<usize>,
}

impl PublicWidths {
    /// A model's: int8 values or token ids in, int8 values out.
    pub const fn int8(vocab: Option<usize>) -> Self {
        Self {
            vocab,
            pad: None,
            tokens: None,
            input_bits: INT8_BITS,
            output_bits: INT8_BITS,
            output_vocab: None,
        }
    }

    pub const fn is_wide(&self) -> bool {
        self.input_bits > INT8_BITS || self.output_bits > INT8_BITS
    }
}

/// The quantization spec a statement is of: v1 where its tables are, or
/// where its input or output is wide, which only a segment of a chain's is.
pub fn statement_quantization(tables: &[TableSpec], widths: PublicWidths) -> &'static str {
    match widths.is_wide() {
        true => QUANTIZATION_V1,
        false => quantization_of(tables),
    }
}

/// The quantization spec a table list is of: v1 where a table holds a wide
/// tensor, which a model of v1 has, and v0 where every table is of int8.
pub fn quantization_of(tables: &[TableSpec]) -> &'static str {
    let wide = tables
        .iter()
        .any(|table| table.reads_wide() || table.widths().iter().any(|&bits| bits > INT8_BITS));
    match wide {
        true => QUANTIZATION_V1,
        false => QUANTIZATION,
    }
}

/// Smallest table the SIMD backend can hold.
pub const MIN_LOG_TABLE_SIZE: u32 = 4;

/// The most parts an embedding's table has: its 2^26 entries at most, in
/// parts of `2^ENTRIES_LOG_PART`.
pub const MAX_ENTRIES_PARTS: u32 = 1 << (MAX_LOG_TABLE_SIZE - ENTRIES_LOG_PART);

/// What kind of operation a group of tables proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// A dense layer or a convolution, with how its products are proved.
    Linear(Matmul),
    /// A channel dot, which is proved with the randomized check only.
    Dot,
    /// A softmax average: a softmax table, a dot check table for its
    /// weighted sums, and a division table that takes them.
    Softmax,
    /// A layer normalization: a layer norm table and a root table.
    LayerNorm,
    Add,
    /// An add that shifts its inputs: a scaled add table and a rescale
    /// table that takes its accumulators over the bus.
    ScaledAdd,
    /// A product of two tensors: a product table and a rescale table that
    /// takes its accumulators over the bus.
    Product,
    /// A rotary: a rotary table and a rescale table that takes its
    /// accumulators over the bus.
    Rotary,
    /// An embedding: an embedding table, and the entries table of its own
    /// that it looks its values up in.
    Embedding,
    MaxPool,
    /// Tensors joined, or a part of one: a copy table.
    Copy,
    Constant,
    /// An argmax: a matmul check table in its order of powers, and an
    /// argmax table that takes the check's sum.
    Argmax,
}

/// Where one operation's rows are in a table list: which tables, and the
/// operation's position among each table's operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpPlace {
    pub kind: OpKind,
    /// The table with the operation's multiplies, its add or its pooling. For
    /// a softmax, the dot check table of its weighted sums.
    pub main: (usize, usize),
    /// The rescale table of an operation that has one: a dense layer, a
    /// convolution, a channel dot, a scaled add, a product or a rotary; or the division table of a
    /// softmax, which takes its accumulators the same way; or the argmax
    /// table of an argmax, which takes a check's sum as a rescale table does.
    pub rescale: Option<(usize, usize)>,
    /// The softmax table of a softmax, the root table of a layer
    /// normalization, or the entries table of an embedding. Any other
    /// operation has none.
    pub helper: Option<(usize, usize)>,
}

/// The order tables of each kind come in, between the Input table and the
/// Range table.
fn kind_rank(table: &TableSpec) -> Option<u32> {
    match table {
        TableSpec::Mac { .. } => Some(0),
        TableSpec::MatmulCheck { .. } => Some(1),
        TableSpec::DotCheck { .. } => Some(2),
        TableSpec::ScaledAdd { .. } => Some(3),
        TableSpec::Product { .. } => Some(4),
        TableSpec::Rotary { .. } => Some(5),
        TableSpec::Softmax { .. } => Some(6),
        TableSpec::Rescale { .. } => Some(7),
        TableSpec::Argmax { .. } => Some(8),
        TableSpec::Division { .. } => Some(9),
        TableSpec::LayerNorm { .. } => Some(10),
        TableSpec::Root { .. } => Some(11),
        TableSpec::Add { .. } => Some(12),
        TableSpec::MaxPool { .. } => Some(13),
        TableSpec::Copy { .. } => Some(14),
        TableSpec::Constant { .. } => Some(15),
        TableSpec::Embedding { .. } => Some(16),
        TableSpec::Activation { .. } => Some(17),
        TableSpec::Exponential { .. } => Some(18),
        TableSpec::Entries { .. } => Some(19),
        TableSpec::Input { .. } | TableSpec::Length { .. } | TableSpec::Range {} => None,
    }
}

/// Where each operation is in a table list, if the list is well formed.
///
/// A well-formed list is: the Input table; the multiply tables, one for each
/// dense layer proved by rows; the matmul check tables; the dot check tables;
/// the scaled add tables; the product tables; the rotary tables; the softmax tables; the rescale tables; the argmax
/// table, if the model ends in an argmax; the division
/// tables; the layer norm tables; the root tables; the add tables; the max
/// pooling tables; the copy tables; the constant tables; the embedding
/// tables; the activation tables; the exponential tables, if there is a
/// softmax; an entries table for each embedding; the Range table.
/// Within a kind, tables come in the order of their first operation, and a
/// table lists its operations in increasing order. Every operation from 0 to
/// the last is in exactly one multiply, matmul check, dot check, scaled add,
/// product, rotary, add, max pooling, copy or constant table. A
/// dense layer or convolution is also in exactly one rescale table, which
/// proves its products the same way; a channel dot is in one that takes the
/// sum of a check; and an add that shifts its inputs is in one rescale table
/// that takes its accumulators over the bus, as are a product and a rotary. A softmax is in one softmax
/// table, one dot check table and one division table, and in no other. A
/// layer normalization is in one layer norm table and one root table. An
/// argmax is the last operation, in a matmul check table that is in its
/// order of powers and in the argmax table; no other layer's matmul check
/// table is in that order, so it is alone in both.
///
/// Which operations share a table is not constrained further. Two tables may
/// have the same parameters: a prover splits a table that would grow too
/// tall.
pub fn op_places(tables: &[TableSpec]) -> Result<Vec<OpPlace>, String> {
    let malformed = |why: &str| {
        Err(format!(
            "malformed table list ({why}). Tables must be: input; length, for a padded model; a mac table for each layer \
             proved by rows; the matmul_check tables; the dot_check tables; the scaled_add tables; \
             the product tables; the rotary tables; the softmax tables; the rescale tables; the argmax table; the division tables; the layer_norm \
             tables; the root tables; the add tables; the max_pool tables; the copy tables; the constant \
             tables; the embedding tables; the activation tables; the exponential tables; \
             the entries tables; range"
        ))
    };
    let [TableSpec::Input { .. }, middle @ .., TableSpec::Range {}] = tables else {
        return malformed("the first table is the input and the last is the range");
    };
    // A padded model's length table comes second.
    let (first, middle) = match middle {
        [TableSpec::Length { .. }, rest @ ..] => (2, rest),
        _ => (1, middle),
    };

    // Kinds in order, and within a kind, tables in the order of their first
    // operation.
    let mut previous: Option<(u32, u32)> = None;
    let mut activations = 0u32;
    let mut exponentials = 0u32;
    for table in middle {
        let Some(rank) = kind_rank(table) else {
            return malformed("an input, length or range table in the middle");
        };
        let ops = table.ops();
        let order = match *table {
            TableSpec::Activation { id, .. } => {
                if id != activations {
                    return malformed("activation tables are numbered from 0 in order");
                }
                activations += 1;
                id
            }
            TableSpec::Exponential { id } => {
                if id != exponentials {
                    return malformed("exponential tables are numbered from 0 in order");
                }
                exponentials += 1;
                id
            }
            // An embedding's parts come in order, after those of the
            // embeddings before it.
            TableSpec::Entries { op, part, .. } => {
                if op as usize >= MAX_OPS || part >= MAX_ENTRIES_PARTS {
                    return malformed("an entries table is of an operation and a part that exist");
                }
                op * MAX_ENTRIES_PARTS + part
            }
            _ => {
                let strictly_increasing = ops.windows(2).all(|pair| pair[0] < pair[1]);
                let in_range = ops.iter().all(|&op| (op as usize) < MAX_OPS);
                if ops.is_empty() || !strictly_increasing || !in_range {
                    return malformed("a table lists its operations in increasing order");
                }
                ops[0]
            }
        };
        if previous.is_some_and(|before| (rank, order) <= before) {
            return malformed("tables are out of order");
        }
        previous = Some((rank, order));
    }
    // An argmax looks nothing up in one, and may be a model's only
    // operation that computes anything.
    let argmax = middle
        .iter()
        .any(|table| matches!(table, TableSpec::Argmax { .. }));
    if activations == 0 && !argmax {
        return malformed("there is no activation table");
    }

    // Each operation's tables.
    let n_ops = middle
        .iter()
        .flat_map(|table| table.ops())
        .map(|&op| op as usize + 1)
        .max()
        .unwrap_or(0);
    if n_ops == 0 {
        return malformed("there are no operations");
    }
    let mut main: Vec<Option<(usize, usize, OpKind)>> = vec![None; n_ops];
    /// What takes an operation's accumulators, and how they reach it.
    #[derive(Clone, Copy)]
    enum Taker {
        Rescale(Matmul),
        Division,
        Argmax,
    }
    let mut taker: Vec<Option<(usize, usize, Taker)>> = vec![None; n_ops];
    let mut softmax: Vec<Option<(usize, usize)>> = vec![None; n_ops];
    let mut root: Vec<Option<(usize, usize)>> = vec![None; n_ops];
    let mut entries: Vec<Option<(usize, usize)>> = vec![None; n_ops];
    let mut entries_parts: Vec<u32> = vec![0; n_ops];
    for (index, table) in middle.iter().enumerate() {
        // The index in the whole list, where the Input table is first, and a
        // length table second.
        let index = index + first;
        for (position, &op) in table.ops().iter().enumerate() {
            let op = op as usize;
            let kind = match *table {
                TableSpec::Mac { input, .. } => {
                    // An operation reads only the model's input or the
                    // output of an earlier operation.
                    if input as usize > op {
                        return malformed("an operation reads a later tensor");
                    }
                    Some(OpKind::Linear(Matmul::Rows))
                }
                TableSpec::MatmulCheck { .. } => Some(OpKind::Linear(Matmul::Check)),
                TableSpec::DotCheck { .. } => Some(OpKind::Dot),
                TableSpec::Add { .. } => Some(OpKind::Add),
                TableSpec::ScaledAdd { .. } => Some(OpKind::ScaledAdd),
                TableSpec::Product { .. } => Some(OpKind::Product),
                TableSpec::Rotary { .. } => Some(OpKind::Rotary),
                TableSpec::Embedding { .. } => Some(OpKind::Embedding),
                TableSpec::Entries { part, .. } => {
                    // Numbered from 0, which is the one the operation's place
                    // names.
                    if part != entries_parts[op] {
                        return malformed("an embedding's entries tables are numbered from 0");
                    }
                    if part == 0 {
                        entries[op] = Some((index, position));
                    }
                    entries_parts[op] += 1;
                    None
                }
                TableSpec::MaxPool { .. } => Some(OpKind::MaxPool),
                TableSpec::Copy { .. } => Some(OpKind::Copy),
                TableSpec::Constant { .. } => Some(OpKind::Constant),
                TableSpec::Rescale { .. }
                | TableSpec::Division { .. }
                | TableSpec::Argmax { .. } => {
                    let way = match *table {
                        TableSpec::Rescale { matmul, .. } => Taker::Rescale(matmul),
                        TableSpec::Argmax { .. } => Taker::Argmax,
                        _ => Taker::Division,
                    };
                    if taker[op].replace((index, position, way)).is_some() {
                        return malformed(
                            "an operation is in two rescale, division or argmax tables",
                        );
                    }
                    None
                }
                TableSpec::Softmax { .. } => {
                    if softmax[op].replace((index, position)).is_some() {
                        return malformed("an operation is in two softmax tables");
                    }
                    None
                }
                TableSpec::Root { .. } => {
                    if root[op].replace((index, position)).is_some() {
                        return malformed("an operation is in two root tables");
                    }
                    None
                }
                TableSpec::LayerNorm { .. } => Some(OpKind::LayerNorm),
                _ => None,
            };
            if let Some(kind) = kind {
                if main[op].replace((index, position, kind)).is_some() {
                    return malformed(
                        "an operation is in two tables of multiplies, adds or poolings",
                    );
                }
            }
        }
    }
    let mut places = Vec::with_capacity(n_ops);
    for (op, (main, taker)) in main.into_iter().zip(taker).enumerate() {
        let Some((table, position, kind)) = main else {
            return malformed("an operation has no table");
        };
        let main = (table, position);
        // The rescale table must take its accumulators from the table that
        // is actually there. A list pairing a multiply table with a rescale
        // that waits for a matmul sum, or the reverse, links nothing.
        // Of the helpers, only a softmax table, a root table or an entries
        // table, and only one of them.
        let helpers = [softmax[op], root[op], entries[op]];
        if helpers.iter().flatten().count() > 1 {
            return malformed("an operation's tables do not match each other");
        }
        if entries[op].is_some() != (kind == OpKind::Embedding) {
            return malformed("an embedding has one entries table, and nothing else has one");
        }
        // Whether the operation's matmul check table is in an argmax's
        // order of powers.
        let by_position = matches!(
            middle[table - first],
            TableSpec::MatmulCheck {
                by_position: true,
                ..
            }
        );
        let (kind, rescale) = match (kind, taker, softmax[op], root[op]) {
            (OpKind::Linear(matmul), Some((table, position, Taker::Rescale(way))), None, None)
                if way == matmul && !by_position =>
            {
                (kind, Some((table, position)))
            }
            // An argmax is the last operation, and its check table is in its
            // order of powers. It is then alone in both its tables: another
            // operation of the check table would be a layer in the argmax's
            // order, and another of the argmax table an argmax that is not
            // last, and each is refused on its own account.
            (
                OpKind::Linear(Matmul::Check),
                Some((taking, position, Taker::Argmax)),
                None,
                None,
            ) if by_position && op + 1 == n_ops => (OpKind::Argmax, Some((taking, position))),
            // A channel dot's products are a check's sum.
            (OpKind::Dot, Some((table, position, Taker::Rescale(Matmul::Check))), None, None) => {
                (kind, Some((table, position)))
            }
            // A dot check table's operation is a softmax where its second
            // side is a softmax table's weights.
            (OpKind::Dot, Some((table, position, Taker::Division)), Some(_), None) => {
                (OpKind::Softmax, Some((table, position)))
            }
            // A scaled add's sums, a product's products and a rotary's sums
            // cross the bus one at a time, as a multiply table's accumulators
            // do.
            (
                OpKind::ScaledAdd | OpKind::Product | OpKind::Rotary,
                Some((table, position, Taker::Rescale(Matmul::Rows))),
                None,
                None,
            ) => (kind, Some((table, position))),
            (OpKind::Add | OpKind::MaxPool | OpKind::Copy | OpKind::Constant, None, None, None) => {
                (kind, None)
            }
            // Both of a layer normalization's tables are of one kind: of
            // int8 tensors, or of wide ones.
            (OpKind::LayerNorm, None, None, Some((root, _)))
                if middle[root - first].reads_wide() == middle[table - first].reads_wide() =>
            {
                (kind, None)
            }
            (OpKind::Embedding, None, None, None) => (kind, None),
            _ => return malformed("an operation's tables do not match each other"),
        };
        places.push(OpPlace {
            kind,
            main,
            rescale,
            // No operation has two, as the checks above see to.
            helper: softmax[op].or(root[op]).or(entries[op]),
        });
    }
    if places.iter().any(|place| place.kind == OpKind::Softmax) != (exponentials > 0) {
        return malformed("there are exponential tables where there is a softmax, and only there");
    }
    Ok(places)
}

/// How many operations a table list describes, if it is well formed.
pub fn n_ops(tables: &[TableSpec]) -> Result<usize, String> {
    Ok(op_places(tables)?.len())
}

/// How each operation's products are proved, read back from a table list.
/// None for an add, a max pooling, a copy, a constant or an embedding, which has no products, and for a channel
/// dot, a softmax, a product of two tensors or a rotary, where there is no choice.
pub fn matmul_choices(tables: &[TableSpec]) -> Result<Vec<Option<Matmul>>, String> {
    Ok(op_places(tables)?
        .into_iter()
        .map(|op| match op.kind {
            OpKind::Linear(matmul) => Some(matmul),
            OpKind::Dot
            | OpKind::Softmax
            | OpKind::LayerNorm
            | OpKind::Add
            | OpKind::ScaledAdd
            | OpKind::Product
            | OpKind::Rotary
            | OpKind::Embedding
            | OpKind::MaxPool
            | OpKind::Copy
            | OpKind::Constant
            | OpKind::Argmax => None,
        })
        .collect())
}

/// The shape of the matmul check table of a model's argmax: how many it
/// chooses among, as `c_out`, and its positions. None for a table list with
/// no argmax.
pub fn argmax_shape(tables: &[TableSpec]) -> Result<Option<crate::air::CheckShape>, String> {
    Ok(op_places(tables)?
        .into_iter()
        .find(|place| place.kind == OpKind::Argmax)
        .map(|place| {
            tables[place.main.0]
                .check_shape()
                .expect("an argmax's main table is a matmul check table")
        }))
}

/// Checks the shape of the table list and the parameters of every table.
pub fn validate_tables(tables: &[TableSpec]) -> Result<(), String> {
    let places = op_places(tables)?;
    for table in tables {
        if !(MIN_LOG_TABLE_SIZE..=MAX_LOG_TABLE_SIZE).contains(&table.log_size()) {
            return Err(format!(
                "table log_size {} is out of range",
                table.log_size()
            ));
        }
        // A tensor is 8 to 16 bits wide. A table's saturation, its distance's
        // limbs and its activation's entries come from the widths.
        if let Some(&bits) = table
            .widths()
            .iter()
            .find(|&&b| !(INT8_BITS..=MAX_BITS).contains(&b))
        {
            return Err(format!(
                "a table of tensors {bits} bits wide is outside the spec, which has {INT8_BITS} \
                 to {MAX_BITS}"
            ));
        }
        match *table {
            // The limb layout of a rescale table comes from these two
            // numbers, and the proof's meaning depends on their sum staying
            // within the field.
            TableSpec::Rescale { shift, q_bits, .. } => {
                // Compared one at a time: a sum of two numbers from a file
                // can wrap round to a small one.
                if shift < 1
                    || q_bits < 1
                    || shift > MAX_RESCALE_BITS
                    || q_bits > MAX_RESCALE_BITS - shift
                {
                    return Err(format!(
                        "rescale shift {shift} and quotient width {q_bits} are outside the spec"
                    ));
                }
            }
            // The limbs of an argmax's distance come from this number, and a
            // distance of more bits could pass for a negative one.
            TableSpec::Argmax { d_bits, .. } => {
                if !(1..=MAX_RESCALE_BITS).contains(&d_bits) {
                    return Err(format!(
                        "an argmax's distance of {d_bits} bits is outside the spec"
                    ));
                }
            }
            // A row holds at least one weight and one value, and no more of
            // either than a layer has.
            TableSpec::MatmulCheck {
                c_out,
                positions,
                w_cols,
                x_cols,
                ..
            } => {
                if !(1..=c_out).contains(&w_cols) || !(1..=positions).contains(&x_cols) {
                    return Err(format!(
                        "a matmul check table of {w_cols} weights and {x_cols} values to a row \
                         does not fit {c_out} outputs and {positions} positions"
                    ));
                }
            }
            // The same for a dot check table, of either tensor's elements.
            TableSpec::DotCheck {
                a_positions,
                b_positions,
                a_cols,
                b_cols,
                ..
            } => {
                if !(1..=a_positions).contains(&a_cols) || !(1..=b_positions).contains(&b_cols) {
                    return Err(format!(
                        "a dot check table of {a_cols} and {b_cols} elements to a row does not \
                         fit {a_positions} and {b_positions} positions"
                    ));
                }
            }
            // The table's columns come from this number.
            TableSpec::Softmax { cols, .. } => {
                if !(1..=MAX_SOFTMAX_KEYS as u32).contains(&cols) {
                    return Err(format!(
                        "a softmax table with {cols} scores to a row is outside the spec"
                    ));
                }
            }
            // With more limbs the two sides of the division's equation could
            // differ by the modulus.
            TableSpec::Division { limbs, .. } => {
                if !(1..=3).contains(&limbs) {
                    return Err(format!(
                        "a division's remainder of {limbs} byte limbs is outside the spec"
                    ));
                }
            }
            // The two checks of the division's remainder are sound only up to
            // the width setup bounds them by.
            TableSpec::LayerNorm { bits, .. } => {
                if !(1..=MAX_RESCALE_BITS).contains(&bits) {
                    return Err(format!(
                        "a layer normalization's remainder of {bits} bits is outside the spec"
                    ));
                }
            }
            // With larger shifts the sum of two shifted int8 values could
            // pass for another in the field, and a wide value has room for
            // as many bits less of shift.
            TableSpec::ScaledAdd {
                shift_a,
                shift_b,
                bits_a,
                bits_b,
                ..
            } => {
                if shift_a > MAX_INPUT_SHIFT
                    || shift_b > MAX_INPUT_SHIFT
                    || bits_a + shift_a > MAX_SHIFTED_BITS
                    || bits_b + shift_b > MAX_SHIFTED_BITS
                {
                    return Err(format!(
                        "a scaled add's input shifts {shift_a} and {shift_b}, for inputs of \
                         {bits_a} and {bits_b} bits, are outside the spec"
                    ));
                }
            }
            // A part is no taller than a part may be.
            TableSpec::Entries { log_size, .. } => {
                if log_size > ENTRIES_LOG_PART {
                    return Err(format!(
                        "an entries table of 2^{log_size} rows is taller than a part may be"
                    ));
                }
            }
            // The table's columns come from this number.
            TableSpec::MaxPool { window, .. } => {
                if !(1..=MAX_POOL_WINDOW as u32).contains(&window) {
                    return Err(format!(
                        "a max pooling window of {window} elements is outside the spec"
                    ));
                }
            }
            _ => {}
        }
    }
    // A rescale table, or a division table, has a row for every output
    // element of every layer it holds. For a layer proved with the matmul check, or a channel dot, the
    // table list gives that number, or with groups the number for one of them,
    // which is the least it can be.
    for (index, table) in tables.iter().enumerate() {
        let (TableSpec::Rescale { ops, log_size, .. }
        | TableSpec::Division { ops, log_size, .. }
        | TableSpec::Argmax { ops, log_size, .. }) = table
        else {
            continue;
        };
        let mut rows = 0u64;
        for &op in ops {
            let place = places[op as usize];
            debug_assert_eq!(place.rescale.map(|(table, _)| table), Some(index));
            let main = &tables[place.main.0];
            if let Some(shape) = main.check_shape().or(main.dot_shape()) {
                rows = rows.saturating_add(shape.c_out as u64 * shape.positions as u64);
            }
        }
        if rows > 1u64 << log_size {
            return Err(format!(
                "a rescale, division or argmax table of 2^{log_size} rows cannot hold {rows} \
                 output elements"
            ));
        }
    }
    Ok(())
}

/// Refuses tables that put as many entries on the bus as the field has
/// elements, or more. `n_public` is how many the verifier adds itself.
///
/// A read adds `1 / (z - value)` to a sum in a field of characteristic `P`.
/// The same value read exactly `P` times adds nothing, whether or not any
/// table has it, so every lookup in the proof means something only while
/// fewer than `P` are made. Emissions are counted with the reads. That is
/// more than the argument needs, and leaves nothing to keep in step with the
/// constraints.
///
/// The list must have passed [`validate_tables`].
pub fn validate_bus_entries(tables: &[TableSpec], n_public: usize) -> Result<(), String> {
    let entries = bus_entries(tables) + n_public as u64;
    if entries >= P as u64 {
        return Err(format!(
            "the tables put {entries} entries on the lookup bus. The lookups are sound only \
             below {P}: prove a smaller model, or this one in parts"
        ));
    }
    Ok(())
}

/// A Merkle root as lowercase hex.
mod hex_root {
    use serde::de::Error;
    use serde::{Deserialize, Deserializer, Serializer};
    use stwo::core::vcs::blake2_hash::Blake2sHash;

    pub fn serialize<S: Serializer>(root: &Blake2sHash, s: S) -> Result<S::Ok, S::Error> {
        let text: String = root.0.iter().map(|b| format!("{b:02x}")).collect();
        s.serialize_str(&text)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Blake2sHash, D::Error> {
        let text = String::deserialize(d)?;
        let bytes = text.as_bytes();
        if bytes.len() != 64 {
            return Err(D::Error::custom("a root is 64 hex characters"));
        }
        let mut out = [0u8; 32];
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let digit = |c: u8| match c {
                b'0'..=b'9' => Ok(c - b'0'),
                b'a'..=b'f' => Ok(c - b'a' + 10),
                _ => Err(D::Error::custom("a root is lowercase hex")),
            };
            out[i] = digit(pair[0])? * 16 + digit(pair[1])?;
        }
        Ok(Blake2sHash(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Commitment {
        Commitment {
            schema_version: SCHEMA_VERSION,
            arithmetizer: ARITHMETIZER.into(),
            field: FIELD.into(),
            hash: HASH.into(),
            quantization: QUANTIZATION.into(),
            statement: STATEMENT.into(),
            parameters: PARAMETERS_INSECURE_TEST.into(),
            config: insecure_test_pcs_config(),
            preprocessed_root: Blake2sHash(std::array::from_fn(|i| (i * 7 + 1) as u8)),
            public_input: PublicTensor {
                name: "x".into(),
                len: 8,
                vocab: None,
                pad: None,
                bits: INT8_BITS,
                tokens: None,
            },
            public_output: PublicTensor {
                name: "y".into(),
                len: 8,
                vocab: None,
                pad: None,
                bits: INT8_BITS,
                tokens: None,
            },
            tables: vec![
                TableSpec::Input { log_size: 4 },
                TableSpec::Mac {
                    op: 0,
                    input: 0,
                    log_size: 6,
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 3,
                    q_bits: 12,
                    matmul: Matmul::Rows,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ],
            info: vec![OpInfo {
                name: "fc".into(),
                kind: "linear".into(),
                n_in: 8,
                n_in_b: None,
                n_out: 8,
                shift: Some(3),
                q_bits: Some(12),
            }],
        }
    }

    #[test]
    fn round_trips_through_json_with_a_hex_root() {
        let c = sample();
        let json = serde_json::to_string_pretty(&c).unwrap();
        assert!(json.contains("\"preprocessed_root\": \"01080f16"), "{json}");
        assert_eq!(serde_json::from_str::<Commitment>(&json).unwrap(), c);
        c.validate().unwrap();
    }

    #[test]
    fn malformed_roots_are_refused() {
        let json = serde_json::to_string(&sample()).unwrap();
        let root = "01080f16";
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "01080F16")).is_err());
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "zz080f16")).is_err());
        assert!(serde_json::from_str::<Commitment>(&json.replace(root, "080f16")).is_err());
    }

    #[test]
    fn unknown_fields_are_refused() {
        let json = serde_json::to_string(&sample()).unwrap();
        let extra = json.replacen('{', "{\"extra\": 1, ", 1);
        assert!(serde_json::from_str::<Commitment>(&extra).is_err());
    }

    fn set_rescale(c: &mut Commitment, shift: u32, q_bits: u32) {
        c.tables[2] = TableSpec::Rescale {
            ops: vec![0],
            log_size: 4,
            shift,
            q_bits,
            matmul: Matmul::Rows,
            bits: 8,
        };
    }

    #[test]
    fn validate_refuses_what_this_verifier_cannot_interpret() {
        type Edit = Box<dyn Fn(&mut Commitment)>;
        let edits: Vec<Edit> = vec![
            Box::new(|c| c.schema_version += 1),
            Box::new(|c| c.arithmetizer = "other".into()),
            Box::new(|c| c.field = "goldilocks".into()),
            Box::new(|c| c.hash = "poseidon".into()),
            Box::new(|c| c.quantization = "other".into()),
            Box::new(|c| c.statement = "partial-m2".into()),
            Box::new(|c| c.parameters = "production".into()),
            // One set's name with another set's numbers, each way round.
            Box::new(|c| c.parameters = PARAMETERS_UNREVIEWED_DRAFT_1.into()),
            Box::new(|c| c.config = unreviewed_draft_1_pcs_config()),
            Box::new(|c| c.config.pow_bits = 0),
            Box::new(|c| c.config.fri_config.n_queries = 1),
            Box::new(|c| c.public_input.len = 0),
            Box::new(|c| c.public_output.name = "x".into()),
            Box::new(|c| c.tables.swap(0, 1)),
            Box::new(|c| {
                c.tables[1] = TableSpec::Mac {
                    op: 1,
                    input: 1,
                    log_size: 6,
                }
            }),
            Box::new(|c| c.tables[0] = TableSpec::Input { log_size: 3 }),
            Box::new(|c| {
                c.tables[1] = TableSpec::Mac {
                    op: 0,
                    input: 0,
                    log_size: MAX_LOG_TABLE_SIZE + 1,
                }
            }),
            Box::new(|c| {
                c.tables.pop();
            }),
            Box::new(|c| c.tables.push(TableSpec::Range {})),
            // The rescale parameters must stay within the spec.
            Box::new(|c| set_rescale(c, 0, 12)),
            Box::new(|c| set_rescale(c, 3, 0)),
            Box::new(|c| set_rescale(c, 3, 28)),
            Box::new(|c| set_rescale(c, 29, 2)),
            // Numbers whose sum wraps round to one within the spec.
            Box::new(|c| set_rescale(c, u32::MAX, 12)),
            Box::new(|c| set_rescale(c, 5, u32::MAX - 2)),
            Box::new(|c| set_rescale(c, 2, u32::MAX)),
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut c = sample();
            edit(&mut c);
            assert!(c.validate().is_err(), "edit {i} was accepted");
        }
        // The limit itself is fine.
        let mut c = sample();
        set_rescale(&mut c, 3, 27);
        c.validate().unwrap();
    }

    /// The sample with its layer writing a wide tensor of `bits` bits, with
    /// the activation table of the width, under the spec it is of.
    fn wide_sample(bits: u32) -> Commitment {
        let mut c = sample();
        let TableSpec::Rescale { bits: b, .. } = &mut c.tables[2] else {
            unreachable!("the sample's third table is its rescale")
        };
        *b = bits;
        c.tables[3] = TableSpec::Activation { id: 0, bits };
        c.quantization = QUANTIZATION_V1.into();
        c
    }

    #[test]
    fn a_commitment_names_the_spec_its_tables_are_of() {
        sample().validate().unwrap();
        for bits in [9, 12, 16] {
            wide_sample(bits).validate().unwrap();
        }
        // v0 with a wide table, and v1 with none.
        let mut c = wide_sample(12);
        c.quantization = QUANTIZATION.into();
        assert!(c.validate().unwrap_err().contains("quantization"));
        let mut c = sample();
        c.quantization = QUANTIZATION_V1.into();
        assert!(c.validate().unwrap_err().contains("quantization"));
        // v2 is of a model with a weight wider than 8 bits, which no table
        // shows: a commitment may be of it with tables of either kind.
        for mut c in [sample(), wide_sample(12)] {
            c.quantization = QUANTIZATION_V2.into();
            c.validate().unwrap();
        }
        // A name that is no spec's is refused.
        for name in ["tinystark-quant-v3", "tinystark-quant-v", ""] {
            let mut c = sample();
            c.quantization = name.into();
            assert!(c.validate().unwrap_err().contains("quantization"), "{name}");
        }
        assert_eq!(quantization_of(&sample().tables), QUANTIZATION);
        assert_eq!(quantization_of(&wide_sample(13).tables), QUANTIZATION_V1);
    }

    /// A public tensor's width: 8, left out of the file, or 9 to 16, which
    /// makes the commitment one of v1. Token ids are never wide.
    #[test]
    fn a_public_tensors_width_is_in_the_spec_and_names_v1() {
        let json = serde_json::to_string(&sample()).unwrap();
        assert!(!json.contains("\"bits\""), "{json}");
        for input in [true, false] {
            let with = |bits| {
                let mut c = sample();
                let tensor = match input {
                    true => &mut c.public_input,
                    false => &mut c.public_output,
                };
                tensor.bits = bits;
                c
            };
            for bits in [9, 12, 16] {
                let mut c = with(bits);
                assert!(c.validate().unwrap_err().contains("quantization"), "{bits}");
                c.quantization = QUANTIZATION_V1.into();
                c.validate().unwrap();
                let json = serde_json::to_string(&c).unwrap();
                assert!(json.contains(&format!("\"bits\":{bits}")), "{json}");
                assert_eq!(serde_json::from_str::<Commitment>(&json).unwrap(), c);
            }
            for bits in [0, 7, 17, u32::MAX] {
                let mut c = with(bits);
                c.quantization = QUANTIZATION_V1.into();
                assert!(c.validate().unwrap_err().contains("bits wide"), "{bits}");
            }
        }
        let mut c = sample();
        c.public_input.vocab = Some(10);
        c.validate().unwrap();
        c.public_input.bits = 12;
        c.quantization = QUANTIZATION_V1.into();
        assert!(c.validate().unwrap_err().contains("token ids"));
    }

    #[test]
    fn widths_outside_the_spec_are_refused() {
        for bits in [0, 7, 17, 32, u32::MAX] {
            let refused = wide_sample(bits).validate().unwrap_err();
            assert!(refused.contains("bits wide"), "{bits}: {refused}");
            // An activation table alone.
            let mut c = sample();
            c.tables[3] = TableSpec::Activation { id: 0, bits };
            c.quantization = QUANTIZATION_V1.into();
            assert!(c.validate().is_err(), "{bits}");
        }
        // An add's, and its distance's.
        let add = |bits, distance_bits| {
            let mut c = sample();
            c.tables[1] = TableSpec::Add {
                ops: vec![0],
                log_size: 4,
                bits,
                distance_bits,
            };
            c.tables.remove(2);
            c.quantization = quantization_of(&c.tables).into();
            c
        };
        add(8, 8).validate().unwrap();
        add(16, 16).validate().unwrap();
        for (bits, distance_bits) in [(17, 8), (8, 17), (7, 8), (8, 0)] {
            assert!(
                add(bits, distance_bits).validate().is_err(),
                "{bits} {distance_bits}"
            );
        }
    }

    /// A scaled add's shifted inputs stay below 2^29 in size: an input of b
    /// bits is shifted by at most 29 - b.
    #[test]
    fn a_scaled_adds_shifts_are_bounded_by_its_inputs_widths() {
        let scaled = |shift_a, bits_a| {
            let mut c = sample();
            c.tables[1] = TableSpec::ScaledAdd {
                ops: vec![0],
                log_size: 4,
                shift_a,
                shift_b: 0,
                bits_a,
                bits_b: 8,
            };
            c.quantization = quantization_of(&c.tables).into();
            c
        };
        for (shift, bits) in [(21, 8), (13, 16), (17, 12), (0, 16)] {
            scaled(shift, bits).validate().unwrap();
        }
        for (shift, bits) in [(22, 8), (14, 16), (18, 12), (21, 9)] {
            assert!(scaled(shift, bits).validate().is_err(), "{shift} {bits}");
        }
    }

    #[test]
    fn a_commitment_of_int8_tables_is_written_as_before_spec_v1() {
        let json = serde_json::to_string(&sample()).unwrap();
        for key in ["bits", "distance_bits", "bits_a", "bits_b"] {
            assert!(!json.contains(&format!("\"{key}\"")), "{json}");
        }
        let wide = serde_json::to_string(&wide_sample(12)).unwrap();
        assert!(
            wide.contains(r#""kind":"activation","id":0,"bits":12"#),
            "{wide}"
        );
        // Read back, a table without a width is int8.
        let read: Commitment = serde_json::from_str(&json).unwrap();
        assert_eq!(read, sample());
    }

    #[test]
    fn every_parameter_set_has_a_name_and_no_two_are_the_same() {
        let configs: Vec<PcsConfig> = PARAMETER_NAMES
            .iter()
            .map(|name| named_parameters(name).expect("a listed name"))
            .collect();
        for (i, a) in configs.iter().enumerate() {
            for b in &configs[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // Names are exact: nothing near a name is a name.
        for near in [
            "",
            "insecure",
            "Insecure-Test",
            "unreviewed-draft",
            "unreviewed-draft-2",
        ] {
            assert!(named_parameters(near).is_none(), "{near:?}");
        }
        // The draft set, number by number, so a change to it is a change to
        // this test and to the arithmetic in docs/MEASUREMENTS.md.
        let draft = named_parameters(PARAMETERS_UNREVIEWED_DRAFT_1).unwrap();
        assert_eq!(draft.pow_bits, 22);
        assert_eq!(draft.fri_config.log_blowup_factor, 2);
        assert_eq!(draft.fri_config.n_queries, 116);
        assert_eq!(draft.fri_config.fold_step, 1);
        assert_eq!(draft.fri_config.log_last_layer_degree_bound, 0);
        assert_eq!(draft.lifting_log_size, None);
        // A commitment under it is one this verifier reads.
        let mut c = sample();
        c.parameters = PARAMETERS_UNREVIEWED_DRAFT_1.into();
        c.config = draft;
        c.validate().unwrap();
    }

    /// Dense layers proved by rows: a multiply table each, and one rescale
    /// table for all of them, since they have the same shift and width.
    fn rows_list(ops: &[u32]) -> Vec<TableSpec> {
        let mut tables = vec![TableSpec::Input { log_size: 4 }];
        tables.extend(ops.iter().map(|&k| TableSpec::Mac {
            op: k,
            input: k,
            log_size: 6,
        }));
        tables.push(TableSpec::Rescale {
            ops: ops.to_vec(),
            log_size: 6,
            shift: 3,
            q_bits: 12,
            matmul: Matmul::Rows,
            bits: 8,
        });
        tables.push(TableSpec::Activation { id: 0, bits: 8 });
        tables.push(TableSpec::Range {});
        tables
    }

    #[test]
    fn table_lists_for_several_operations() {
        assert_eq!(n_ops(&rows_list(&[0])), Ok(1));
        assert_eq!(n_ops(&rows_list(&[0, 1, 2])), Ok(3));
        validate_tables(&rows_list(&[0, 1, 2])).unwrap();
        // The three share a rescale table, each in its position.
        let places = op_places(&rows_list(&[0, 1, 2])).unwrap();
        for (k, place) in places.iter().enumerate() {
            assert_eq!(place.kind, OpKind::Linear(Matmul::Rows));
            assert_eq!(place.main, (1 + k, 0));
            assert_eq!(place.rescale, Some((4, k)));
        }
        // Operations out of order, repeated, skipped, or absent.
        for bad in [&[1u32, 0][..], &[0, 0], &[0, 2], &[1], &[]] {
            assert!(n_ops(&rows_list(bad)).is_err(), "{bad:?}");
        }
        let most: Vec<u32> = (0..MAX_OPS as u32).collect();
        assert_eq!(n_ops(&rows_list(&most)), Ok(MAX_OPS));
        let too_many: Vec<u32> = (0..=MAX_OPS as u32).collect();
        assert!(n_ops(&rows_list(&too_many)).is_err());
        // A stray table in the middle, or a bad parameter.
        let mut stray = rows_list(&[0, 1]);
        stray.insert(2, TableSpec::Range {});
        assert!(n_ops(&stray).is_err());
        let mut stray = rows_list(&[0, 1]);
        stray.insert(2, TableSpec::Input { log_size: 4 });
        assert!(n_ops(&stray).is_err());
        let mut bad_shift = rows_list(&[0, 1]);
        bad_shift[3] = TableSpec::Rescale {
            ops: vec![0, 1],
            log_size: 6,
            shift: 20,
            q_bits: 12,
            matmul: Matmul::Rows,
            bits: 8,
        };
        assert_eq!(n_ops(&bad_shift), Ok(2));
        assert!(validate_tables(&bad_shift).is_err());
    }

    /// A checked layer's two tables must both say so. Either half alone
    /// would leave the accumulators linked to nothing.
    #[test]
    fn a_layers_tables_must_agree_on_how_its_products_are_proved() {
        let check = TableSpec::MatmulCheck {
            ops: vec![0],
            log_size: 4,
            c_out: 8,
            positions: 1,
            w_cols: 8,
            x_cols: 1,
            by_position: false,
        };
        let rescale = |matmul| TableSpec::Rescale {
            ops: vec![0],
            log_size: 4,
            shift: 3,
            q_bits: 12,
            matmul,
            bits: 8,
        };
        let with = |first: TableSpec, second: TableSpec| {
            let mut c = sample();
            c.tables[1] = first;
            c.tables[2] = second;
            c
        };
        let mac = sample().tables[1].clone();
        assert!(matches!(mac, TableSpec::Mac { .. }));

        with(mac.clone(), rescale(Matmul::Rows)).validate().unwrap();
        with(check.clone(), rescale(Matmul::Check))
            .validate()
            .unwrap();
        assert!(with(mac, rescale(Matmul::Check)).validate().is_err());
        assert!(with(check.clone(), rescale(Matmul::Rows))
            .validate()
            .is_err());

        assert_eq!(
            matmul_choices(&with(check, rescale(Matmul::Check)).tables),
            Ok(vec![Some(Matmul::Check)])
        );
        assert_eq!(
            matmul_choices(&sample().tables),
            Ok(vec![Some(Matmul::Rows)])
        );

        // One weight column per output, and no more outputs than the
        // rescale table has rows.
        for (n_out, ok) in [(0, false), (1, true), (16, true), (17, false)] {
            let check = TableSpec::MatmulCheck {
                ops: vec![0],
                log_size: 4,
                c_out: n_out,
                positions: 1,
                w_cols: n_out,
                x_cols: 1,
                by_position: false,
            };
            assert_eq!(
                with(check, rescale(Matmul::Check)).validate().is_ok(),
                ok,
                "n_out = {n_out}"
            );
        }
        // The check table and the rescale table hold the same operation.
        let other_op = TableSpec::MatmulCheck {
            ops: vec![1],
            log_size: 4,
            c_out: 8,
            positions: 1,
            w_cols: 8,
            x_cols: 1,
            by_position: false,
        };
        assert!(with(other_op, rescale(Matmul::Check)).validate().is_err());
    }

    fn rescale_of(ops: &[u32], matmul: Matmul) -> TableSpec {
        TableSpec::Rescale {
            ops: ops.to_vec(),
            log_size: 6,
            shift: 3,
            q_bits: 12,
            matmul,
            bits: 8,
        }
    }

    fn check_of(ops: &[u32], c_out: u32) -> TableSpec {
        TableSpec::MatmulCheck {
            ops: ops.to_vec(),
            log_size: 5,
            c_out,
            positions: 8,
            w_cols: 1,
            x_cols: 4,
            by_position: false,
        }
    }

    /// A table list with a multiply table, a check table and an add, as a
    /// model of three operations would have. The add uses another
    /// activation table than the layers.
    fn graph_tables() -> Vec<TableSpec> {
        vec![
            TableSpec::Input { log_size: 4 },
            TableSpec::Mac {
                op: 0,
                input: 0,
                log_size: 6,
            },
            check_of(&[1], 2),
            rescale_of(&[0], Matmul::Rows),
            rescale_of(&[1], Matmul::Check),
            TableSpec::Add {
                ops: vec![2],
                log_size: 4,
                bits: 8,
                distance_bits: 8,
            },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Activation { id: 1, bits: 8 },
            TableSpec::Range {},
        ]
    }

    #[test]
    fn table_lists_of_a_graph() {
        let tables = graph_tables();
        assert_eq!(
            op_places(&tables).unwrap(),
            vec![
                OpPlace {
                    kind: OpKind::Linear(Matmul::Rows),
                    main: (1, 0),
                    rescale: Some((3, 0)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::Linear(Matmul::Check),
                    main: (2, 0),
                    rescale: Some((4, 0)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::Add,
                    main: (5, 0),
                    rescale: None,
                    helper: None,
                },
            ]
        );
        assert_eq!(n_ops(&tables), Ok(3));
        assert_eq!(
            matmul_choices(&tables),
            Ok(vec![Some(Matmul::Rows), Some(Matmul::Check), None])
        );
        validate_tables(&tables).unwrap();

        type Edit = fn(&mut Vec<TableSpec>);
        let broken: [(&str, Edit); 24] = [
            // A multiply table names the tensor it reads, and reads only
            // the model's input or an earlier output.
            ("a multiply table reads a later tensor", |t| {
                if let TableSpec::Mac { input, .. } = &mut t[1] {
                    *input = 1
                }
            }),
            // Every operation is in one table of multiplies or adds.
            ("the add under another operation's number", |t| {
                t[5] = TableSpec::Add {
                    ops: vec![1],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("the add under a number past the last", |t| {
                t[5] = TableSpec::Add {
                    ops: vec![3],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("the add listed twice", |t| {
                t[5] = TableSpec::Add {
                    ops: vec![2, 2],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("an add table of no operations", |t| {
                t[5] = TableSpec::Add {
                    ops: vec![],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("a second add table for the same add", |t| {
                t.insert(
                    6,
                    TableSpec::Add {
                        ops: vec![2],
                        log_size: 4,
                        bits: 8,
                        distance_bits: 8,
                    },
                )
            }),
            ("a check table for the layer proved by rows", |t| {
                t[2] = check_of(&[0, 1], 2)
            }),
            ("a check table's operations out of order", |t| {
                t[1] = check_of(&[1, 0], 2);
                t.remove(2);
            }),
            // A dense layer or convolution has a rescale table that proves
            // its products the same way, and an add has none.
            ("the add with a rescale table", |t| {
                t[4] = rescale_of(&[1, 2], Matmul::Check)
            }),
            ("the checked layer in the rescale table of the rows", |t| {
                t[3] = rescale_of(&[0, 1], Matmul::Rows);
                t.remove(4);
            }),
            ("the checked layer in both rescale tables", |t| {
                t[3] = rescale_of(&[0, 1], Matmul::Rows)
            }),
            ("the checked layer without a rescale table", |t| {
                t.remove(4);
            }),
            ("the checked layer's rescale table by rows", |t| {
                t[4] = rescale_of(&[1], Matmul::Rows)
            }),
            // Tables come kind by kind, and within a kind in the order of
            // their first operation.
            ("the add table before the rescale tables", |t| t.swap(4, 5)),
            ("the rescale tables in the other order", |t| t.swap(3, 4)),
            ("no activation table", |t| {
                t.remove(7);
                t.remove(6);
            }),
            ("activation tables numbered from 1", |t| {
                t[6] = TableSpec::Activation { id: 1, bits: 8 };
                t[7] = TableSpec::Activation { id: 2, bits: 8 };
            }),
            ("an activation table twice", |t| {
                t[7] = TableSpec::Activation { id: 0, bits: 8 }
            }),
            // A row of a check table holds at least one of each, and no
            // more than the layer has.
            ("no weight columns", |t| {
                if let TableSpec::MatmulCheck { w_cols, .. } = &mut t[2] {
                    *w_cols = 0
                }
            }),
            ("more weight columns than outputs", |t| {
                if let TableSpec::MatmulCheck { w_cols, .. } = &mut t[2] {
                    *w_cols = 3
                }
            }),
            ("no value columns", |t| {
                if let TableSpec::MatmulCheck { x_cols, .. } = &mut t[2] {
                    *x_cols = 0
                }
            }),
            ("more value columns than positions", |t| {
                if let TableSpec::MatmulCheck { x_cols, .. } = &mut t[2] {
                    *x_cols = 9
                }
            }),
            ("no positions", |t| {
                if let TableSpec::MatmulCheck { positions, .. } = &mut t[2] {
                    *positions = 0
                }
            }),
            ("more outputs than the rescale table has rows", |t| {
                if let TableSpec::MatmulCheck { positions, .. } = &mut t[2] {
                    *positions = 33
                }
            }),
        ];
        for (what, edit) in broken {
            let mut tables = graph_tables();
            edit(&mut tables);
            assert!(validate_tables(&tables).is_err(), "{what}");
        }
        // An add table of a size the prover cannot hold.
        let mut tables = graph_tables();
        if let TableSpec::Add { log_size, .. } = &mut tables[5] {
            *log_size = MAX_LOG_TABLE_SIZE + 1;
        }
        assert!(validate_tables(&tables).is_err());
    }

    /// Operations with the same table parameters share a table: five
    /// operations in three shapes, two rescale settings and one add table.
    #[test]
    fn table_lists_with_shared_tables() {
        let tables = vec![
            TableSpec::Input { log_size: 4 },
            check_of(&[0, 3], 2),
            check_of(&[1], 4),
            rescale_of(&[0, 1], Matmul::Check),
            TableSpec::Rescale {
                ops: vec![3],
                log_size: 4,
                shift: 5,
                q_bits: 9,
                matmul: Matmul::Check,
                bits: 8,
            },
            TableSpec::Add {
                ops: vec![2, 4],
                log_size: 5,
                bits: 8,
                distance_bits: 8,
            },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ];
        validate_tables(&tables).unwrap();
        let places = op_places(&tables).unwrap();
        assert_eq!(places.len(), 5);
        assert_eq!((places[0].main, places[0].rescale), ((1, 0), Some((3, 0))));
        assert_eq!((places[1].main, places[1].rescale), ((2, 0), Some((3, 1))));
        assert_eq!((places[2].main, places[2].rescale), ((5, 0), None));
        assert_eq!((places[3].main, places[3].rescale), ((1, 1), Some((4, 0))));
        assert_eq!((places[4].main, places[4].rescale), ((5, 1), None));
        assert_eq!(
            matmul_choices(&tables).unwrap(),
            vec![
                Some(Matmul::Check),
                Some(Matmul::Check),
                None,
                Some(Matmul::Check),
                None
            ]
        );
        // No two tables' columns have the same names.
        let mut ids: Vec<String> = crate::air::preprocessed_ids(&tables)
            .into_iter()
            .map(|id| id.id)
            .collect();
        let n = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), n);
        // The first rescale table has 16 and 32 outputs to hold: 48 rows of
        // its 64. One row fewer in the table is too few.
        let mut small = tables.clone();
        small[3] = TableSpec::Rescale {
            ops: vec![0, 1],
            log_size: 5,
            shift: 3,
            q_bits: 12,
            matmul: Matmul::Check,
            bits: 8,
        };
        assert!(validate_tables(&small).is_err());
        // Two layers in one rescale table, with 48 outputs between them and
        // then with 2^64 + 1, which is still too many for its 64 rows.
        let of = |ops: &[u32], c_out: u32, positions: u32| TableSpec::MatmulCheck {
            ops: ops.to_vec(),
            log_size: 5,
            c_out,
            positions,
            w_cols: 1,
            x_cols: 1,
            by_position: false,
        };
        let two = |first: TableSpec, second: TableSpec| {
            vec![
                TableSpec::Input { log_size: 4 },
                first,
                second,
                rescale_of(&[0, 1], Matmul::Check),
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        validate_tables(&two(of(&[0], 2, 8), of(&[1], 4, 8))).unwrap();
        let wraps = two(of(&[0], u32::MAX, u32::MAX), of(&[1], 1 << 17, 1 << 16));
        assert!(validate_tables(&wraps).is_err());
        // Two tables may have the same parameters, as when a prover splits
        // a table that would be too tall. Their columns still have different
        // names: a table is named after its first operation.
        let mut twice = tables.clone();
        twice[2] = check_of(&[1], 2);
        validate_tables(&twice).unwrap();
        let mut ids: Vec<String> = crate::air::preprocessed_ids(&twice)
            .into_iter()
            .map(|id| id.id)
            .collect();
        let n = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), n);
        // A second add table, for another add.
        let mut more = tables.clone();
        more.insert(
            6,
            TableSpec::Add {
                ops: vec![5],
                log_size: 4,
                bits: 8,
                distance_bits: 8,
            },
        );
        validate_tables(&more).unwrap();
        assert_eq!(n_ops(&more), Ok(6));
        // An operation is in one table of a kind, and no more. Each of
        // these lists is in order, and puts an operation in two tables.
        let mut twice = tables.clone();
        twice[2] = check_of(&[1, 3], 4);
        assert!(validate_tables(&twice).is_err());
        let mut twice = tables.clone();
        twice.insert(
            6,
            TableSpec::Add {
                ops: vec![4],
                log_size: 4,
                bits: 8,
                distance_bits: 8,
            },
        );
        assert!(validate_tables(&twice).is_err());
        let mut twice = tables.clone();
        twice[4] = TableSpec::Rescale {
            ops: vec![1, 3],
            log_size: 6,
            shift: 5,
            q_bits: 9,
            matmul: Matmul::Check,
            bits: 8,
        };
        assert!(validate_tables(&twice).is_err());
        // The list is canonical: operations in another order within a
        // table, or tables in another order, is another list and not read.
        let mut reordered = tables.clone();
        reordered[5] = TableSpec::Add {
            ops: vec![4, 2],
            log_size: 5,
            bits: 8,
            distance_bits: 8,
        };
        assert!(validate_tables(&reordered).is_err());
        let mut swapped = tables.clone();
        swapped.swap(1, 2);
        assert!(validate_tables(&swapped).is_err());
    }

    #[test]
    fn table_lists_with_max_poolings() {
        let pool_of = |ops: &[u32], window: u32| TableSpec::MaxPool {
            ops: ops.to_vec(),
            log_size: 4,
            window,
        };
        // The graph's three operations, then two poolings with one size of
        // window and one with another.
        let mut tables = graph_tables();
        tables.splice(6..6, [pool_of(&[3, 5], 4), pool_of(&[4], 6)]);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(places.len(), 6);
        for (op, main) in [(3, (6, 0)), (4, (7, 0)), (5, (6, 1))] {
            assert_eq!(
                places[op],
                OpPlace {
                    kind: OpKind::MaxPool,
                    main,
                    rescale: None,
                    helper: None,
                }
            );
        }
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 9] = [
            ("poolings before the adds", |t| t.swap(5, 6)),
            ("poolings after the activations", |t| t.swap(7, 8)),
            ("pooling tables out of order", |t| t.swap(6, 7)),
            ("a pooling in two tables", |t| {
                t[7] = TableSpec::MaxPool {
                    ops: vec![4, 5],
                    log_size: 4,
                    window: 6,
                }
            }),
            ("a pooling that is also an add", |t| {
                t[5] = TableSpec::Add {
                    ops: vec![2, 4],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("a pooling with a rescale table", |t| {
                t[4] = rescale_of(&[1, 4], Matmul::Check)
            }),
            // Operation 4, with operations 3 and 5 still listed.
            ("an operation with no table", |t| {
                t.remove(7);
            }),
            ("a window of nothing", |t| {
                t[7] = TableSpec::MaxPool {
                    ops: vec![4],
                    log_size: 4,
                    window: 0,
                }
            }),
            ("a window of 257", |t| {
                t[7] = TableSpec::MaxPool {
                    ops: vec![4],
                    log_size: 4,
                    window: 257,
                }
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // The largest window, and the smallest.
        for window in [1, 256] {
            let mut list = tables.clone();
            list[7] = pool_of(&[4], window);
            assert_eq!(validate_tables(&list), Ok(()));
        }
        // Two tables with one size of window are a table that was split.
        let mut list = tables.clone();
        list[6] = pool_of(&[3], 4);
        list[7] = pool_of(&[4, 5], 4);
        assert_eq!(validate_tables(&list), Ok(()));
        // A pooling's facts are written as an add's are: with no rescale.
        let pool = OpInfo {
            name: "pool".into(),
            kind: "max_pool2d".into(),
            n_in: 32,
            n_in_b: None,
            n_out: 8,
            shift: None,
            q_bits: None,
        };
        assert_eq!(
            serde_json::to_string(&pool).unwrap(),
            r#"{"name":"pool","kind":"max_pool2d","n_in":32,"n_out":8}"#
        );
    }

    #[test]
    fn table_lists_with_scaled_adds() {
        let scaled_of = |ops: &[u32], shifts: [u32; 2]| TableSpec::ScaledAdd {
            ops: ops.to_vec(),
            log_size: 4,
            shift_a: shifts[0],
            shift_b: shifts[1],
            bits_a: 8,
            bits_b: 8,
        };
        // The graph's three operations, then two adds that shift. Their
        // sums go to the rescale table that takes accumulators over the
        // bus, which the dense layer proved by rows already has.
        let mut tables = graph_tables();
        tables.insert(3, scaled_of(&[3, 4], [0, 2]));
        tables[4] = rescale_of(&[0, 3, 4], Matmul::Rows);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(places.len(), 5);
        assert_eq!(
            places[3..],
            [
                OpPlace {
                    kind: OpKind::ScaledAdd,
                    main: (3, 0),
                    rescale: Some((4, 1)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::ScaledAdd,
                    main: (3, 1),
                    rescale: Some((4, 2)),
                    helper: None,
                },
            ]
        );
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 7] = [
            ("scaled adds after the rescales", |t| t.swap(3, 4)),
            ("scaled adds before the matmul checks", |t| t.swap(2, 3)),
            ("a scaled add with no rescale", |t| {
                t[4] = rescale_of(&[0, 3], Matmul::Rows)
            }),
            ("a scaled add whose rescale waits for a matmul sum", |t| {
                t[4] = rescale_of(&[0, 3], Matmul::Rows);
                t[5] = rescale_of(&[1, 4], Matmul::Check);
            }),
            ("a scaled add that is also an add", |t| {
                t[6] = TableSpec::Add {
                    ops: vec![2, 4],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("an add that does not shift, with a rescale", |t| {
                t[4] = rescale_of(&[0, 2, 3, 4], Matmul::Rows)
            }),
            ("an input shift of 22", |t| {
                t[3] = TableSpec::ScaledAdd {
                    ops: vec![3, 4],
                    log_size: 4,
                    shift_a: 22,
                    shift_b: 0,
                    bits_a: 8,
                    bits_b: 8,
                }
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // The largest input shifts.
        let mut list = tables.clone();
        list[3] = scaled_of(&[3, 4], [21, 21]);
        assert_eq!(validate_tables(&list), Ok(()));
        // Two tables for two pairs of shifts.
        let mut list = tables.clone();
        list[3] = scaled_of(&[3], [0, 2]);
        list.insert(4, scaled_of(&[4], [2, 0]));
        assert_eq!(validate_tables(&list), Ok(()));
    }

    #[test]
    fn table_lists_with_products() {
        let product_of = |ops: &[u32]| TableSpec::Product {
            ops: ops.to_vec(),
            log_size: 4,
        };
        // The graph's three operations, then a product and an add that
        // shifts. The scaled add tables come first, then the product
        // tables, and both hand their accumulators to the rescale table that
        // takes them over the bus.
        let mut tables = graph_tables();
        tables.insert(
            3,
            TableSpec::ScaledAdd {
                ops: vec![4],
                log_size: 4,
                shift_a: 0,
                shift_b: 2,
                bits_a: 8,
                bits_b: 8,
            },
        );
        tables.insert(4, product_of(&[3]));
        tables[5] = rescale_of(&[0, 3, 4], Matmul::Rows);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(
            places[3..],
            [
                OpPlace {
                    kind: OpKind::Product,
                    main: (4, 0),
                    rescale: Some((5, 1)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::ScaledAdd,
                    main: (3, 0),
                    rescale: Some((5, 2)),
                    helper: None,
                },
            ]
        );
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 7] = [
            ("products before the scaled adds", |t| t.swap(3, 4)),
            ("products after the rescales", |t| t.swap(4, 5)),
            ("a product with no rescale", |t| {
                t[5] = rescale_of(&[0, 4], Matmul::Rows)
            }),
            ("a product whose rescale waits for a matmul sum", |t| {
                t[5] = rescale_of(&[0, 4], Matmul::Rows);
                t[6] = rescale_of(&[1, 3], Matmul::Check);
            }),
            ("a product that is also an add", |t| {
                t[7] = TableSpec::Add {
                    ops: vec![2, 3],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            ("a product that is also a scaled add", |t| {
                t[3] = TableSpec::ScaledAdd {
                    ops: vec![3, 4],
                    log_size: 4,
                    shift_a: 0,
                    shift_b: 2,
                    bits_a: 8,
                    bits_b: 8,
                }
            }),
            ("a product in two product tables", |t| {
                t.insert(
                    5,
                    TableSpec::Product {
                        ops: vec![3],
                        log_size: 4,
                    },
                )
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // Products share a table, or have one each.
        let mut list = graph_tables();
        list.insert(3, product_of(&[3, 4]));
        list[4] = rescale_of(&[0, 3, 4], Matmul::Rows);
        assert_eq!(validate_tables(&list), Ok(()));
        list[3] = product_of(&[3]);
        list.insert(4, product_of(&[4]));
        assert_eq!(validate_tables(&list), Ok(()));
    }

    #[test]
    fn table_lists_with_embeddings() {
        // An embedding, then a dense layer proved by rows: the embedding
        // table after the multiply and rescale tables, and its entries table
        // after the activation tables.
        let tables = vec![
            TableSpec::Input { log_size: 4 },
            TableSpec::Mac {
                op: 1,
                input: 1,
                log_size: 6,
            },
            rescale_of(&[1], Matmul::Rows),
            TableSpec::Embedding {
                ops: vec![0],
                log_size: 4,
            },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Entries {
                op: 0,
                part: 0,
                log_size: 6,
            },
            TableSpec::Entries {
                op: 0,
                part: 1,
                log_size: 4,
            },
            TableSpec::Range {},
        ];
        assert_eq!(validate_tables(&tables), Ok(()));
        assert_eq!(
            op_places(&tables).unwrap()[0],
            OpPlace {
                kind: OpKind::Embedding,
                main: (3, 0),
                rescale: None,
                helper: Some((5, 0)),
            }
        );
        assert_eq!(matmul_choices(&tables).unwrap(), [None, Some(Matmul::Rows)]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 12] = [
            ("no entries table", |t| {
                t.remove(5);
                t.remove(5);
            }),
            ("no part 0", |t| drop(t.remove(5))),
            ("the parts the other way round", |t| t.swap(5, 6)),
            ("a part skipped", |t| {
                t[6] = TableSpec::Entries {
                    op: 0,
                    part: 2,
                    log_size: 4,
                }
            }),
            ("a part twice", |t| t[6] = t[5].clone()),
            ("a part taller than a part may be", |t| {
                t[5] = TableSpec::Entries {
                    op: 0,
                    part: 0,
                    log_size: ENTRIES_LOG_PART + 1,
                }
            }),
            ("entries before the activations", |t| t.swap(4, 5)),
            ("an embedding table after the activations", |t| t.swap(3, 4)),
            ("two parts 0", |t| {
                t.insert(
                    6,
                    TableSpec::Entries {
                        op: 0,
                        part: 0,
                        log_size: 6,
                    },
                )
            }),
            ("an entries table for a dense layer", |t| {
                t[5] = TableSpec::Entries {
                    op: 1,
                    part: 0,
                    log_size: 6,
                };
                t.remove(6);
            }),
            ("an embedding with a rescale", |t| {
                t[2] = rescale_of(&[0, 1], Matmul::Rows)
            }),
            ("an entries table of no embedding", |t| {
                t.insert(
                    7,
                    TableSpec::Entries {
                        op: 2,
                        part: 0,
                        log_size: 4,
                    },
                )
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
    }

    #[test]
    fn table_lists_with_rotaries() {
        // The graph's three operations, then a product and a rotary: the
        // product tables, then the rotary tables, and both hand their
        // accumulators to the rescale table that takes them over the bus.
        let mut tables = graph_tables();
        tables.insert(
            3,
            TableSpec::Product {
                ops: vec![3],
                log_size: 4,
            },
        );
        tables.insert(
            4,
            TableSpec::Rotary {
                ops: vec![4],
                log_size: 4,
            },
        );
        tables[5] = rescale_of(&[0, 3, 4], Matmul::Rows);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(
            places[4],
            OpPlace {
                kind: OpKind::Rotary,
                main: (4, 0),
                rescale: Some((5, 2)),
                helper: None,
            }
        );
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 5] = [
            ("rotaries before the products", |t| t.swap(3, 4)),
            ("rotaries after the rescales", |t| t.swap(4, 5)),
            ("a rotary with no rescale", |t| {
                t[5] = rescale_of(&[0, 3], Matmul::Rows)
            }),
            ("a rotary whose rescale waits for a matmul sum", |t| {
                t[5] = rescale_of(&[0, 3], Matmul::Rows);
                t[6] = rescale_of(&[1, 4], Matmul::Check);
            }),
            ("a rotary that is also a product", |t| {
                t[3] = TableSpec::Product {
                    ops: vec![3, 4],
                    log_size: 4,
                }
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // The kinds' order, not the operations', decides: a rotary of an
        // earlier operation than a product's still comes after it.
        let mut list = tables.clone();
        list[3] = TableSpec::Product {
            ops: vec![4],
            log_size: 4,
        };
        list[4] = TableSpec::Rotary {
            ops: vec![3],
            log_size: 4,
        };
        assert_eq!(validate_tables(&list), Ok(()));
        list.swap(3, 4);
        assert!(validate_tables(&list).is_err());
    }

    #[test]
    fn table_lists_with_channel_dots() {
        let dot_of = |ops: &[u32], cols: [u32; 2]| TableSpec::DotCheck {
            ops: ops.to_vec(),
            log_size: 4,
            a_positions: 4,
            b_positions: 6,
            a_cols: cols[0],
            b_cols: cols[1],
        };
        // The graph's three operations, then two channel dots, which share
        // the rescale table of the layer proved with the check.
        let mut tables = graph_tables();
        tables.insert(3, dot_of(&[3, 4], [2, 3]));
        tables[5] = rescale_of(&[1, 3, 4], Matmul::Check);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(
            places[3..],
            [
                OpPlace {
                    kind: OpKind::Dot,
                    main: (3, 0),
                    rescale: Some((5, 1)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::Dot,
                    main: (3, 1),
                    rescale: Some((5, 2)),
                    helper: None,
                },
            ]
        );
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let edit_dot = |cols: [u32; 2]| {
            let mut list = tables.clone();
            list[3] = dot_of(&[3, 4], cols);
            list
        };
        for cols in [[0, 3], [5, 3], [2, 0], [2, 7]] {
            assert!(validate_tables(&edit_dot(cols)).is_err(), "{cols:?}");
        }
        assert_eq!(validate_tables(&edit_dot([4, 6])), Ok(()));
        let bad: [(&str, Edit); 6] = [
            ("dots after the rescales", |t| t.swap(3, 4)),
            ("dots before the matmul checks", |t| t.swap(2, 3)),
            ("a dot with no rescale", |t| {
                t[5] = rescale_of(&[1, 3], Matmul::Check)
            }),
            // Nothing would take the check's sum.
            ("a dot whose rescale takes accumulators", |t| {
                t[4] = rescale_of(&[0, 4], Matmul::Rows);
                t[5] = rescale_of(&[1, 3], Matmul::Check);
            }),
            ("a dot that is also an add", |t| {
                t[6] = TableSpec::Add {
                    ops: vec![2, 4],
                    log_size: 4,
                    bits: 8,
                    distance_bits: 8,
                }
            }),
            // 16 outputs of the layer and 24 of each dot's one group.
            ("a rescale table too short for the dots", |t| {
                if let TableSpec::Rescale { log_size, .. } = &mut t[5] {
                    *log_size = 5
                }
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
    }

    /// A model of one layer, a channel dot of its output with itself, and a
    /// softmax.
    fn softmax_tables() -> Vec<TableSpec> {
        let dot = |op: u32, a_positions, b_positions| TableSpec::DotCheck {
            ops: vec![op],
            log_size: 4,
            a_positions,
            b_positions,
            a_cols: 2,
            b_cols: 2,
        };
        vec![
            TableSpec::Input { log_size: 4 },
            check_of(&[0], 2),
            dot(1, 4, 4),
            dot(2, 2, 4),
            TableSpec::Softmax {
                ops: vec![2],
                log_size: 5,
                cols: 4,
                padded: false,
            },
            rescale_of(&[0, 1], Matmul::Check),
            TableSpec::Division {
                ops: vec![2],
                log_size: 4,
                limbs: 2,
            },
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Exponential { id: 0 },
            TableSpec::Range {},
        ]
    }

    #[test]
    fn table_lists_with_softmaxes() {
        let tables = softmax_tables();
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(
            places[1..],
            [
                OpPlace {
                    kind: OpKind::Dot,
                    main: (2, 0),
                    rescale: Some((5, 1)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::Softmax,
                    main: (3, 0),
                    rescale: Some((6, 0)),
                    helper: Some((4, 0)),
                },
            ]
        );
        assert_eq!(matmul_choices(&tables).unwrap()[1..], [None, None]);

        type Edit = fn(&mut Vec<TableSpec>);
        let bad: [(&str, Edit); 14] = [
            ("no softmax table", |t| drop(t.remove(4))),
            ("no division", |t| drop(t.remove(6))),
            ("no dot check", |t| drop(t.remove(3))),
            ("no exponential table", |t| drop(t.remove(8))),
            ("an exponential table numbered from 1", |t| {
                t[8] = TableSpec::Exponential { id: 1 }
            }),
            ("an exponential table before the activations", |t| {
                t.swap(7, 8)
            }),
            ("a softmax table after the rescales", |t| t.swap(4, 5)),
            ("a division before the rescales", |t| t.swap(5, 6)),
            // The sums would be rescaled and never divided.
            ("a rescale in place of the division", |t| {
                t[5] = rescale_of(&[0, 1, 2], Matmul::Check);
                t.remove(6);
            }),
            ("a rescale and a division", |t| {
                t[5] = rescale_of(&[0, 1, 2], Matmul::Check)
            }),
            ("a channel dot that is divided", |t| {
                t[5] = rescale_of(&[0], Matmul::Check);
                t[6] = TableSpec::Division {
                    ops: vec![1, 2],
                    log_size: 6,
                    limbs: 2,
                };
            }),
            ("no scores to a row", |t| {
                t[4] = TableSpec::Softmax {
                    ops: vec![2],
                    log_size: 5,
                    cols: 0,
                    padded: false,
                }
            }),
            // Four limbs are more than the field holds.
            ("four limbs", |t| {
                t[6] = TableSpec::Division {
                    ops: vec![2],
                    log_size: 4,
                    limbs: 4,
                }
            }),
            // 8 outputs to a group, and at least one group to each of three.
            ("a division table too short", |t| {
                if let TableSpec::DotCheck { b_positions, .. } = &mut t[3] {
                    *b_positions = 9
                }
            }),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // Exponential tables where nothing uses them.
        let mut list = graph_tables();
        list.insert(list.len() - 1, TableSpec::Exponential { id: 0 });
        assert!(validate_tables(&list).is_err());
    }

    #[test]
    fn table_lists_with_layer_normalizations() {
        let norm = |ops: &[u32], bits| TableSpec::LayerNorm {
            ops: ops.to_vec(),
            log_size: 5,
            bits,
            wide: false,
        };
        let root = |ops: &[u32]| TableSpec::Root {
            ops: ops.to_vec(),
            log_size: 4,
            wide: false,
        };
        // The graph's three operations, then two normalizations.
        let mut tables = graph_tables();
        tables.splice(5..5, [norm(&[3, 4], 29), root(&[3, 4])]);
        assert_eq!(validate_tables(&tables), Ok(()));
        let places = op_places(&tables).unwrap();
        assert_eq!(
            places[4],
            OpPlace {
                kind: OpKind::LayerNorm,
                main: (5, 1),
                rescale: None,
                helper: Some((6, 1)),
            }
        );
        assert_eq!(matmul_choices(&tables).unwrap()[3..], [None, None]);
        type Edit = Box<dyn Fn(&mut Vec<TableSpec>)>;
        let bad: Vec<(&str, Edit)> = vec![
            ("no root table", Box::new(|t| drop(t.remove(6)))),
            ("no layer norm table", Box::new(|t| drop(t.remove(5)))),
            (
                "a root for one of two",
                Box::new(move |t| t[6] = root(&[3])),
            ),
            (
                "a root for an add",
                Box::new(move |t| t[6] = root(&[2, 3, 4])),
            ),
            ("the root table first", Box::new(|t| t.swap(5, 6))),
            (
                "a rescale as well",
                Box::new(|t| t[4] = rescale_of(&[1, 3], Matmul::Check)),
            ),
            ("no bits", Box::new(move |t| t[5] = norm(&[3, 4], 0))),
            // Past 30 the two range checks could wrap.
            ("31 bits", Box::new(move |t| t[5] = norm(&[3, 4], 31))),
        ];
        for (what, edit) in bad {
            let mut list = tables.clone();
            edit(&mut list);
            assert!(validate_tables(&list).is_err(), "{what} was accepted");
        }
        // A softmax's dot check with a root in place of its softmax table.
        let mut list = softmax_tables();
        list.remove(4);
        list.insert(6, root(&[2]));
        assert!(validate_tables(&list).is_err());
        let mut list = tables.clone();
        list[5] = norm(&[3, 4], 30);
        assert_eq!(validate_tables(&list), Ok(()));
    }

    /// The same value looked up `P` times adds nothing to the lookup sum, so
    /// a list that allows that many lookups proves nothing.
    #[test]
    fn as_many_bus_entries_as_the_field_has_elements_are_refused() {
        // By hand, for the sample: the input table has 2 entries a row; the
        // multiply table 2; the rescale table 11, which are an accumulator,
        // three lookups of r below 2^3 and q and its distance below 2^12,
        // the activation and the output; each byte table 1.
        let entries = |c: &Commitment| bus_entries(&c.tables);
        let small = sample();
        let rescale = 1 + 2 + 2 * 3 + 1 + 1;
        assert_eq!(entries(&small), 16 * 2 + 64 * 2 + 16 * rescale + 2 * 256);

        // Poolings with the largest window, in the largest tables.
        let with_poolings = |n: u32| {
            let mut c = sample();
            let pools = (1..=n).map(|op| TableSpec::MaxPool {
                ops: vec![op],
                log_size: MAX_LOG_TABLE_SIZE,
                window: MAX_POOL_WINDOW as u32,
            });
            c.tables.splice(3..3, pools);
            c
        };
        for (n, ok) in [(0, true), (1, false), (8, false)] {
            let c = with_poolings(n);
            assert_eq!(validate_tables(&c.tables), Ok(()), "{n}");
            assert_eq!(entries(&c) < P as u64, ok, "{n}");
            assert_eq!(c.validate().is_ok(), ok, "{n}");
        }
        let why = with_poolings(8).validate().unwrap_err();
        assert!(why.contains("lookup bus"), "{why}");

        // The limit itself, with the verifier's own entries making it up.
        let room = P as usize - entries(&small) as usize;
        validate_bus_entries(&small.tables, room - 1).unwrap();
        assert!(validate_bus_entries(&small.tables, room).is_err());
        assert!(validate_bus_entries(&small.tables, room + 1).is_err());

        // A commitment counts its own public values.
        let mut c = sample();
        let tall = |op, log_size| TableSpec::Constant {
            ops: vec![op],
            log_size,
        };
        // 31 tables of 2^26 rows and one entry a row, then smaller ones, up
        // to just under the limit.
        let mut left = P as u64 - entries(&c) - 16;
        let mut constants = vec![];
        for log_size in (MIN_LOG_TABLE_SIZE..=MAX_LOG_TABLE_SIZE).rev() {
            while left >= 1 << log_size {
                constants.push(tall(constants.len() as u32 + 1, log_size));
                left -= 1 << log_size;
            }
        }
        c.tables.splice(3..3, constants);
        let room = (P as u64 - entries(&c)) as usize;
        assert!((16..48).contains(&room), "{room}");
        c.public_input.len = 8;
        c.public_output.len = room - 9;
        c.validate().unwrap();
        c.public_output.len += 1;
        assert!(c.validate().is_err());
        c.public_output.len -= 1;
        c.public_input.len += 1;
        assert!(c.validate().is_err());
    }

    #[test]
    fn operation_facts_round_trip_with_and_without_a_rescale() {
        let linear = OpInfo {
            name: "fc".into(),
            kind: "linear".into(),
            n_in: 8,
            n_in_b: None,
            n_out: 4,
            shift: Some(3),
            q_bits: Some(12),
        };
        let add = OpInfo {
            name: "sum".into(),
            kind: "add".into(),
            n_in: 4,
            n_in_b: None,
            n_out: 4,
            shift: None,
            q_bits: None,
        };
        let json = serde_json::to_string(&vec![linear.clone(), add.clone()]).unwrap();
        assert!(json.contains(r#"{"name":"sum","kind":"add","n_in":4,"n_out":4}"#));
        assert!(json.contains(r#""shift":3,"q_bits":12}"#));
        assert_eq!(
            serde_json::from_str::<Vec<OpInfo>>(&json).unwrap(),
            vec![linear, add]
        );
    }

    // ---- a model that ends in an argmax ---------------------------------------

    /// A check table in an argmax's order of powers: `c_out` is how many it
    /// chooses among.
    fn argmax_check_of(ops: &[u32], c_out: u32) -> TableSpec {
        match check_of(ops, c_out) {
            TableSpec::MatmulCheck {
                ops,
                log_size,
                c_out,
                positions,
                w_cols,
                x_cols,
                ..
            } => TableSpec::MatmulCheck {
                ops,
                log_size,
                c_out,
                positions,
                w_cols,
                x_cols,
                by_position: true,
            },
            _ => unreachable!(),
        }
    }

    fn argmax_of(ops: &[u32], log_size: u32, d_bits: u32) -> TableSpec {
        TableSpec::Argmax {
            ops: ops.to_vec(),
            log_size,
            d_bits,
        }
    }

    /// A convolution of 2 outputs at 8 positions, then an argmax among 5.
    fn argmax_tables() -> Vec<TableSpec> {
        vec![
            TableSpec::Input { log_size: 4 },
            check_of(&[0], 2),
            argmax_check_of(&[1], 5),
            rescale_of(&[0], Matmul::Check),
            argmax_of(&[1], 6, 20),
            TableSpec::Activation { id: 0, bits: 8 },
            TableSpec::Range {},
        ]
    }

    fn argmax_commitment() -> Commitment {
        let mut commitment = sample();
        commitment.tables = argmax_tables();
        commitment.public_output.name = "ids".into();
        commitment.public_output.vocab = Some(5);
        commitment
    }

    #[test]
    fn table_lists_with_an_argmax() {
        let tables = argmax_tables();
        assert_eq!(
            op_places(&tables).unwrap(),
            vec![
                OpPlace {
                    kind: OpKind::Linear(Matmul::Check),
                    main: (1, 0),
                    rescale: Some((3, 0)),
                    helper: None,
                },
                OpPlace {
                    kind: OpKind::Argmax,
                    main: (2, 0),
                    rescale: Some((4, 0)),
                    helper: None,
                },
            ]
        );
        validate_tables(&tables).unwrap();
        let shape = argmax_shape(&tables).unwrap().unwrap();
        assert_eq!(
            (shape.c_out, shape.positions, shape.by_position),
            (5, 8, true)
        );
        assert_eq!(argmax_shape(&graph_tables()).unwrap(), None);
        assert_eq!(
            matmul_choices(&tables).unwrap(),
            [Some(Matmul::Check), None]
        );
        assert_eq!(quantization_of(&tables), QUANTIZATION);

        // An argmax alone: no operation has an activation, and no table.
        let alone = vec![
            TableSpec::Input { log_size: 4 },
            argmax_check_of(&[0], 5),
            argmax_of(&[0], 6, 20),
            TableSpec::Range {},
        ];
        validate_tables(&alone).unwrap();
        // Any other list needs one.
        let mut none = argmax_tables();
        none.remove(5);
        none.remove(4);
        none.remove(2);
        assert!(validate_tables(&none)
            .unwrap_err()
            .contains("no activation table"));

        let refused = |edit: &dyn Fn(&mut Vec<TableSpec>), why: &str| {
            let mut tables = argmax_tables();
            edit(&mut tables);
            let error = validate_tables(&tables).unwrap_err();
            assert!(error.contains(why), "{why}: {error}");
        };
        let mismatch = "an operation's tables do not match each other";
        // The argmax's check table in the other order of powers, and a
        // layer's in the argmax's: each would fold what its other table
        // does not.
        refused(&|t| t[2] = check_of(&[1], 5), mismatch);
        refused(&|t| t[1] = argmax_check_of(&[0], 2), mismatch);
        // An argmax that is not the last operation.
        refused(
            &|t| {
                t[1] = argmax_check_of(&[0], 2);
                t[2] = check_of(&[1], 5);
                t[3] = rescale_of(&[1], Matmul::Check);
                t[4] = argmax_of(&[0], 6, 20);
            },
            mismatch,
        );
        // Two layers in its check table, or in its own.
        refused(
            &|t| {
                t[1] = argmax_check_of(&[0, 1], 5);
                t.remove(2);
            },
            mismatch,
        );
        refused(
            &|t| {
                t[1] = argmax_check_of(&[0], 2);
                t[3] = argmax_of(&[0, 1], 6, 20);
                t.remove(4);
            },
            mismatch,
        );
        // In a rescale table as well, or in none.
        refused(
            &|t| t[3] = rescale_of(&[0, 1], Matmul::Check),
            "an operation is in two rescale, division or argmax tables",
        );
        refused(
            &|t| {
                t.remove(4);
            },
            mismatch,
        );
        // Its table comes after the rescale tables.
        refused(&|t| t.swap(3, 4), "tables are out of order");
        // A distance of no bits, and of more than a difference of two
        // accumulators has.
        for d_bits in [0, 31, 32, u32::MAX] {
            refused(
                &|t| t[4] = argmax_of(&[1], 6, d_bits),
                "is outside the spec",
            );
        }
        for d_bits in [1, 30] {
            let mut tables = argmax_tables();
            tables[4] = argmax_of(&[1], 6, d_bits);
            validate_tables(&tables).unwrap();
        }
        // A row for each of the 5 at each of the 8 positions: 40.
        refused(
            &|t| t[4] = argmax_of(&[1], 5, 20),
            "cannot hold 40 output elements",
        );
    }

    #[test]
    fn a_commitments_output_is_ids_where_its_model_ends_in_an_argmax() {
        argmax_commitment().validate().unwrap();
        let why = "a model's output is ids where it ends in an argmax, and only there";
        let refused = |edit: &dyn Fn(&mut Commitment)| {
            let mut commitment = argmax_commitment();
            edit(&mut commitment);
            let error = commitment.validate().unwrap_err();
            assert!(error.contains(why), "{error}");
        };
        // The number chosen among is the argmax's, and so is the number of
        // ids.
        refused(&|c| c.public_output.vocab = None);
        refused(&|c| c.public_output.vocab = Some(4));
        refused(&|c| c.public_output.vocab = Some(6));
        refused(&|c| c.public_output.vocab = Some(0));
        refused(&|c| c.public_output.len = 7);
        refused(&|c| c.public_output.len = 40);
        // Ids are not a wide tensor.
        refused(&|c| c.public_output.bits = 12);
        // And a model that ends in no argmax gives no ids.
        let mut plain = sample();
        plain.public_output.vocab = Some(5);
        assert!(plain.validate().unwrap_err().contains(why));
        // An output is not a text.
        for edit in [
            (|c: &mut Commitment| c.public_output.pad = Some(0)) as fn(&mut Commitment),
            |c| c.public_output.tokens = Some(8),
        ] {
            let mut commitment = argmax_commitment();
            edit(&mut commitment);
            assert!(commitment.validate().unwrap_err().contains("not a text"));
        }
        // It reads as it is written.
        let text = serde_json::to_string(&argmax_commitment()).unwrap();
        assert!(text.contains(r#""vocab":5"#));
        assert_eq!(
            serde_json::from_str::<Commitment>(&text).unwrap(),
            argmax_commitment()
        );
        assert_eq!(argmax_commitment().widths().output_vocab, Some(5));
        assert_eq!(sample().widths().output_vocab, None);
    }
}
