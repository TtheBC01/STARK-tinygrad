//! A model proved as a chain of segments. Builds without the `prover`
//! feature.
//!
//! A segment is a run of a model's operations that reads one tensor and
//! writes one, so it is a model in its own right, with its own commitment
//! and its own proof. Consecutive segments are linked by the tensor between
//! them, the boundary: one segment's public output and the next one's public
//! input. The verifier reads each boundary once, from the chain proof, and
//! uses it for both proofs, so what left one segment is what entered the
//! next. See `docs/SEGMENTED_PROVING.md`.
//!
//! A segment's proof is not tied to its chain or its place in it, and does
//! not need to be: it says that its segment, on one tensor, gives another,
//! wherever it is used. What makes the chain's statement is checked here: the
//! segments are the commitment's, in its order, each proved, with one
//! boundary between each two and the public input and output at the ends.

use std::fmt;

use serde::{Deserialize, Serialize};
use stwo::core::pcs::PcsConfig;

use crate::commitment::{named_parameters, Commitment, PublicTensor, HASH};
use crate::model::{PublicIo, FIELD, INT8_BITS, QUANTIZATION, QUANTIZATION_V1, QUANTIZATION_V2};
use crate::verify::{in_width, input_length, verify, Proof};

/// The `schema_version` of a chain's `commitment.json`. A single model's is 1.
pub const CHAIN_SCHEMA_VERSION: u32 = 2;

/// What an accepted chain proof states: the committed chain of segments, on
/// the public input, produces the public output.
pub const CHAIN_STATEMENT: &str = "inference-chain";

/// The most segments a chain may have.
pub const MAX_SEGMENTS: usize = 4096;

/// The first bytes of a chain's `proof.bin`.
pub const CHAIN_PROOF_MAGIC: [u8; 4] = *b"STGC";
/// Bumped whenever the bytes after the header change meaning. A chain proof
/// whose boundaries are all int8 is of version 1, which is what it was
/// before boundaries could be wide; one with a wide boundary is of version 2.
pub const CHAIN_PROOF_FORMAT_VERSION: u8 = 2;
/// The version of a chain proof whose boundaries are all int8.
pub const CHAIN_PROOF_FORMAT_VERSION_INT8: u8 = 1;
const CHAIN_PROOF_HEADER_LEN: usize = CHAIN_PROOF_MAGIC.len() + 1;
/// The largest chain proof the decoder will look at.
pub const MAX_CHAIN_PROOF_BYTES: usize = 1 << 32;

/// The quantization spec of a chain: the latest any segment is of. A
/// segment of v2 has a weight wider than 8 bits, one of v1 a wide tensor and
/// no such weight, and one of v0 neither.
fn chain_quantization(segments: &[Commitment]) -> &'static str {
    let any = |spec: &str| segments.iter().any(|s| s.quantization == spec);
    match (any(QUANTIZATION_V2), any(QUANTIZATION_V1)) {
        (true, _) => QUANTIZATION_V2,
        (false, true) => QUANTIZATION_V1,
        (false, false) => QUANTIZATION,
    }
}

/// What a verifier holds about a chain: the segments' commitments in order,
/// and what they must all share.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainCommitment {
    pub schema_version: u32,
    pub field: String,
    pub hash: String,
    pub quantization: String,
    pub statement: String,
    pub parameters: String,
    pub config: PcsConfig,
    pub segments: Vec<Commitment>,
}

impl ChainCommitment {
    /// The chain of these segments' commitments, which must form one.
    pub fn new(segments: Vec<Commitment>) -> Result<Self, String> {
        let first = segments.first().ok_or("a chain has segments")?;
        let chain = Self {
            schema_version: CHAIN_SCHEMA_VERSION,
            field: FIELD.into(),
            hash: HASH.into(),
            quantization: chain_quantization(&segments).into(),
            statement: CHAIN_STATEMENT.into(),
            parameters: first.parameters.clone(),
            config: first.config,
            segments,
        };
        chain.validate()?;
        Ok(chain)
    }

    /// Checks that this verifier can interpret the chain, and that its
    /// segments fit one after another.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CHAIN_SCHEMA_VERSION {
            return Err(format!(
                "schema_version is {}, a chain's is {CHAIN_SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        for (what, got, want) in [
            ("field", &self.field, FIELD),
            ("hash", &self.hash, HASH),
            (
                "quantization",
                &self.quantization,
                chain_quantization(&self.segments),
            ),
            ("statement", &self.statement, CHAIN_STATEMENT),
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
        // A model of one segment is a model, and has one form: schema 1.
        if !(2..=MAX_SEGMENTS).contains(&self.segments.len()) {
            return Err(format!(
                "a chain has 2 to {MAX_SEGMENTS} segments, not {}",
                self.segments.len()
            ));
        }
        for (index, segment) in self.segments.iter().enumerate() {
            segment
                .validate()
                .map_err(|e| format!("segment {index}: {e}"))?;
            if segment.parameters != self.parameters {
                return Err(format!(
                    "segment {index} has the parameters {:?}, the chain {:?}",
                    segment.parameters, self.parameters
                ));
            }
        }
        for (index, pair) in self.segments.windows(2).enumerate() {
            let output = &pair[0].public_output;
            // A boundary is a tensor. An argmax's ids are a model's output,
            // which nothing reads: only the last segment ends in one.
            if output.vocab.is_some() {
                return Err(format!(
                    "segment {index} ends in an argmax, and only a chain's last segment may"
                ));
            }
            // A segment's input may say that its statement gives the text's
            // length, which the tensor before it does not.
            let input = &PublicTensor {
                tokens: None,
                ..pair[1].public_input.clone()
            };
            if output != input {
                return Err(format!(
                    "segment {index} writes {:?} of {} elements of {} bits, and segment {} \
                     reads {:?} of {} of {}",
                    output.name,
                    output.len,
                    output.bits,
                    index + 1,
                    input.name,
                    input.len,
                    input.bits
                ));
            }
        }
        if self.public_input().name == self.public_output().name {
            return Err("the chain's input and output must have different names".into());
        }
        // A segment given the text's length is of a padded chain, whose first
        // segment reads the ids with their padding token, and has as many
        // positions as there are ids.
        let first = self.public_input();
        for (index, segment) in self.segments.iter().enumerate().skip(1) {
            if let Some(tokens) = segment.public_input.tokens {
                if first.pad.is_none() || tokens != first.len {
                    return Err(format!(
                        "segment {index} is given the length of a text of {tokens} positions, and \
                         the chain reads no such padded text"
                    ));
                }
            }
        }
        // The chain's ends are the model's, and a model's input and output
        // are int8, or its input token ids, or its output an argmax's ids.
        // Only a boundary may be wide.
        for (what, tensor) in [
            ("input", self.public_input()),
            ("output", self.public_output()),
        ] {
            if tensor.bits != INT8_BITS {
                return Err(format!(
                    "the chain's {what} {:?} is {} bits wide; a model's is int8, and only a \
                     boundary may be wide",
                    tensor.name, tensor.bits
                ));
            }
        }
        Ok(())
    }

    /// The model's input: the first segment's.
    pub fn public_input(&self) -> &PublicTensor {
        &self.segments[0].public_input
    }

    /// The model's output: the last segment's.
    pub fn public_output(&self) -> &PublicTensor {
        &self.segments[self.segments.len() - 1].public_output
    }
}

/// What ties one segment to the next.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Link {
    /// The boundary tensor's elements, read by the verifier: an int8
    /// boundary's.
    Public(Vec<i8>),
    /// The same for a wide boundary, whose elements are of its width, 9 to
    /// 16 bits, each held in 16.
    Wide(Vec<i16>),
}

impl Link {
    /// The link that carries `values`, of a tensor of `bits` bits. None if a
    /// value is outside that width.
    pub fn of(values: &[i32], bits: u32) -> Option<Self> {
        if !in_width(values, bits) {
            return None;
        }
        Some(match bits {
            INT8_BITS => Self::Public(values.iter().map(|&v| v as i8).collect()),
            _ => Self::Wide(values.iter().map(|&v| v as i16).collect()),
        })
    }

    /// The boundary's values, and the width the link holds them in: 8 for
    /// int8 or 16 for a wide boundary.
    pub fn values(&self) -> (Vec<i32>, u32) {
        match self {
            Self::Public(values) => (values.iter().map(|&v| v as i32).collect(), INT8_BITS),
            Self::Wide(values) => (values.iter().map(|&v| v as i32).collect(), 16),
        }
    }

    pub fn is_wide(&self) -> bool {
        matches!(self, Self::Wide(_))
    }
}

/// A chain's proof: a link between each two segments, and each segment's
/// proof, as the bytes of the `proof.bin` it would have by itself.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainProof {
    pub links: Vec<Link>,
    pub proofs: Vec<Vec<u8>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChainProofDecodeError {
    TooShort,
    TooLarge,
    BadMagic,
    UnsupportedVersion(u8),
    Malformed(String),
    TrailingBytes(usize),
    /// The bytes decode to a chain proof whose own encoding is other bytes.
    NotCanonical,
}

impl fmt::Display for ChainProofDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => f.write_str("file is too short to be a chain proof"),
            Self::TooLarge => f.write_str("file is too large to be a chain proof"),
            Self::BadMagic => f.write_str("file does not start with the chain proof marker"),
            Self::UnsupportedVersion(v) => write!(
                f,
                "chain proof format version {v} is not supported (this build reads \
                 {CHAIN_PROOF_FORMAT_VERSION})"
            ),
            Self::Malformed(why) => write!(f, "chain proof does not decode: {why}"),
            Self::TrailingBytes(n) => write!(f, "{n} unexpected bytes after the chain proof"),
            Self::NotCanonical => {
                f.write_str("chain proof is not written the one way its contents are written")
            }
        }
    }
}

impl ChainProof {
    /// The format version of this proof: 2 if a boundary is wide, and 1 if
    /// every boundary is int8.
    pub fn version(&self) -> u8 {
        match self.links.iter().any(Link::is_wide) {
            true => CHAIN_PROOF_FORMAT_VERSION,
            false => CHAIN_PROOF_FORMAT_VERSION_INT8,
        }
    }

    /// The contents of a chain's `proof.bin`: the marker, a version byte,
    /// then the postcard encoding of the links and the proofs.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = CHAIN_PROOF_MAGIC.to_vec();
        bytes.push(self.version());
        bytes.extend(postcard::to_allocvec(self).expect("a chain proof serializes"));
        bytes
    }

    /// Decodes a chain's `proof.bin`, from an untrusted prover. Only the
    /// bytes [`ChainProof::to_bytes`] writes are read. The segments' proofs
    /// are decoded when they are verified.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChainProofDecodeError> {
        if bytes.len() < CHAIN_PROOF_HEADER_LEN {
            return Err(ChainProofDecodeError::TooShort);
        }
        if bytes.len() > MAX_CHAIN_PROOF_BYTES {
            return Err(ChainProofDecodeError::TooLarge);
        }
        if bytes[..CHAIN_PROOF_MAGIC.len()] != CHAIN_PROOF_MAGIC {
            return Err(ChainProofDecodeError::BadMagic);
        }
        let version = bytes[CHAIN_PROOF_MAGIC.len()];
        if !(CHAIN_PROOF_FORMAT_VERSION_INT8..=CHAIN_PROOF_FORMAT_VERSION).contains(&version) {
            return Err(ChainProofDecodeError::UnsupportedVersion(version));
        }
        let (proof, rest) =
            postcard::take_from_bytes::<ChainProof>(&bytes[CHAIN_PROOF_HEADER_LEN..])
                .map_err(|e| ChainProofDecodeError::Malformed(e.to_string()))?;
        if !rest.is_empty() {
            return Err(ChainProofDecodeError::TrailingBytes(rest.len()));
        }
        // This also refuses a proof of version 1 with a wide boundary, and
        // one of version 2 without.
        if proof.to_bytes() != bytes {
            return Err(ChainProofDecodeError::NotCanonical);
        }
        Ok(proof)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChainVerifyError {
    /// The chain commitment is not one this verifier can interpret.
    Commitment(String),
    /// The chain proof, or the public values, do not have the chain's shape.
    Shape(String),
    /// A segment's proof does not decode, or is not accepted.
    Segment { index: usize, why: String },
}

impl fmt::Display for ChainVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Commitment(why) => write!(f, "unusable commitment: {why}"),
            Self::Shape(why) => f.write_str(why),
            Self::Segment { index, why } => write!(f, "segment {index}: {why}"),
        }
    }
}

/// Verifies that `io.output` is the committed chain's output on `io.input`:
/// each segment's proof against its commitment, on the boundary before it
/// and the boundary after it, the chain's input and output at the ends.
///
/// Stops at the first segment it does not accept, and names it.
pub fn verify_chain(
    commitment: &ChainCommitment,
    io: &PublicIo,
    proof: &ChainProof,
) -> Result<(), ChainVerifyError> {
    commitment
        .validate()
        .map_err(ChainVerifyError::Commitment)?;
    let segments = &commitment.segments;
    let n = segments.len();
    if proof.proofs.len() != n || proof.links.len() != n - 1 {
        return Err(ChainVerifyError::Shape(format!(
            "a chain of {n} segments has {n} proofs and {} links; this one has {} and {}",
            n - 1,
            proof.proofs.len(),
            proof.links.len()
        )));
    }
    if io.input.len() != commitment.public_input().len
        || io.output.len() != commitment.public_output().len
    {
        return Err(ChainVerifyError::Shape(
            "the public input or output has the wrong length".into(),
        ));
    }
    // A padded chain's text: its ids before the padding token, which the
    // first segment's statement names. Every segment after it that has a
    // padded softmax is given the length; validation saw that each has the
    // text's positions.
    let length = match segments[0].public_input.pad {
        Some(pad) => Some(input_length(&io.input, pad).ok_or_else(|| {
            ChainVerifyError::Shape(
                "the ids are not a text then its padding token to the end".into(),
            )
        })?),
        None => None,
    };
    let mut boundaries = Vec::with_capacity(n - 1);
    for (index, link) in proof.links.iter().enumerate() {
        let tensor = &segments[index].public_output;
        // A boundary is given in the one form its width has, and inside
        // its width.
        let (values, held) = link.values();
        if (tensor.bits > INT8_BITS) != link.is_wide() {
            return Err(ChainVerifyError::Shape(format!(
                "the boundary after segment {index}, {:?}, is {} bits wide, and is given in {held}",
                tensor.name, tensor.bits
            )));
        }
        if !in_width(&values, tensor.bits) {
            return Err(ChainVerifyError::Shape(format!(
                "the boundary after segment {index}, {:?}, holds a value past its {} bits",
                tensor.name, tensor.bits
            )));
        }
        if values.len() != tensor.len {
            return Err(ChainVerifyError::Shape(format!(
                "the boundary after segment {index}, {:?}, has {} elements, not {}",
                tensor.name,
                values.len(),
                tensor.len
            )));
        }
        boundaries.push(values);
    }
    for (index, (segment, bytes)) in segments.iter().zip(&proof.proofs).enumerate() {
        // The chain's input, which may be token ids, or the boundary before
        // the segment.
        let input = if index == 0 {
            &io.input
        } else {
            &boundaries[index - 1]
        };
        let output = if index == n - 1 {
            &io.output
        } else {
            &boundaries[index]
        };
        let fail = |why: String| ChainVerifyError::Segment { index, why };
        let segment_proof =
            Proof::from_bytes(bytes).map_err(|e| fail(format!("unreadable proof: {e}")))?;
        let segment_io = PublicIo {
            input: input.clone(),
            output: output.clone(),
            length: segment.public_input.tokens.and(length),
        };
        verify(segment, &segment_io, segment_proof).map_err(|e| fail(e.to_string()))?;
    }
    Ok(())
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::commitment::{PARAMETERS_INSECURE_TEST, PARAMETERS_UNREVIEWED_DRAFT_1};
    use crate::model::{identity_table, relu_table, LinearOp, MacWiring, Model, ModelWitness};
    use crate::prove::{build_traces, prove, setup};

    /// A model of five dense layers, 12 -> 10 -> 10 -> 9 -> 8 -> 5, its
    /// tensors named `t0` to `t5`, with weights from `seed`.
    fn layers(seed: u64) -> Vec<LinearOp> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i64
        };
        let widths = [12, 10, 10, 9, 8, 5];
        widths
            .windows(2)
            .enumerate()
            .map(|(k, pair)| {
                let (n_in, n_out) = (pair[0], pair[1]);
                let weight = (0..n_in * n_out)
                    .map(|_| (next() % 256 - 128) as i8)
                    .collect();
                let bias = (0..n_out).map(|_| (next() % 4001 - 2000) as i32).collect();
                let table = if k % 2 == 0 {
                    relu_table()
                } else {
                    identity_table()
                };
                LinearOp::new(
                    &format!("op{k}"),
                    &format!("t{k}"),
                    &format!("t{}", k + 1),
                    n_in,
                    n_out,
                    7,
                    weight,
                    bias,
                    MacWiring::dense(n_in, n_out),
                    table,
                )
                .unwrap()
            })
            .collect()
    }

    /// A segment: its model, its commitment, its public values and its proof.
    struct Part {
        model: Model,
        commitment: Commitment,
        io: PublicIo,
        proof: Proof,
    }

    /// A segment of these layers, reading `input` at the width the first
    /// layer was made for.
    fn part(ops: Vec<LinearOp>, input: &[i32], parameters: &str) -> Part {
        let model = Model::reading(ops.clone(), ops[0].input_bits).unwrap();
        let commitment = setup(&model, parameters).unwrap();
        let x = input.iter().map(|&v| v as i64).collect();
        let witness = ModelWitness::honest_from_input(&model, x, 0, &[]);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        let proof = prove(&model, commitment.config, &io, &traces).unwrap();
        Part {
            model,
            commitment,
            io,
            proof,
        }
    }

    /// The five layers cut into segments of 1, 2 and 2 layers, proved on
    /// `x`, under `parameters`.
    fn parts_on(x: &[i32], parameters: &str) -> Vec<Part> {
        parts_of(layers(3), x, parameters)
    }

    /// The same for any five layers.
    fn parts_of(mut ops: Vec<LinearOp>, x: &[i32], parameters: &str) -> Vec<Part> {
        let rest = ops.split_off(1);
        let (middle, last) = {
            let mut middle = rest;
            let last = middle.split_off(2);
            (middle, last)
        };
        let first = part(ops, x, parameters);
        let second = part(middle, &first.io.output, parameters);
        let third = part(last, &second.io.output, parameters);
        vec![first, second, third]
    }

    fn input(seed: i64) -> Vec<i32> {
        (0..12)
            .map(|i| ((i * 37 + seed * 11) % 256 - 128) as i32)
            .collect()
    }

    struct Chain {
        parts: Vec<Part>,
        commitment: ChainCommitment,
        io: PublicIo,
        proof: ChainProof,
    }

    fn chain_of(parts: Vec<Part>) -> Chain {
        let commitment =
            ChainCommitment::new(parts.iter().map(|p| p.commitment.clone()).collect()).unwrap();
        let io = PublicIo {
            input: parts[0].io.input.clone(),
            output: parts[parts.len() - 1].io.output.clone(),
            length: None,
        };
        let proof = ChainProof {
            links: parts[..parts.len() - 1]
                .iter()
                .map(|p| Link::of(&p.io.output, p.commitment.public_output.bits).unwrap())
                .collect(),
            proofs: parts.iter().map(|p| p.proof.to_bytes()).collect(),
        };
        Chain {
            parts,
            commitment,
            io,
            proof,
        }
    }

    fn chain() -> Chain {
        chain_of(parts_on(&input(1), PARAMETERS_INSECURE_TEST))
    }

    fn boundary(proof: &mut ChainProof, index: usize) -> &mut Vec<i8> {
        let Link::Public(values) = &mut proof.links[index] else {
            panic!("boundary {index} is wide")
        };
        values
    }

    fn wide_boundary(proof: &mut ChainProof, index: usize) -> &mut Vec<i16> {
        let Link::Wide(values) = &mut proof.links[index] else {
            panic!("boundary {index} is int8")
        };
        values
    }

    #[test]
    fn a_chain_states_what_the_whole_model_computes() {
        let c = chain();
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        // The chain's output is the whole model's.
        let whole = Model::new(layers(3)).unwrap();
        let x = input(1).iter().map(|&v| v as i64).collect();
        let witness = ModelWitness::honest_from_input(&whole, x, 0, &[]);
        assert_eq!(witness.public_io(), c.io);
        // And its parts are the commitment's, in order.
        assert_eq!(c.commitment.public_input().name, "t0");
        assert_eq!(c.commitment.public_output().name, "t5");
        assert_eq!(c.parts.len(), 3);
        assert_eq!(c.parts[1].model.ops.len(), 2);
    }

    #[test]
    fn the_public_values_are_the_chains_ends() {
        let c = chain();
        for (input, output) in [(true, false), (false, true)] {
            let mut io = c.io.clone();
            if input {
                io.input[0] ^= 1;
            }
            if output {
                io.output[0] ^= 1;
            }
            let index = if input { 0 } else { 2 };
            let err = verify_chain(&c.commitment, &io, &c.proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Segment { index: i, .. } if i == index),
                "{err}"
            );
        }
        let mut io = c.io.clone();
        io.output.pop();
        let err = verify_chain(&c.commitment, &io, &c.proof).unwrap_err();
        assert!(matches!(err, ChainVerifyError::Shape(_)), "{err}");
    }

    /// One element of a boundary changed is refused by the segment that
    /// wrote it, and the next one. Both are checked: whichever comes first
    /// refuses.
    #[test]
    fn a_boundary_changed_is_refused() {
        let c = chain();
        for index in 0..2 {
            for element in [0, 4] {
                let mut proof = c.proof.clone();
                boundary(&mut proof, index)[element] ^= 1;
                let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
                assert_eq!(
                    err,
                    ChainVerifyError::Segment {
                        index,
                        why: "the tables' lookup sums do not cancel".into()
                    }
                );
            }
        }
        // Each side refuses it by itself: the next segment, given the
        // changed boundary as its input, and the one that wrote it, given
        // it as its output.
        for index in 0..2 {
            let mut changed = boundary(&mut c.proof.clone(), index).clone();
            changed[0] ^= 1;
            let writer = &c.parts[index];
            let reader = &c.parts[index + 1];
            let as_output = PublicIo {
                input: writer.io.input.clone(),
                output: changed.iter().map(|&v| v as i32).collect(),
                length: None,
            };
            let as_input = PublicIo {
                input: changed.iter().map(|&v| v as i32).collect(),
                output: reader.io.output.clone(),
                length: None,
            };
            assert!(verify(&writer.commitment, &as_output, writer.proof.clone()).is_err());
            assert!(verify(&reader.commitment, &as_input, reader.proof.clone()).is_err());
        }
    }

    #[test]
    fn a_boundary_of_another_length_is_refused() {
        let c = chain();
        for change in [-1i32, 1] {
            let mut proof = c.proof.clone();
            let values = boundary(&mut proof, 1);
            if change < 0 {
                values.pop();
            } else {
                values.push(0);
            }
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(&err, ChainVerifyError::Shape(why) if why.contains("boundary after segment 1")),
                "{err}"
            );
        }
    }

    /// Every number of proofs and links but one for each segment and one
    /// between each two.
    #[test]
    fn a_proof_or_a_link_left_out_or_added_is_refused() {
        let c = chain();
        type Edit = Box<dyn Fn(&mut ChainProof)>;
        let edits: Vec<Edit> = vec![
            Box::new(|p| {
                p.proofs.pop();
            }),
            Box::new(|p| {
                p.proofs.remove(1);
            }),
            Box::new(|p| p.proofs.push(p.proofs[2].clone())),
            Box::new(|p| {
                p.links.pop();
            }),
            Box::new(|p| p.links.push(p.links[1].clone())),
            Box::new(|p| {
                p.proofs.pop();
                p.links.pop();
            }),
            Box::new(|p| {
                p.proofs.clear();
                p.links.clear();
            }),
        ];
        for (k, edit) in edits.iter().enumerate() {
            let mut proof = c.proof.clone();
            edit(&mut proof);
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(matches!(err, ChainVerifyError::Shape(_)), "edit {k}: {err}");
        }
    }

    #[test]
    fn segments_proofs_exchanged_are_refused() {
        let c = chain();
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            let mut proof = c.proof.clone();
            proof.proofs.swap(a, b);
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Segment { index, .. } if index == a),
                "{a} {b}: {err}"
            );
        }
    }

    /// The same segments proved on another input. Its proofs are true
    /// statements, but of other tensors: taken with this chain's boundaries
    /// they are refused, and taken with their own boundaries the ends are
    /// not this chain's.
    #[test]
    fn a_segment_proved_on_another_input_is_refused() {
        let c = chain();
        let other = chain_of(parts_on(&input(2), PARAMETERS_INSECURE_TEST));
        assert_ne!(other.parts[1].io.input, c.parts[1].io.input);
        for index in 0..3 {
            let mut proof = c.proof.clone();
            proof.proofs[index] = other.proof.proofs[index].clone();
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Segment { index: i, .. } if i == index),
                "{index}: {err}"
            );
        }
        // The middle proof and the boundaries it was proved between: then
        // the first segment's output, or the last one's input, is not this
        // chain's.
        let mut proof = c.proof.clone();
        proof.proofs[1] = other.proof.proofs[1].clone();
        proof.links = other.proof.links.clone();
        let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
        assert!(
            matches!(err, ChainVerifyError::Segment { index: 0, .. }),
            "{err}"
        );
        // The whole other chain, for this chain's public values.
        let err = verify_chain(&c.commitment, &c.io, &other.proof).unwrap_err();
        assert!(
            matches!(err, ChainVerifyError::Segment { index: 0, .. }),
            "{err}"
        );
        verify_chain(&c.commitment, &other.io, &other.proof).unwrap();
    }

    /// A segment's root replaced by that of a model of the same shape with
    /// other weights: the honest proof is refused, and the other model's
    /// proof, made for this boundary, is refused by the commitment's root.
    #[test]
    fn a_segment_of_another_model_is_refused() {
        let c = chain();
        let mut others = layers(4);
        let middle = others.drain(1..3).collect();
        let other = part(middle, &c.parts[1].io.input, PARAMETERS_INSECURE_TEST);
        assert_ne!(
            other.commitment.preprocessed_root,
            c.parts[1].commitment.preprocessed_root
        );

        let mut commitment = c.commitment.clone();
        commitment.segments[1] = other.commitment.clone();
        let err = verify_chain(&commitment, &c.io, &c.proof).unwrap_err();
        assert!(
            matches!(err, ChainVerifyError::Segment { index: 1, .. }),
            "{err}"
        );
        // The other model's proof, with its own output as the boundary.
        let mut proof = c.proof.clone();
        proof.proofs[1] = other.proof.to_bytes();
        *boundary(&mut proof, 1) = other.io.output.iter().map(|&v| v as i8).collect();
        let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
        assert_eq!(
            err,
            ChainVerifyError::Segment {
                index: 1,
                why: "proof is for different preprocessed columns than the commitment's".into()
            }
        );
    }

    #[test]
    fn a_commitment_whose_segments_do_not_fit_is_refused() {
        let c = chain();
        type Edit = Box<dyn Fn(&mut ChainCommitment)>;
        let edits: Vec<(Edit, &str)> = vec![
            (Box::new(|c| c.segments.swap(0, 1)), "writes"),
            (Box::new(|c| c.segments.swap(1, 2)), "writes"),
            (
                Box::new(|c| {
                    c.segments.remove(1);
                }),
                "writes",
            ),
            (
                Box::new(|c| c.segments.push(c.segments[2].clone())),
                "writes",
            ),
            (
                Box::new(|c| c.segments[1].public_input.name = "u1".into()),
                "writes",
            ),
            (Box::new(|c| c.segments[1].public_output.len += 1), ""),
            (Box::new(|c| c.segments.truncate(1)), "2 to 4096 segments"),
            (Box::new(|c| c.segments.clear()), "2 to 4096 segments"),
            (
                Box::new(|c| {
                    let first = c.segments[0].clone();
                    c.segments = vec![first; MAX_SEGMENTS + 1];
                }),
                "2 to 4096 segments",
            ),
            (
                Box::new(|c| c.segments[2].public_output.name = "t0".into()),
                "different names",
            ),
            (Box::new(|c| c.schema_version = 1), "schema_version"),
            (Box::new(|c| c.schema_version = 3), "schema_version"),
            (Box::new(|c| c.statement = "inference".into()), "statement"),
            (Box::new(|c| c.field = "goldilocks".into()), "field"),
            (Box::new(|c| c.hash = "poseidon".into()), "hash"),
            (
                Box::new(|c| c.quantization = "other".into()),
                "quantization",
            ),
            (
                Box::new(|c| c.parameters = "production".into()),
                "unknown proof parameters",
            ),
            (
                Box::new(|c| c.parameters = PARAMETERS_UNREVIEWED_DRAFT_1.into()),
                "config does not match",
            ),
            (
                Box::new(|c| c.segments[1].arithmetizer = "other".into()),
                "segment 1: arithmetizer",
            ),
        ];
        for (k, (edit, message)) in edits.iter().enumerate() {
            let mut commitment = c.commitment.clone();
            edit(&mut commitment);
            let why = commitment.validate().unwrap_err();
            assert!(why.contains(message), "edit {k}: {why}");
            let err = verify_chain(&commitment, &c.io, &c.proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Commitment(_)),
                "edit {k}: {err}"
            );
        }
    }

    /// Every segment under the chain's one parameter set.
    #[test]
    fn a_chain_has_one_parameter_set() {
        let c = chain();
        let draft = parts_on(&input(1), PARAMETERS_UNREVIEWED_DRAFT_1);
        let mut commitment = c.commitment.clone();
        commitment.segments[1] = draft[1].commitment.clone();
        let why = commitment.validate().unwrap_err();
        assert!(why.contains("segment 1 has the parameters"), "{why}");
        // The whole chain under the draft set is a chain.
        let draft = chain_of(draft);
        verify_chain(&draft.commitment, &draft.io, &draft.proof).unwrap();
        assert!(ChainCommitment::new(vec![]).is_err());
        assert!(ChainCommitment::new(vec![c.parts[0].commitment.clone()]).is_err());
    }

    #[test]
    fn a_commitment_round_trips_and_refuses_unknown_fields() {
        let c = chain();
        let json = serde_json::to_string(&c.commitment).unwrap();
        let back: ChainCommitment = serde_json::from_str(&json).unwrap();
        assert_eq!(back, c.commitment);
        let extra = json.replacen('{', "{\"extra\": 1, ", 1);
        assert!(serde_json::from_str::<ChainCommitment>(&extra).is_err());
        // A single model's commitment is not a chain's, nor the reverse.
        let single = serde_json::to_string(&c.parts[0].commitment).unwrap();
        assert!(serde_json::from_str::<ChainCommitment>(&single).is_err());
        assert!(serde_json::from_str::<Commitment>(&json).is_err());
    }

    #[test]
    fn a_chain_proof_is_read_only_as_it_is_written() {
        let c = chain();
        let bytes = c.proof.to_bytes();
        assert_eq!(ChainProof::from_bytes(&bytes).unwrap(), c.proof);
        type E = ChainProofDecodeError;
        assert_eq!(ChainProof::from_bytes(&bytes[..4]), Err(E::TooShort));
        let mut other = bytes.clone();
        other[0] = b'X';
        assert_eq!(ChainProof::from_bytes(&other), Err(E::BadMagic));
        // Version 2 is a chain proof's with a wide boundary, which this one
        // does not have; version 3 is none.
        assert_eq!(bytes[4], 1);
        let mut other = bytes.clone();
        other[4] = 2;
        assert_eq!(ChainProof::from_bytes(&other), Err(E::NotCanonical));
        for version in [0, 3] {
            let mut other = bytes.clone();
            other[4] = version;
            assert_eq!(
                ChainProof::from_bytes(&other),
                Err(E::UnsupportedVersion(version))
            );
        }
        let mut other = bytes.clone();
        other.push(0);
        assert_eq!(ChainProof::from_bytes(&other), Err(E::TrailingBytes(1)));
        // Cut anywhere, it is an error and not a panic.
        for len in (0..bytes.len()).step_by(97) {
            assert!(ChainProof::from_bytes(&bytes[..len]).is_err(), "{len}");
        }
        // The number of links, written with padding: 2 as 82 00.
        assert_eq!(bytes[5], 2);
        let padded = [&bytes[..5], &[0x82, 0x00], &bytes[6..]].concat();
        assert_eq!(ChainProof::from_bytes(&padded), Err(E::NotCanonical));
        // A segment's proof is today's proof.bin, and a single model's proof
        // is not a chain's.
        assert!(Proof::from_bytes(&c.proof.proofs[0]).is_ok());
        assert_eq!(
            ChainProof::from_bytes(&c.parts[0].proof.to_bytes()),
            Err(E::BadMagic)
        );
        assert!(Proof::from_bytes(&bytes).is_err());
    }

    /// A segment proof that does not decode is that segment's failure.
    #[test]
    fn a_segment_proof_that_does_not_decode_is_refused() {
        let c = chain();
        let mut proof = c.proof.clone();
        proof.proofs[2].push(0);
        let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
        assert_eq!(
            err,
            ChainVerifyError::Segment {
                index: 2,
                why: "unreadable proof: 1 unexpected bytes after the proof".into()
            }
        );
        let mut proof = c.proof.clone();
        proof.proofs[1] = c.proof.to_bytes();
        let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
        assert!(
            matches!(&err, ChainVerifyError::Segment { index: 1, why } if why.starts_with("unreadable proof")),
            "{err}"
        );
    }

    /// A chain whose middle segment has a wide tensor inside it, between its
    /// two layers: that segment is of spec v1, and so is the chain.
    #[test]
    fn a_chain_with_a_wide_tensor_inside_a_segment_is_of_v1() {
        let mut ops = layers(3);
        ops[1] = ops[1].clone().with_widths(8, 12).unwrap();
        ops[2] = ops[2].clone().with_widths(12, 8).unwrap();
        let c = chain_of(parts_of(ops, &input(1), PARAMETERS_INSECURE_TEST));
        let specs: Vec<&str> = c
            .parts
            .iter()
            .map(|p| p.commitment.quantization.as_str())
            .collect();
        assert_eq!(specs, [QUANTIZATION, QUANTIZATION_V1, QUANTIZATION]);
        assert_eq!(c.commitment.quantization, QUANTIZATION_V1);
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        let mut commitment = c.commitment.clone();
        commitment.quantization = QUANTIZATION.into();
        assert!(commitment.validate().unwrap_err().contains("quantization"));
        assert!(verify_chain(&commitment, &c.io, &c.proof).is_err());
        // A chain of int8 segments alone is of v0.
        assert_eq!(chain().commitment.quantization, QUANTIZATION);
    }

    /// A chain with weights of 12 bits in one segment: that segment is of
    /// spec v2, and so is the chain, whatever its other segments are of.
    #[test]
    fn a_chain_with_wide_weights_in_a_segment_is_of_v2() {
        // Sixteen times the weights and the bias, shifted four bits further:
        // the same layer, in weights of 12 bits.
        let widened = |op: &LinearOp| {
            let weight = op.weight.iter().map(|&w| w * 16).collect();
            LinearOp::new_wide(
                &op.name,
                &op.input,
                &op.output,
                op.n_in,
                op.n_out,
                op.shift + 4,
                crate::model::Weights::wide(weight, 12),
                op.bias.iter().map(|&b| b * 16).collect(),
                op.wiring.clone(),
                op.table.clone(),
            )
            .unwrap()
        };
        let specs = |c: &Chain| -> Vec<String> {
            let parts = c.parts.iter();
            parts.map(|p| p.commitment.quantization.clone()).collect()
        };
        let mut ops = layers(3);
        ops[1] = widened(&ops[1]);
        let c = chain_of(parts_of(ops.clone(), &input(1), PARAMETERS_INSECURE_TEST));
        assert_eq!(
            specs(&c).iter().filter(|s| *s == QUANTIZATION_V2).count(),
            1
        );
        assert!(specs(&c).iter().any(|s| s == QUANTIZATION));
        assert_eq!(c.commitment.quantization, QUANTIZATION_V2);
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        // It computes what the int8 chain computes.
        assert_eq!(c.io, chain().io);
        // And it is of no earlier spec.
        for earlier in [QUANTIZATION, QUANTIZATION_V1] {
            let mut commitment = c.commitment.clone();
            commitment.quantization = earlier.into();
            assert!(commitment.validate().unwrap_err().contains("quantization"));
            assert!(verify_chain(&commitment, &c.io, &c.proof).is_err());
        }
        // With a segment of v1 beside it, the chain is still of v2.
        let last = ops.len() - 1;
        ops[last - 1] = ops[last - 1].clone().with_widths(8, 12).unwrap();
        ops[last] = ops[last].clone().with_widths(12, 8).unwrap();
        let c = chain_of(parts_of(ops, &input(1), PARAMETERS_INSECURE_TEST));
        assert!(specs(&c).iter().any(|s| s == QUANTIZATION_V1));
        assert_eq!(c.commitment.quantization, QUANTIZATION_V2);
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
    }

    /// The five layers with wide boundaries: `t1`, after the first segment,
    /// of 12 bits, and `t3`, after the second, of 16.
    fn wide_layers(seed: u64) -> Vec<LinearOp> {
        let mut ops = layers(seed);
        ops[0] = ops[0].clone().with_widths(8, 12).unwrap();
        ops[1] = ops[1].clone().with_widths(12, 8).unwrap();
        ops[2] = ops[2].clone().with_widths(8, 16).unwrap();
        ops[3] = ops[3].clone().with_widths(16, 8).unwrap();
        ops
    }

    fn wide_chain_on(x: &[i32]) -> Chain {
        chain_of(parts_of(wide_layers(3), x, PARAMETERS_INSECURE_TEST))
    }

    /// Whether a value of the boundary is past int8.
    fn past_int8(values: &[i32]) -> bool {
        values.iter().any(|v| !(-128..128).contains(v))
    }

    /// A chain whose boundaries are wide states what the whole model
    /// computes. Its commitment gives each boundary's width, and its proof
    /// holds them as 16-bit values, which makes it of version 2.
    #[test]
    fn a_chain_with_wide_boundaries_states_what_the_whole_model_computes() {
        let c = wide_chain_on(&input(1));
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        let whole = Model::new(wide_layers(3)).unwrap();
        let x = input(1).iter().map(|&v| v as i64).collect();
        let witness = ModelWitness::honest_from_input(&whole, x, 0, &[]);
        assert_eq!(witness.public_io(), c.io);
        let widths: Vec<[u32; 2]> = c
            .commitment
            .segments
            .iter()
            .map(|s| [s.public_input.bits, s.public_output.bits])
            .collect();
        assert_eq!(widths, [[8, 12], [12, 16], [16, 8]]);
        // Every segment is of v1: the middle one's tables are wide, and the
        // first and the last are only at their ends.
        for part in &c.parts {
            assert_eq!(part.commitment.quantization, QUANTIZATION_V1);
        }
        assert_eq!(c.commitment.quantization, QUANTIZATION_V1);
        assert!(c.proof.links.iter().all(Link::is_wide));
        // The boundaries hold values an int8 would not.
        assert!(past_int8(&c.parts[0].io.output));
        assert!(past_int8(&c.parts[1].io.output));
        let bytes = c.proof.to_bytes();
        assert_eq!(bytes[4], CHAIN_PROOF_FORMAT_VERSION);
        assert_eq!(ChainProof::from_bytes(&bytes).unwrap(), c.proof);
        let json = serde_json::to_string(&c.commitment).unwrap();
        assert_eq!(
            serde_json::from_str::<ChainCommitment>(&json).unwrap(),
            c.commitment
        );
        assert!(json.contains("\"bits\":12") && json.contains("\"bits\":16"));
        // Each boundary changed is refused, as an int8 one is.
        for index in 0..2 {
            let mut proof = c.proof.clone();
            wide_boundary(&mut proof, index)[3] ^= 1;
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Segment { index: i, .. } if i == index),
                "{err}"
            );
        }
    }

    /// A version-1 proof with a wide boundary, and a version-2 proof
    /// without, are not written the one way.
    #[test]
    fn a_chain_proofs_version_is_that_of_its_boundaries() {
        type E = ChainProofDecodeError;
        let mut bytes = wide_chain_on(&input(1)).proof.to_bytes();
        bytes[4] = 1;
        assert_eq!(ChainProof::from_bytes(&bytes), Err(E::NotCanonical));
        bytes[4] = 3;
        assert_eq!(
            ChainProof::from_bytes(&bytes),
            Err(E::UnsupportedVersion(3))
        );
    }

    /// The first input, after `start`, on which the first segment's output
    /// fits in int8 although the boundary is 12 bits wide.
    fn narrow_wide_boundary() -> Chain {
        for seed in 2..4000 {
            let x: Vec<i32> = (0..12).map(|i| (i * 13 + seed * 7) % 21 - 10).collect();
            let model = Model::new(vec![wide_layers(3)[0].clone()]).unwrap();
            let witness = ModelWitness::honest_from_input(
                &model,
                x.iter().map(|&v| v as i64).collect(),
                0,
                &[],
            );
            if !past_int8(&witness.public_io().output) {
                return wide_chain_on(&x);
            }
        }
        panic!("no input keeps the first boundary inside int8");
    }

    /// A wide boundary is given as 16-bit values, and an int8 boundary as
    /// int8 values, even where the values would fit the other. Where they
    /// do not, int8 values for a wide boundary are other values.
    #[test]
    fn a_boundary_given_in_the_other_form_is_refused() {
        let wrong = |c: &Chain, proof: &ChainProof, index: usize| {
            let err = verify_chain(&c.commitment, &c.io, proof).unwrap_err();
            assert!(
                matches!(&err, ChainVerifyError::Shape(why)
                    if why.contains(&format!("boundary after segment {index}"))
                        && why.contains("is given in")),
                "{err}"
            );
        };
        // A wide boundary given as int8: its values cut to 8 bits, and
        // values that fit.
        let c = wide_chain_on(&input(1));
        let (values, _) = c.proof.links[0].values();
        assert!(past_int8(&values));
        let mut proof = c.proof.clone();
        proof.links[0] = Link::Public(values.iter().map(|&v| v as i8).collect());
        wrong(&c, &proof, 0);
        let c = narrow_wide_boundary();
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        let (values, _) = c.proof.links[0].values();
        let mut proof = c.proof.clone();
        proof.links[0] = Link::Public(values.iter().map(|&v| v as i8).collect());
        wrong(&c, &proof, 0);
        // An int8 boundary given as 16-bit values.
        let c = chain();
        let mut proof = c.proof.clone();
        let (values, _) = proof.links[1].values();
        proof.links[1] = Link::Wide(values.iter().map(|&v| v as i16).collect());
        wrong(&c, &proof, 1);
    }

    /// A value past a boundary's width: 2^11 on the boundary of 12 bits,
    /// and the 16-bit values past int8 on an int8 boundary.
    #[test]
    fn a_boundary_value_past_its_width_is_refused() {
        let c = wide_chain_on(&input(1));
        for value in [2048, -2049, i16::MAX, i16::MIN] {
            let mut proof = c.proof.clone();
            wide_boundary(&mut proof, 0)[2] = value;
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(&err, ChainVerifyError::Shape(why) if why.contains("past its 12 bits")),
                "{value}: {err}"
            );
        }
        // At the edges of the width it is a value, and the segments refuse
        // it as another.
        for value in [2047, -2048] {
            let mut proof = c.proof.clone();
            wide_boundary(&mut proof, 0)[2] = value;
            let err = verify_chain(&c.commitment, &c.io, &proof).unwrap_err();
            assert!(
                matches!(err, ChainVerifyError::Segment { index: 0, .. }),
                "{value}: {err}"
            );
        }
        // Each segment by itself refuses the value past the width, the one
        // that wrote it and the one that reads it.
        let mut changed = c.parts[0].io.output.clone();
        changed[2] = 2048;
        let as_output = PublicIo {
            input: c.parts[0].io.input.clone(),
            output: changed.clone(),
            length: None,
        };
        let as_input = PublicIo {
            input: changed,
            output: c.parts[1].io.output.clone(),
            length: None,
        };
        for (part, io) in [(&c.parts[0], as_output), (&c.parts[1], as_input)] {
            assert!(matches!(
                verify(&part.commitment, &io, part.proof.clone()),
                Err(crate::verify::VerifyError::PublicValueRange)
            ));
        }
    }

    /// The segment after a wide boundary, proved on an input past the
    /// boundary's width: the proof is of a true computation, on a value its
    /// tensor cannot hold, and nothing in it says so. The verifier's check
    /// of the input's range is what refuses it.
    #[test]
    fn a_segment_proved_on_an_input_past_its_width_is_refused() {
        let c = wide_chain_on(&input(1));
        let mut x = c.parts[1].io.input.clone();
        for value in [2048, -2049, 5000] {
            x[2] = value;
            let forged = part(wide_layers(3)[1..3].to_vec(), &x, PARAMETERS_INSECURE_TEST);
            assert_eq!(forged.commitment, c.parts[1].commitment);
            assert!(
                matches!(
                    verify(&forged.commitment, &forged.io, forged.proof.clone()),
                    Err(crate::verify::VerifyError::PublicValueRange)
                ),
                "{value}"
            );
            let mut proof = c.proof.clone();
            proof.proofs[1] = forged.proof.to_bytes();
            assert!(verify_chain(&c.commitment, &c.io, &proof).is_err());
        }
    }

    /// The commitment gives each boundary's width, the writer's and the
    /// reader's the same.
    #[test]
    fn a_chain_whose_widths_do_not_fit_is_refused() {
        let c = wide_chain_on(&input(1));
        type Edit = fn(&mut ChainCommitment);
        let edits: [Edit; 4] = [
            |c| c.segments[1].public_input.bits = 8,
            |c| c.segments[0].public_output.bits = 13,
            |c| c.segments[2].public_input.bits = 12,
            |c| {
                c.segments[1].public_output.bits = 8;
                c.segments[2].public_input.bits = 8;
            },
        ];
        for (k, edit) in edits.iter().enumerate() {
            let mut commitment = c.commitment.clone();
            edit(&mut commitment);
            assert!(commitment.validate().is_err(), "edit {k}");
            assert!(
                matches!(
                    verify_chain(&commitment, &c.io, &c.proof),
                    Err(ChainVerifyError::Commitment(_))
                ),
                "edit {k}"
            );
        }
        let mut commitment = c.commitment.clone();
        commitment.segments[1].public_input.bits = 8;
        assert!(commitment.validate().unwrap_err().contains("of 12 bits"));
        // The chain's ends are the model's, int8 whatever the segments say.
        for (end, bits) in [(0, 12), (2, 16), (0, 9), (2, 9)] {
            let mut commitment = c.commitment.clone();
            let segment = &mut commitment.segments[end];
            match end {
                0 => segment.public_input.bits = bits,
                _ => segment.public_output.bits = bits,
            }
            segment.validate().unwrap();
            let why = commitment.validate().unwrap_err();
            assert!(why.contains("only a boundary may be wide"), "{why}");
            assert!(ChainCommitment::new(commitment.segments).is_err());
        }
    }

    /// A segment's commitment with another width for its wide input or
    /// output, which its values fit: the proof was made for the width it
    /// had, which the transcript binds.
    #[test]
    fn a_segments_public_widths_are_bound_to_its_proof() {
        let c = wide_chain_on(&input(1));
        type Edit = fn(&mut Commitment);
        let edits: [Edit; 4] = [
            |c| c.public_output.bits = 13,
            |c| c.public_output.bits = 16,
            |c| c.public_input.bits = 13,
            |c| c.public_input.bits = 16,
        ];
        for (k, edit) in edits.iter().enumerate() {
            // The first segment's output, then the second one's input.
            let part = &c.parts[k / 2];
            verify(&part.commitment, &part.io, part.proof.clone()).unwrap();
            let mut commitment = part.commitment.clone();
            edit(&mut commitment);
            commitment.validate().unwrap();
            assert!(
                verify(&commitment, &part.io, part.proof.clone()).is_err(),
                "edit {k}"
            );
        }
    }

    // ---- padded chains ---------------------------------------------------------

    use crate::model::{ConvShape, DotOp, EmbeddingOp, Op, SoftmaxOp};

    const VOCAB: usize = 50;
    const PAD: usize = 0;
    const TEXT: usize = 6;

    /// A padded model of text as three segments: the embedding of four
    /// channels with its padding token and a 1 x 1 convolution; attention over
    /// the text, a padded softmax with a window, which is a part of the text
    /// given its length; and a convolution after it.
    fn padded_segments(seed: u64) -> [Vec<Op>; 3] {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i64
        };
        let mut int8s =
            |n: usize| -> Vec<i8> { (0..n).map(|_| (next() % 256 - 128) as i8).collect() };
        let shape = ConvShape {
            c_in: 4,
            h: 1,
            w: TEXT,
            c_out: 4,
            kernel: [1, 1],
            stride: [1, 1],
            padding: [0, 0],
        };
        let conv = |name: &str, input: &str, output: &str, weights: Vec<i8>| -> Op {
            LinearOp::conv(
                name,
                input,
                output,
                shape,
                7,
                weights,
                vec![0; 4],
                identity_table(),
            )
            .unwrap()
            .into()
        };
        let rows = int8s(VOCAB * 4);
        let embedding = EmbeddingOp::new("embed", "ids", "e", [VOCAB, 4], TEXT, rows)
            .unwrap()
            .with_pad(PAD)
            .unwrap();
        let h = conv("h", "e", "h", int8s(16));
        let q = conv("q", "h", "qs", int8s(16));
        let k = conv("k", "h", "ks", int8s(16));
        let v = conv("v", "h", "vs", int8s(16));
        let dot = DotOp::new(
            "dot",
            "qs",
            "ks",
            "s",
            4,
            2,
            [TEXT, TEXT],
            6,
            identity_table(),
        )
        .unwrap();
        let window: Vec<u8> = (0..TEXT * TEXT)
            .map(|at| ((at / TEXT).abs_diff(at % TEXT) <= 2) as u8)
            .collect();
        let weights: Vec<u8> = (0..256).map(|d| (255 - d).max(1) as u8).collect();
        let softmax = SoftmaxOp::new(
            "softmax",
            ["s", "vs"],
            "y",
            4,
            2,
            [TEXT, TEXT],
            weights,
            identity_table(),
        )
        .unwrap()
        .with_mask(window)
        .unwrap()
        .with_padding()
        .unwrap();
        let out = conv("out", "y", "z", int8s(16));
        [
            vec![embedding.into(), h],
            vec![q, k, v, dot.into(), softmax.into()],
            vec![out],
        ]
    }

    fn padded_text(seed: i64, length: usize) -> Vec<i64> {
        (0..TEXT as i64)
            .map(|p| match p < length as i64 {
                true => 1 + (p * 7 + seed * 13) % (VOCAB as i64 - 1),
                false => PAD as i64,
            })
            .collect()
    }

    /// The three segments proved on `ids`, the middle one for a text of
    /// `claimed` tokens; and the whole model's witness.
    fn padded_parts(ids: &[i64], claimed: usize) -> (Vec<Part>, ModelWitness) {
        let [first, middle, last] = padded_segments(3);
        let whole = Model::new([first.clone(), middle.clone(), last.clone()].concat()).unwrap();
        let whole_witness = ModelWitness::honest_ids(&whole, ids);
        let mut parts = Vec::new();
        let mut x = ids.to_vec();
        for model in [
            Model::new(first).unwrap(),
            Model::part_of_text(middle, INT8_BITS).unwrap(),
            Model::new(last).unwrap(),
        ] {
            let length = model.text_tokens().map(|_| claimed);
            let witness = ModelWitness::honest_from_text(&model, x.clone(), 0, &[], length);
            let io = witness.public_io();
            let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
            let traces = build_traces(&model, &witness).unwrap();
            let proof = prove(&model, commitment.config, &io, &traces).unwrap();
            x = witness.layers.last().unwrap().y.clone();
            parts.push(Part {
                model,
                commitment,
                io,
                proof,
            });
        }
        (parts, whole_witness)
    }

    #[test]
    fn honest_padded_chains_verify_and_give_the_whole_model() {
        for length in [1, 3, TEXT] {
            let ids = padded_text(length as i64, length);
            let (parts, whole) = padded_parts(&ids, length);
            assert_eq!(parts[1].commitment.public_input.tokens, Some(TEXT));
            assert_eq!(parts[1].io.length, Some(length));
            assert_eq!(parts[0].commitment.public_input.pad, Some(PAD));
            assert_eq!(parts[2].commitment.public_input.tokens, None);
            let c = chain_of(parts);
            let want: Vec<i32> = whole
                .layers
                .last()
                .unwrap()
                .y
                .iter()
                .map(|&v| v as i32)
                .collect();
            assert_eq!(c.io.output, want, "{length}");
            verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        }
    }

    #[test]
    fn a_segment_proved_for_another_length_is_rejected() {
        // The middle segment is proved for a text of 4, on the boundary of a
        // text of 2: the chain gives it the length its ids say.
        let ids = padded_text(2, 2);
        let (parts, _) = padded_parts(&ids, 4);
        let c = chain_of(parts);
        let result = verify_chain(&c.commitment, &c.io, &c.proof);
        assert!(
            matches!(result, Err(ChainVerifyError::Segment { index: 1, .. })),
            "{result:?}"
        );
        // Alone, it verifies for the length it was proved for, and not for
        // the chain's, nor with none.
        let part = &c.parts[1];
        assert!(verify(&part.commitment, &part.io, part.proof.clone()).is_ok());
        for length in [Some(2), None, Some(0), Some(TEXT + 1)] {
            let io = PublicIo {
                length,
                ..part.io.clone()
            };
            assert!(
                verify(&part.commitment, &io, part.proof.clone()).is_err(),
                "{length:?}"
            );
        }
        // A segment not given a length is not to be given one.
        let first = &c.parts[0];
        let io = PublicIo {
            length: Some(2),
            ..first.io.clone()
        };
        assert!(verify(&first.commitment, &io, first.proof.clone()).is_err());
    }

    #[test]
    fn a_padded_chain_refuses_ids_that_are_not_a_text() {
        let ids = padded_text(5, 3);
        let (parts, _) = padded_parts(&ids, 3);
        let mut c = chain_of(parts);
        c.io.input[4] = 9;
        let result = verify_chain(&c.commitment, &c.io, &c.proof);
        assert!(
            matches!(result, Err(ChainVerifyError::Shape(_))),
            "{result:?}"
        );
    }

    #[test]
    fn a_chain_gives_a_length_only_to_segments_of_its_padded_text() {
        let ids = padded_text(1, 3);
        let (parts, _) = padded_parts(&ids, 3);
        let c = chain_of(parts);
        assert!(c.commitment.validate().is_ok());
        let mut other = c.commitment.clone();
        other.segments[1].public_input.tokens = Some(TEXT + 1);
        assert!(other.validate().is_err(), "another number of positions");
        let mut other = c.commitment.clone();
        other.segments[0].public_input.pad = None;
        assert!(
            other.validate().is_err(),
            "a first segment with no padding token"
        );
        let mut other = c.commitment.clone();
        other.segments[2].public_input.tokens = Some(TEXT);
        assert!(
            other.validate().is_err(),
            "a segment with no padded softmax given the length"
        );
    }

    // ---- a chain whose model ends in an argmax -------------------------------

    use crate::model::{ArgmaxOp, Weights};

    fn part_of_ops(ops: Vec<Op>, input: &[i32]) -> Part {
        let model = Model::new(ops).unwrap();
        let commitment = setup(&model, PARAMETERS_INSECURE_TEST).unwrap();
        let x = input.iter().map(|&v| v as i64).collect();
        let witness = ModelWitness::honest_from_input(&model, x, 0, &[]);
        let io = witness.public_io();
        let traces = build_traces(&model, &witness).unwrap();
        let proof = prove(&model, commitment.config, &io, &traces).unwrap();
        Part {
            model,
            commitment,
            io,
            proof,
        }
    }

    /// An argmax among four, of the five values of `t5`, as a segment of
    /// its own. Outputs 1 and 2 are alike.
    fn argmax_part(input: &[i32]) -> Part {
        let weight: Vec<i8> = vec![
            3, -7, 20, 1, -4, 9, 9, -30, 5, 2, 9, 9, -30, 5, 2, -8, 14, 6, -1, 0,
        ];
        let argmax = ArgmaxOp::new(
            "pick",
            "t5",
            "ids",
            [5, 1, 1],
            4,
            Weights::from(weight),
            vec![10, -3, -3, 0],
            8,
        )
        .unwrap();
        part_of_ops(vec![Op::from(argmax)], input)
    }

    fn argmax_chain() -> Chain {
        let mut parts = parts_on(&input(1), PARAMETERS_INSECURE_TEST);
        let last = argmax_part(&parts[2].io.output);
        parts.push(last);
        chain_of(parts)
    }

    #[test]
    fn a_chain_may_end_in_an_argmax() {
        let c = argmax_chain();
        let output = c.commitment.public_output();
        assert_eq!(
            (output.name.as_str(), output.len, output.vocab),
            ("ids", 1, Some(4))
        );
        // The last segment has no activation table: it is an argmax alone.
        assert!(!c.parts[3]
            .commitment
            .tables
            .iter()
            .any(|table| matches!(table, crate::air::TableSpec::Activation { .. })));
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        // Another id, and one that is none of the four.
        for id in [(c.io.output[0] + 1) % 4, 4, -1] {
            let mut io = c.io.clone();
            io.output[0] = id;
            let refused = verify_chain(&c.commitment, &io, &c.proof).unwrap_err();
            assert!(
                matches!(refused, ChainVerifyError::Segment { index: 3, .. }),
                "{id}: {refused:?}"
            );
        }
        // The boundary before it is a tensor, and is bound as any other is.
        let mut proof = c.proof.clone();
        boundary(&mut proof, 2)[0] ^= 1;
        assert!(verify_chain(&c.commitment, &c.io, &proof).is_err());
    }

    #[test]
    fn only_a_chains_last_segment_ends_in_an_argmax() {
        // A segment that reads four token ids' worth of vocabulary, named as
        // the argmax's output is: the two would join as any boundary does,
        // were ids a tensor.
        let c = argmax_chain();
        let embedding =
            EmbeddingOp::new("embed", "ids", "e", [4, 3], 1, (0..12).collect()).unwrap();
        let conv = LinearOp::conv(
            "after",
            "e",
            "out",
            ConvShape {
                c_in: 3,
                h: 1,
                w: 1,
                c_out: 2,
                kernel: [1, 1],
                stride: [1, 1],
                padding: [0, 0],
            },
            3,
            vec![1, -2, 3, 4, 5, -6],
            vec![0, 7],
            relu_table(),
        )
        .unwrap();
        let after = part_of_ops(vec![Op::from(embedding), Op::from(conv)], &c.io.output);
        let reads = &after.commitment.public_input;
        let writes = c.commitment.public_output();
        assert_eq!(reads, writes);
        let mut segments: Vec<Commitment> = c.parts.iter().map(|p| p.commitment.clone()).collect();
        segments.push(after.commitment.clone());
        let refused = ChainCommitment::new(segments).unwrap_err();
        assert!(
            refused.contains("segment 3 ends in an argmax, and only a chain's last segment may"),
            "{refused}"
        );
    }
}
