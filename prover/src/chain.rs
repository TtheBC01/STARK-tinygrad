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
use crate::model::{PublicIo, FIELD, QUANTIZATION, QUANTIZATION_V1};
use crate::verify::{verify, Proof};

/// The `schema_version` of a chain's `commitment.json`. A single model's is 1.
pub const CHAIN_SCHEMA_VERSION: u32 = 2;

/// What an accepted chain proof states: the committed chain of segments, on
/// the public input, produces the public output.
pub const CHAIN_STATEMENT: &str = "inference-chain";

/// The most segments a chain may have.
pub const MAX_SEGMENTS: usize = 4096;

/// The first bytes of a chain's `proof.bin`.
pub const CHAIN_PROOF_MAGIC: [u8; 4] = *b"STGC";
/// Bumped whenever the bytes after the header change meaning.
pub const CHAIN_PROOF_FORMAT_VERSION: u8 = 1;
const CHAIN_PROOF_HEADER_LEN: usize = CHAIN_PROOF_MAGIC.len() + 1;
/// The largest chain proof the decoder will look at.
pub const MAX_CHAIN_PROOF_BYTES: usize = 1 << 32;

/// The quantization spec of a chain: v1 where a segment is of v1, and v0
/// where every segment is.
fn chain_quantization(segments: &[Commitment]) -> &'static str {
    match segments.iter().any(|s| s.quantization == QUANTIZATION_V1) {
        true => QUANTIZATION_V1,
        false => QUANTIZATION,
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
            let (output, input) = (&pair[0].public_output, &pair[1].public_input);
            if output != input {
                return Err(format!(
                    "segment {index} writes {:?} of {} elements, and segment {} reads {:?} of {}",
                    output.name,
                    output.len,
                    index + 1,
                    input.name,
                    input.len
                ));
            }
        }
        if self.public_input().name == self.public_output().name {
            return Err("the chain's input and output must have different names".into());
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
    /// The boundary tensor's elements, read by the verifier.
    Public(Vec<i8>),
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
    /// The contents of a chain's `proof.bin`: the marker, a version byte,
    /// then the postcard encoding of the links and the proofs.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = CHAIN_PROOF_MAGIC.to_vec();
        bytes.push(CHAIN_PROOF_FORMAT_VERSION);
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
        if version != CHAIN_PROOF_FORMAT_VERSION {
            return Err(ChainProofDecodeError::UnsupportedVersion(version));
        }
        let (proof, rest) =
            postcard::take_from_bytes::<ChainProof>(&bytes[CHAIN_PROOF_HEADER_LEN..])
                .map_err(|e| ChainProofDecodeError::Malformed(e.to_string()))?;
        if !rest.is_empty() {
            return Err(ChainProofDecodeError::TrailingBytes(rest.len()));
        }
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
    let boundaries: Vec<&Vec<i8>> = proof
        .links
        .iter()
        .map(|link| match link {
            Link::Public(values) => values,
        })
        .collect();
    for (index, values) in boundaries.iter().enumerate() {
        let tensor = &segments[index].public_output;
        if values.len() != tensor.len {
            return Err(ChainVerifyError::Shape(format!(
                "the boundary after segment {index}, {:?}, has {} elements, not {}",
                tensor.name,
                values.len(),
                tensor.len
            )));
        }
    }
    for (index, (segment, bytes)) in segments.iter().zip(&proof.proofs).enumerate() {
        // The chain's input, which may be token ids, or the int8 boundary
        // before the segment.
        let input = if index == 0 {
            io.input.clone()
        } else {
            boundaries[index - 1].iter().map(|&v| v as i32).collect()
        };
        let output = if index == n - 1 {
            &io.output
        } else {
            boundaries[index]
        };
        let fail = |why: String| ChainVerifyError::Segment { index, why };
        let segment_proof =
            Proof::from_bytes(bytes).map_err(|e| fail(format!("unreadable proof: {e}")))?;
        let segment_io = PublicIo {
            input,
            output: output.clone(),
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

    fn part(ops: Vec<LinearOp>, input: &[i8], parameters: &str) -> Part {
        let model = Model::new(ops).unwrap();
        let commitment = setup(&model, parameters).unwrap();
        let witness = ModelWitness::honest(&model, input);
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
    fn parts_on(x: &[i8], parameters: &str) -> Vec<Part> {
        parts_of(layers(3), x, parameters)
    }

    /// The same for any five layers.
    fn parts_of(mut ops: Vec<LinearOp>, x: &[i8], parameters: &str) -> Vec<Part> {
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

    fn input(seed: i64) -> Vec<i8> {
        (0..12)
            .map(|i| ((i * 37 + seed * 11) % 256 - 128) as i8)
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
        };
        let proof = ChainProof {
            links: parts[..parts.len() - 1]
                .iter()
                .map(|p| Link::Public(p.io.output.clone()))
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
        let Link::Public(values) = &mut proof.links[index];
        values
    }

    #[test]
    fn a_chain_states_what_the_whole_model_computes() {
        let c = chain();
        verify_chain(&c.commitment, &c.io, &c.proof).unwrap();
        // The chain's output is the whole model's.
        let whole = Model::new(layers(3)).unwrap();
        let witness = ModelWitness::honest(&whole, &input(1));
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
                output: changed.clone(),
            };
            let as_input = PublicIo {
                input: changed.iter().map(|&v| v as i32).collect(),
                output: reader.io.output.clone(),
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
        let input: Vec<i8> = c.parts[1].io.input.iter().map(|&v| v as i8).collect();
        let other = part(middle, &input, PARAMETERS_INSECURE_TEST);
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
        *boundary(&mut proof, 1) = other.io.output.clone();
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
        let mut other = bytes.clone();
        other[4] = 2;
        assert_eq!(
            ChainProof::from_bytes(&other),
            Err(E::UnsupportedVersion(2))
        );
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
}
