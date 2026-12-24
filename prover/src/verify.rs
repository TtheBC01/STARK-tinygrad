//! Verification. Builds without the `prover` feature.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};

use num_traits::Zero;
use serde::{Deserialize, Serialize};
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::m31::M31;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::CommitmentSchemeVerifier;
use stwo::core::poly::line::LinePoly;
use stwo::core::proof::StarkProof;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::core::verifier::{verify as stwo_verify, VerificationError};
use stwo_constraint_framework::Relation;

use crate::air::{bus, column_log_sizes, components, Bus, Challenges, TableSpec};
use crate::commitment::{n_ops, Commitment, PublicWidths, STATEMENT};
use crate::model::{bits_range, PublicIo, ARITHMETIZER, INT8_BITS};
use crate::util::{checked_inverse, felt, m31};

/// Number of Merkle roots in a proof: preprocessed, main trace, interaction
/// trace, composition polynomial.
pub const N_COMMITMENTS: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proof {
    /// One claimed LogUp sum per table, in table order.
    pub claimed_sums: Vec<SecureField>,
    pub stark_proof: StarkProof<Blake2sMerkleHasher>,
}

/// The first bytes of a `proof.bin`.
pub const PROOF_MAGIC: [u8; 4] = *b"STGP";
/// Bumped whenever the bytes after the header change meaning, which includes
/// any Stwo upgrade that changes its proof type.
pub const PROOF_FORMAT_VERSION: u8 = 3;
const PROOF_HEADER_LEN: usize = PROOF_MAGIC.len() + 1;
/// The largest `proof.bin` the decoder will look at.
pub const MAX_PROOF_BYTES: usize = 1 << 30;

#[derive(Debug, PartialEq, Eq)]
pub enum ProofDecodeError {
    TooShort,
    TooLarge,
    BadMagic,
    UnsupportedVersion(u8),
    Malformed(String),
    TrailingBytes(usize),
    /// The bytes decode to a proof whose own encoding is other bytes.
    NotCanonical,
}

impl fmt::Display for ProofDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProofDecodeError::TooShort => f.write_str("file is too short to be a proof"),
            ProofDecodeError::TooLarge => f.write_str("file is too large to be a proof"),
            ProofDecodeError::BadMagic => f.write_str("file does not start with the proof marker"),
            ProofDecodeError::UnsupportedVersion(v) => write!(
                f,
                "proof format version {v} is not supported (this build reads {PROOF_FORMAT_VERSION})"
            ),
            ProofDecodeError::Malformed(why) => write!(f, "proof does not decode: {why}"),
            ProofDecodeError::TrailingBytes(n) => write!(f, "{n} unexpected bytes after the proof"),
            ProofDecodeError::NotCanonical => {
                f.write_str("proof is not written the one way its contents are written")
            }
        }
    }
}

impl Proof {
    /// The contents of a `proof.bin`: the marker, a version byte, then the
    /// postcard encoding of the proof.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = PROOF_MAGIC.to_vec();
        bytes.push(PROOF_FORMAT_VERSION);
        bytes.extend(postcard::to_allocvec(self).expect("a proof serializes"));
        bytes
    }

    /// Decodes a `proof.bin`. The bytes come from an untrusted prover: every
    /// failure is an error, and nothing after the proof is tolerated.
    ///
    /// Only the bytes [`Proof::to_bytes`] writes are read. The decoder takes a
    /// number with padding, such as `85 00` for 5, so without that check one
    /// proof would have many files.
    ///
    /// Decoding does not validate the proof's contents. In particular a
    /// decoded field element may be out of range; [`verify`] checks that.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ProofDecodeError> {
        if bytes.len() < PROOF_HEADER_LEN {
            return Err(ProofDecodeError::TooShort);
        }
        if bytes.len() > MAX_PROOF_BYTES {
            return Err(ProofDecodeError::TooLarge);
        }
        if bytes[..PROOF_MAGIC.len()] != PROOF_MAGIC {
            return Err(ProofDecodeError::BadMagic);
        }
        let version = bytes[PROOF_MAGIC.len()];
        if version != PROOF_FORMAT_VERSION {
            return Err(ProofDecodeError::UnsupportedVersion(version));
        }
        let (proof, rest) = postcard::take_from_bytes::<Proof>(&bytes[PROOF_HEADER_LEN..])
            .map_err(|e| ProofDecodeError::Malformed(e.to_string()))?;
        if !rest.is_empty() {
            return Err(ProofDecodeError::TrailingBytes(rest.len()));
        }
        if proof.to_bytes() != bytes {
            return Err(ProofDecodeError::NotCanonical);
        }
        Ok(proof)
    }
}

/// The M31 modulus.
const P: u64 = (1 << 31) - 1;

/// Whether the last FRI layer's polynomial is stored the one way an honest
/// prover stores it.
///
/// Stwo's `LinePoly` holds its coefficients and, redundantly, the log of
/// their count. Deserialization takes both from the proof and nothing checks
/// that they agree; the verifier reads the stored log in some places and the
/// real count in others. In a release build a stored log that is off by a
/// multiple of 64 makes no difference to the verdict, so the same proof has
/// several byte strings. A proof must have one.
fn last_fri_layer_is_canonical(proof: &Proof) -> bool {
    let stored = &proof.stark_proof.fri_proof.last_layer_poly;
    let coeffs: &[SecureField] = stored;
    if !coeffs.len().is_power_of_two() {
        return false;
    }
    let rebuilt = LinePoly::new(coeffs.to_vec());
    match (
        postcard::to_allocvec(stored),
        postcard::to_allocvec(&rebuilt),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Whether every field element in the proof is in canonical form, below `P`.
///
/// Stwo's field type deserializes any 32-bit value, and its arithmetic assumes
/// reduced inputs. A proof carrying `v + P` in place of `v` is a different
/// byte string for the same element, and unreduced inputs make the arithmetic
/// wrap. Neither belongs in a proof, so such a proof is refused outright.
///
/// The walk goes through the proof's serialized form so that it cannot miss a
/// field if Stwo's proof type changes. Every number in a proof is a field
/// element coordinate, a hash byte or a small parameter, all below `P`,
/// except the proof-of-work nonce, which is a full 64-bit value.
fn field_elements_are_canonical(proof: &Proof) -> bool {
    fn walk(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Number(n) => n.as_u64().is_some_and(|v| v < P),
            serde_json::Value::Array(items) => items.iter().all(walk),
            serde_json::Value::Object(fields) => fields
                .iter()
                .all(|(key, v)| key == "proof_of_work" || walk(v)),
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::String(_) => {
                true
            }
        }
    }
    serde_json::to_value(proof).is_ok_and(|value| walk(&value))
}

#[derive(Debug)]
pub enum VerifyError {
    /// The commitment is not one this verifier can interpret.
    Commitment(String),
    /// The proof was made with proof parameters other than the commitment's.
    ConfigMismatch,
    /// The proof does not have the shape the commitment's tables require.
    MalformedProof,
    /// The proof's preprocessed root is not the commitment's.
    RootMismatch,
    /// The public input or output does not have the committed length.
    PublicValueShape,
    /// A public value is outside its range: its tensor's width, int8 unless
    /// the commitment says it is wide, or for a token id below the committed
    /// vocabulary's size, or for an argmax's id below the number it chooses
    /// among.
    PublicValueRange,
    /// A field element in the proof is not in canonical form.
    NonCanonicalFieldElement,
    /// The tables' claimed sums do not add to zero.
    LogupSumNonZero,
    Stark(VerificationError),
    /// The library's verifier panicked. Treated as a rejection.
    Panicked,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyError::Commitment(why) => write!(f, "unusable commitment: {why}"),
            VerifyError::ConfigMismatch => {
                f.write_str("proof parameters differ from the commitment's")
            }
            VerifyError::MalformedProof => f.write_str("proof has the wrong shape"),
            VerifyError::RootMismatch => {
                f.write_str("proof is for different preprocessed columns than the commitment's")
            }
            VerifyError::PublicValueShape => {
                f.write_str("the public input or output has the wrong length")
            }
            VerifyError::PublicValueRange => f.write_str("a public value is outside its range"),
            VerifyError::NonCanonicalFieldElement => {
                f.write_str("proof holds a field element that is not in canonical form")
            }
            VerifyError::LogupSumNonZero => f.write_str("the tables' lookup sums do not cancel"),
            VerifyError::Stark(e) => write!(f, "STARK verification failed: {e}"),
            VerifyError::Panicked => f.write_str("the verifier panicked on this proof"),
        }
    }
}

fn mix_text(channel: &mut Blake2sChannel, text: &str) {
    channel.mix_u64(text.len() as u64);
    let words: Vec<u32> = text
        .as_bytes()
        .chunks(4)
        .map(|chunk| {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(word)
        })
        .collect();
    channel.mix_u32s(&words);
}

fn mix_int8(channel: &mut Blake2sChannel, values: &[i8]) {
    channel.mix_u64(values.len() as u64);
    channel.mix_u32s(&values.iter().map(|&v| v as u8 as u32).collect::<Vec<_>>());
}

/// The values of a wide tensor: the word `wide` and the width, then each
/// value as 16 bits, so that they are never read as int8 values or ids.
fn mix_wide(channel: &mut Blake2sChannel, values: &[i32], bits: u32) {
    mix_text(channel, "wide");
    channel.mix_u64(bits as u64);
    channel.mix_u64(values.len() as u64);
    channel.mix_u32s(&values.iter().map(|&v| v as u16 as u32).collect::<Vec<_>>());
}

/// A public tensor of int8 values or of a wide tensor's. Int8 values are
/// mixed as they were before tensors had widths.
fn mix_values(channel: &mut Blake2sChannel, values: &[i32], bits: u32) {
    match bits {
        INT8_BITS => mix_int8(
            channel,
            &values.iter().map(|&v| v as i8).collect::<Vec<_>>(),
        ),
        _ => mix_wide(channel, values, bits),
    }
}

/// The public input: values as an output's are mixed, or token ids, each
/// whole, after the word `ids` and the vocabulary's size, so that one kind is
/// never read as the other.
fn mix_input(channel: &mut Blake2sChannel, values: &[i32], widths: PublicWidths) {
    match widths.vocab {
        None => mix_values(channel, values, widths.input_bits),
        Some(vocab) => {
            mix_text(channel, "ids");
            channel.mix_u64(vocab as u64);
            // A padded model's padding token, which says the text's length.
            if let Some(pad) = widths.pad {
                mix_text(channel, "pad");
                channel.mix_u64(pad as u64);
            }
            channel.mix_u64(values.len() as u64);
            channel.mix_u32s(&values.iter().map(|&v| v as u32).collect::<Vec<_>>());
        }
    }
}

/// The length of the text a padded model's public input holds: the ids
/// before the first padding token. None for ids that are not a padded text,
/// which the verifier refuses: a padding token first, or another token after
/// one.
pub fn input_length(values: &[i32], pad: usize) -> Option<usize> {
    let ids: Vec<i64> = values.iter().map(|&v| v as i64).collect();
    crate::model::text_length(&ids, pad)
}

/// Whether each public input value is in its range: inside its width, an
/// int8 unless the input is a wide tensor, or for token ids from 0 to one
/// less than the vocabulary's size. Everything after this takes it as given:
/// an id at or past the size would name a row of another channel of an
/// embedding, and a value past its width would break every bound of what
/// reads it.
pub fn input_in_range(values: &[i32], vocab: Option<usize>, bits: u32) -> bool {
    match vocab {
        Some(vocab) => {
            let range = 0..vocab.min(i32::MAX as usize) as i64;
            values.iter().all(|&v| range.contains(&(v as i64)))
        }
        None => in_width(values, bits),
    }
}

/// Whether each value is inside a tensor of `bits` bits.
pub fn in_width(values: &[i32], bits: u32) -> bool {
    let (low, high) = bits_range(bits);
    values.iter().all(|&v| (low..=high).contains(&(v as i64)))
}

/// The public output: a tensor's values, or for a model that ends in an
/// argmax its ids, each whole, after the word `ids` and the number chosen
/// among, as an input of token ids is mixed.
fn mix_output(channel: &mut Blake2sChannel, values: &[i32], widths: PublicWidths) {
    match widths.output_vocab {
        None => mix_values(channel, values, widths.output_bits),
        Some(choices) => {
            mix_text(channel, "ids");
            channel.mix_u64(choices as u64);
            channel.mix_u64(values.len() as u64);
            channel.mix_u32s(&values.iter().map(|&v| v as u32).collect::<Vec<_>>());
        }
    }
}

/// Whether each public output value is in its range: inside its width, or
/// for the ids of an argmax from 0 to one less than the number it chooses
/// among.
pub fn output_in_range(values: &[i32], widths: PublicWidths) -> bool {
    input_in_range(values, widths.output_vocab, widths.output_bits)
}

/// Binds the statement to the transcript before any challenge is drawn: the
/// table list, and the public input and output.
///
/// Without the public values here, a prover could look at the lookup
/// challenges first and then search for an output whose terms balance.
pub fn mix_statement(
    channel: &mut Blake2sChannel,
    quantization: &str,
    tables: &[TableSpec],
    io: &PublicIo,
    widths: PublicWidths,
) {
    mix_text(channel, ARITHMETIZER);
    // The spec the commitment says its model is of. For a model of v0 or v1
    // it is what the tables and the public tensors say, which is what was
    // mixed in before a commitment could be of v2.
    mix_text(channel, quantization);
    mix_text(channel, STATEMENT);
    mix_text(
        channel,
        &serde_json::to_string(tables).expect("a table list serializes"),
    );
    mix_input(channel, &io.input, widths);
    // A part of a padded model's statement gives the text's length.
    if let Some(tokens) = widths.tokens {
        mix_text(channel, "length");
        channel.mix_u64(tokens as u64);
        channel.mix_u64(io.length.unwrap_or(0) as u64);
    }
    mix_output(channel, &io.output, widths);
}

/// The bus id of the model's output tensor: the output of its last operation.
pub const fn output_tensor_id(n_ops: u32) -> u32 {
    bus::tensor(n_ops)
}

/// Whether a table list has a length table, which a padded model's does.
pub fn tables_have_length(tables: &[TableSpec]) -> bool {
    tables.get(1).is_some_and(TableSpec::is_length)
}

/// The LogUp terms the verifier contributes. It produces every public input
/// element once, for the Input table to read, and reads every public output
/// element once. For a padded model with a length table, whose text has
/// `text`'s positions and length, it also produces each position's bit once,
/// for the length table to read: 1 before the length and 0 from it on.
///
/// Returns `None` if a denominator is zero, which happens with negligible
/// probability and is treated as a rejection.
pub fn public_logup_sum(
    relation: &Bus,
    io: &PublicIo,
    n_ops: u32,
    text: Option<(usize, usize)>,
) -> Option<SecureField> {
    let combine = |id: u32, index: usize, value: i64| -> SecureField {
        <Bus as Relation<M31, SecureField>>::combine(
            relation,
            &[m31(id), M31::from(index), felt(value)],
        )
    };
    let mut sum = SecureField::zero();
    for (index, &value) in io.input.iter().enumerate() {
        sum -= checked_inverse(combine(bus::PUBLIC_INPUT, index, value as i64))?;
    }
    for (index, &value) in io.output.iter().enumerate() {
        sum += checked_inverse(combine(output_tensor_id(n_ops), index, value as i64))?;
    }
    if let Some((positions, length)) = text {
        for position in 0..positions {
            sum -= checked_inverse(combine(bus::LENGTH, position, (position < length) as i64))?;
        }
    }
    Some(sum)
}

/// Verifies that `io.output` is the committed model's output on `io.input`.
///
/// Stwo's `verify` checks that some committed columns satisfy the
/// constraints. The checks that turn that into the statement above are made
/// here: the root, the table list and the proof parameters come from the
/// commitment; the public values are bound to the transcript and enter the
/// lookup sum; and the sums must cancel.
///
/// Never panics: Stwo's verifier does on some malformed proofs, and that is
/// reported as [`VerifyError::Panicked`].
pub fn verify(commitment: &Commitment, io: &PublicIo, proof: Proof) -> Result<(), VerifyError> {
    match catch_unwind(AssertUnwindSafe(|| verify_checked(commitment, io, proof))) {
        Ok(result) => result,
        Err(_) => Err(VerifyError::Panicked),
    }
}

fn verify_checked(commitment: &Commitment, io: &PublicIo, proof: Proof) -> Result<(), VerifyError> {
    commitment.validate().map_err(VerifyError::Commitment)?;
    if io.input.len() != commitment.public_input.len
        || io.output.len() != commitment.public_output.len
    {
        return Err(VerifyError::PublicValueShape);
    }
    // The output's range is also proved, by the lookup of what wrote it;
    // the input's is not, and is checked here alone.
    let widths = commitment.widths();
    if !input_in_range(&io.input, widths.vocab, widths.input_bits)
        || !output_in_range(&io.output, widths)
    {
        return Err(VerifyError::PublicValueRange);
    }
    // A padded model's ids are a text then its padding token: the length is
    // where the padding begins, and gives each position's bit. A part of a
    // padded model that does not read the ids is given the length, and no
    // other statement has one.
    let text = match (widths.pad, widths.tokens, io.length) {
        (Some(pad), _, None) => Some((
            io.input.len(),
            input_length(&io.input, pad).ok_or(VerifyError::PublicValueRange)?,
        )),
        (None, Some(tokens), Some(length)) if (1..=tokens).contains(&length) => {
            Some((tokens, length))
        }
        (None, None, None) => None,
        _ => return Err(VerifyError::PublicValueRange),
    };
    let text = text.filter(|_| tables_have_length(&commitment.tables));
    // The proof carries its own parameters; they must be the commitment's.
    if proof.stark_proof.config != commitment.config {
        return Err(VerifyError::ConfigMismatch);
    }
    if proof.stark_proof.commitments.len() != N_COMMITMENTS
        || proof.claimed_sums.len() != commitment.tables.len()
    {
        return Err(VerifyError::MalformedProof);
    }
    if proof.stark_proof.commitments[0] != commitment.preprocessed_root {
        return Err(VerifyError::RootMismatch);
    }
    if !field_elements_are_canonical(&proof) {
        return Err(VerifyError::NonCanonicalFieldElement);
    }
    if !last_fri_layer_is_canonical(&proof) {
        return Err(VerifyError::MalformedProof);
    }

    let tables = &commitment.tables;
    let config = commitment.config;
    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let commitment_scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    let sizes = column_log_sizes(tables);

    // The root comes from the commitment, never from the proof.
    commitment_scheme.commit(commitment.preprocessed_root, &sizes[0], channel);
    mix_statement(channel, &commitment.quantization, tables, io, widths);
    commitment_scheme.commit(proof.stark_proof.commitments[1], &sizes[1], channel);

    let challenges = Challenges::draw(channel);
    let relation = &challenges.relation;
    channel.mix_felts(&proof.claimed_sums);

    // Stwo checks each table's sum. That the sums cancel, together with the
    // verifier's own terms for the public values, is checked here.
    let n_ops = n_ops(tables).map_err(VerifyError::Commitment)? as u32;
    let public_sum =
        public_logup_sum(relation, io, n_ops, text).ok_or(VerifyError::LogupSumNonZero)?;
    let total = proof
        .claimed_sums
        .iter()
        .fold(public_sum, |acc, &sum| acc + sum);
    if total != SecureField::zero() {
        return Err(VerifyError::LogupSumNonZero);
    }

    commitment_scheme.commit(proof.stark_proof.commitments[2], &sizes[2], channel);

    let built = components(tables, &challenges, &proof.claimed_sums);
    let refs: Vec<_> = built.iter().map(|c| c.as_component()).collect();
    stwo_verify(&refs, channel, commitment_scheme, proof.stark_proof).map_err(VerifyError::Stark)
}
