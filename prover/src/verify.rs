//! Verification. Builds without the `prover` feature.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};

use num_traits::Zero;
use serde::{Deserialize, Serialize};
use stwo::core::channel::{Blake2sChannel, Channel};
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::CommitmentSchemeVerifier;
use stwo::core::proof::StarkProof;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::core::verifier::{verify as stwo_verify, VerificationError};

use crate::air::{column_log_sizes, components, AccumulatorRelation, TableSpec};
use crate::commitment::{Commitment, STATEMENT_M2};
use crate::model::{ARITHMETIZER, QUANTIZATION};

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

/// Binds the statement to the transcript before any challenge is drawn. Both
/// sides call this with the same table list.
pub fn mix_statement(channel: &mut Blake2sChannel, tables: &[TableSpec]) {
    mix_text(channel, ARITHMETIZER);
    mix_text(channel, QUANTIZATION);
    mix_text(channel, STATEMENT_M2);
    channel.mix_u64(tables.len() as u64);
    for table in tables {
        channel.mix_u64(table.op as u64);
        channel.mix_u64(table.kind as u64);
        channel.mix_u64(table.log_size as u64);
    }
}

/// Verifies a proof against a model commitment.
///
/// At milestone 2 an accepted proof means only this: for the committed layer
/// there are per-row input values, accumulators, quotients and remainders
/// satisfying the accumulate and rescale equations. It is **not** yet a
/// statement about a public input and output; see
/// [`crate::commitment::UNBOUND_AT_M2`].
///
/// Never panics: Stwo's verifier does on some malformed proofs, and that is
/// reported as [`VerifyError::Panicked`].
pub fn verify(commitment: &Commitment, proof: Proof) -> Result<(), VerifyError> {
    match catch_unwind(AssertUnwindSafe(|| verify_checked(commitment, proof))) {
        Ok(result) => result,
        Err(_) => Err(VerifyError::Panicked),
    }
}

fn verify_checked(commitment: &Commitment, proof: Proof) -> Result<(), VerifyError> {
    commitment.validate().map_err(VerifyError::Commitment)?;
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

    let tables = &commitment.tables;
    let config = commitment.config;
    let channel = &mut Blake2sChannel::default();
    config.mix_into(channel);
    let commitment_scheme = &mut CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
    let sizes = column_log_sizes(tables);

    // The root comes from the commitment, never from the proof.
    commitment_scheme.commit(commitment.preprocessed_root, &sizes[0], channel);
    mix_statement(channel, tables);
    commitment_scheme.commit(proof.stark_proof.commitments[1], &sizes[1], channel);

    let relation = AccumulatorRelation::draw(channel);
    channel.mix_felts(&proof.claimed_sums);

    // Stwo checks each table's sum. That the sums cancel is checked here.
    let total = proof
        .claimed_sums
        .iter()
        .fold(SecureField::zero(), |acc, &sum| acc + sum);
    if total != SecureField::zero() {
        return Err(VerifyError::LogupSumNonZero);
    }

    commitment_scheme.commit(proof.stark_proof.commitments[2], &sizes[2], channel);

    let built = components(tables, &relation, &proof.claimed_sums);
    let refs: Vec<_> = built.iter().map(|c| c.as_component()).collect();
    stwo_verify(&refs, channel, commitment_scheme, proof.stark_proof).map_err(VerifyError::Stark)
}
