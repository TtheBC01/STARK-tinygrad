//! STARK prover and verifier for quantized tinygrad inference.
//!
//! Verification builds without the `prover` feature. Everything that
//! generates traces or proofs is behind it.
//!
//! - [`model`] holds the model description and witness, read from disk and
//!   validated.
//! - [`air`] holds the tables and their constraints.
//! - [`commitment`] is what a verifier holds about a model.
//! - [`verify`] is verification.
//! - `prove` is setup and proving (with the `prover` feature).
//! - [`orientation`] holds the milestone 0 probes of the Stwo library.

pub mod air;
pub mod commitment;
pub mod model;
pub mod npy;
pub mod orientation;
#[cfg(feature = "prover")]
pub mod prove;
pub mod util;
pub mod verify;
