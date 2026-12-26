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
//! - [`chain`] is a model proved as a chain of segments, and its verification.
//! - `prove` is setup and proving (with the `prover` feature).
//! - `backend` is which of the proof library's backends a proof is made on
//!   (with the `prover` feature).
//! - `kernels` reads, compiles, loads and launches the tinygrad backend's
//!   kernels (with the `tinygrad-backend` feature).
//! - [`orientation`] holds the milestone 0 probes of the Stwo library.

pub mod air;
#[cfg(feature = "prover")]
pub mod backend;
pub mod chain;
pub mod commitment;
#[cfg(feature = "tinygrad-backend")]
pub mod kernels;
pub mod model;
pub mod npy;
pub mod orientation;
#[cfg(feature = "prover")]
pub mod prove;
#[cfg(feature = "tinygrad-backend")]
pub mod symbols;
pub mod util;
pub mod verify;
