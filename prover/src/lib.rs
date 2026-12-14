//! STARK prover and verifier for quantized tinygrad inference.
//!
//! Verification builds without the `prover` feature. Everything that
//! generates traces or proofs is behind it.

pub mod orientation;
