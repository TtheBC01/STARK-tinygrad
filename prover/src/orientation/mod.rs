//! Milestone 0: small proofs that exercise the Stwo features the design
//! depends on.
//!
//! None of this is part of the inference prover. It is kept, with its tests,
//! because each test pins down an assumption about the library that the real
//! tables rely on. If a Stwo upgrade breaks one of these, the assumption has
//! changed.
//!
//! * [`two_tables`]: two tables of different heights, preprocessed columns,
//!   a LogUp relation between them with a preprocessed multiplicity, public
//!   values bound by verifier-computed LogUp terms, and the checks Stwo's
//!   `verify` leaves to the caller.
//! * [`challenge_column`]: witness columns that depend on a challenge drawn
//!   after the main trace is committed, in the same component as a LogUp
//!   relation. This is the mechanism the randomized matmul check needs.

pub mod challenge_column;
pub mod common;
pub mod two_tables;
