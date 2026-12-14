# Decisions and deviations

One dated line each. "Owner" is the project owner. Entries marked **needs owner confirmation** were made by the implementer to keep work moving and should be confirmed or reversed. Entries marked **confirmed** were first made that way and have since been confirmed.

- 2026-12-13. Prover library is Stwo 2.3.0 from crates.io, not Plonky3. Owner, after the design review. Reasons in DESIGN.md, "Why Stwo".
- 2026-12-13. tinygrad is pinned to the v0.14.0 release commit `6f87158d77f66a36d5f8bbe915170b24e2acabe8`, not a recent master commit. Owner.
- 2026-12-13. Rust toolchain is `nightly-2026-01-15`, the one Stwo's v2.3.0 tag pins. Installed with rustup into the home directory, without a default toolchain and without editing the shell profile. Owner approved the install.
- 2026-12-13. The Python environment is managed by uv 0.13.15, with `uv.lock` committed. Owner chose uv over bootstrapping pip or installing `python3-venv`.
- 2026-12-13. Python is 3.14, the system interpreter. numpy 2.5.5 and pytest 9.2.0 are the newest releases at scaffolding.
- 2026-12-13. The single test command is `uv run pytest`. pytest builds the Rust crate and runs `cargo test`, `cargo fmt --check` and `cargo clippy -D warnings`.
- 2026-12-13. Deviation: the Python project is not built as a wheel (`tool.uv.package = false`). Tests import from `python/` through pytest's `pythonpath`. This avoids adding a build backend before there is anything to package.
- 2026-12-13. `LICENSE` was renamed `LICENSE-APACHE` and `LICENSE-MIT` was added. Its copyright line reads "The stark-tinygrad contributors". **Confirmed** by the owner, 2026-12-13.
- 2026-12-13. Deviation, **confirmed** by the owner, 2026-12-13: Rust dependencies beyond Stwo. `num-traits`, `itertools` and `serde` are already in Stwo's dependency tree and are named directly only because its API is written against their traits. `serde_json` is new and brings in `itoa`, `memchr` and `zmij`. It is needed because Stwo has no byte format for proofs, and DESIGN.md already specifies JSON files.
- 2026-12-13. The format of `proof.bin` is undecided. JSON works and is large. Open until milestone 2.
- 2026-12-13. Milestone 0's exit test is a two-table LogUp proof and a challenge-column spike, replacing the Fibonacci AIR of the first draft. Recorded in DESIGN.md.
- 2026-12-13. The milestone 0 probes stay in the crate, under `prover/src/orientation/`, as regression tests on library assumptions.
- 2026-12-13. Test proof parameters are named `insecure_test_pcs_config` and `insecure_weaker_test_pcs_config`.
- 2026-12-13. Until milestone 2 the `setup`, `prove` and `verify` subcommands exit with status 2, so that "not implemented" cannot be read as accepted (0) or rejected (1).
- 2026-12-13. The verifier takes the preprocessed root, the table heights and the proof parameters from the commitment, and mixes the public input and output into the transcript before any challenge is drawn. Both probes do this; the real verifier must.
- 2026-12-13. Milestone 1: the tinygrad implementation computes in int32 and rescales with `>>`. The numpy reference computes in int64 and rescales with `floor_divide`, so the two do not share a mistake.
- 2026-12-13. Milestone 1: every function refuses an input of the wrong type instead of casting it.
- 2026-12-13. Milestone 1: the accumulator bound is enforced in `LinearParams.__post_init__`, so it holds for every layer that exists, not only for exported ones.
- 2026-12-13. Milestone 1, **confirmed** by the owner, 2026-12-13: four points the spec's prose left open were fixed by the reference. Tables are indexed `T[x + 128]`; tables built from a real function round half up; `B_q` is the bit length of `Q` plus one; hints are as defined in `rescale_hints_ref` and `saturate_hints_ref`. These are clarifications, not changes to a stated rule, but the working rules require asking before the spec changes.
- 2026-12-13. Milestone 1: elementwise add and the prover hints are implemented in the reference now, ahead of the milestones that use them, because the spec defines them and milestone 2 needs the hints.
- 2026-12-13. Milestone 1: differential tests run on every tinygrad backend that works on the machine, found at collection time. On the development machine that is `NV` and `PYTHON`.
- 2026-12-13. Milestone 2: the accumulator relation between the multiply-accumulate and rescale tables is built now, ahead of milestone 3, because the rescale table means nothing without it.
- 2026-12-13. Milestone 2: the rescale shift lives in preprocessed columns (2^s and 2^(s−1)), not in a verifier parameter. The commitment carries only table heights.
- 2026-12-13. Milestone 2: a proof is marked `partial-m2`, and `verify` refuses to run without `--unsound-partial-statement`. Both go away when milestone 3 binds the public input and output.
- 2026-12-13. Milestone 2: each edge the proof leaves unbound has a `known_gap_m2_...` test asserting a false claim is accepted. Milestone 3 must invert them.
- 2026-12-13. Milestone 2, deviation: arrays are one `.npy` file each, not `.npz` archives, and the proof is `proof.json`. This avoids adding a zip dependency. Formats may change until milestone 4; the choice is listed as an open question.
- 2026-12-13. Milestone 2: proof parameters are selected by name (`insecure-test` only, so far), never given as numbers.
- 2026-12-13. Milestone 2: `setup` enforces the accumulator bound and the dense-wiring check in Rust, duplicating the Python checks, because anyone recomputing a commitment relies on it.
- 2026-12-13. Milestone 2: `prove` stops if the model files do not match `commitment.json`, unless `--allow-commitment-mismatch` is passed.
- 2026-12-13. Milestone 2: the prover copies `acc`, `q` and `r` from the witness as given and does not recompute them.
- 2026-12-13. Milestone 2: `verify` exits 1 for anything it does not accept, including a panic in the proof library; 2 is only for usage errors. The release profile pins `panic = "unwind"` so this holds.
- 2026-12-13. Milestone 2: the helpers shared with the milestone 0 probes moved to `prover/src/util.rs`.
- 2026-12-13. Go on the randomized matmul check: Stwo 2.3.0 hosts challenge-dependent witness columns next to LogUp in one component. The fallback pin to a `proving` repository commit is not needed.
