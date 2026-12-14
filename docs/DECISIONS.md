# Decisions and deviations

One dated line each. "Owner" is the project owner. Entries marked **needs owner confirmation** were made by the implementer to keep work moving and should be confirmed or reversed.

- 2026-12-13. Prover library is Stwo 2.3.0 from crates.io, not Plonky3. Owner, after the design review. Reasons in DESIGN.md, "Why Stwo".
- 2026-12-13. tinygrad is pinned to the v0.14.0 release commit `6f87158d77f66a36d5f8bbe915170b24e2acabe8`, not a recent master commit. Owner.
- 2026-12-13. Rust toolchain is `nightly-2026-01-15`, the one Stwo's v2.3.0 tag pins. Installed with rustup into the home directory, without a default toolchain and without editing the shell profile. Owner approved the install.
- 2026-12-13. The Python environment is managed by uv 0.13.15, with `uv.lock` committed. Owner chose uv over bootstrapping pip or installing `python3-venv`.
- 2026-12-13. Python is 3.14, the system interpreter. numpy 2.5.5 and pytest 9.2.0 are the newest releases at scaffolding.
- 2026-12-13. The single test command is `uv run pytest`. pytest builds the Rust crate and runs `cargo test`, `cargo fmt --check` and `cargo clippy -D warnings`.
- 2026-12-13. Deviation: the Python project is not built as a wheel (`tool.uv.package = false`). Tests import from `python/` through pytest's `pythonpath`. This avoids adding a build backend before there is anything to package.
- 2026-12-13. `LICENSE` was renamed `LICENSE-APACHE` and `LICENSE-MIT` was added. Its copyright line reads "The stark-tinygrad contributors". **Needs owner confirmation** of the copyright holder.
- 2026-12-13. Deviation, **needs owner confirmation**: Rust dependencies beyond Stwo. `num-traits`, `itertools` and `serde` are already in Stwo's dependency tree and are named directly only because its API is written against their traits. `serde_json` is new and brings in `itoa`, `memchr` and `zmij`. It is needed because Stwo has no byte format for proofs, and DESIGN.md already specifies JSON files.
- 2026-12-13. The format of `proof.bin` is undecided. JSON works and is large. Open until milestone 2.
- 2026-12-13. Milestone 0's exit test is a two-table LogUp proof and a challenge-column spike, replacing the Fibonacci AIR of the first draft. Recorded in DESIGN.md.
- 2026-12-13. The milestone 0 probes stay in the crate, under `prover/src/orientation/`, as regression tests on library assumptions.
- 2026-12-13. Test proof parameters are named `insecure_test_pcs_config` and `insecure_weaker_test_pcs_config`.
- 2026-12-13. Until milestone 2 the `setup`, `prove` and `verify` subcommands exit with status 2, so that "not implemented" cannot be read as accepted (0) or rejected (1).
- 2026-12-13. The verifier takes the preprocessed root, the table heights and the proof parameters from the commitment, and mixes the public input and output into the transcript before any challenge is drawn. Both probes do this; the real verifier must.
- 2026-12-13. Go on the randomized matmul check: Stwo 2.3.0 hosts challenge-dependent witness columns next to LogUp in one component. The fallback pin to a `proving` repository commit is not needed.
