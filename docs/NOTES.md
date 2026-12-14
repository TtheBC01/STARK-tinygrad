# Notes from reading and running the pinned sources

Findings go here as they are made. Each entry says whether it was **run** (a test in this repository exercises it) or only **read** (seen in source, not exercised).

## Pins

| Item | Pin | Where recorded |
| --- | --- | --- |
| Stwo | `stwo` 2.3.0 and `stwo-constraint-framework` 2.3.0 from crates.io | `prover/Cargo.toml`, `prover/Cargo.lock` |
| Rust | `nightly-2026-01-15`, the toolchain Stwo's own v2.3.0 tag pins | `prover/rust-toolchain.toml` |
| tinygrad | v0.14.0, commit `6f87158d77f66a36d5f8bbe915170b24e2acabe8` | `pyproject.toml`, `uv.lock` |
| Python | 3.14 (3.14.4 on the development machine) | `pyproject.toml`, `.python-version` |
| numpy, pytest | 2.5.5, 9.2.0 | `pyproject.toml`, `uv.lock` |

## Running the tests

One command runs everything, including building the Rust crate and running its tests:

```bash
uv run pytest
```

- `uv` manages the Python environment in `.venv`. The system Python has no pip or ensurepip, which is why plain `python -m venv` is not used.
- rustup was installed without editing the shell profile, so `cargo` may not be on `PATH`. `tests/conftest.py` falls back to `~/.cargo/bin/cargo`. To use cargo by hand, run `export PATH="$HOME/.cargo/bin:$PATH"` first.
- The Rust tests alone: `cargo test` inside `prover/`.

## Milestone 0: capability checklist

Every item was exercised against Stwo 2.3.0 as published. The tests are in `prover/src/orientation/`.

| Capability | Result | Evidence |
| --- | --- | --- |
| Several tables of different heights in one proof | **Run, works.** A 16-row and a 64-row table in one proof. | `two_tables::tests::honest_proof_verifies` |
| Preprocessed columns committed separately from the witness | **Run, works.** They form tree 0; columns of both heights share it. | `two_tables::tests::prover_root_matches_setup` |
| LogUp lookups between tables | **Run, works.** | `two_tables::tests::value_not_in_the_input_table_is_caught_by_the_sum_check` |
| A preprocessed column used as a LogUp multiplicity | **Run, works.** No Stwo example does this. | `two_tables` Input table; removing it breaks 17 tests |
| M31 with QM31 for challenges | **Run.** | all proofs |
| Proof serialization to and from bytes | **Run, works through serde.** Stwo has no byte format of its own; see Discrepancies. | `two_tables::tests::proof_round_trips_through_a_file` |
| A verifier usable without the prover | **Run, works.** The library compiles with the `prover` feature off. | `tests/test_prover_crate.py::test_verifier_builds_without_prover_code` |
| Witness columns that depend on a mid-proof challenge | **Run, works**, in the same component and the same interaction tree as LogUp. | `challenge_column::tests::*` |
| Toolchain | **Run.** The prover needs `nightly-2026-01-15`. Whether the verifier-only build compiles on stable was **not tested**: no stable toolchain is installed. | `prover/rust-toolchain.toml` |
| `verify` does not pin the preprocessed root | **Run, confirmed.** A proof for different wiring is accepted when the root is taken from the proof. | `two_tables::tests::proof_for_different_wiring_is_rejected_by_the_root_check` |
| The proof carries its own PCS configuration | **Run, confirmed.** `StarkProof` holds a `PcsConfig`, and Stwo's examples build the verifier from it. A proof made with weaker parameters is accepted unless the caller compares. | `two_tables::tests::proof_with_weaker_parameters_is_rejected_by_the_config_check` |

The go/no-go for the randomized matmul check is **go**: nothing in 2.3.0 blocks it, and the fallback to a `proving` repository commit is not needed.

## Milestone 0: what the probes are

- **`two_tables`** is the wiring design in miniature. An Input table takes each public value from the verifier and re-emits it with a preprocessed read count. A taller Reader table reads one input element per row at a preprocessed index, computes `y = x*x + 1`, and emits the output for the verifier to consume. Tuples are `(tensor id, element index, value)`.
- **`challenge_column`** proves a committed column equals a public vector by random evaluation: after the column is committed, `rho` is drawn, and two extension-field columns in the interaction tree hold `rho^i` and the running sum of `a_i * rho^i`. A LogUp relation sits in the same component. Either mechanism can be switched off so each can be tested alone.

Both are kept as regression tests. If a Stwo upgrade breaks one, an assumption the real tables rely on has changed.

## Facts established about Stwo 2.3.0

All **run** unless marked.

**LogUp**

- Sign convention: an entry with multiplicity `m` adds `m / combine(tuple)` to the component's claimed sum, where `combine(x) = sum_i alpha^i * x_i - z`. Reading is `+1`, producing `n` times is `-n`.
- Each `relation!` type draws its own `(z, alpha)` from the channel when `draw` is called. Several relations mean several sequential draws from the same transcript point.
- `LogupTraceGenerator` and the `finalize_logup*` call in `evaluate` must batch identically. `finalize_logup_in_pairs` with two entries is one extension column; `finalize_logup` with one entry is one extension column.
- Stwo checks each component's LogUp column against that component's claimed sum. It does **not** check that the claimed sums add up. The caller does that, and must include its own terms for public values.
- A `max_constraint_log_degree_bound` of `log_size + 1` admits constraints of degree 3 in the columns, because the bound is on the quotient. A pair of LogUp fractions with a column as multiplicity fits.

**Layout**

- Column order inside a tree is the order components are created with one `TraceLocationAllocator`, and within a component the order `evaluate` asks for columns. Trace generation has to commit in the same order.
- Custom interaction columns are read with `next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0])`. They share tree 2 with LogUp's columns; whichever is requested first comes first.
- Row offsets are in coset order, and the domain is cyclic: on row 0, offset `-1` is the last row. This gives a "final value" check with only an `is_first` selector.
- Stored columns are in bit-reversed circle-domain order. `orientation::common::trace::column` converts from row order; every column goes through it.
- The SIMD backend needs tables of at least 16 rows (`LOG_N_LANES = 4`).
- The preprocessed root depends on the blowup factor, and not on the query count or proof-of-work bits.

**Prover and verifier behaviour**

- `prove` re-checks the constraints at the out-of-domain point and returns `ProvingError::ConstraintsNotSatisfied` if they fail. This is why several negative tests assert on `prove`. It is a sanity check in the prover, not a substitute for the verifier.
- Stwo mixes nothing about the statement into the transcript. The caller must mix the public input and output **before** drawing challenges, or a prover could pick an output after seeing them.
- **Stwo's verifier panics on some malformed proofs.** Removing one decommitment makes `verify` panic in `zip_eq` instead of returning an error (`two_tables::tests::proof_with_a_missing_decommitment_is_never_accepted`). Read, not run: `verify_ex` and `verify_values` also `unwrap` on empty commitment lists. A panic is not an acceptance, but the `verify` subcommand must turn one into exit status 1. This is a requirement on milestone 2.
- `checked_inverse` exists because the field `inverse` panics on zero, and the verifier computes inverses of values the prover influences.

## Checking that the negative tests bite

All 31 Rust tests passed the first time they compiled, which says nothing about whether the negative tests can fail. So each constraint and each verifier check was removed in turn, and the suite rerun, to see that the test meant to depend on it fails.

| Removed | Tests that then fail |
| --- | --- |
| Root comparison in `verify_toy` | the wiring-substitution test |
| Root comparison, and root taken from the proof | both root tests |
| PCS configuration comparison | the weaker-parameters test |
| Cross-table sum check | both sum-check tests |
| Reader's arithmetic constraint | the arithmetic-witness test |
| Preprocessed read count (forced to 1) | 17 tests, including the honest proof |
| Spike: final-sum constraint | the differing-column test |
| Spike: running-sum step constraint | both forged-sum tests |
| Spike: power constraint | the forged-powers test |
| Spike: verifier sum check | the LogUp-alone test |

Two things this turned up:

- One spike test did not isolate the constraint it named: its forgery also broke the final-sum constraint. It was rewritten so that only the power constraint is violated.
- The preprocessed root is protected twice. The explicit comparison gives a clear error, and feeding the commitment's root (not the proof's) into the Merkle verifier independently makes a substituted tree fail. Removing either alone changes no verdict.

The script that did this is not in the repository. It edits source by text pattern, which is too brittle to maintain as it stands.

## Milestone 2: one linear layer

### What was built

- `prover/src/npy.rs`: a small reader for `.npy` arrays and the uncompressed `.npz` archives that hold them. Integers only, element type checked and never converted.
- `prover/src/model.rs`: loads and validates the description and the witness. It holds the second implementation of the accumulator bound, and a check that wiring arrays describe a dense layer.
- `prover/src/air.rs`: the multiply-accumulate and rescale tables and the accumulator relation between them.
- `prover/src/commitment.rs`, `verify.rs`, `prove.rs`, `main.rs`: the commitment, the verifier, setup and proving, and the three subcommands.
- `python/stark_tinygrad/bridge.py`: writes the files and calls the binary.
- `tests/test_linear_proof.py`: 44 end-to-end tests. The crate has 80 tests of its own.

Milestone 2 itself added no dependency. Afterwards the owner chose `.npz` archives over one `.npy` file per array, which added the `zip` crate with compression switched off, and postcard for the proof file, which added the `postcard` crate.

### The proof file's size

Measured on proofs from this milestone, with the insecure test parameters:

| Layer | `proof.json` | `proof.bin` (postcard) | Ratio |
| --- | --- | --- | --- |
| 7 × 5 | 17,168 bytes | 5,104 bytes | 3.4 |
| 784 × 16 | 55,476 bytes | 15,640 bytes | 3.5 |
| 2000 × 32 | 66,578 bytes | 18,679 bytes | 3.6 |

- Merkle hashes are most of a proof: 13,600 of the 15,640 bytes for the middle layer.
- Before choosing, the binary sizes were estimated by counting the JSON's contents; the estimates were 4% to 6% above what postcard produced.
- These proofs use three FRI queries. Real parameters will make every proof much larger; how the ratio moves was not measured.

### Field elements out of range

- **Read:** Stwo's `M31` derives `Deserialize`, so a proof can decode with a 32-bit value at or above the modulus. Its arithmetic assumes reduced values.
- **Run:** with this project's canonical-form check switched off, five such proofs were tried (an aliased sampled value, queried value, claimed sum and FRI witness, and the value `P` itself). Stwo rejected all five, each for an incidental reason: the altered bytes change the transcript or a hash.
- That covers altering an honest proof. It does not cover a prover that builds a proof from scratch around unreduced values, which was not attempted. `verify` therefore refuses any proof with an out-of-range element before Stwo sees it.
- The check walks the proof's serialized form, so it cannot miss a field if Stwo's proof type changes. It exempts the proof-of-work nonce, which is a 64-bit integer.

### Results

- **Run:** layers from 1×1 to 784×16 prove and verify, including tables that exactly fill their power-of-two height and tables that are mostly padding.
- **Run:** a witness whose accumulator and quotient came from tinygrad, on `NV` and on `PYTHON`, proves and verifies. Its arrays equal the numpy reference's, element for element.
- **Run:** a 4000-wide layer of −128 weights on an all −128 input, with accumulators above 2^28, proves and verifies.
- **Run:** the Rust and Python accumulator bounds give the same `q_bits` on random layers and on the hand-worked example.
- **Run:** one altered accumulator, quotient or remainder makes the prover unable to produce a proof. One altered input value produces a proof the verifier rejects, because the two tables then disagree.
- **Run:** a proof for a description with an altered weight, bias, shift or wiring order is rejected against the original commitment.

### Things learned

- **The release build must unwind on panic.** `verify` turns a panic in Stwo into a rejection with `catch_unwind`. With `panic = "abort"` that would be a crash, so `Cargo.toml` now pins `panic = "unwind"` for the release profile. The end-to-end test removes a decommitment from a real proof and checks the exit status is 1.
- **Stwo's `prove` refuses an unsatisfied witness**, so "one altered hint" is tested as "the prover cannot prove it". Tests that need the verifier to do the rejecting use a witness where every table is self-consistent and only the link between tables is wrong.
- **A prover should not repair its witness.** The rescale table's accumulator, quotient and remainder are copied from the witness files as given. If the prover recomputed them, a wrong hint from Python would be silently fixed and the test would pass for the wrong reason.
- **Negative field elements.** `util::felt` maps a signed integer to the field with `rem_euclid`. Stwo's own `From<i32>` does the same; the helper exists for `i64` inputs.

### Checking that the tests bite

Twenty-one changes, one at a time, each caught by at least one test:

- Tables: the accumulate constraint removed; the accumulator never restarting; the bias dropped; every row emitting its accumulator; the output index left out of the relation's tuple; the rescale equation removed; the rounding offset dropped; padding rows taking part in the relation.
- Verifier: the sum check removed; the root taken from the proof; the parameters taken from the proof; panics not caught; the commitment not validated.
- Model: the dense-wiring check removed; the bound's limit raised to 31; |x| taken as 127; the bias ignored.
- Files and command line: the element-type check removed; `verify` running without its flag; `prove` skipping the commitment check; `setup` not enforcing the bound.

## Milestone 3: a full statement about a dense layer

### What was built

- Five tables on one LogUp relation: Input, Multiply-accumulate, Rescale (with saturate and the activation lookup), Activation and Range.
- The verifier takes the public input and output, adds its own lookup terms for them, and binds them to the transcript.
- `verify <commitment.json> <io.npz> <proof.bin>` with no flags. It runs from a directory holding only those three files.
- The crate has 110 tests; `tests/test_dense_proof.py` has 81.

### Results

- **Run:** a linear layer plus ReLU proves and verifies, as do layers with tanh, random and identity tables, from 1×1 to 784×16, with shifts chosen to give the remainder a top limb of 1 bit, a full byte, and 1 bit of a second limb.
- **Run:** a witness computed by tinygrad on `NV` and on `PYTHON` proves and verifies.
- **Run:** any single altered witness value is not accepted: the input, the output, the saturated value, the accumulator, and each of the six hints, at three positions each.
- **Run:** an altered activation output is rejected even when the prover claims it as the public output too.
- **Run:** one altered element of the public input or output is rejected, whether it is altered after proving or before.
- **Run:** a proof for an altered weight, bias, shift, wiring order or activation table entry is rejected against the original commitment.
- **Run:** the three false claims that milestone 2 accepted are rejected.

### Things learned

- **Two checks in the proposed saturate gadget were redundant.** Removing "both bits cannot be set" and the range lookup of the saturated value failed no test. Working out why showed each is implied: both bits set forces d = −257, and the activation table only has int8 inputs. Both were removed.
- **Two essential constraints had no test.** Removing "b_lo is a bit" or "b_hi is a bit" also failed no test, but for the opposite reason: the tests were too weak. The forgery that needs them uses a selector that is a field element, not 0 or 1, chosen so the distance is small and the saturated value lands on a wrong int8. It exists only when the quotient is wide (about 23 bits here) and has to be searched for. `a_selector_that_is_not_a_bit_is_refused` now does that.
- **The index in each bus tuple needed reordering tests.** A wrong value was always caught without the index, because read counts are exact. What the index stops is the same values in another order: the model run on a permuted input, or its output claimed in another order. Four tests now cover the four indices.
- **The shift is no longer under the root.** It moved to the table list. The altered-shift test first expected a root mismatch and failed; the proof was still rejected, through the table list. The test now says so.
- **serde does not apply `deny_unknown_fields` to a unit variant** of an internally tagged enum. `{"kind":"range","extra":1}` was accepted until the variant was written `Range {}`.
- **Stwo's `ProvingError` has a single variant**, `ConstraintsNotSatisfied`.

### Checking that the tests bite

Twenty-seven changes, each made in the constraints and, where a lookup was involved, in the trace generator too, so that honest proofs still verified:

- Constraints: the accumulate step, the rescale equation, each selector being a bit, and the definitions of the saturated value and the distance.
- Lookups: the limbs of the remainder, the quotient and the distance; the scaled top-limb lookup; the output left out of the activation tuple.
- Indices: left out of the tuple for the public input, the input tensor, the accumulators and the output tensor.
- Verifier: the sum check; the root, and the parameters, taken from the proof; panics not caught; the commitment not validated; public lengths not checked; the canonical-form check.
- Commitment and model: the rescale parameters not bounded; the wiring check; the bound's limit; the table length.
- Command line: `prove` skipping the commitment check.

All are caught. The first pass missed four; two became removals and two became the forgery test, as described above.

### Cost, for orientation only

For the standard test layer (7 inputs, 9 outputs, shift 7), the rescale table has 10 witness columns and 11 bus entries per row, which is 6 extension-field interaction columns. The multiply table has 2 witness columns and 2 bus entries. Nothing has been measured for speed.

## Discrepancies with DESIGN.md

- **`proof.bin` is not "the library's serialized proof".** Stwo provides serde derives and no format. A serde format crate is needed. `serde_json` is used for the round-trip test and will be needed for `model.json` and `commitment.json` anyway. See DECISIONS.md; the choice for `proof.bin` is open.
- **The verifier has one more duty than DESIGN.md listed:** binding the statement to the transcript before challenges are drawn. Added to the design's table.
- **A verdict must survive a verifier panic.** Not in the design. Added as a milestone 2 requirement.
- **The saturate gadget lost a constraint and a lookup**, and the shift left the preprocessed columns. Both are described under milestone 3 above, and DESIGN.md now matches.
- **A second preprocessed tree is possible on a fork.** zk-inference-prover commits selectors and wiring in a "shape tree" the verifier rebuilds itself, separate from the weights tree it compares with a published manifest. That is the two-root scheme DESIGN.md dropped. It runs on a modified Stwo, and vanilla 2.3.0 treats tree 0 specially, so the single-root decision stands, but the idea has a working precedent.

## Notes on zk-inference-prover

Read from its `main` branch on Dec 13, 2026: `docs/statement.md` and `prover/src/gadgets/freivalds/mod.rs`. Nothing was run.

**How it states what is proved**

- A proof covers one segment: one transformer layer over one block of token positions, or the head over one block. A sequence is a grid of segments, and a separate step checks that adjacent segments' boundary commitments match.
- The statement document is a table of **edges**, each marked bound, unbound or absent, with a paragraph per edge saying what a dishonest prover could do if it were unbound. Every way of switching an edge off is a flag named `--unsound-...`, and a run that used one is recorded as a control, never as a result.
- Worth copying: write this project's statement the same way, as a list of edges with the attack each one prevents, and print which were bound with every proof.

**How its Freivalds gadget is built**

- It is two-sided: random `rv` over output index and random `s` over token index, each as powers of one challenge. The check is `r^T Y s = (r^T W)(X s)`, reduced to scalars.
- Rows run over (input channel, token chunk). Each row holds several preprocessed weights and several committed activation bytes, which is how the committed cost per weight gets far below one cell.
- Three kinds of extension-field running column, all read with `next_extension_interaction_mask(INTERACTION_TRACE_IDX, [-1, 0])`:
  - `v = sum_t s^t * X[k, t]`, shared by every matmul with the same input.
  - `u = sum_i rv^i * W[i, k]`, one per matmul.
  - `acc = sum_k u * v`, one per matmul, compared with a claim on an `end` row.
- Preprocessed selectors (`nofirst`, `last`, `notzero`, `end`) gate the recurrences.
- The claim it compares against is the *same* random evaluation taken over the accumulator cells that the rescale component commits. Nothing is committed twice, and no per-element lookup links the matmul to the rescale.
- The mechanism is exactly what `challenge_column` exercises here. Its `eval.claim(...)` call is an addition in its fork; on vanilla 2.3.0 a constant in the eval struct does the same job.

**A design input for milestones 3 and 5**

It wires tensors between components by comparing random-evaluation claims, not by per-element LogUp. Where a consumer reads a whole tensor in a fixed order, one running-sum column per side and one equality replace a lookup per element and its multiplicity. DESIGN.md wires everything with LogUp, which is more general (it handles the arbitrary index maps of convolution padding). Decide at milestone 3 whether dense layers should use claims instead.

## Milestone 1: tinygrad integer semantics at the pin

All **run** against tinygrad v0.14.0 (commit `6f87158d`), on the `NV` backend and on the `PYTHON` emulator. `tests/test_tinygrad_semantics.py` holds the ones `quant.py` depends on.

| Behaviour | Result at the pin |
| --- | --- |
| int8 × int8 | Stays int8 and wraps: 100 × 100 gave 16 |
| `dot` of two int8 vectors | Computed in int8: gave −8 where the true value was 32504 |
| `.sum()` of an int8 tensor | Widens to int32, but only after any multiply has already wrapped |
| int8 tensor + Python constant 256 | The constant wraps to 0; the tensor is unchanged |
| `>>` on signed int32 | Allowed, arithmetic, floors. Checked down to −2^29 |
| `//` on int32 | Floors |
| `.div(rounding_mode="trunc")` | Truncates toward zero |
| `Tensor.idiv` | Does not exist |
| `clip(-128, 127)` then cast to int8 | Exact |
| Cast of an out-of-range int32 to int8 | Wraps (200 becomes −56). Always clip first |
| `table[x + 128]` with int8 `x` | Wrong values, no error |
| `table[x.cast(int32) + 128]` | Correct |
| int32 matmul after casting both operands | Exact at the int8 extremes |
| `.realize()` then a later `.numpy()` | The buffer stays readable |

Every rule DESIGN.md took from reading master holds at the pin. Nothing had to change.

### Backends on the development machine

- **Working:** `NV` (tinygrad's own NVIDIA driver interface, and the default) and `PYTHON`.
- **`CPU` does not work:** it shells out to `clang`, which is not installed. `DEV=CPU:LLVM` also needs clang. `CC=gcc` fails too; the backend passes clang-style flags such as `--target`, and the exact cause was not looked into. Installing clang would add a third backend to every differential test; that needs `sudo` and is the owner's call.
- `CUDA` and `CL` fail to initialise. `nvidia-smi` reports a driver and library version mismatch, which is probably why; `NV` is unaffected because it does not use those libraries.
- Tests discover working backends at collection time (`tests/conftest.py`). Set `STARK_TINYGRAD_DEVICES=NV,PYTHON` to choose explicitly; a named backend that does not work is then an error.
- tinygrad caches compiled kernels under `~/.cache/tinygrad`.

### What milestone 1 built

- `python/stark_tinygrad/quant.py`: the numpy reference (functions ending `_ref`, int64 inside, normative), the tinygrad implementation (int32 inside), the accumulator bound, activation table builders, and the prover hints for rescale and saturate.
- `tests/test_quant.py` compares three implementations: a scalar oracle in plain Python integers that is the spec written out literally, the numpy reference, and tinygrad on each backend.
- The exit test is `test_mlp_matches_reference_at_every_intermediate`: a 784-128-64-10 MLP with ReLU and tanh tables, compared at the accumulator, the rescaled value, the saturated value and the output of every layer. The test asserts its data saturates in both directions and hits a negative exact half, so those branches are known to be exercised.
- `test_linear_matches_reference_at_the_bound` runs a 20,000-wide layer of ±128 weights with the largest bias the bound allows, on worst-case inputs, so accumulators above 2^27 are compared.

### Checking that the tests bite

As at milestone 0, all tests passed first time, so `quant.py` was broken on purpose, one rule at a time, and the suite rerun. All 25 changes were caught:

- tinygrad side: multiplying in int8, dropping the bias, dropping the rounding offset, truncating division, rounding half away from zero, a clip bound off by one, no clip, an int8 table index, an off-by-one table index, adding in int8, skipping the activation.
- Reference side: truncating division, no rounding offset, a wrong clip bound, no table offset, dropping the bias. These are caught by the scalar oracle, not by tinygrad agreeing with a wrong reference.
- Bound: |x| taken as 127, bias ignored, limit 31, q width one bit short, floor in place of ceiling.
- Hints, the table rounding rule, and the int8 type check.

The script is not in the repository, for the same reason as before.

### Where the reference made the prose precise

DESIGN.md says the reference is normative. Writing it forced four choices the prose had left open. None changes a rule that was already stated; the prose now matches.

- Tables are indexed `T[x + 128]`.
- A table built from a real function rounds half up: `floor(v + 0.5)`, the same rule as the rescale.
- `B_q` is the bit length of `Q` plus one.
- The bound is checked when a layer's parameters are constructed, not only at export. A layer that fails cannot be run.

## Not verified

- Whether the verifier-only build compiles on stable Rust.
- tinygrad's `CPU` backend, and any GPU backend other than `NV`.
- The exporter's index-tensor technique and tinygrad's private pooling helper. Those are milestone 4.
- Proof sizes and prover times. The probe tables are too small to mean anything.
- Any security level. The test parameters are named `insecure_test_pcs_config` and give about 13 bits by Stwo's own conjectured accounting.
