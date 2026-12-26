# Notes from reading and running the pinned sources

The project was called stark-tinygrad until 2026-12-22, and entries from before then use that name: `stark_tinygrad` is now `tinystark`, and `STARK_TINYGRAD_` begins `TINYSTARK_` ([the plan](RENAME.md)).

Findings go here as they are made. Each entry says whether it was **run** (a test in this repository exercises it) or only **read** (seen in source, not exercised).

## Pins

| Item | Pin | Where recorded |
| --- | --- | --- |
| Stwo | `stwo` 2.3.0 and `stwo-constraint-framework` 2.3.0 from crates.io | `prover/Cargo.toml`, `prover/Cargo.lock` |
| Rust | `nightly-2026-01-15`, the toolchain Stwo's own v2.3.0 tag pins | `rust-toolchain.toml` |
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
| Toolchain | **Run.** The prover needs `nightly-2026-01-15`. Whether the verifier-only build compiles on stable was **not tested**: no stable toolchain is installed. | `rust-toolchain.toml` |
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

## Milestone 4: the exporter, and models of several layers

### What was built

- `trace.py`: the layer functions `linear` and `activation`, and the recorder behind them.
- `export.py`: the model description, wiring from index tensors, the numpy re-evaluation, and the export self-check.
- `run.py`: the forward pass that keeps every intermediate and derives the hints.
- `bridge.py`: `setup`, `prove` and `verify` as functions, on top of the binary.
- Rust: a model is a chain of layers; the table list, trace building, proving and verification all loop over operations.
- `examples/mnist_scale_mlp.py`, and `tests/test_mlp_proof.py` with 60 tests. The crate has 122.

### The exit test

`test_mnist_scale_mlp_is_proved_from_a_script` runs the example: a 784-128-64-10 model, 109,184 multiplies, exported, committed, run with tinygrad, proved and verified with no hand-written file. It then reads the description back from the files the prover used, evaluates it in numpy through the wiring arrays, and requires every value of every layer to equal what tinygrad computed.

One run on the development machine (16 cores), with the insecure test parameters:

| Step | Time |
| --- | --- |
| export, including the self-check and tinygrad's first compile | 1.13 s |
| setup | 0.04 s |
| run | 0.03 s |
| prove | 0.22 s |
| verify | under 0.01 s |

The proof was 27,853 bytes. The largest table has 2^17 rows. These are one run each and include starting the binary and reading files; they say the pipeline is not slow at this size and nothing about production parameters.

### Facts established about tinygrad at the pin

All **run**, on `NV` and `PYTHON`:

- Pushing `arange(n_in)` through `unsqueeze` and `expand` gives the wiring of a dense layer exactly.
- An unfold, multiply and sum computes the same accumulators as the matmul it replaced, bit for bit.
- A realized tensor stays readable after later layers have run, which is all the run mode needs.
- `x + 0` returns a new Tensor object. The recorder relies on that: it recognises tensors by identity, so anything a model does to a tensor between layers is noticed.

### A proof with more than one byte string

- **Found:** with one constraint removed during the checks below, the test that flips one bit of a proof at a time reported an accepted proof. The cause had nothing to do with the removed constraint.
- **Read:** Stwo's `LinePoly`, the last FRI layer's polynomial, stores its coefficients and also the log of their count. Deserialization takes both from the proof. `len()` returns `1 << log_size` with only a debug assertion that it matches.
- **Run:** in a release build, a stored log of 64 where 0 is correct is accepted: the shifts wrap. In a debug build it panics. A stored log of 1, 2 or 63 is rejected in both.
- This is malleability, not a soundness break: the statement proved is the same, and trying to hide extra coefficients behind a small stored log fails an assertion in the fold. `verify` now rejects any proof whose stored size does not match.
- **The test was weaker than it looked.** It flipped one bit per byte, chosen by position, and the last byte's bit happened not to be the one that matters. It now flips all eight bits of every byte, about 74,000 proofs, across threads, in both build modes.
- With three FRI queries a tampered proof can also survive by chance, so that test is about ignored fields, not soundness.

### Other things learned

- **`st.export` and the module `stark_tinygrad.export` share a name.** `from stark_tinygrad import export` gives the function. Code that needs the module imports it by its full name.
- **Dataclasses holding numpy arrays cannot be compared with `==`.** Two test bugs and one would-be bug in `run` came from that; `run` compares layers field by field.
- **The earlier removal-check script mis-reported one result** by parsing test names loosely. It now reads cargo's own `FAILED` lines.

### Checking that the tests bite

Thirty-six changes: 28 in the Rust code, 7 in the Python code, and the last-FRI-layer check. Most of the Rust ones are milestone 3's, adapted to several layers. New at this milestone:

- one activation id shared by every layer's table;
- the index left out of every tensor's tuple at once, which the intermediate-tensor reordering test catches;
- the chain checks in the model: a layer need not read the previous output, widths need not match, names need not be distinct;
- the table list need not be in operation order;
- in Python: the export self-check removed; the wiring not taken from the unfold; a layer may read any tensor; the model may return any tensor; an activation need not follow a linear layer; `run` accepts any model; the layer count need not match on write;
- the last-FRI-layer check removed.

All were caught on the first pass, apart from the bit-flip finding above, which the pass itself turned up.

### Not covered

- Two cross-layer confusions have no isolating test: a rescale table taking another layer's accumulator, and a layer reading another tensor's values. Each would need two layers to exchange values consistently, which the data dependencies between layers make circular. The ids that prevent them are tested only by honest proofs verifying.

## Milestone 5: the randomized matmul check

### What was built

- **A second way to prove a dense layer's products**, in `prover/src/air.rs`. The module comment there states the argument; DESIGN.md has it under "Matrix multiplication: two strategies".
  - *The matmul check table* takes the multiply-accumulate table's place. It has one row per input element, one preprocessed weight column per output, one committed column (the input value) and a running sum in the interaction trace.
  - *The rescale table* gains a running sum over its own accumulators, less the preprocessed biases, and loses its bus read of the accumulator.
  - *The proof* carries one claim per checked layer. Both tables are constrained against it.
- **The choice is made at setup**: `setup --matmul rows|check`, and `st.setup(..., matmul=...)`. It is recorded in the commitment's table list, and `prove` reads it from there. A model may mix the two, layer by layer; the command line applies one choice to every layer.
- **`prover/examples/compare_matmul.rs`** proves the same models both ways and prints cells, columns, times and proof sizes.
- **`examples/mnist_scale_mlp.py`** now proves its inference both ways.

### The exit test

"Same layer proved both ways; measured cells and prover time for each; a false product is rejected."

- **Both ways:** `a_layer_proved_both_ways_is_two_commitments_to_one_statement` in Rust and `test_the_same_layer_is_proved_both_ways` in Python. One layer, one input, one output; each proof is accepted under its own commitment and under no other.
- **Measured:** the table under "Matrix multiplication: two strategies" in DESIGN.md, from `compare_matmul`. `sizes_of_a_layer_proved_each_way` counts the columns and cells of a small layer by hand and compares them with what the tables report.
- **A false product is rejected:** `a_false_product_is_rejected`, `no_choice_of_claim_or_running_sums_rescues_a_false_product` and `errors_that_cancel_in_a_plain_sum_are_refused` in Rust, and `test_false_product_with_everything_after_it_consistent_is_not_accepted` in Python. In each, the rescale row is right for its accumulator, every lookup balances and the false output is claimed as the public output. Only the product is false.

### Results

Run on the development machine, with the insecure test parameters; best of a few runs. Whole proofs, so the rescale, activation and range tables are included.

| Model | Way | Preprocessed cells | Main cells | Interaction cells | Columns | Setup | Prove | Verify | Proof |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 784 → 128 | rows | 921,728 | 265,088 | 533,504 | 72 | 21 ms | 149 ms | 0.7 ms | 23,310 B |
|  | check | 137,600 | 3,968 | 17,920 | 204 | 1.6 ms | 9 ms | 0.8 ms | 15,964 B |
| 1024 → 1024 | rows | 7,346,944 | 2,109,952 | 4,225,024 | 72 | 163 ms | 1,241 ms | 0.9 ms | 29,656 B |
|  | check | 1,059,584 | 13,824 | 43,008 | 1,100 | 9 ms | 36 ms | 5.9 ms | 48,832 B |
| 4096 → 256 | rows | 7,353,856 | 2,104,576 | 4,218,880 | 72 | 129 ms | 1,248 ms | 1.2 ms | 28,974 B |
|  | check | 1,071,104 | 11,520 | 58,368 | 332 | 9 ms | 35 ms | 1.7 ms | 22,257 B |
| 784 → 128 → 64 → 10 | rows | 987,504 | 284,912 | 574,336 | 188 | 19 ms | 155 ms | 0.9 ms | 27,863 B |
|  | check | 148,240 | 5,552 | 23,744 | 402 | 1.7 ms | 12 ms | 1.3 ms | 23,692 B |

The Python example, which goes through files and three runs of the binary, took 0.22 s to prove the MNIST-scale model by rows and 0.02 s with the check, in one run.

- **Prover time** falls by a factor of 13 for the MNIST-scale model and about 35 for a million weights.
- **Committed cells** (main and interaction) fall from about 8 per weight to a few per input element. For 784 → 128 that is 21,888 cells in the whole proof against 798,592.
- **Preprocessed cells** are about one per weight, times the padding of the input count to a power of two (784 inputs pad to 1,024).
- **Proof size and verifier time follow the column count.** They are smaller or equal up to a few hundred outputs and larger beyond: at 1,024 outputs the proof is 65% larger and verification takes six times as long. This is at 13 bits of conjectured security; real parameters open more queries, and every query opens every column, so the gap will widen.

### Things learned

- **The mechanism of the milestone 0 probe carries over to the real prover unchanged.** A running sum in the interaction tree, next to LogUp columns, in two different tables that share a constant from the proof, works on Stwo 2.3.0 as published. Within a table the interaction columns are committed in the order the constraints ask for them: the running sum first, then the LogUp columns.
- **A constraint with a thousand preprocessed columns in it is accepted.** No limit was met at 1,024 outputs. Building a component looks each preprocessed column up by name with a linear search, so setup work there grows with the square of the column count (read in `stwo-constraint-framework`'s `component.rs`, not measured separately).
- **A false product stops the prover; it does not reach the verifier.** By rows a wrong accumulator unbalances the lookup sum, which only the verifier checks, so a proof is produced and then rejected. With the check it violates a constraint, and Stwo's prover refuses to finish. The tests assert which of the two happens.
- **The verifier has nothing to check about a claim.** It is a constant in two tables' constraints. The only new verifier check is that the proof carries the right number of them.
- **The order of a layer's multiply rows stops mattering.** A description with the rows reordered is a different commitment by rows and the same one with the check.
- **`LinearOp::new` always starts a layer as "by rows".** A test helper that rebuilt a layer through it silently proved the wrong way; the root comparison in the test caught it. Anything that rebuilds a layer must carry the choice over.
- **The suite passed the first time again**, so the removal checks below are what show the tests bite.

### Checking that the tests bite

Each constraint, lookup and check was removed in turn and the suite rerun, as at every milestone. A lookup is removed from the constraints and from the trace generator together, so that honest proofs still verify. The list is the milestone 4 list, adapted, with the new ones added: 53 in all, and **all 53 were caught on the first pass**.

The new ones, and a test that fails when each is removed:

| Removed or weakened | Caught by |
| --- | --- |
| The check table's running-sum constraint | `an_altered_running_sum_is_refused`, `no_choice_of_claim_or_running_sums_rescues_a_false_product` |
| The check table's read of the tensor | `a_checked_layer_run_on_a_different_input_is_rejected`, and the multi-layer tests that run later layers on another tensor |
| The challenge, fixed at one so that every output is weighted alike | `errors_that_cancel_in_a_plain_sum_are_refused`, `outputs_swapped_in_the_rescale_table_and_in_the_claim_are_rejected` |
| The rescale table's running-sum step | `an_altered_running_sum_is_refused`, `no_choice_of_claim_or_running_sums_rescues_a_false_product` |
| The rescale table's comparison with the claim | `a_false_product_is_rejected` and five others |
| The verifier's count of matmul claims | `a_tampered_matmul_claim_is_rejected` |
| Commitment: a multiply table paired with a rescale table that waits for a claim, and the reverse | `a_layers_tables_must_agree_on_how_its_products_are_proved` |
| Commitment: the bound on the number of weight columns | the same |
| `prove` taking the way of proving from the commitment | `test_mnist_scale_mlp_is_proved_from_a_script` |
| `setup` honouring `--matmul`; the Python `setup` passing it on and refusing an unknown name | the same, and `test_setup_takes_the_way_products_are_proved` |
| The proof's version byte; the last FRI layer's stored size | `undecodable_proof_bytes_are_errors_not_panics`, `fri_last_layer_with_a_wrong_stored_size_is_refused`, and the bit-flip test |

Two more changes break honest proofs and so are caught by nearly every test: a check table whose rows give nothing back of the claim, and a rescale sum that leaves the bias out.

One thing was removed that **no test notices**, as expected: mixing the matmul claims into the transcript, taken out of the prover and the verifier together. It is not a hole. Each claim is fixed by the interaction commitment through the constraints that mention it. The lines stay because every message from the prover belongs in the transcript.

Two tests were added because of this pass's planning, not its results: `errors_that_cancel_in_a_plain_sum_are_refused`, for the case where the challenge does no work, and the matmul claim in `non_canonical_field_elements_are_refused`.

The bit-flip test now runs on a proof of each kind, so the new proof field is covered by it.

The script is not in the repository, as before.

### Not covered

- **That the challenge is drawn after the main trace is committed.** Drawing it earlier would let a prover choose accumulators to fit it. No negative test can show this short of mounting that attack; it rests on reading `prove` and `verify`.
- **The soundness bound itself**, (n\_out − 1)/|QM31| per layer, is an argument, not something a test measures.
- **Mixing the claims into the transcript.** Both sides do it. Removing it from both changes no verdict, because the interaction commitment already fixes each claim.
- **Wide layers.** Nothing splits the weight columns over several rows.
- **Convolution**, and the two-sided form of the check it needs. That is milestone 6.
- **Any security level, and any cost at real parameters.** As before.

## Milestone 6: convolution, add, and models that are graphs

### What was built

- **Convolution in the quantization module** (`quant.py`): `ConvParams`, a reference written as a loop over output positions, and a tinygrad implementation built on an explicit unfold. The accumulator bound is the dense layer's, over one window.
- **A recorder for graphs** (`trace.py`): `st.conv2d`, `st.add` and `st.flatten` beside `st.linear` and `st.activation`. A tensor may be read more than once.
- **The exporter and run mode for graphs** (`export.py`, `run.py`): operations of three kinds, tensor shapes, a convolution's wiring from index tensors, and an add's values.
- **In the prover:**
  - *The model* is a list of operations, each a dense layer, a convolution or an add, with the tensors each reads.
  - *One matmul check table* proves a dense layer or a convolution. It has a group of rows per column of the weight matrix, a few weights and a few input values to a row. DESIGN.md has the argument under "Matrix multiplication: two strategies".
  - *An add table* reads two tensors and applies the saturate gadget and the activation to their sum.
  - *The table list* names the tensors each table reads, so the graph is part of the commitment.
- **`examples/residual_cnn.py`** proves a CNN with a residual connection from a script.

### The exit test

"A small CNN with a residual connection is proved end to end."

- `test_residual_cnn_is_proved_from_a_script` runs the example: a 1 × 16 × 16 image through a convolution, a residual block (a second convolution whose output is added to the first one's), a strided convolution and a dense layer, about 250,000 multiplies. Nothing is hand-written. The proof is accepted; the numpy re-evaluation from the files on disk matches tinygrad at every value of every operation; a false output is not accepted.
- `a_small_cnn_with_a_residual_connection_proves_and_verifies` is the same shape in Rust, on a 6 × 6 image, with the dense layer proved each way.

### Results

Run on the development machine, with the insecure test parameters; best of a few runs (`cargo run --release --example compare_matmul`).

| Model | Multiplies | Preprocessed cells | Main cells | Interaction cells | Columns | Setup | Prove | Verify | Proof |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN, 1 × 16 × 16 image, 8 channels | 249,856 | 147,792 | 116,656 | 299,456 | 551 | 1.9 ms | 31 ms | 1.4 ms | 31,774 B |
| CNN, 1 × 32 × 32 image, 16 channels | 3,768,320 | 1,114,960 | 903,856 | 2,300,288 | 545 | 11 ms | 153 ms | 1.6 ms | 35,612 B |
| dense 1024 → 1024, check | 1,048,576 | 1,073,920 | 16,896 | 100,352 | 342 | 10 ms | 36 ms | 1.5 ms | 24,415 B |
| dense 1024 → 1024, rows | 1,048,576 | 7,346,944 | 2,109,952 | 4,225,024 | 72 | 170 ms | 1,246 ms | 0.9 ms | 27,560 B |
| MLP 784 → 128 → 64 → 10, check | 109,184 | 148,240 | 5,552 | 23,744 | 402 | 1.9 ms | 12 ms | 1.4 ms | 24,091 B |

- **The larger CNN is 0.85 committed cells and 0.3 preprocessed cells per multiply.** A row per multiply would be 6 and 7.
- **A convolution's cost is its unfold, not its weights.** Each input element is read once for every window it is in, and each read is a committed cell and a lookup. The weights are a small part of the preprocessed columns; the indices and flags of the reads are most of it.
- **The wide dense layer no longer pays.** With the weights split over rows, a 1024 → 1024 layer has 342 columns in place of 1,100, a proof smaller than by rows, and verification in 1.5 ms where it took 5.9.

The Python example, through files and three runs of the binary, took 0.05 s to prove in one run. Its export took 2.2 s, nearly all of it tinygrad compiling kernels for the first time.

### Facts established about tinygrad at the pin

All **run** at v0.14.0, on `NV` and on the `PYTHON` emulator.

- **`conv2d` is a pad, the pooling helper, and a multiply and sum.** Read in `tinygrad/mixin/op.py`. The pooling helper `_pool` is in `tinygrad/mixin/movement.py`; it is private.
- **`t.pad(((0, 0), (ph, ph), (pw, pw)), value=v)` followed by `._pool(kernel, stride)`** gives shape (channels, out height, out width, kernel height, kernel width). Permuted and reshaped it is the convolution's unfold.
- **The same two calls work on an int32 tensor of element indices padded with −1.** The result equals the convolution's wiring written out from its definition with plain loops, for every shape tested, on both backends. `test_convolution_wiring_from_index_tensors_is_the_definition` pins this.
- **tinygrad's own `conv2d` on int32 operands agrees** with the reference. It is compared, not used.
- **`reshape` returns a new object when the shape changes and the same object when it does not.** The recorder tells tensors apart by identity, so `st.flatten` registers whatever it gets back as the tensor it was given.

### Things learned

- **Rust derives the convolution's wiring independently and it matched the first time.** The exporter's array comes from tinygrad's movement operations; setup's comes from five nested loops over the declared shape. Requiring them equal is the strongest check on the exporter that exists so far.
- **One challenge is enough for a two-sided check.** Weighting element (o, p) by a power of z that depends on o · P + p makes the weights of the outputs r = z^P apart, and the rescale table's Horner sum over its rows, in order, produces exactly those weights. No second challenge and no column of powers.
- **Spare slots go first.** A group's rows have room for more weights and values than the layer has, unless the counts divide evenly. Putting the zeros before the real entries means Horner's rule ignores them; putting them after would multiply the sum by a power of the challenge.
- **Padding needs no constraint.** The design had a flag forcing a padding cell to zero. Leaving the cell out of the sum, and out of the lookups, does the same with nothing to enforce. `padding_cannot_be_given_a_value` is the forgery this prevents: accumulators computed as if the padding were 3, with 3 written in every padding cell.
- **A tensor with two readers needs nothing new.** Its producer's read count is the total over its readers, which is a preprocessed number. `two_readers_of_a_tensor_must_read_the_same_tensor` runs one reader on an altered copy.
- **A tensor nothing reads has to be refused.** It would be emitted with a read count of zero and tied to nothing. The recorder, the description and the Rust model each refuse it.
- **The add's selector must be a bit, and one sum shows it.** For 63 + 63 = 126, an upper selector of −26 gives a saturated value of 100 and a distance of 52, which is a byte. Every lookup is satisfied. `an_adds_selector_that_is_not_a_bit_is_refused` is that forgery.
- **Rewriting the prover around a list of tables left the 135 existing tests passing but one**, which expected an old JSON string. Per-table preprocessed columns are now looked up by name, so a column built in the wrong order is an error and not a silent mismatch.

### Checking that the tests bite

Each constraint, lookup and check was removed in turn and the suite rerun. The list was rewritten for this milestone, because the prover was: 83 removals, of the constraints, the lookups, the verifier's checks, the commitment's and the model's validation, the command line, and the Python recorder, exporter, run mode and quantization code.

**78 were caught on the first pass and 5 were not.** None of the five was a hole in a proof; each was a check that nothing tested directly:

| Removed | Why nothing noticed | What was done |
| --- | --- | --- |
| Setup's rule that an add's two tensors have one shape | Every test's tensors differed in element count as well, which another check refuses | Added `test_setup_refuses_an_add_of_tensors_of_different_shapes`: equal counts, different shapes, with a control |
| The recorder's refusal of a tensor it did not produce | A later check refused the same model, with a worse message | The test now requires the recorder's own message |
| The recorder's refusal of an activation after its input was read | The export self-check caught the resulting description, because tinygrad had read the value before the activation and the description said after | The test now requires the recorder's own message |
| The recorder's refusal of a dense layer reading an unflattened tensor | The test's model was wrong: its convolution had the wrong channel count and was refused for that. With that fixed, a lower-level check still refused it | The model was fixed and the test requires the recorder's own message |
| The cast of the input to int32 before a convolution's multiply | Not a real weakening: the weights are int32 already, and tinygrad promotes | The removal was redefined to drop both casts, which is caught |

All 83 are caught now.

The new constraints and checks, and a test that fails when each is removed:

| Removed or weakened | Caught by |
| --- | --- |
| A group's running weights, or its running values | `an_altered_running_column_of_a_group_is_refused`, `no_choice_of_claim_or_running_columns_rescues_a_false_convolution` |
| The flag that leaves a cell that reads nothing out of the sum | `padding_cannot_be_given_a_value`, `cells_that_read_nothing_do_not_count` |
| The check table's running-sum constraint | `a_false_product_in_a_convolution_is_refused` and the dense ones |
| The challenge, fixed at one | `errors_that_cancel_across_positions_are_refused` and the dense ones |
| One bus id for every tensor | `an_add_reads_each_of_its_tensors_where_it_says`, `claiming_an_intermediate_tensor_as_the_output_is_rejected` |
| The element index in a tensor's tuple | `a_convolution_run_on_a_different_input_is_rejected` and four others |
| The saturate gadget's four constraints, now shared | the rescale tests, and `an_add_must_saturate_as_the_spec_says`, `an_adds_selector_that_is_not_a_bit_is_refused`, `a_false_sum_is_rejected` |
| The range lookup of an add's distance | `an_add_must_saturate_as_the_spec_says` |
| Commitment: an operation reading a later tensor; the check table's column bounds; outputs beyond the rescale table | `table_lists_of_a_graph` |
| Model: an unknown tensor, a mismatched element count, a tensor nothing reads | `a_model_is_a_graph_of_operations` |
| Setup's comparison of a convolution's exported wiring with its own | `test_setup_refuses_a_convolution_whose_wiring_is_not_its_own` |
| A convolution asked for by rows | `a_convolution_is_laid_out_in_groups_of_rows` |
| The exporter's wiring reversed; its re-evaluation reading an element for padding; the self-check | the export tests, which fail at the self-check |
| The convolution's pad value, its window order, its bias; the reference's stride | `test_convolution_matches_the_reference`, `test_convolution_agrees_with_tinygrads_own` |
| The run mode's comparison of tensors read, and of stride and padding | `test_run_refuses_a_graph_other_than_the_one_exported` |

Six changes break honest proofs and so are caught by many tests at once: a check table whose rows give nothing back of the claim, one whose every row adds its group's product, one that does not read its tensor, powers that do not separate outputs by position, a rescale sum without the bias, and padding that reads element 0.

The bit-flip test now also runs on a convolution's proof and an add's.

The script is not in the repository, as before.

### Not covered

- **Pooling, batch dimensions, dilation, groups and concatenation.** None is built.
- **An add of one tensor under two shapes**, a flattened tensor and the same tensor unflattened, is refused by the exporter and by setup. The elements would line up; the rule that an add's tensors have one shape is applied to the shapes their layers gave them.
- **An add of tensors at different scales.** The spec has both inputs at one scale.
- **Dense layers proved by rows inside a larger graph** are covered by two fixtures only; the row-per-multiply table is otherwise tested on chains.
- **The layout's two numbers** were not tuned.
- **The `PYTHON` emulator runs the small convolution tests only.** The CNN end-to-end tests run on `NV`.
- **That the challenge is drawn after the main trace is committed**, as at milestone 5.
- **Any security level, and any cost at real parameters.**

## Milestone 7: measure and decide

The report is [`MEASUREMENTS.md`](MEASUREMENTS.md). These notes are what the report leaves out: what was built to make it, how it was checked, and what was learned about the library on the way.

### What was built

- **`prover/examples/measure.rs`.** Builds a model from a spec, proves it and prints one JSON object. The parent process starts one child per measurement so that each has its own peak memory, read from `/proc/self/status` after writing `5` to `/proc/self/clear_refs` to reset the kernel's record. Models: one dense layer, the MNIST-scale MLP, the residual CNN of milestone 6, and a CIFAR-style residual network of any depth and width.
- **`prove_timed`** in `prover/src/prove.rs`: the prover, also reporting the time of its four parts. `prove` calls it and drops the timings, so there is one prover.
- **`constraint_count`** in `prover/src/air.rs`.
- **The parameter set `unreviewed-draft-1`**: 22 bits of proof of work, blowup 4, 116 queries. `PARAMETER_NAMES` lists both sets. The Python bridge has the name as `UNREVIEWED_DRAFT_1_PARAMETERS`. The default everywhere is still `insecure-test`.
- **`tools/soundness_model.py`.** The arithmetic behind that set, in the standard library alone. It prints the bits each round of the protocol gives for each measured proof.
- **`docs/measurements/m7.jsonl`.** 60 measurements in five groups: `sizes`, `threads`, `settings`, `native-cpu` and `native-cpu-and-threaded-lookups-experiment`. The last group is of code that is not in the repository.

No constraint was added or changed, so the arithmetizer identifier and both file formats are as they were at milestone 6. A commitment's `parameters` field has one more value it can take.

### The exit test

"A written decision on AIR versus sum-check, on production proof parameters, on whether to pursue a GPU prover, and on whether the Starknet route is worth starting." Written, in `MEASUREMENTS.md`, with the measurements each rests on. The owner confirmed them on Dec 14, 2026.

The deliverable, "prover time, peak memory and proof size against model size", is the tables in that report and the data file behind them.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test --release` and `cargo test`: 175 library tests and 3 integration tests pass. Five are new.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 505 passed, 7 skipped, all seven "too slow on the emulator". 25 are new: 10 in `tests/test_draft_parameters.py` and 15 in `tests/test_soundness_model.py`.

### Things learned about the library

- **`pow_bits` is checked once, after the FRI commit phase and before the queries.** Stwo 2.3.0 has no proof of work on any other challenge. Its SIMD backend refuses more than 32 bits.
- **Grinding is slow and lumpy here.** The SIMD grinder searches in blocks, so 20 and 22 bits both take about 0.2 s, and 26 bits takes one to several seconds depending on the proof. Built with AVX2 it was about twice as fast in the one case measured.
- **Every opened value is combined with powers of one challenge** (`core/pcs/quotients.rs`, `fri_answers`). That is where the factor of opened values in the batching round comes from.
- **All polynomials are lifted to one domain**, the tallest table's height times the blowup, so FRI runs once at that size whatever the mix of table heights.
- **`FriConfig::new` takes four arguments** at 2.3.0: last-layer log degree bound (0 to 10), log blowup (1 to 16), queries and fold step.
- **The fold step and the last-layer size change the proof by a few percent at most.** The proof is the opened column values.
- **The comment at the top of `core/pcs/mod.rs` says the scheme is not in the unique-decoding regime by design.** The draft parameters are sized as if it were, which is the conservative reading of the query round and says nothing about whether the rest of the model fits.
- **The default release build does not use AVX2.** The library's SIMD types compile to whatever the target allows, and the default target is a generic x86-64.
- **Stwo's own tracing spans would give a finer profile** than the four parts measured here, but reading them needs a subscriber crate, which is a new dependency. `perf` is disabled for unprivileged users on the development machine.

### Things learned about this prover

- **The lookup columns are computed one table after another on one thread.** That is most of the interaction tree's time, and the largest part of a convolutional network's proof on all cores.
- **The preprocessed tree is rebuilt and recommitted by every proof.** Setup does the same work once more to get the root.
- **A table list cannot be sized one table at a time**: a rescale table of a checked layer needs its check table before it. The measurement program sizes each prefix of the list and takes differences.
- **The accumulator bound stops a dense layer at about 65,536 random int8 inputs**, which two of the planned measurement models ended in.
- **64 operations is a low ceiling**: the shape of ResNet-56 needs 85.

### Checking that the tests bite

18 removals or alterations, each expected to fail a test (`mutate_m7.py`, kept outside the repository like its predecessors). All 18 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| The draft set with one query fewer, one bit less proof of work, or blowup 2 | The Rust test that pins its numbers, and the Python test that requires the fewest queries for 100 bits |
| The draft name resolving to the test set's numbers | Rust: the sets must differ |
| `validate` accepting a name with another set's numbers | Rust: the validate edits |
| A near name accepted | Rust and Python: only exact names |
| A part of the prove call not timed | Rust: no part may be zero |
| The unique-decoding radius, the Johnson exponent, the field's size | The cross-check against soundcalc's published report |
| Batching ignoring the number of opened values; proof of work counted in the batching round; folding rounds at the wrong size | The same cross-check |
| `queries_for` rounding down | The fewest-queries test |
| Lookup entries not counted | The test that halving them adds a bit |
| The measurement program claiming a raw run was verified, or reporting a wrong count of opened values | The two tests that run it |

One thing the cross-check does not pin: it compares whole bits, and the out-of-domain round of the published report lands exactly on a whole number at constraint degree 3, so a degree of 2 would pass too. That round is never the weakest here.

### Not covered

- Everything under "Not measured, not verified" in `MEASUREMENTS.md`.
- The measurement program's memory readings on anything but Linux, where they are empty.
- The timings test allows the four parts to be 90% of a call on any one of five attempts. A machine slow enough to fail that five times running would fail it without a bug.

## Milestone 8: use the CPU

The first item of the work milestone 7 proposed. Nothing about what is proved changed: no constraint, no file format, no parameter. Every proof is byte for byte the one milestone 7's prover made.

### What was built

- **`util::threads::in_order`.** Runs independent jobs on threads from the standard library and returns the results in order. No new dependency. The number of threads is the proof library's: `RAYON_NUM_THREADS` when set, the machine's parallelism when not, and one when the crate is built without the `parallel` feature.
- **This project's own column building on threads.** Preprocessed columns, a matmul check table a column at a time and every other table whole; the conversion of every column to the library's layout; each layer's trace columns in `build_traces`; each checked layer's running columns; and each table's lookup columns.
- **`ModelProver`.** A model made ready to prove: its preprocessed columns and their committed tree, built once. `prove(&io, &traces)` proves one input from it, and the tree is lent to the library's commitment scheme for the length of that proof. `setup` and the one-shot `prove` are now built on it.
- **`prove <model dir> <run dir>...`.** The command takes several run directories and prepares the model once for all of them. It used to build the preprocessed tree twice for a single run: once to check the model against `commitment.json`, once to prove.
- **`prover/.cargo/config.toml`**: `-C target-cpu=native`, with the reason and how to build without it.
- **The measurement program** also reports the time to prepare a model, the time of a proof from a prepared model, and a checksum of the proof's bytes.

### The exit test

Proofs unchanged, and measured again on the same models.

- **Unchanged.** Before any change, the measurement program recorded a checksum of 16 proofs: eight models under both parameter sets. After the changes, on the generic build and on the host-CPU build, all 16 checksums are the same. In `docs/measurements/m8.jsonl` every model and parameter set has one checksum across the three groups of measurements, 26 pairs in all.
- **Measured again.** Under the draft parameters, on the development machine:

| Spec | Prove at milestone 7 | Prove now | Faster by | Each further input | Peak memory at milestone 7 | Peak memory now |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 206 ms | 97 ms | 2.1x | 95 ms | 16 MB | 19 MB |
| `dense:1024:1024` | 237 ms | 113 ms | 2.1x | 110 ms | 53 MB | 60 MB |
| `dense:4096:4096` | 852 ms | 357 ms | 2.4x | 273 ms | 684 MB | 779 MB |
| `cnn:16:8` | 232 ms | 107 ms | 2.2x | 105 ms | 26 MB | 30 MB |
| `cnn:32:16` | 382 ms | 171 ms | 2.2x | 161 ms | 134 MB | 166 MB |
| `cnn:64:16` | 843 ms | 391 ms | 2.2x | 359 ms | 528 MB | 632 MB |
| `resnet:1:16:32` | 569 ms | 222 ms | 2.6x | 210 ms | 242 MB | 283 MB |
| `resnet:3:16:32` | 1,117 ms | 390 ms | 2.9x | 357 ms | 584 MB | 643 MB |
| `resnet:5:16:32` | 1,643 ms | 557 ms | 3.0x | 508 ms | 942 MB | 993 MB |
| `resnet:3:32:32` | 1,890 ms | 670 ms | 2.8x | 590 ms | 1,174 MB | 1,279 MB |
| `resnet:3:64:32` | 3,592 ms | 1,246 ms | 2.9x | 1,092 ms | 2,394 MB | 2,613 MB |
| `resnet:3:16:64` | 3,549 ms | 1,211 ms | 2.9x | 1,070 ms | 2,281 MB | 2,484 MB |
| `resnet:3:32:64` | 6,605 ms | 2,495 ms | 2.6x | 2,177 ms | 4,556 MB | 4,961 MB |

"Prove now" prepares the model and proves, as one call does. "Each further input" is a proof from a model already prepared.

- **Peak memory is 5 to 24% higher.** Columns that were built one after another are now built at once. The cause was not looked into further.
- **The two changes are worth about the same.** Threads and one preparation alone, on the generic build, then the host-CPU build on top:

| Spec | Milestone 7 | Threads and one preparation | And built for this CPU |
| --- | --- | --- | --- |
| `dense:4096:4096` | 852 ms | 600 ms | 357 ms |
| `resnet:3:16:32` | 1,117 ms | 721 ms | 390 ms |
| `resnet:3:64:32` | 3,592 ms | 2,211 ms | 1,246 ms |

- **The prover now scales with threads.** With the test parameters, so that proof of work does not blur it:

| Spec | Threads | Milestone 7 | Now | Over one thread, milestone 7 | Over one thread, now |
| --- | --- | --- | --- | --- | --- |
| `resnet:3:16:32` | 1 | 2,815 ms | 1,580 ms | 1.0x | 1.0x |
| `resnet:3:16:32` | 4 | 1,126 ms | 421 ms | 2.5x | 3.8x |
| `resnet:3:16:32` | 8 | 805 ms | 261 ms | 3.5x | 6.1x |
| `resnet:3:16:32` | 16 | 765 ms | 239 ms | 3.7x | 6.6x |
| `dense:4096:4096` | 1 | 1,785 ms | 1,014 ms | 1.0x | 1.0x |
| `dense:4096:4096` | 8 | 596 ms | 256 ms | 3.0x | 4.0x |
| `dense:4096:4096` | 16 | 544 ms | 205 ms | 3.3x | 5.0x |

- **Where the time is now**, for `resnet:3:64:32` under the draft parameters: preparing the model 156 ms, the main trace 93 ms, the interaction trace 342 ms, the library's own part 648 ms. At milestone 7 these were 379, 217, 1,756 and 1,148 ms. The library's part is now the largest.
- **Setup is 2.4 to 4 times faster** for the larger models, since it is the same preparation: 572 ms to 237 ms for `resnet:3:64:32`.
- **Building the trace columns from a witness** fell from 255 ms to 109 ms for the largest model.
- **Verification and proof sizes are as they were**, as they must be.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test --release` and `cargo test`: 186 library tests and 3 integration tests pass. Eleven are new.
- `cargo check --no-default-features --lib`, and the same with only the `prover` feature: both build.
- `uv run pytest`: 520 passed, 7 skipped, all seven "too slow on the emulator". 15 are new: 14 in `tests/test_prove_several_runs.py`, and one that checks the recorded measurements hold one proof for each model and parameter set.

### Things learned about the library

- **The commitment scheme can be lent a tree.** `CommitmentSchemeProver::trees` holds each tree owned or borrowed, and `commit_tree` takes a tree built elsewhere and mixes its root into the transcript. That is what makes one preparation possible without touching the library.
- **A tree is built from coefficients in two public steps**: `PolyOps::interpolate_columns`, then `CommitmentTreeProver::new` with the blowup, the twiddles, whether to keep coefficients, the lifting size and a column pool. `ModelProver::new` takes those steps with the settings the library's own `commit` uses, and the unchanged proofs show it.
- **The library's lookup-column finisher runs on its own thread pool** when called from one of this crate's threads. Nothing went wrong with one inside the other.
- **Proofs do not depend on the instruction set.** The generic and the host-CPU builds gave the same bytes for every proof compared.
- **An environment `RUSTFLAGS` replaces the flags in `.cargo/config.toml`**, which is how a portable binary is built.

### Checking that the tests bite

19 removals or alterations (`mutate_m8.py`, outside the repository). 17 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| Results returned in the order jobs finished; threads never used; a job's panic swallowed | The thread helper's own tests |
| Every value column given the first column's wiring; every weight column the first column's weights; a group's last-row flag never set | Rust: honest proofs no longer verify |
| The preprocessed root not put in the transcript | Rust: a prepared model's proof is not the one `prove` makes |
| The timed prover leaving out the time to prepare | Rust: the four parts must come to 90% of a call |
| Lookup columns committed in another table order | Rust: honest proofs no longer verify |
| `prove` going on after a run that fails; proving only the first run; proving in reverse; not saying which run failed; accepting no run | The Python tests of several runs |
| `prove` not checking the model against the commitment | Python, old and new |
| The bridge passing only the first run, or accepting none | Python |

The two that were not caught at first:

- **The test hook handed a layer's columns under the next layer's number.** No test looked at the number. This is test plumbing and not the prover, and it was so before this milestone. A test now checks that each checked layer's columns arrive once, under its own number.
- **A prepared model putting any known name on its numbers.** Still refused, because the commitment it builds is validated and validation compares the name with the numbers. The first check gives the clearer message and stays; the alteration changes no behaviour.

### Not covered

- Machines other than the development one, and processors without AVX2. The host-CPU build was not run anywhere else.
- A generic build under test. The tests run the host-CPU build; the generic build was built once, measured, and its proofs compared.
- The crate's tests with the `parallel` feature off. That configuration was only checked to build.
- Why peak memory rose.
- The command-line `prove` timed end to end against milestone 7's. The saving there is one whole preparation for a single run, by construction, and was not measured separately.
- Thread counts above 16, and what happens when the proof library's pool and this crate's threads are both large on a machine with many cores.

## Milestone 9: shared tables

The second item of the work milestone 7 proposed. The owner agreed the two format changes before any were made: the table list of `commitment.json`, and `proof.bin` version 3 without matmul claims.

### What was built

- **Tables shared by operations.** A matmul check table for layers of one shape, a rescale table for layers of one shift and quotient width proved one way, an add table for adds, an activation table for each different table of entries. Each operation has a run of consecutive rows; the last operation of a table also has the table's padding. `TableSpec` lists a table's operations in `ops`.
- **Ids in preprocessed columns.** What used to be a constant of a table is a column where the table is shared: the bus ids of the tensor a matmul check row reads (`src`), of the tensor a rescale or add row writes (`tensor`), of an add's two inputs (`a_tensor`, `b_tensor`), of the activation table a row uses (`act`), and by rows of the multiply table an accumulator comes from (`acc_bus`).
- **A layer's two tables linked by the bus.** The relation has six elements where it had three. On a layer's last row the matmul check table emits `(CLAIM, key, s0, s1, s2, s3)`, its running sum as four coordinates, and the rescale table reads the same tuple for its own sum. Both running sums restart on a layer's first row, by preprocessed flags. The proof's `matmul_claims` are gone.
- **A limit on how tall a shared table grows**, and a rule for when to allow twice as much, described in DESIGN.md.
- **The limit of 64 operations raised to 1,024.**
- **Columns named after a table's first operation**, as in `op3/rescale/bias`, so that two tables with the same parameters have different column names.

The quantization spec, the model files, the witness and the public values are as they were. Nothing in the Python package changed but the arithmetizer identifier.

### The exit test

Proofs smaller for deep models without a slower prover, and no way for an operation of a shared table to use what belongs to another.

- Under the draft parameters the proofs of the networks of 31 operations and more are 56 to 65% smaller, verification is 1.8 to 2.6 times as fast, and proving is between 5% faster and 13% slower. The table is in DESIGN.md.
- The shapes of ResNet-56 and ResNet-110, which have 85 and 166 operations and could not be built before, prove in 0.80 s and 1.40 s with proofs of 1.7 MB and 2.8 MB.
- The negative tests for shared tables are listed under "Checking that the tests bite".

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test --release` and `cargo test`: 199 library tests and 3 integration tests pass. Thirteen more than at milestone 8.
- `cargo check --no-default-features --lib`, and with only the `prover` feature: both build.
- `uv run pytest`: 552 passed, 7 skipped, all seven "too slow on the emulator". 32 are new: 31 in `tests/test_shared_tables.py` and one that checks the recorded measurements.
- `examples/residual_cnn.py` and `examples/mnist_scale_mlp.py`: accepted.

### What changed for the existing tests

No negative test was removed. These had to change because the mechanism they test changed, and each is recorded here so the change can be checked.

- **A false product is now rejected by the verifier, not refused by the prover.** With the claim a constant of two tables, a false product broke a constraint. With the two sums meeting on the bus, every constraint holds and the lookup sums do not cancel. Seven tests expected a refusal and now expect the verifier's sum check to fail: the false product in a dense layer and in a convolution, errors that cancel in a plain sum and across positions, an altered value in the check table, cells that read nothing, and padding given a value. The Python test of a false product expects "rejected by verifier" both ways.
- **The tests that forged the claim forge the running sums.** `no_choice_of_claim_or_running_sums_rescues_a_false_product` is `no_forged_running_sum_rescues_a_false_product`, with six forgeries where it had five; the convolution's has seven where it had six. Each still ends with the two sums agreeing and a broken constraint, and each is still a no-op on an honest trace. Two of the convolution's are checked to really make the sums meet.
- **`a_tampered_matmul_claim_is_rejected` is `a_layers_two_sums_must_meet_on_the_bus`.** There is no claim in the proof to tamper with. The test shows the proof of a false product is made and rejected for its sums, that copying the honest proof's claimed sums over it does not help, and that the number of claimed sums is fixed.
- **`claims_of_different_layers_cannot_be_exchanged` is `sums_of_different_layers_cannot_be_exchanged`**, on two layers that share a table.
- **A running sum is no longer free up to a constant.** `an_altered_running_sum_is_refused` ended by showing that the matmul side's sum could be shifted as a whole and still be accepted. Each sum now starts from nothing on a layer's first row, and the shift is refused.
- **Tests that altered tensor numbers in the table list.** Which tensors a matmul check table or an add reads is no longer in the list. `commitment_with_another_wiring_of_the_graph_is_refused` became two tests: a proof for another wiring of the graph is refused for its root, and a commitment that lists other operations in its tables is refused. The table-list test in `commitment.rs` lost its three cases about tensors a check table or an add reads, and has 24 malformed lists where it had 14.
- **The non-canonical field element test** no longer has a matmul claim to alias.
- **Tests that counted tables** count them by a rule of their own, or give bounds.

### Things learned about the library

- **Several steps cost in proportion to the tallest table, not to the cells.** With every layer of a shape in one table, the tallest table of the ResNet-20 shape went from 2^14 to 2^17 rows and the library's part of a proof took 1.6 times as long on one thread, for the same cells. Its quotients are accumulated per sample point at the size of the tallest table, and a table of each height adds sample points. Memory rose for the same reason.
- **The cost is not in the Merkle trees.** The lifted commitment hashes each column at its own height.
- **A relation combines as many values as it is given**, up to its size. An ordinary tuple of three and a sum's tuple of six use the same relation and the same challenges.
- **An extension-field column can be read as its four coordinates** with four base-column masks, which is how a sum is put on the bus.
- **`perf` being unavailable cost time here.** The cause was found by comparing one-thread timings and reading the library.

### Things learned about this design

- **Sharing has to be limited.** With no limit the ResNet-20 shape has 680 columns and an 807 kB proof, and takes 659 ms and 1,072 MB. With a table no taller than twice an operation's own it has 1,019 columns and an 897 kB proof, and takes 394 ms and 718 MB.
- **A shallow model should not be given taller tables.** A network of five operations got a proof 2% smaller and a prover 37% slower with them. The rule takes them only where they leave at most three quarters of the columns.
- **Rescale tables share less than matmul check tables.** A layer's quotient width comes from its weights, so layers of one shape and shift often differ by a bit and do not share. The residual networks have four shapes of matmul check and six or seven rescale settings.
- **The verifier checks less about the graph than it did.** It used to refuse a table list in which a matmul check table or an add read a later tensor. Those numbers are now preprocessed columns, which the verifier takes on trust with the root, as it takes the weights. A multiply table still names its tensor and is still checked.
- **The security arithmetic moved by under a bit.** Fewer opened values and taller tables nearly cancel: the model gives the ResNet-20 shape 98.2 bits where it gave 97.4, and the largest network 95.2 where it gave 94.4.

### Checking that the tests bite

23 removals or alterations (`mutate_m9.py`, outside the repository). Where a constraint and the prover's columns had to stay in step for an honest proof to verify, both were altered together, so that only a test of a false statement could tell. 22 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| A layer's matmul sum does not restart; starts only at the top of the table | Honest proofs of several layers no longer verify |
| A layer's two sums not linked at all | The false-product tests: 14 fail |
| Every layer's sum under one key, in the constraints and the prover alike | One test: two layers that exchange their products |
| A sum on the bus without its last coordinate, likewise | One test: a layer's sum goes on the bus whole |
| A matmul check table reads every layer's values from the first tensor | Honest proofs, and the test of a layer reading another's tensor |
| Every rescale row uses the first activation table; every operation uses it; every operation has its own | Honest proofs; the tests that count activation tables |
| A rescale table by rows reads every accumulator from the first multiply table | Honest proofs by rows |
| An add reads its second tensor from wherever the first add does | The test of an add reading another add's tensors |
| The last operation of a table does not take the padding | Nearly every proof |
| An activation table counts only its first user | Honest proofs |
| A shared table grows without limit; no table is shared; taller tables always or never taken | The tests of the limit and of the rule |
| A rescale table need not prove the products the layer's way; a table lists operations in any order; tables in any order; a rescale table too small | The table-list tests |
| A proof may carry more claimed sums than tables | The claimed-sum tests |

The one not caught at first: **an operation listed in two tables of multiplies or adds.** Every malformed list the tests had was refused for another reason as well. Three lists that are in order and put an operation in two tables were added.

Two tests were written for an alteration no other test would see:

- **One key for every layer.** Two layers that both read the model's input have their products exchanged, each with its own biases and rescale. Every read is of a value its tensor holds and every row is a right rescale, so the only thing wrong is that each layer's rescale sum is the other's matmul sum. The test checks that the sums do cross over before it checks the rejection.
- **A coordinate left out.** A unit test that the bus tuple of a sum changes when any one of its four coordinates or its key does.

### Not covered

- The choice of the two numbers in the sharing rule. They come from one set of measurements on one machine.
- Models whose layers differ in more ways than the measured ones. A model of many shapes shares little.
- Why the library costs what it does for a tall table, beyond reading it. No profile was taken.
- A sum's tuple in the security arithmetic. The tool counts every bus entry as a tuple of three; two entries for each layer have six.
- The emulator backend for the new Python tests' largest model. They ran on the NVIDIA backend.
- Whether rounding quotient widths up, so that more layers share a rescale table, would be worth it. It is an open question in DESIGN.md.

## Milestone 10: average pooling

The owner chose pooling over proof of work before the lookup challenges, and average pooling alone over average and max. Proof of work was put off because the batching round is the weakest in every model measured, so lifting the lookup round would change no model's level.

### What was built

- **`quant.avg_pool_scale`**: the multiplier and shift of an average over a window, as DESIGN.md's quantization spec now states them.
- **`quant.avg_pool_params`**: the convolution an average pooling is. Each output channel reads its own input channel with the multiplier at every element of the window; no bias.
- **`st.avg_pool2d`**: the layer function. It builds those parameters and calls `st.conv2d`, so a pooling is recorded, exported, run and proved as a convolution.
- **`quant.avg_pool2d_ref`**: a reference written from the definition of an average, with plain loops over windows. It shares the scale with the parameters and nothing else.
- **`examples/resnet20.py`**: the layers of ResNet-20 on a 3 × 32 × 32 image, proved end to end from a script.
- **A `resnetp` family in the measurement program**: the residual networks with a pooled head.

Nothing changed in the prover, the verifier, the constraints or any file format. The quantization spec gained a paragraph that defines average pooling in terms of the convolution it already had.

### The exit test

The layers of ResNet-20 are proved from a Python script, and the pooled tensor in the proof is the average.

- `examples/resnet20.py` is accepted: 32 operations, of which 22 are convolutions (one of them the pooling), 9 adds and one dense layer. On the development machine: export 7.5 s, once per model; run 0.38 s; prove 0.36 s through the command line; verify 0.01 s. The test runs it under the draft parameters.
- The test reads the tensors the proof is about back from `witness.npz` and compares the pooled one with the reference, and, since 8 × 8 is a power of two, with the average computed directly.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. The crate's tests are as at milestone 9: 199 and 3.
- `uv run pytest`: 706 passed, 8 skipped, all eight "too slow on the emulator". 65 of the tests are new, in `tests/test_pooling.py`. The count rose by more than that because the machine was restarted since milestone 9 and two more tinygrad backends work on it, CUDA and CL beside NV and the emulator: every test that runs once for each backend now runs on four, and all pass.
- Measured with the draft parameters (`docs/measurements/m10.jsonl`):

| Model | Operations | Weights and biases | Tables | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `resnet:3:16:32`, dense over the whole feature map | 31 | 312,010 | 22 | 1,019 | 388 ms | 11.5 ms | 897 kB | 717 MB |
| `resnetp:3:16:32`, the layers of ResNet-20 | 32 | 533,898 | 24 | 1,143 | 390 ms | 11.8 ms | 945 kB | 710 MB |
| `resnetp:9:16:32`, of ResNet-56 | 86 | 1,115,850 | 47 | 2,517 | 782 ms | 19.8 ms | 1,749 kB | 1,658 MB |
| `resnetp:18:16:32`, of ResNet-110 | 167 | 1,988,778 | 80 | 4,463 | 1,368 ms | 31.2 ms | 2,867 kB | 3,036 MB |
| `resnetp:3:64:32`, four times as wide | 32 | 8,519,178 | 25 | 1,435 | 1,381 ms | 16.9 ms | 1,234 kB | 2,986 MB |

- **The pooled head costs next to nothing to prove**: 390 ms against 388 ms, and 48 kB more proof for the two tables the pooling adds.
- **Its weights are another matter.** A pooling over c channels is a full convolution of c² weights for each element of the window, all but c of them zero for each element. That is 262,144 weights for ResNet-20's 64 channels, nearly half of the model's count above, and 4.2 million at 256 channels.

### Things learned

- **The spec already had average pooling in it.** A convolution with constant weights is an average up to the scale, and the scale is the only thing to decide.
- **A window that is not a power of two cannot be averaged exactly** with power-of-two scales. The nearest multiplier that is still an int8 weight leaves an error under one part in 127, and at the extremes the result saturates: a 7 × 7 window of all 127 comes to 127.6, rounds to 128 and saturates to 127.
- **tinygrad's own float average agrees** with the integer one, rounded half up, where the window is a power of two.
- **The exporter took a 64-channel 8 × 8 kernel without change.** Nothing in it assumed small kernels.

### Checking that the tests bite

16 removals or alterations (`mutate_m10.py`, outside the repository). 15 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| A power-of-two window given a bit too much shift, or treated like any other | The exact-average tests |
| The multiplier rounded down; the shift one smaller than it could be | The scale tests |
| Every channel reads the first, or every channel, or the channels in reverse | The reference against the convolution |
| The pooling given a bias; the stride defaulting to 1; padding dropped | The same, and the parameter test |
| The reference rounding down, not saturating, or padding with the edge | The average tests |
| A window of one element allowed | The parameter tests |
| Pooling in a model ignoring the stride it is given | The tinygrad test |

The one not caught at first: **the layer function taking a tensor of any shape.** The convolution under it refuses the same tensor, so the test saw a refusal either way. The test now requires the pooling's own message.

### Not covered

- Max pooling, which is not built.
- A trained model. The weights are random, so nothing here says what the 0.49% scale error of a 7 × 7 pooling does to accuracy.
- Pooling with a window that overlaps padding in a proved model. The reference and tinygrad tests cover it; the proved models pool without padding.
- The example on tinygrad's emulator, which is too slow for 41 million multiplies. It ran on the NVIDIA backend.
- The cost of a pooling's zero weights at widths above 256 channels.
- The removal-check scripts of milestones 5 to 9 were in a scratch directory that has since been cleared. Their results are recorded above under each milestone; the scripts themselves would have to be written again to rerun them.

## Milestone 11: max pooling

The owner chose max pooling as the next operation and approved, before anything was built, the addition to the quantization spec and the additions to four file formats. Both are stated in DESIGN.md.

### What was built

- **The operation**, in the Rust model (`MaxPoolOp`) and the Python package (`MaxPoolParams`, `MaxPoolLayer`, `st.max_pool2d`).
- **A table and its constraints** (`MaxPoolEval`): a row for each output element, with a cell and a selector for each element of the window. Poolings with windows of one size share a table.
- **A reference** (`quant.max_pool2d_ref`), written from the definition: the largest element of each window, with the window cut off at the input's edge.
- **The tinygrad implementation** (`quant.max_pool_max`): the convolution's unfold, padded with −128, and a maximum over each window.
- **Export, run and the files**: the wiring comes from the same unfold as a convolution's; the run finds which element holds each maximum through the exported wiring.
- **`examples/lenet5.py`**: the layers of LeNet-5, proved end to end from a script.
- **`lenet` and `vgg` families in the measurement program.**

### The exit test

The layers of LeNet-5, with two max poolings, are proved from a Python script, under the test parameters and under the draft parameters, and the pooled tensors in the proof are the maxima.

- `examples/lenet5.py` is accepted: 7 operations and 416,520 multiplies. On the development machine at the test parameters: export 2.2 s, once per model; run 0.07 s; prove 0.05 s through the command line; verify 0.01 s; a proof of 40 kB.
- The test reads the tensors the proof is about back from `witness.npz` and compares both pooled tensors with the reference.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 218 and 3 pass. 19 of the 218 are new.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 826 passed, 10 skipped, all ten "too slow on the emulator". 120 are new, in `tests/test_max_pooling.py`.
- Measured with the draft parameters (`docs/measurements/m11.jsonl`):

| Model | Operations | Multiplies | Tables | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lenet`, the layers of LeNet-5 | 7 | 416,520 | 15 | 762 | 127 ms | 8.0 ms | 647 kB | 52 MB |
| `vgg:16:32`, six convolutions and three max poolings | 10 | 9,889,792 | 15 | 698 | 196 ms | 9.4 ms | 665 kB | 193 MB |
| `vgg:32:32` | 10 | 38,653,952 | 15 | 716 | 290 ms | 9.8 ms | 719 kB | 380 MB |
| `vgg:64:32` | 10 | 152,805,376 | 15 | 752 | 483 ms | 11.5 ms | 791 kB | 764 MB |
| `resnetp:3:16:32`, for comparison: no max pooling | 32 | 41,075,328 | 24 | 1,143 | 403 ms | 12.2 ms | 963 kB | 658 MB |

- **A max pooling table is cheap beside a convolution's.** With a window of w elements it has 6 + 2w preprocessed columns, 2w + 2 in the main trace and 4(w + 1) in the interaction trace: 44 columns for a 2 × 2 window and 84 for 3 × 3, at a row for each output element. A network's three poolings share one table.
- **The ResNet-20 layers measure 963 kB and 403 ms here against 945 kB and 390 ms at milestone 10**, with the same tables and columns. The table list and the arithmetizer's name are part of the transcript, so the queries fall elsewhere and the openings share more or fewer hashes. The time is within what one run varies by; the measurements are single runs.

### Things learned

- **Max pooling needs no range check of its own and no saturation.** The maximum is one of the elements read, so it is an int8 because they are.
- **Padding as "does not count" cost nothing extra in the constraints.** A cell on padding is simply not read from the bus. It is free, and it is harmless: see the gadget's description in DESIGN.md.
- **tinygrad's own float max pooling agrees** with the reference on every case tested, padding included.
- **The convolution's unfold served unchanged** for values and for wiring. A pooling's wiring is a convolution's whose kernel reads each channel on its own.
- **A window need not be selected only once.** A constraint that exactly one selector is set over the whole window would be redundant, as b\_lo · b\_hi = 0 was in the saturate gadget: a second selector on a cell on padding only demands that the cell equal the maximum.

### Checking that the tests bite

24 removals or alterations (`mutate_m11.py`, outside the repository). 22 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| A selector need not be a bit | The forgery with selectors of −1 and 2 |
| Nothing need be selected | A maximum larger than every element, with no selection |
| The maximum need not be the selected element | The same, with the largest element selected |
| An element on padding may be the one selected | The same, with a cell on padding selected |
| The maximum need not be at least each element | A smaller element claimed as the maximum |
| Padding as large as the kernel; a window of any size (Rust and Python) | The shape and parameter tests |
| A table list with any window; a pooling with a rescale table | The table-list tests |
| The last of several maxima named (Rust and Python) | The by-hand and wiring tests |
| A selection outside the window not checked | The witness test |
| The loader taking any wiring for a pooling | Setup's refusals, through the command line |
| Padding counted as zero in tinygrad | tinygrad against the reference |
| The stride defaulting to 1; the reference's windows one short at the edge | The parameter and by-hand tests |
| Padding tying with the lowest value in the run's selection | The wiring test on a tensor of −128 |
| A run taking any pooling for the exported one; not comparing maxima | The run tests |
| A float kernel raising a `TypeError` | The parameter test |

The two not caught at first:

- **A pooling's witness with saturation hints.** The test gave one hint array where an add has three, so a prover that took a whole set would have passed it. The test now gives the whole set. The hints would have been ignored, so this was not a soundness matter.
- **A pooling of a tensor with more than three dimensions recorded.** Equivalent: the unfold refuses such a tensor itself.

Five of the constraint alterations keep every honest proof valid, which is what makes them worth running: they are caught only by a test that makes the forgery. Alterations to the bus reads, the activation lookup and the emit are not in the list, because they break honest proofs and any test catches them.

### Not covered

- A trained model. The weights are random.
- Windows of more than nine elements in a proof. The largest proved is 3 × 3; the limit of 256 is tested as a limit only.
- Max pooling with dilation or with windows rounded up at the edge (`ceil_mode`), which are not in the spec.
- The LeNet example on tinygrad's emulator and on CUDA and CL. It ran on the NV backend; the smaller model of the tests ran on all four.
- Memory and time are single runs.
- The removal checks were run on the prover's library tests or on `tests/test_max_pooling.py`, whichever covers the altered code, not on both suites each time.

## Milestone 12: convolution with groups

The owner chose groups as the next operation and approved, before anything was built, the addition to the quantization spec, the format changes, and average pooling's move to a convolution with a group for each channel. All are stated in DESIGN.md.

### What was built

- **Groups in the model**: `LinearOp::grouped_conv` in Rust and `ConvParams(groups=...)` in Python. The weight holds, for each output channel, the input channels of its own group.
- **No new table.** A matmul check table holds one group's weights for each column of the whole weight matrix, and its running sum is multiplied by a power of the challenge where each group begins. One preprocessed flag, `next`, marks those rows.
- **The reference and tinygrad**: `conv_accumulate_ref` and `conv_accumulate` work a group at a time.
- **Average pooling** is now built with a group for each channel.
- **A `mobile` family in the measurement program**: depthwise-separable convolutions with a pooled head.

### The exit test

A network with a depthwise convolution, a convolution of two groups and a pooled head is proved from Python on every working backend but the emulator, and a false product in the first group, the last or one between is not accepted.

- The proved tensors are compared with the reference and, as a third statement of the same thing, with the convolution without groups whose weights are zero outside the groups.
- `examples/resnet20.py` is still accepted, with its pooling now holding 4,096 weights. Its export takes 5.4 s where it took 7.5 s.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 227 and 3 pass. 9 of the 227 are new.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 898 passed, 11 skipped, all eleven "too slow on the emulator". 72 of the passes are new, in `tests/test_grouped_conv.py`.
- The three example scripts are accepted.
- Measured with the draft parameters (`docs/measurements/m12.jsonl`), against the same models before groups (`m10.jsonl`, `m11.jsonl`):

| Model | Weights and biases | Columns | Prove | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- |
| `resnetp:3:16:32`, the layers of ResNet-20, before | 533,898 | 1,143 | 403 ms | 963 kB | 658 MB |
| after | 275,850 | 1,086 | 425 ms | 922 kB | 655 MB |
| `resnetp:9:16:32`, of ResNet-56, before | 1,115,850 | 2,517 | 782 ms | 1,749 kB | 1,658 MB |
| after | 857,802 | 2,467 | 812 ms | 1,711 kB | 1,483 MB |
| `resnetp:3:64:32`, four times as wide, before | 8,519,178 | 1,435 | 1,381 ms | 1,234 kB | 2,986 MB |
| after | 4,341,258 | 1,186 | 1,428 ms | 1,088 kB | 2,626 MB |

| Model | Operations | Weights and biases | Multiplies | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mobile:16:32`, depthwise-separable | 15 | 19,802 | 2,108,032 | 1,109 | 225 ms | 11.2 ms | 890 kB | 258 MB |
| `mobile:32:32` | 15 | 63,658 | 6,837,504 | 1,127 | 342 ms | 12.1 ms | 940 kB | 498 MB |
| `mobile:64:32` | 15 | 223,562 | 24,160,768 | 1,163 | 582 ms | 13.3 ms | 1,012 kB | 1,005 MB |

- **The pooled head's zero weights are gone.** A pooling over c channels held c² weights for each element of its window and holds c. For the widest network that halves the model's weights and takes 146 kB off the proof and 360 MB off the memory.
- **The prover is not faster for it.** The times are single runs within a few percent of each other. The pooling's zeros were preprocessed cells in a table few rows tall, and the time is in the convolutions.
- **Every matmul check table has one more preprocessed column**, the `next` flag, whether or not it holds a convolution with groups. The LeNet layers have 767 columns where they had 762.
- **A depthwise-separable network proves at 14 to 33 times its inference time**, like the other families. Its cost is in the 1 × 1 convolutions and the reads of the unfolded input, not in the depthwise weights.

### Things learned

- **The matmul check needed one term and one flag.** The outputs of group γ need the weights of the first group times z^((g − 1 − γ) · m). Horner's rule over the groups gives that from one multiplication of the running sum at each group's first row.
- **The rescale table needed nothing.** It folds every output element in order whatever the groups, which is also what makes the check table's step rigid: a wrong step leaves the two sums apart.
- **The number of groups does not belong in the table list.** A table of one shape holds layers with and without groups; the groups are where the `next` flags are.
- **The wiring does not know about groups.** They decide which weights multiply a row of the unfolded input, not what the row reads, so `wiring.npz` and the read counts are unchanged.
- **tinygrad's own grouped convolution agrees** with the reference on every case tested.

### What changed for the existing tests

No negative test was weakened or removed. Four tests had expectations that the approved change alters, and were updated:

- Three Rust tests count a matmul check table's preprocessed columns, which rose by one.
- `test_cnn_description_round_trips_through_its_files` expects `"groups": 1` in a convolution's description, and now also checks that the groups survive the round trip.
- `test_the_convolution_of_a_pooling_has_one_weight_and_no_bias` expected the pooling's weight to have a zero for every pair of different channels. It now expects a group for each channel, and compares the pooling's accumulators with those of the convolution it used to be.
- Two tests name the arithmetizer.

### Checking that the tests bite

19 removals or alterations (`mutate_m12.py`, outside the repository). 18 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| The group step 1, or one output channel's power; the constraint or the prover's column taking no step | The honest grouped proofs and the forged running sums |
| A group marked one row late; only the second group marked | The test of where the flags are, and the honest proofs |
| Every column given the first group's weights; every output reading the first group's columns | The by-hand test and the comparison with the convolution without groups |
| Groups that need not divide the input channels, or the output channels (Rust and Python) | The parameter tests |
| The loader not comparing the weight's shape with the groups | Setup's refusals, through the command line |
| The reference reading the first group's channels; tinygrad taking the groups' weights in reverse | The by-hand test; tinygrad against the reference |
| The input channels taken as the weight's own | The parameter test |
| A description read back with one group; the re-evaluation taking the groups' rows in reverse | The round trip and the re-evaluation tests |
| A pooling built with one group | The end-to-end model |

The one not caught: **a run that does not compare the groups of a layer with the exported one's.** Equivalent: the layers read the same tensor and have equal weights, and the groups are the tensor's channels divided by the weight's.

One alteration showed a gap before it was run: groups that do not divide the input channels were refused only because the number of weights then came out wrong. The test now tries every number of weights.

Every alteration to the step breaks honest proofs of a convolution with groups, so any honest test catches it. That is the rigidity noted above, and it means the forged-sum tests are not what guards the step: the rescale table's independent sum is.

### Not covered

- A trained model. The weights are random.
- Depthwise convolutions wider than 256 channels in a proof.
- A convolution with groups proved with a row per multiply, which does not exist: a convolution is proved with the check.
- Memory and time are single runs.
- The removal checks were run on the prover's library tests or on `tests/test_grouped_conv.py` and `tests/test_pooling.py`, whichever covers the altered code.

## Milestone 13: a trained model

The owner chose a trained model as the next step. Until now every model proved had random weights, so nothing said what accuracy survives the int8 spec.

### What was built

- **`stark_tinygrad.ptq`**: post-training quantization to the spec. `scale_for` picks the largest power-of-two scale that holds a magnitude, `quantize_values` rounds to it, and `quantize_layer` does a dense layer or a convolution: the weight's scale from its largest weight, the output's from the largest output seen on calibration data, the bias at the accumulator's scale, and a shift of at least 1.
- **`examples/train_lenet5_mnist.py`**: trains LeNet-5 on MNIST with tinygrad, quantizes it, and measures both models.
- **`examples/models/lenet5_mnist.npz`** and **`.json`**: the trained, quantized model, 61,706 weights and biases in 66 kB, and what was measured of it.
- **`examples/lenet5_mnist.py`**: loads the stored model and proves its inferences on MNIST digits.

Nothing changed in the prover, the constraints, the quantization spec or any file format. No dependency was added: training uses tinygrad's own layers and optimizer.

### Nothing was downloaded

MNIST was already in tinygrad's download cache on the development machine: four files, with the sizes, headers and label counts MNIST has. Their SHA-256 digests are recorded beside the model. The examples and the tests read the cache directly and do not fetch; the two example scripts fetch through tinygrad's loader only when run with `--download`, and a test checks that without it the network is not touched.

### The exit test

Inferences of the trained model on the first five digits of MNIST's test set are proved, under the test parameters and under the draft parameters. Each proof verifies, and the digit each proved output names is the image's label: 7, 2, 1, 0, 4.

- A proof is for its own image and its own scores: it is not accepted with one score altered, nor for another image.
- A digit the model gets wrong is proved like any other. A proof says what the model computed, not that it was right.
- Where MNIST is not in the cache these tests are skipped, and a test that proves the trained model on made-up images runs in their place.

### Results

**Accuracy**, on MNIST's 10,000 test images:

| Model | Right | Accuracy |
| --- | --- | --- |
| Real-valued, as trained | 9,889 | 98.89% |
| int8, as proved | 9,888 | 98.88% |

- **Quantization cost one image in ten thousand.** The two models name the same digit on 9,992 of the test images.
- **On the 5,000 training images kept out of training**: 98.86% real-valued, 98.88% int8.
- **The int8 number is exact and is checked by a test**: the stored model, on the cached test set, in the integer arithmetic the proofs are about, is right 9,888 times. The real-valued number is what the training run printed; the real-valued weights were not kept.
- **Training**: 3,000 steps of 256 images with Adam, about 15 seconds on the NV backend, on 55,000 images.
- **The scales chosen**: the input at 7 fractional bits; the layers' outputs at 5, 3, 1, 2 and 2; weights at 7 or 8; shifts of 9, 9, 9, 7 and 7.

**Proving** (`docs/measurements/m13.jsonl`), through the Python API, which runs the prover as a program:

| Parameters | Digits | Prove a digit | Verify a digit | Proof |
| --- | --- | --- | --- | --- |
| `insecure-test` | 16 in one call | 29 ms | 4 ms | 42 kB |
| `unreviewed-draft-1` | 1 | 149 ms | 17 ms | 654 kB |
| `unreviewed-draft-1` | 16 in one call | 130 ms | 17 ms | 650 kB |

- Export takes 1.7 s the first time in a process and 0.1 s after; setup 0.02 s; a run 0.07 s.
- All 16 digits were named rightly, and all 32 proofs under the two parameter sets were accepted.

**Checks**

- `uv run pytest`: 920 passed, 12 skipped, all twelve "too slow on the emulator". 22 of the passes are new, in `tests/test_trained_model.py`.
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` in both profiles: as at milestone 12. No Rust source changed.

### Things learned

- **The simplest quantizer was enough for LeNet-5.** One power-of-two scale a tensor, from a largest magnitude, with no fine-tuning and no scale search.
- **Power-of-two scales waste up to a bit of each tensor's range**, and it did not matter here. The outputs' scales fell as the network went on, to 1 fractional bit after the first dense layer, because the largest magnitudes grow.
- **Halving the bytes is the input's quantization.** The spec has no zero point, so a byte cannot be an int8 as it is. Training on exactly the halved values means the input is not a place where the real model and the int8 model differ.
- **The spec's operations were enough for a real classifier**: convolution, max pooling, ReLU by table, dense layers.
- **A batch evaluation was needed to measure accuracy.** The layer functions take one image; ten thousand runs of the model would take minutes. The batch version is a second implementation of the same integers, and is tested against the first.

### Checking that the tests bite

22 removals or alterations (`mutate_m13.py`, outside the repository). 21 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| A scale that lets its magnitude round to 128, or is one too large | The scale test |
| Quantized values wrapping instead of saturating, or rounded down | The rounding test |
| The output scale not limited by the shift; the shift one too large; the bias at the weight's scale; a bias of any size taken | The layer tests |
| An image read as bytes less 128 | The input test |
| The batch evaluation rounding down, pooling the smallest, or without one ReLU | The batch evaluation against the reference |
| The batch evaluation not saturating | The recorded accuracy |
| The data fetched without being asked; a label or image file of any form read | The data test |
| The digit taken as the last largest score | The digit test |
| A model file with other arrays read | The model file test |
| The real network reading bytes over 255; every layer quantized as if it read the input; the script writing without being asked | The training script's tests |

The one not caught at first: **a model file of other shapes read.** The test's wrong-shaped file was refused for another reason, a bias that did not match its weight. The test now also gives a file the spec accepts and that is not LeNet-5.

One of these showed a second gap. **The batch evaluation without saturation** passed the comparison with the reference, because the trained model seldom saturates, and was caught only by the recorded accuracy on real digits, which needs the dataset. A test now runs the batch evaluation on random weights with small shifts, which saturate at every layer, against the reference; it catches the alteration without the dataset.

### Not covered

- Any model but LeNet-5, and any dataset but MNIST. A deeper network, or one with residual adds, which need both inputs at one scale, may need more of the quantizer.
- The real-valued accuracy cannot be rechecked: the real-valued weights were not kept. Training again gives a slightly different model.
- Training is not checked to be repeatable across backends. Two runs on the NV backend gave the same accuracies.
- Training that knows about the quantization, per-channel scales, and scales that are not powers of two, which the spec does not have.
- The tests on real digits, and the check of the recorded accuracy, are skipped on a machine without MNIST in tinygrad's cache.
- `--download` was not exercised against the network. A test puts a stand-in in place of tinygrad's loader.
- The times are single runs, and include starting the prover as a program.

## Milestone 14: an add at two scales

The owner chose the add at two scales as the next step and approved, before anything was built, the addition to the quantization spec and the additions to the file formats. Both are stated in DESIGN.md. Until now a residual add needed both its inputs at one scale, which is the first thing a trained residual network runs into.

### What was built

- **The add's three shifts**, in the Rust model (`AddOp::scaled`) and the Python package (`AddParams`, `st.add(a, b, input_shifts=..., shift=...)`). With none it is the add as it was.
- **A scaled add table** (`ScaledAddEval`): a row for each element, the two values read, and their shifted sum put on the bus as an accumulator. It has no constraint beyond its lookups.
- **No new rescale.** The sum goes to a rescale table that takes accumulators over the bus one at a time. That table was built for dense layers proved with a row per multiply, and is unchanged.
- **`ptq.add_shifts`**: the shifts that three scales call for.
- **A `resnetq` family in the measurement program**: the residual networks with an add at two scales on every residual connection.

### The exit test

A network with two adds that shift and one that does not is proved from Python on every working backend but the emulator, and a false sum with everything after it consistent is not accepted.

- The proved tensors are compared with the reference and, for the first add, with plain integers written out in the test.
- The reference itself is held against exact fractions, and against the real values the scales stand for: the add's output is the sum of the two real values to within half a step of the output's scale.
- The five example scripts are still accepted.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 240 and 3 pass. 13 of the 240 are new.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 992 passed, 13 skipped, all thirteen "too slow on the emulator". 72 of the passes are new, in `tests/test_scaled_add.py`.
- Measured with the draft parameters (`docs/measurements/m14.jsonl`), the same layers with the plain add and with an add at two scales on every residual connection:

| Model | Adds | Tables | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `resnetp:3:16:32`, the layers of ResNet-20 | plain | 24 | 1,086 | 420 ms | 12.0 ms | 918 kB | 654 MB |
| `resnetq:3:16:32` | at two scales | 29 | 1,228 | 436 ms | 12.3 ms | 990 kB | 695 MB |
| `resnetp:9:16:32`, of ResNet-56 | plain | 47 | 2,467 | 825 ms | 19.6 ms | 1,714 kB | 1,485 MB |
| `resnetq:9:16:32` | at two scales | 57 | 2,754 | 897 ms | 21.1 ms | 1,846 kB | 1,632 MB |
| `resnetq:3:64:32`, four times as wide | at two scales | 30 | 1,328 | 1,599 ms | 15.5 ms | 1,155 kB | 2,770 MB |

- **An add at two scales on every residual connection costs 4 to 9% in time, 8% in proof size and 6 to 10% in memory.** The family uses two pairs of input shifts and two rescale shifts, so it has four more kinds of table than the plain one. A network whose adds need more different shifts would have more.

### Things learned

- **A scaled add is a layer of two weights.** Its sum is an accumulator, and everything a layer does to an accumulator applies. Seeing that left nothing to build but a table of two columns.
- **The table for dense layers proved by rows was the one to reuse.** It takes one accumulator a row over the bus, which is what an add produces. The matmul check's way, a random combination of a whole layer's products, has nothing to save on a sum of two terms.
- **The sum needs no column and no constraint.** It is a linear expression over two values that the bus has already tied to their tensors.
- **The verifier has to bound the input shifts itself.** They are table parameters. The model refuses large ones, but the verifier sees only the table list, and a rescale table's own limits say nothing about what is put on the bus for it.
- **Forbidding a rescale of 0 with shifted inputs costs nothing.** An output as fine as the finer input is reached by shifting both inputs one bit further.

### What changed for the existing tests

- **One negative test changed meaning, and is not weaker for it.** `test_setup_refuses_descriptions_that_are_not_a_graph_of_layers` had a case that required setup to refuse an add with a `shift`, which was an unknown field. The approved spec gives an add a shift, so that description is now a valid model. The case was replaced by eight that are still refused: an add that shifts an input without rescaling, an input shift of 22, three input shifts, a negative shift, a shift too large to prove, a description with no shift or no input shifts stated, and one with a field an add does not have.
- Three tests write or read an add's description, which now states its shifts.
- Three tests name the arithmetizer.

### Checking that the tests bite

19 removals or alterations (`mutate_m14.py`, outside the repository). All 19 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| The table's sum ignoring the second shift, in the constraints and the prover alike | The honest proofs: the rescale table's accumulator is no longer the sum |
| A scaled add whose rescale waits for a matmul sum, or that has none; a table list with any input shift | The table-list tests |
| The model's sum using one shift for both; its rescale rounding down | The by-hand tests |
| Every scaled add's sums under the first operation's number | The models with more than one such add |
| A scaled add's witness file with no accumulator | The end-to-end model, through the command line |
| The reference ignoring a shift or not rescaling; tinygrad doing either | The by-hand test; tinygrad against the reference |
| A scaled add recorded as one that does not shift; the re-evaluation treating it so; its hints an add's | The end-to-end model and export's own check |
| A description read back without its shifts; a run not comparing an add's shifts | The round trip; the run test |
| The common scale without its extra bit; the two input shifts exchanged | The test of the shifts three scales call for |

Two alterations were not run because they change nothing: the model's own refusal of an input shift above 21, and of a rescale of 0 with shifted inputs. Both are also refused by the accumulator bound, which fails for such shifts. The verifier's check of the input shifts is not redundant in that way, and its removal was caught.

### Not covered

- A trained network with adds at two scales. The scales here are chosen by hand; milestone 13's quantizer does not yet choose scales for a network with residual adds.
- Input shifts above 5 in a proof, and above 21 anywhere: larger ones are tested in the reference and as limits.
- An add of more than two tensors, and a concatenation.
- Memory and time are single runs.
- The removal checks were run on the prover's library tests or on `tests/test_scaled_add.py` and `tests/test_cnn_proof.py`, whichever covers the altered code.

## Milestone 15: a trained residual network

The owner chose a trained ResNet as the next step. It is the first trained network to use the add at two scales, and the first test of whether the quantizer of milestone 13 holds up on a deeper network with residual adds and batch normalization.

### The download

The owner approved downloading CIFAR-10 and chose the source: the mirror the pinned tinygrad's own loader uses, `data.brainchip.com`, over the dataset's own page.

- **One file**, `cifar-10-binary.tar.gz`, fetched with tinygrad's own `fetch`, which unpacks the gzip as it downloads: 184,391,680 bytes of tar in tinygrad's download cache. Its SHA-256 is recorded beside the model.
- **The MD5 the dataset's page publishes could not be checked**, because the file as downloaded is never on disk. What was checked is the contents: six batches of 10,000 images of 3,073 bytes, 5,000 training images and 1,000 test images of each class, and the ten class names.
- **Nothing in the archive is written to disk.** It is read member by member, by name.
- **The examples and tests never fetch it.** A test checks that without the cache the network is not touched.

### What was built

- **`examples/train_resnet20_cifar10.py`**: trains ResNet-20 with batch normalization, folds each normalization into its convolution, chooses scales, quantizes, and measures.
- **`examples/models/resnet20_cifar10.npz`** and **`.json`**: the trained, quantized model, 271,690 weights and biases in 294 kB, and what was measured of it.
- **`examples/resnet20_cifar10.py`**: loads the stored model and proves its inferences on CIFAR-10 images.

Nothing changed in the prover, the constraints, the quantization spec, the file formats or the package. No dependency was added.

### The exit test

Inferences of the trained ResNet-20 on the first four images of CIFAR-10's test set are proved, under the test parameters and under the draft parameters. Each proof verifies, and what each proved output names is what the model names: a cat, two ships and an airplane, all four rightly.

- A proof is for its own image and its own scores.
- An image the model gets wrong is proved like any other.
- Where CIFAR-10 is not in the cache these tests are skipped, and a test that proves the trained model on made-up images runs in their place.

### Results

**Accuracy**, on CIFAR-10's 10,000 test images:

| Model | Right | Accuracy |
| --- | --- | --- |
| Real-valued, as trained | 9,047 | 90.47% |
| int8, as proved | 9,026 | 90.26% |

- **Quantization cost 21 images in ten thousand.** The two models name the same class on 9,798 of the test images.
- **On the 5,000 training images kept out of training**: 90.82% real-valued, 90.64% int8.
- **The int8 number is exact and is checked by a test.** The real-valued number is what the training run printed; the real-valued weights were not kept.
- **Training**: 40 epochs of batches of 256, about nine minutes on the NV backend, on 45,000 images, with random crops and flips. ResNet-20 trained for 160 epochs or more is usually reported a point or so higher; this run was not tuned for accuracy.

**The scales chosen**

- **Six of the nine residual adds have their two inputs at different scales.** Two more have them at one scale and an output a bit coarser. One is the add with no shifts.
- **Every add's shifts are small**: an input shift of 0 or 1 and a rescale of 0 or 1. The model has four scaled add tables.
- **How large a tensor gets was taken as the 99.9th percentile of its magnitudes.** On the images kept aside:

| Taken as the largest | int8 accuracy on the images kept aside |
| --- | --- |
| The maximum | 89.96% |
| The 99.999th percentile | 90.16% |
| The 99.99th percentile | 90.60% |
| The 99.9th percentile | 90.64% |

**Proving** (`docs/measurements/m15.jsonl`), through the Python API, which runs the prover as a program:

| Parameters | Images | Prove an image | Verify an image | Proof |
| --- | --- | --- | --- | --- |
| `insecure-test` | 16 in one call | 0.24 s | 7 ms | 67 kB |
| `unreviewed-draft-1` | 1 | 0.56 s | 26 ms | 1.06 MB |
| `unreviewed-draft-1` | 16 in one call | 0.39 s | 25 ms | 1.06 MB |

- Export takes 5.6 s the first time in a process; setup 0.1 s; a run 0.39 s.
- All 16 images were named rightly, and all 34 proofs under the two parameter sets were accepted.

**Checks**

- `uv run pytest`: 1,015 passed, 14 skipped, all fourteen "too slow on the emulator". 23 of the passes are new, in `tests/test_trained_resnet.py`. The suite now takes five minutes where it took three: measuring the stored model on the whole test set takes 50 seconds, and the short run of the training script 40.
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`: as at milestone 14. No Rust source changed.
- The six example scripts are accepted.

### Things learned

- **The simple quantizer held up, with two additions.** Batch normalization had to be folded, and the residual adds needed their own scales. One power-of-two scale a tensor still cost only two tenths of a point.
- **The add at two scales was needed.** Left to the data, a block's two convolutions and its shortcut do not end at one scale: six adds of nine differ by a bit.
- **Clipping outliers was worth more than the add's shifts cost.** Taking a high percentile for a tensor's size, so that a few values saturate and the rest gain a bit, recovered 0.7 of a point on the images kept aside against taking the maximum.
- **Folded weights did not hurt.** Folding multiplies each output channel's weights by its own factor, which is where one scale for a whole tensor could lose precision. For this network it did not show.
- **Reading the bytes less 128 keeps all eight bits.** For MNIST the bytes were halved to keep the background at zero; a photograph has no background to keep.
- **Measuring accuracy needed a faster evaluation than for LeNet-5.** The batch evaluation is in float64, so that numpy's matrix multiply applies, and is exact because every value is an integer far below 2^53. It takes about 5 ms an image.

### Checking that the tests bite

20 removals or alterations (`mutate_m15.py`, outside the repository). 18 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| An image read as halved bytes | The input test |
| The data fetched without being asked; a batch of any size, or a label that is no class, read | The data test |
| The batch evaluation's add ignoring a shift, its average over 32, its rounding down, its not saturating | The batch evaluation against the reference |
| An add's shifts of any form, a convolution of any shape, or a file with other arrays, read | The model file test |
| The class taken as the last largest score | The class test |
| The model's adds built without their shifts | The batch evaluation against the model tinygrad runs |
| Folding that forgets the running mean | The folding test |
| A shortcut convolution's scale taken as its input's; an add's two input scales exchanged | The quantizer on an untrained network |
| The worst way of measuring a tensor taken; the script writing without being asked | The short run of the training script |

The two not caught at first:

- **A sum's scale one too large.** Nothing tied the scale chosen for a tensor to how large the tensor was measured to be. A test now requires each sum's scale, and each layer's output scale, to be the largest that holds the measured size.
- **Folding that divides by the variance where it should divide by its root.** The first form of this alteration did not parse, so it was caught for the wrong reason. Written so that it runs, it is caught by the folding test.

### Not covered

- Any other residual network, and any dataset but CIFAR-10. A network with depthwise convolutions is the likely place for one scale a tensor to cost more.
- The real-valued accuracy cannot be rechecked: the real-valued weights were not kept. Training again gives a slightly different model.
- Training is not checked to be repeatable, on this backend or across backends. It was run once.
- Training that knows about the quantization, and scales for each channel.
- The published MD5 of the dataset's archive, as said above.
- The tests on real images, and the check of the recorded accuracy, are skipped on a machine without CIFAR-10 in tinygrad's cache.
- `--download` was not exercised by a test against the network. A test puts a stand-in in place of tinygrad's fetch. The download itself was done once, by hand, with the same call.
- The times are single runs, and include starting the prover as a program.
- The removal checks were run on `tests/test_trained_resnet.py` alone.

## README and continuous integration

Added after milestone 15 at the owner's request: `README.md`, `.github/workflows/ci.yml`, and `tests/test_readme.py`, which runs the README's example as written.

**How the workflow was checked before it was pushed.** Its steps were run from clean clones on four cores, with no dataset cached and the prover built for x86-64-v3. The Rust steps pass as written, in about four minutes. The Python suite was run on tinygrad's CPU backend and the emulator, and took nine minutes. The development machine has no clang, so two things differ from a runner: tinygrad compiled its kernels through libLLVM and not from C, and the few helper programs it needs clang for were compiled by gcc. tinygrad's C renderer with a real clang is therefore first tested by the first run on GitHub.

**What it found.** `test_the_training_script_trains_quantizes_and_measures` failed. It is written to make up its data where CIFAR-10 is not cached, but the script it runs also records the digest of the dataset's file, which was not there. The test was added at milestone 15 and had only ever run with the dataset present. It now gives the script a stand-in file. Every other test passed, or was skipped for want of a dataset or on the emulator.

## Milestone 16: the quantizer

`st.quantize` takes a trained model in real numbers, written once with the functions of `stark_tinygrad.real`, and gives an int8 model that the package exports, runs and proves. The design, and what differs from it as built, is in [`QUANTIZER.md`](QUANTIZER.md).

### What was built

- **`real.py`**: the layer functions in real numbers, the recorder behind them, and their refusals.
- **`quantizer.py`**: recording, checking the record, measuring, choosing scales, the report, and saving and loading.
- **`evaluate.py`**: `st.evaluate_batch`, an exported model's int8 outputs for a batch.
- **`examples/train_mobilenet_cifar10.py`**, **`examples/mobilenet_cifar10.py`** and the stored model: a small MobileNet, 271,882 weights and biases.
- **The two earlier training scripts** now use the quantizer. Their own conversions and batch evaluations are in `tests/hand_conversion.py`.

Nothing changed in the prover, the constraints, the quantization spec or the existing file formats. No dependency was added.

### The exit test

- **The same conversions.** From the same weights the quantizer gives the weights, biases, shifts and scales of the hand-written conversions exactly. Tests check it for an untrained LeNet-5 and ResNet-20, the second at two percentiles. It was also checked once, by hand, on trained ones, with the prototype the design came from.
- **A MobileNet with no conversion code of its own.** It is 89.47% right on CIFAR-10's test set in int8 against 89.62% before: 15 images in ten thousand, where a point was allowed. Its inferences on the first four test images are proved under both parameter sets.

### Results

On the 5,000 images kept out of training:

| Taken as the largest | int8 accuracy on the images kept aside |
| --- | --- |
| The maximum | 90.78% |
| The 99.999th percentile | 90.50% |
| The 99.99th percentile | 90.42% |
| The 99.9th percentile | 90.76% |

The real-valued network has 90.90% there. All four are within half a point, so the choice mattered little here.

**Proving** (`docs/measurements/m16.jsonl`), through the Python API:

| Parameters | Images | Prove an image | Verify an image | Proof |
| --- | --- | --- | --- | --- |
| `insecure-test` | 16 in one call | 0.88 s | 11 ms | 120 kB |
| `unreviewed-draft-1` | 1 | 1.78 s | 41 ms | 1.91 MB |
| `unreviewed-draft-1` | 16 in one call | 1.27 s | 40 ms | 1.91 MB |

- It costs three times what the ResNet-20 does, with as many weights. It has more values to prove: about 1.06 million elements over all its tensors, up to 384 channels wide, against about 0.29 million.
- Loading the stored model exports it: 9.6 s the first time in a process, most of it tinygrad compiling kernels, and 0.8 s after.
- Quantizing it from 1,000 samples took about 40 s, and evaluating it on 10,000 images under 2 s. The hand-written numpy evaluation of ResNet-20 takes 50 s; `evaluate_batch` takes 1.

**Checks**

- `uv run pytest`: 1,066 passed, 14 skipped, all fourteen "too slow on the emulator", in eight minutes. 48 of the passes are new. The check of the ResNet-20's recorded accuracy was afterwards moved to `st.evaluate_batch`, which took it from 50 seconds to 14, and run again on its own.
- Without either dataset, the five test files this milestone touches: 82 passed, 16 skipped, 14 of them for want of a dataset.
- The seven example scripts are accepted. No Rust source changed.

### Things learned

- **Depthwise convolutions were not the problem they were expected to be**, on this one network. By the report, a depthwise layer's output is off by 15.9% of its size on average, and another convolution's by 15.3%.
- **An activation's check needed parts of the range, not only another order.** The first version gave a function all 256 points twice, the second time shuffled. Subtracting the mean passed it: the mean of all the points is the same in any order. A test found it.
- **A test had passed by luck.** The short run of the ResNet training script asks that the int8 model agree with the real one on more than half of 300 images. The new script takes its global average by a pooling where the old one took a mean. The two give the same outputs, but their gradients round differently, and after three epochs on 1,700 images the networks were not alike: 198 agreed before, 139 after. On the new network the quantizer and the hand-written conversion agree with the real one on the same 139, so the conversion was not the cause; and with the old mean put back, training gives the old network exactly. The test now trains for six epochs, with the same threshold.
- **Each test file had its own copy of the example modules.** With two files loading the same example, a stand-in for the dataset was put into one copy and the script read the other. They now share one.

### Checking that the tests bite

36 alterations of the new code (`mutate_m16.py`, outside the repository), run on `tests/test_quantizer.py` without its slowest tests. Two of them change no result, and were expected to pass. Of the other 34, 28 were caught on the first run. The six that were not, and the tests that now catch them:

| Altered | Why it was missed |
| --- | --- |
| A normalization that does not scale the layer's own bias | Every layer ahead of a normalization had no bias |
| Padding recorded width first | No test recorded padding that differed between the two |
| The scale after an activation taken as the one before it, in two ways | The two were equal in the test's network |
| The report leaving out values cut off at the low end | None were |
| A layer nothing reads accepted by the recorder | Export refused it later, with the same words |

### Not covered

- Any other dataset, and any network larger than these. Activations other than ReLU are proved on a small untrained network only.
- The real-valued weights of the stored MobileNet were not kept, so its real-valued accuracy cannot be rechecked.
- A model that mutates a tensor in place between layers. The check of the record would catch one that changes the outputs.
- `quantized.json` is not bound to the weights beside it: scales edited by hand, or from another model of the same shape, are believed.
- A layer whose shift the spec has no room for is refused. Choosing a coarser weight scale would let some of them through.

## Milestone 17: packaging

The package and the prover install from one wheel of 1.5 MB. The design, the measurements behind it and how to release are in [`PACKAGING.md`](PACKAGING.md). Nothing changed in the prover, the constraints, the spec or the file formats.

**The exit test** is a CI job, `wheel.yml`: on a runner with Rust removed and no copy of the repository, `pip` installs the wheel and its dependencies, and both of the README's examples run from an empty folder, on Python 3.12 with numpy 2.0.0 and on Python 3.14 with the newest numpy. The same was done by hand on the development machine, on Python 3.14.

`uv run pytest`: 1,072 passed, 14 skipped, all for want of time on the emulator.

**Things learned**

- **`verify` could have called a good proof bad.** On a processor without AVX2 the released prover is stopped by a signal. `st.verify` took that for "not accepted". It is now an error.
- **A prover built at home names its builder.** Rust puts the paths of the sources into the program for its panic messages, 116 of them under the home directory, and maturin's list of libraries has the repository's path.
- **tinygrad could be named by its release.** It had been assumed that the pin to a commit kept the package off PyPI. The release is that commit.

**Not covered**

- A processor without AVX2. The test stands a program that kills itself with the same signal in for the prover.
- The release workflow, until it is first run.
- Installing from the source, with `pip install git+https://…`, which needs rustup.
- Any platform but Linux on x86-64.

## Milestone 18: the product of two computed tensors

The first of five milestones towards proving a pre-trained transformer, as [`TRANSFORMERS.md`](TRANSFORMERS.md) plans them. The owner approved the plan, with the additions to the spec and to the file formats, before anything was built. Until now one side of every product was fixed weights. Attention scores multiply two tensors that both depend on the input.

### What was built

- **The channel dot**, in the spec, the Rust model (`DotOp`) and the Python package (`DotParams`, `st.channel_dot(a, b, shift=..., groups=...)`): the dot product, over the channels, of every position of one tensor with every position of another. Groups are attention heads.
- **A dot check table** (`DotCheckEval`): the randomized matmul check with both sides read over the bus. Its running-column constraints are the matmul check's own, moved into two functions that both tables call.
- **No new rescale.** The sums go to the rescale table of layers proved with the check, with a bias of zero.
- **Batch evaluation** of a model with a channel dot. `st.quantize` does not take one yet; that is milestone 21.
- **`scores` and `keys` families in the measurement program**: the attention scores of one block, and the same without the product.

### The exit test

A network with attention scores in three heads is proved from Python on the NVIDIA backend, and false scores with everything after them consistent are not accepted.

- The false claims are: one product too large, in each head; two heads, two queries or two keys exchanged; one head over all the channels; and all zeros.
- The proved scores are compared with numpy's own matrix product of the two proved tensors, and the reference with numpy's `einsum`.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 260 and 3 pass.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 1,125 passed, 15 skipped, all fifteen "too slow on the emulator". 53 of the passes are new, in `tests/test_channel_dot.py`.
- Measured with the draft parameters (`docs/measurements/m18.jsonl`), best of three runs:

| Shape | Multiplies | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| `scores:192:3:14`: one block of DeiT-Tiny's scores, 196 tokens | 21.8 million | 295 | 473 ms | 28 ms | 590 kB | 776 MB |
| `keys:192:3:14`: the same with the keys added to the queries in place of the product | 14.5 million | 264 | 269 ms | 17 ms | 508 kB | 445 MB |
| `scores:128:4:8`: the scores of the small transformers, 64 tokens | 2.6 million | 312 | 144 ms | 10 ms | 429 kB | 110 MB |

- **The product itself is cheap. Its outputs are not.** One block has 7.4 million products of two computed values and 115,248 scores. The dot check table is about a twentieth of the proof's committed cells, and the rescale table 87%. Softmax does not replace that rescale, because it reads the rescaled scores. An earlier version of this note said it does.
- **A model without a channel dot is laid out as before**: the ResNet-20 shape has the columns and cells it had at milestone 14.

### Things learned

- **A spare flag costs a degree.** The matmul check skips its running columns where a column of weights fits one row. With both sides read from tensors, both carry the flag that says whether a cell reads anything, and their product on one row is of degree 4 where 3 is the limit. Keeping the running columns always was simpler than a second form of the table.
- **Fewer, taller columns gave smaller proofs.** With 4, 8, 16 and 32 elements of each tensor to a row, proving takes the same time (449 to 473 ms) and the proof is 590, 614, 651 and 720 kB. The table uses 4. The matmul check's 16 was not measured again.
- **The measurement program undercounted the matmul check's degree for a convolution with groups**: it took one group's outputs for all of them. The degree goes into the soundness arithmetic. For the ResNet-20 shape, whose pooled head has groups, the total is 200,755 and not 200,692, which moves nothing. It now counts a layer's outputs from the model.

### What changed for the existing tests

- Four test files and the stored MobileNet's `model.json` name the arithmetizer.
- A test helper that computes a layer's rescale takes any operation that rescales. Nothing it computes changed. The test that mistreats a group's step takes the operation to alter, so that both tables run it.
- No negative test was changed or removed.

### Checking that the tests bite

24 removals or alterations, made in a copy of the repository: 12 in the prover and 12 in the Python package. All were caught.

| Altered | Caught by |
| --- | --- |
| Each of the two running columns, and the running sum, left unconstrained | The altered columns; a false product with a column bent by just what makes the two tables' sums meet |
| Either tensor not read over the bus, and not counted as read | The channel dot of other values, and of other tensors: both forgeries are accepted without the read |
| Cells counted whether or not they read an element | The cells that read nothing |
| The groups' step ignored | The altered sums; honest proofs with groups no longer verify |
| The table list: any number of elements to a row, any kind of rescale, or too short a rescale table | The table-list test |
| The accumulator bound not enforced, or with one side at 127 | The bound's tests |
| The reference, or tinygrad's version, with the groups or the sides wrong, or multiplying in int8 | The by-hand test, `einsum`, and tinygrad against the reference |
| The Python bound with one side at 127, or over all the channels | The bound's test; the case that reaches the bound |
| The recorder exchanging the sides; the groups or the shift written or read back wrong; a run not comparing parameters; batch evaluation ignoring the groups or the shift | The end-to-end model, the round trip, the run test and the batch test |

The first attempt at removing a read was no test of it: the tensor's read count stayed as it was, so even honest proofs failed. It was redone with the count adjusted.

### Not covered

- Attention as a whole. There is no softmax and no weighted average yet, so the scores here go into a convolution.
- A trained model with a channel dot. The weights are random.
- The removal checks were run on the prover's library tests and on `tests/test_channel_dot.py`, not on the whole suite.
- GPU backends other than the NVIDIA one, as before.

## Milestone 19: softmax, and a trained transformer

The second of the five milestones in [`TRANSFORMERS.md`](TRANSFORMERS.md). With milestone 18's product of two computed tensors it makes attention whole, and a transformer whose normalization can be folded into its layers can be proved from end to end.

### What was built

- **The softmax average**, in the spec, the Rust model (`SoftmaxOp`) and the Python package (`SoftmaxParams`, `st.softmax_average(scores, values, weights)`, `st.softmax_weights(scale, temperature)`): softmax over each row of scores and the average of values it weights, as one operation.
- **A softmax table** (`SoftmaxEval`): reads the scores, proves each row's largest, looks up every score's weight in an exponential table, adds the weights up, and puts weights and totals on the bus.
- **A division table** (`DivisionEval`): the first place the prover divides by something that depends on the input.
- **No new check for the weighted sums.** They are a channel dot of the values with the weights, in milestone 18's table and unchanged.
- **A trained transformer**: `examples/train_transformer_cifar10.py` trains and converts it, `examples/models/transformer_cifar10/` holds it, and `examples/transformer_cifar10.py` proves it.
- **An `attention` family in the measurement program.**

### The trained model

Six blocks, 128 channels, four heads, 64 tokens, 876,426 weights and biases once its batch normalization is folded in, trained once on 45,000 images of CIFAR-10 for 50 epochs, in 22 minutes on the development machine's GPU.

| | Real | int8 |
| --- | --- | --- |
| 5,000 images kept out of training | 89.32% | 89.34% |
| 10,000 test images | 88.97% | 88.63% |

The percentile was chosen on the images kept out, as before: 86.44% with the largest magnitude, 88.86% with the 99.99th percentile, 89.16% with the 99.9th and 89.34% with the 99.5th, which was taken.

### The exit test

Inferences of the trained transformer on images of the test set are proved from Python, with the insecure test parameters and with the draft ones. In a small network with attention, each of these claims is refused or rejected, with everything after it honest and the output that results: a maximum above every score, the second largest score as the maximum, a weight that is not the table's, all weights the same, a total that is not the weights', a sum that is not the products', and a quotient that is off by one or by 25.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 282 and 3 pass.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 1,192 passed, 16 skipped, all sixteen "too slow on the emulator". 67 of the passes are new, in `tests/test_softmax.py` and `tests/test_trained_transformer.py`.
- The trained transformer, sixteen test images proved in one call with the draft parameters: 0.60 s to prove each, 33 ms to verify, proofs of 1.59 MB, all accepted. The run in tinygrad that makes the witness takes 1.05 s an image, longer than the proof.
- One block's attention with random weights and the draft parameters (`docs/measurements/m19.jsonl`), best of three runs:

| Shape | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- |
| `scores:192:3:14`: DeiT-Tiny's, scores only | 295 | 471 ms | 28 ms | 592 kB | 773 MB |
| `attention:192:3:14`: with values and softmax | 454 | 554 ms | 20 ms | 675 kB | 999 MB |
| `scores:128:4:8`: the small transformer's, scores only | 312 | 143 ms | 10 ms | 435 kB | 104 MB |
| `attention:128:4:8`: with values and softmax | 511 | 155 ms | 9 ms | 544 kB | 138 MB |

- **Softmax adds 18% to the time of the scores and 29% to the memory** at DeiT-Tiny's shape. Of the committed cells there, the rescale tables hold 62%, the divisions 14%, the two dot checks 11% and the softmax table 9%.
- **How many scores a row of the softmax table holds hardly matters**: with 2, 4, 8 and 16, proving takes 523 to 534 ms and the proof is 664, 675, 706 and 738 kB. The table uses 4. Two would make it twice as tall, which a deep model pays for in more tables.

### Things learned

- **A maximum that is too large does little harm to a true softmax.** Every weight of the row shrinks by one factor and the average stays, but for rounding. The first version of a negative test claimed such a maximum and found the model's output unchanged. The weights are a table, though, and may hold anything, so the constraint is needed. The tests use weights that are not exponential, with which a false maximum is a false output.
- **The exponential table does a range check's work.** It has no entry for a negative distance, so the lookup alone says no score is above the maximum.
- **A prover's own cells need their flag inside every sum.** The spare cells at the end of a row of scores are the prover's. In a sum of selected distances, one of them could cancel another.
- **Witness generation is now the slower half.** The spec's reference finds the hints with loops over rows of scores. It is simple on purpose, and has not been made fast.

### What changed for the existing tests

- Five test files and the stored MobileNet's `model.json` name the arithmetizer.
- The numbers that keep kinds of bus tuple apart were spread from four apart to eight, because the two new kinds did not fit. No test names them but the one that checks they do not collide, which covers the new ones.
- No negative test was changed or removed.

### Checking that the tests bite

41 removals or alterations, made in a copy of the repository: 25 in the prover and 16 in the Python package. 40 were caught on the first run.

| Altered | Caught by |
| --- | --- |
| Selectors that need not be bits; a maximum that may change along a row, or need not be the selected score; a count left free, or that need not be one | A maximum that is no score, claimed in each way that rule stands against |
| Spare cells counted as selected, or their weights added | The spare cells |
| Scores not read; weights not looked up, or not tied to the sums; totals not tied to the divisions | A softmax of other scores; false weights; sums of other weights; a division by another total |
| The division's equation, its running sum, or the remainder's distance left free; either of the two limb lookups left out | False quotients, one too large and one too small |
| The table list: any width, any number of limbs, no exponential table, a channel dot that is divided, a short division table | The table-list test |
| Rows of any length; a first weight of zero; two limbs for 129 scores | The shape and bound tests |
| The reference or tinygrad's version rounding or flooring wrongly, with the wrong largest score, or in int8 | The by-hand test, exact fractions, and tinygrad against the reference |
| The scale or the temperature of the weights ignored; inputs exchanged; the output's shape read back wrong; a run not comparing parameters | The weights' test, the end-to-end model, the round trip and the run test |

**The one that was missed**: a run that does not compare tinygrad's sums and averages with the spec's. Nothing tested it. A test with a backend that averages wrongly was added, and catches it.

### Not covered

- Layer normalization, which nearly every pre-trained transformer has.
- `st.quantize` for attention. The conversion is in the training script, and is tested there.
- Rows of more than 300 scores in a network, and above 8,192 anywhere. One row of 8,192 is proved, at both extremes.
- One training run, so nothing is known of how the accuracy varies.
- The removal checks were run on the prover's library tests and on `tests/test_softmax.py`, not on the whole suite.

## Milestone 20: layer normalization, and the cost of DeiT-Tiny's shape

The third of the five milestones in [`TRANSFORMERS.md`](TRANSFORMERS.md). Nearly every pre-trained transformer has layer normalization, and it cannot be folded into other layers as batch normalization can: it divides by a standard deviation that depends on the token.

### The decision the milestone began with

Whether a residual stream's channels may have scales of their own was left for an integer prototype. It was tried on DeiT-Tiny in exact integers, outside the repository, and turned out simpler than it had been proposed: one small whole number for each channel, the same through the whole stream. 71.6% of Imagenette's validation images without, 74.3% with numbers up to 4, 76.0% in real numbers. The table is in `TRANSFORMERS.md`. The owner chose to have them, and to lift the limit on the number of channels with them.

### What was built

- **Layer normalization**, in the spec, the Rust model (`NormOp`) and the Python package (`LayerNormParams`, `st.layer_norm`), with a scale and a gain for each channel.
- **A layer norm table** (`LayerNormEval`), a row for each element: the position's two sums, the rounded and saturated quotient, and the activation.
- **A root table** (`RootEval`), a row for each position: that the divisor is the root the sums give, for a variance of up to 36 bits.
- **`ptq.quantize_layer_norm` and `ptq.channel_scales`**: the parameters a trained normalization calls for, and each channel's whole number.
- **A second trained transformer**, the first one's twin with layer normalization. The two example scripts take `--layer-norm`.
- **`norm` and `vit` families in the measurement program.** `vit:192:3:14:12:16` is the shape of DeiT-Tiny but for its class token and position embedding.

### The trained model

The network and training of milestone 19 with layer normalization in the blocks and before the mean; 878,090 weights, biases and gains.

| | Real | int8 |
| --- | --- | --- |
| 5,000 images kept out of training | 87.88% | 87.82% |
| 10,000 test images | 87.70% | 87.17% |

Every scale in it is 1. A small network trained here has no channels like DeiT-Tiny's. The percentile hardly matters: 87.74% to 87.82% on the images kept out.

### The exit test

Inferences of that transformer on images of the test set are proved from Python, with the insecure test parameters and with the draft ones. In a small network, each of these claims is refused or rejected, with everything after it honest and the output that results: a root too large, too small, zero, or another position's; a false sum, alone and with the root it would give; false squares with the root they would give; and a quotient one too large, or at either end of int8.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 303 and 3 pass.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 1,266 passed, 19 skipped, all nineteen "too slow on the emulator". 74 of the passes are new, in `tests/test_layer_norm.py` and `tests/test_trained_transformer.py`.
- The trained transformer, sixteen test images proved in one call with the draft parameters: 0.64 s to prove each, 37 ms to verify, proofs of 1.69 MB, all accepted. Making the witness takes 1.18 s an image.
- With random weights and the draft parameters (`docs/measurements/m20.jsonl`), best of three runs:

| Shape | Operations | Weights | Multiplies | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `norm:192:14`: one normalization of 196 tokens of 192 channels | 1 | | | 147 | 227 ms | 19 ms | 449 kB | 304 MB |
| `vit:128:4:8:6:4`: near the small transformer | 76 | 1.3 million | 82 million | 2,322 | 637 ms | 22 ms | 1,602 kB | 1,220 MB |
| `vit:192:3:14:12:16`: DeiT-Tiny's | 148 | 5.7 million | 1,247 million | 1,772 | 8.1 s | 42 ms | 1,546 kB | 12.2 GB |

- **The whole of DeiT-Tiny's shape proves in 8.1 seconds.** The proposal's estimate, with existing layers in the place of the new ones, was 13.5 s and 15.3 GB.
- **Two thirds of its committed cells are rescales.** The layer normalizations hold 12%, the dot checks 6%, the matmul checks 5%, the softmaxes 5% and the divisions 4%. If this is to be cheaper, the rescale table is the place to look.
- **By the arithmetic in `MEASUREMENTS.md` such a proof is near 93 bits**, which is what the proposal expected of its size. That arithmetic is as unreviewed as it was.

### Things learned

- **A second modulus is cheaper than limbs.** The variance does not fit the field. Splitting every product into limbs was the plan. Checking the same equation on the lowest bytes took one constraint and two cells, and together with the field it settles numbers of up to 39 bits.
- **The end of int8 can be its own selector.** A saturated value says which side it is saturated on, so the bound on that side can be waived by a factor that is zero there. The rescale table's saturation has two selector bits, a distance and its limbs for the same job. This form there would save cells in the largest table there is. It was not tried.
- **What broke DeiT-Tiny was three channels.** With whole numbers up to 4, 189 of 192 channels have a 1.
- **A root from floating point needs its correction, and small tests do not show it.** Below 2^24 a float32 holds every integer. The first tests had no variance large enough for the correction to matter.

### What changed for the existing tests

- Six test files and two stored models' `model.json` name the arithmetizer.
- The trained transformer's tests run for both models.
- No negative test was changed or removed.

### Checking that the tests bite

47 removals or alterations, made in a copy of the repository: 27 in the prover and 20 in the Python package.

| Altered | Caught by |
| --- | --- |
| Either sum along a position left free; the whole sum or the divisor free to change along it, or the sum not compared with the running one | The altered columns; a channel normalized with another sum or divisor; a false sum |
| Either bound on the quotient, or the lookups of either distance | False quotients: one off, at either end of int8, and within where they are past it |
| Values not read; the root table not tied to the layer norm table; the divisor not the root's | Other values; another position's root; a divisor that is not the root's |
| The variance's equation in the field | A root that is right only modulo 256 |
| The same equation modulo 256, or its carry's lookup | Every root that is right only in the field |
| The bound that makes the root the largest | Roots too small by 1, 7 and 60 |
| The lookups of the sum's, the squares' or the root's limbs | A lowest limb that is not a byte and solves the equation |
| The table list: any width, no root table; each of the four bounds in the model | The table-list test and the bounds' tests |
| The reference or tinygrad's version with another root, rounding or width; the bounds in Python; parameters written, read back or compared wrongly; the rules of `ptq` | The by-hand test, exact fractions, tinygrad against the reference, the limits, the round trip, the run tests, the real normalization |

**Two things this turned up.**

- **Five of the prover's rules were at first caught only by the test that counts a table's columns and constraints.** That shows a rule is gone, not that it was needed. A forgery was written for each, in which all else holds, and each is accepted without its rule.
- **The correction of tinygrad's root could be removed unnoticed.** It is now a function with a test of its own, on numbers for which the plain root is wrong.

### Not covered

- A trained network that needs the channel scales. They are tested in a small network with random weights, and on DeiT-Tiny in the prototype only.
- DeiT-Tiny itself. Its class token and position embedding need constants, joining and taking part of a tensor, which are milestone 21.
- Variances between 2^33 and 2^36 in a proof. The bounds and the argument cover them.
- One training run.
- The removal checks were run on the prover's library tests and on `tests/test_layer_norm.py`, not on the whole suite.

## Milestone 21: the quantizer takes transformers

The fourth of the five milestones in [`TRANSFORMERS.md`](TRANSFORMERS.md). Until now each small transformer had a conversion to int8 of its own, two hundred lines in its training script.

### What was built

- **Three operations that compute nothing**, in the spec, the Rust model (`CopyOp`, `ConstantOp`) and the package: `st.concat`, `st.take` and `st.constant`.
- **A copy table and a constant table.** The first has one witness column and the second none. Neither has a constraint but its lookups.
- **`real.layer_norm`, `real.channel_dot`, `real.softmax_average`, `real.concat`, `real.take` and `real.constant`**, which compute in real numbers, can be trained, and are recorded for the quantizer.
- **Folding, decided once the model is recorded** (`real.fold_affines`): a batch normalization, or the offset of a layer normalization, goes back into the layer before it, forward into those that read it, past an average, or into a layer of its own.
- **`st.quantize` for all of these**, with a rescale put in where tensors at different scales are joined. How it works is in [`QUANTIZER.md`](QUANTIZER.md#transformers-since-milestone-21).
- **The training script of the small transformers** has no conversion left. The one it had is in `tests/transformer_conversion.py`.
- **A `deit` family in the measurement program**: `vit` with a class token and a position embedding.

### The exit test

`st.quantize` reproduces both small transformers. Two things were checked.

On untrained networks of two blocks, with either normalization and at two percentiles, every scale, weight, bias, gain, shift, table and wire is the one the conversion by hand gives. The reference differs from the script's old code in two places, both of them choices of the quantizer's: the stem is measured before its ReLU and not after, and the mean over the tokens keeps the tokens' scale.

On trained networks, with the reference still keeping the mean at a finer scale, and the stem measured before its ReLU in both. What measuring it after would have given these networks was not tried:

| | Real | By `st.quantize` | By hand |
| --- | --- | --- | --- |
| Batch normalization, 10,000 test images | 88.72% | 87.81% | 87.81% |
| 5,000 images kept out of training | 89.06% | 88.48% | 88.48% |
| Layer normalization, 10,000 test images | 87.63% | 87.54% | 87.54% |
| 5,000 images kept out of training | 87.86% | 87.98% | 87.98% |

Both are at the 99.9th percentile, which did best on the images kept out. There the two conversions chose the same scales. At the other three percentiles the two differ by at most 0.03 points.

### The trained models

The networks of milestones 19 and 20 were not kept in real numbers, so both were trained again, with the rewritten script and the same settings: 21 to 22 minutes each. They are not the same networks. The one with batch normalization lost 0.9 points to quantization where the last one lost 0.3, by either conversion, and is 0.8 points less accurate in int8 than the model it replaces. Each is a single run.

### Results

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`: clean. `cargo test`, in both profiles: 316 and 3 pass.
- `cargo check --no-default-features --lib`: the verifier still builds without the prover.
- `uv run pytest`: 1,337 passed, 20 skipped, all twenty "too slow on the emulator", in eleven minutes.
- The trained transformers, sixteen test images proved in one call with the draft parameters, all accepted. Batch normalization: 0.60 s to prove each, 33 ms to verify, proofs of 1.57 MB. Layer normalization: 0.65 s, 35 ms, 1.67 MB.
- With random weights and the draft parameters (`docs/measurements/m21.jsonl`), best of three runs:

| Shape | Operations | Multiplies | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| `vit:192:3:14:12:16`: as at milestone 20 | 148 | 1,247 million | 8.2 s | 39 ms | 1,560 kB | 12.3 GB |
| `deit:192:3:14:12:16`: DeiT-Tiny's, complete | 152 | 1,254 million | 8.2 s | 40 ms | 1,609 kB | 12.4 GB |

### Things learned

- **A check that always runs second hides the one before it.** Three of the loader's checks on shapes could be removed unnoticed. The tests did see a refusal, from a later layer that could not read the misshapen tensor. A test now has models in which nothing later would notice.
- **A test model in which everything is read once cannot tell a count from a one.** A constant's read count could be fixed at 1. A constant is now read twice in a test.
- **Saving is part of an experiment.** The first training run was lost because its weights could not be saved on a machine with no clang. The next one saved and read back an untrained network before it began.

### What changed for the existing tests

- Seven test files and the stored MobileNet's `model.json` name the arithmetizer.
- `test_an_activation_and_a_normalization_directly_follow_a_layer` had half its cases lifted: a batch normalization may now follow anything. That half is replaced by tests of where one is folded. The half about activations stands.
- The trained transformers' tests read the stored models with `st.load_quantized`. Their tests of the conversion by hand are gone with it, and the comparison with the quantizer is in their place.
- No test of a dishonest prover was changed or removed.

### Checking that the tests bite

58 removals or alterations, made in copies of the repository: 19 in the prover and 39 in the Python package.

| Altered | Caught by |
| --- | --- |
| A copy that does not read its source, or reads another tensor or element | False copies, copies from another place, any altered cell |
| A constant taken from the witness | A false constant |
| Read counts; the table list's order and kinds; the limits on joins, parts and models | Honest models of other shapes, the table-list test, the limits by hand |
| Declared shapes not checked | Models in which nothing later would notice |
| The reference or tinygrad's version along another axis, in another order or one element on; what is refused, compared, read back or batched | By hand, tinygrad against the reference, the run and round-trip tests |
| Folding: an offset lost, groups ignored, past a layer that pads or has an activation, back into a layer others read, two composed wrongly | The record against the model's own outputs, for each case |
| The quantizer's scales, weights and rescales | The parameters each layer should have, and the conversion by hand |

Six were not caught at first: the four above, a join's height and width read back from a saved model, and the limit on the scale of small scores. Each now has a test that fails without the rule.

### Not covered

- **A pre-trained transformer.** That is milestone 22.
- **The whole number for each channel** that `st.layer_norm` takes. The quantizer gives every channel 1.
- **tinygrad's CPU backend** with the new functions, which the development machine cannot run. CI covers it.
- **A join of tensors whose sizes differ by much.** It is held at the coarsest scale, and the small ones lose precision. The report shows it.
- **The soundness of the new tables** has had no review but this one, as with all the others.

## Milestone 22: DeiT-Tiny

The last of the five milestones in [`TRANSFORMERS.md`](TRANSFORMERS.md), and the first model here that was not trained for this project.

### What was built

- **DeiT-Tiny** (`examples/quantize_deit_tiny.py`), written with `stark_tinygrad.real`, and a reader for the published weights that runs nothing in the file and refuses an array that is missing, left over or of another shape.
- **Scales of least error** in `st.quantize`, as another way of measuring beside the percentiles.
- **Whole numbers for the channels of a residual stream** (`channel_numbers`). `real.streams` finds the streams and `real.hold_channels` divides the numbers out. The prover has taken them since milestone 20.
- **`examples/deit_tiny.py`**, which proves what the stored model says of any photograph.
- **A faster softmax for runs.** The reference is a loop written to be read, and a run went through it twice. A run now has a version without loops, held to the reference by a test. Making DeiT-Tiny's witness went from 4.1 s to 1.7 s.

Nothing in the prover, the formats or the spec changed.

### The exit test

| Imagenette, the model choosing among 1,000 classes | Real | int8 |
| --- | --- | --- |
| 3,925 validation photographs | 75.97% | 73.48% |
| 1,000 training photographs kept out of calibration | 76.40% | 73.30% |

2.5 points lost, where the limit was 5. The two models give the same answer on 3,448 of the 3,925. 100 other training photographs, ten of each class, chose the scales and the numbers.

Four validation photographs of four classes are proved by the test with the draft parameters. A score one lower, or one pixel different, and the proof is not accepted.

### Results

- `uv run pytest`, with the photographs and Pillow there: 1,363 passed, 20 skipped, all twenty "too slow on the emulator", in fifteen minutes.
- `cargo test` was not changed by this milestone and runs as part of that.
- Sixteen validation photographs proved in one call with the draft parameters, all accepted, twelve of them answered rightly: 9.4 s to prove each, 64 ms to verify, proofs of 1.94 MB, 13.1 GB at the most. Once for the model, 8.9 s to load it and 1.6 s for setup. Making a witness takes 1.7 s.
- Quantizing it takes about a minute, and the whole script, which decodes and measures 5,000 photographs, under four.

### How it was measured

- **The choices were made away from the validation set, but not blind to it.** Which way to size channels, and the largest number, were judged on the 1,000 photographs kept out. Validation accuracy was printed beside them and seen. The number 4 was chosen at milestone 20.
- **The network is checked against a second one.** The test suite has DeiT-Tiny written again in numpy from its authors' description, and with random weights the two agree. With the published weights it has the accuracy the prototype measured.

### Things learned

- **What suits small models misled.** On the networks trained here the percentile hardly mattered. Here the 99.5th gave 40% where the largest value gave 72%, on the photographs kept out.
- **The witness was slow for a reason that was not arithmetic.** Most of the time was a reference meant for reading, run twice. The rest is tinygrad planning each layer, about the same for a small model as for this one.

### What changed for the existing tests

None was changed. Tests were added to `tests/test_quantize_transformers.py` and `tests/test_softmax.py`.

### Checking that the tests bite

25 alterations of the Python code, made in a copy of the repository. The prover was not changed, so nothing in it was altered.

| Altered | Caught by |
| --- | --- |
| Least error: without the cutting, the worst scale, one batch of the samples, one scale off | Every scale tried one by one |
| A stream's numbers: not given to the normalization, always on, not from the sizes; a writer or a reader left as it was | The model held by channel against the model; a network with two large channels |
| What counts as a stream: with the input or the output in it, through an activation or a join of channels, read by anything, read by no normalization | The cases that are not one |
| The fast softmax: another rounding, another of equal scores | The reference |
| The published weights: pixels without the mean, queries and values exchanged, positions laid out the other way, the approximate GELU, a checksum or an array too many let through | The second network, and made-up files |

Two were not caught at first. No test ran a stream that a layer with weights reads beside the normalization. And the comparison with the second network allowed two parts in a thousand, which hid the approximate GELU, a difference of one part in ten thousand. They agree to one part in a million, and the test now asks for one in a hundred thousand.

### Not covered

- **The other 990 classes of ImageNet.** Imagenette's ten are thought easy ones. DeiT-Tiny's authors report 72.2% on all thousand; what the int8 model would have there is not known.
- **How a photograph becomes 224 x 224 pixels.** The proof is about the pixels.
- **Proving it in CI.** It takes more memory than a standard runner has, and the tests that do are skipped there. So are those that need the photographs.
- **A larger pre-trained model.** DeiT-Small is twice as wide, with four times the weights. Most committed cells go with the width, so it may need about twice the time and memory. That is a guess: it was not tried.

## The soundness audit's fixes

What was found, and what was done, is in [`SOUNDNESS_AUDIT.md`](SOUNDNESS_AUDIT.md). Learned on the way:

- **Counting lookups from the constraints beats counting them by hand.** Stwo's components say how many entries each row puts on the bus. The audit's own count, written by hand for each kind of table, had only the reads and would have needed an edit for each new table.
- **Two readers of one zip file can disagree in more ways than one thinks of.** Each way found was closed, and then the next was looked for. Accepting only the layout numpy writes ended that.
- **A guard can look tested and not be.** Five of the conditions on a zip file's layout could be removed with every test passing, because another condition refused the same files. Each now has a file that it alone refuses.
- **A tinygrad tensor can change and stay the same object.** `h += 1` does. Both recorders know a tensor by identity, so neither sees it. The comparisons after recording do.
- **Random files found what reading and hand-made files did not.** After the `.npz` reader was fixed by hand, 150,000 random files showed 750 it accepted that numpy refuses, one kind of which numpy reads as a pickle when allowed to. The list of things to refuse was never going to be complete. The rule that every byte belongs to a member, the directory or the end record is.
- **The first fix was wrong about real files, and only a real file showed it.** It refused a zip64 record unless the end record's fields were full. numpy writes one for any archive over 2 GiB, where they are not. No test had a file that size. One does now, run by hand.
- **numpy decides what a file is by its first bytes, and a zip reader by its last.** So bytes in front of an archive are a different file to each.
- **Two numbers from a file, added before they are compared, can wrap.** A rescale width of 2^32 − 1 passed the check in a release build and crashed the verifier later. A debug build would have stopped at the sum, which is why the tests, run both ways, never saw one answer.
- **Stwo's verifier panics on some altered proofs**, about one in 2,400 of those tried, at `vcs_lifted/verifier.rs` lines 132 and 143 and at `point.rs` line 50 of the constraint framework. The catch around it has been earning its place.
- **The two Fiat–Shamir papers attack protocols where the statement can know its own challenge**: a circuit whose values are not committed (GKR), or a statement the verifier generates by running a program. Neither is the case here, and the reason is in `SOUNDNESS_AUDIT.md`. The rule to keep is that the verifier's transcript holds the constraint system itself and never a program that makes it.

## Milestone 23: segmented proving, steps 1 and 2

The plan, and the owner's four decisions on it, are in [`SEGMENTED_PROVING.md`](SEGMENTED_PROVING.md).
Steps 1 and 2 change no format: each segment is a model as the prover already knows one.

**Step 1: cutting and running in Python** (`python/stark_tinygrad/chain.py`)

- `st.cuts(description)` lists the tensors a model may be cut at: the output of each operation after
  which no other tensor crosses.
- `st.segment(description, cuts=[...])` or `st.segment(description, max_elements=...)` gives a
  `st.Chain`. The budget makes each segment as long as it can be while its tensors, its input counted,
  stay under it, and never leaves a segment of joins, parts and constants alone.
- `st.run_chain(chain, x, run_dir)` runs the segments in turn and writes each one's witness and
  `io.npz` to `<run dir>/segments/NNN/`, holding one segment's values at a time. `Chain.write` writes
  each segment's model files to `<model dir>/segments/NNN/`.
- Tensors keep their names from the whole model, so a boundary has one name on both sides.
- `tests/test_chain.py` has 19 tests: the places to cut against a slow count, on the four stored
  models and 30 random ones; chains of random models against the whole model, with the boundaries in
  their files; each segment of a random transformer proved, and refused with its input or output
  changed; and each refusal. Each of the module's 16 conditions was removed in turn, and a test failed
  each time. Two did not at first, the budget itself and the rule for the last segment, and each got
  a test of its own.
- The stored DeiT-Tiny has 30 places to cut: after its convolution, its join and its add, after each
  block's two residual adds, and after its last normalization, its class token and its flattening.
- A stored transformer, cut in three, was set up, proved and verified segment by segment with the
  prover as it is, in about a quarter of a second each.

**Step 2: measuring** (`prover/examples/measure.rs`, `--segments N`)

The example cuts the model it builds where one tensor crosses, near N equal shares of its tensor
elements, and sets up, proves and verifies each segment in turn on the previous one's output. It
checks the chain's output against the whole model's where the whole model's witness fits in memory.
Its layer normalization now lowers the shift, and the gains with it, until the bound holds, so a
block can be built at any width; the models measured before are built as they were. Parameters
`unreviewed-draft-1`, 16 threads, random weights; the lines are in `docs/measurements/m23.jsonl`.

DeiT-Tiny's shape (`deit:192:3:14:12:16`):

| Segments | Cells | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 1 | 530 M | 7.9 s | 41 ms | 1.6 MB | 11.1 GB |
| 2 | 558 M | 7.8 s | 66 ms | 2.7 MB | 6.8 GB |
| 3 | 595 M | 7.8 s | 89 ms | 3.8 MB | 5.0 GB |
| 4 | 572 M | 8.2 s | 113 ms | 4.6 MB | 3.8 GB |
| 6 | 645 M | 10.0 s | 166 ms | 6.4 MB | 3.1 GB |
| 12 | 688 M | 13.5 s | 299 ms | 12.0 MB | 2.1 GB |

A block 1,024 wide with 16 heads, from one and two blocks in one proof:

| Tokens | Cells per block | Prove per block | Memory per block | One block with the stem and head |
| --- | --- | --- | --- | --- |
| 122 | 118 M | 1.3 s | 2.1 GB | 170 M cells, 3.0 s, 4.5 GB |
| 485 | 811 M | 16.1 s | 14.7 GB | 863 M cells, 25.1 s, 24.4 GB |

28 such blocks, 355 million weights (`deit:1024:16:11:28:16` and `deit:1024:16:22:28:16`):

| Tokens | Segments | Cells | Witness | Prepare | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 122 | 4 | 4.02 B | 43 s | 12 s | 67 s | 0.20 s | 6.3 MB | 22.6 GB |
| 122 | 7 | 3.78 B | 43 s | 9 s | 51 s | 0.34 s | 10.5 MB | 13.8 GB |
| 122 | 14 | 3.74 B | 43 s | 8 s | 57 s | 0.68 s | 18.0 MB | 8.2 GB |
| 122 | 28 | 3.74 B | 43 s | 8 s | 68 s | 1.35 s | 33.6 MB | 5.6 GB |
| 485 | 28 | 20.2 B | 174 s | 59 s | 539 s | 3.84 s | 36.0 MB | 27.8 GB |

The witness column is this crate's own integer forward pass on one thread. At 122 tokens each chain's
output was the whole model's. At 485 tokens the whole model's witness, 303 million tensor elements
with their hints, was not computed, and the check was not made; each segment's proof was accepted on
the previous segment's output.

Learned:

- **Memory falls with segments, but not to a share of the whole.** Each segment has fixed costs:
  twiddles, the byte tables, and here the whole model's weights, built in memory by the example.
- **Memory does not creep.** The process keeps what the first segment used, 2 to 12 GB as resident
  memory between segments, and every later segment peaks about as high as the first. One spike, 27.8
  GB against 22.7, was in the segment of the 485-token chain that holds the stem.
- **Segments cost cells, proof and verifying.** Each pays its own byte tables and an input table, and
  tables are no longer shared across segments: 5% to 30% more cells for DeiT-Tiny's shape cut in 2 to
  12. Each adds 1.2 to 1.3 MB of proof, and 50 ms of verifying at 122 tokens or 140 ms at 485. Larger segments can cost more cells than smaller ones, as 4 against 14 at
  122 tokens, because a table is padded to a power of two.
- **Proving time is minutes.** 28 blocks at 485 tokens prove in nine minutes, with three more for the
  witness on one thread.
- **The plan's estimates for width 1,024** were 1.6 times too high at 128 tokens and about right at 512.
  A wider block has fewer cells for each channel of each token: 940 at 1,024 by 122, where 192 by 196
  has 1,290.
- **Lookups were not counted**, only estimated at one for four cells. The 20 billion cells at 485
  tokens would be about 5 billion lookups, past the limit, so one proof of that model is not sound
  whatever the memory.
- **A test failed once and not again.** `test_the_segment_size_limit_is_the_provers` failed once with
  an error that began "Unic", reading `model.rs`, which is plain ASCII. Three further runs passed. It
  now reads the file as UTF-8, which removes any dependence on the locale. The cause is not known.

## Milestone 23: segmented proving, steps 3 to 6

The owner asked for the rest of the plan in the same pull request as steps 1 and 2, a commit for each
step. What was built departs from the plan in four places, which
[`SEGMENTED_PROVING.md`](SEGMENTED_PROVING.md#built) lists.

**Step 3: the chain commitment, the chain proof and their verification** (`prover/src/chain.rs`)

- A chain's `commitment.json` is schema 2: the shared fields once, and `segments`, each segment's whole
  schema 1 commitment, in order. Validation adds: 2 to 4,096 segments, each valid by itself, all under
  the chain's parameter set, each one's output the next one's input by name and length, and different
  names at the two ends.
- A chain's `proof.bin` is `STGC`, version 1, then postcard: the links, each a boundary's int8
  elements, and each segment's `proof.bin` as bytes. Only the encoding its contents give is read.
- `verify_chain` checks the counts, the public values' lengths and each boundary's, then verifies each
  segment against its entry on the boundary before it and after it, the statement's input and output
  at the ends, and stops at the first segment it refuses, naming it.
- The command line's `verify` tells a chain by `schema_version` and looks at a proof file's size before
  reading it.
- 13 tests in `chain.rs` and 2 on the command line. Each of the 28 conditions was removed in turn in a
  copy, and a test failed each time. One was first tried against text the formatter had moved, and when tried again was caught too.

**Step 4: `setup` and `prove` for a chain** (`prover/src/main.rs`)

- A chain's model directory holds `segments/000` and on, each a model directory, and no `model.json`;
  anything else there is refused. `setup` sets each segment up in turn, writes its `commitment.json`,
  prints its cells, and writes the chain's.
- `prove` prepares one segment at a time for every run, skips a segment whose `proof.bin` is accepted
  for its `io.npz`, checks that each segment's input is the previous one's output, and writes each
  run's chain proof.
- `tests/test_chain_prover.py` drives the binary: 6 tests, of setup, of several runs in one call
  giving the proofs that one at a time gives, of a stopped run going on, of segments that do not meet,
  of model files that are not the commitment's, and of the layout. Each of 8 conditions was removed in
  turn, and a test failed each time. One did not at first: a stopped run would have kept a proof that
  read well but was another run's. The test now plants one.

**Step 5: the Python API** (`bridge.py`, `chain.py`)

- `st.setup` takes a chain, `st.run_chain` also writes the chain's `io.npz`, `st.prove_chain` proves
  it, `st.verify` takes a chain's commitment, and `st.check_commitment` recomputes a chain's
  commitment and names the segment that differs, as `segments[1].preprocessed_root`.
- A chain of one segment is written, run and proved as a model, so the same calls work at any size.
- `tests/test_chain_api.py` has 4 tests, and the README an example of a chain that its test runs. Each
  of 8 conditions was removed in turn, and a test failed each time.

**Step 6: the exit test**

- **DeiT-Tiny in four segments**, cut after blocks 2, 5 and 8, through the whole command line, gives
  the whole model's output, is accepted for it and refused for another, and its commitment checks
  against its files. It takes 25 s and is a test, `test_deit_tiny_proved_in_four_segments`. It needs
  12 GB of memory where proving DeiT-Tiny in one piece needs 24, so it runs on GitHub's runners,
  which the single proof does not.
- **28 blocks 1,024 wide**, with `measure.rs`, which now builds each chain's commitment and proof and
  verifies them with `verify_chain`, as the command line does:

  | Tokens | Segments | Cells | Witness | Prepare | Prove | Verify the chain | Chain proof | Peak memory |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 122 | 7 | 3.78 B | 43 s | 8 s | 49 s | 0.38 s | 11.3 MB | 13.8 GB |
  | 122 | 28 | 3.74 B | 43 s | 8 s | 65 s | 1.44 s | 37.0 MB | 5.7 GB |
  | 485 | 28 | 20.2 B | 175 s | 60 s | 539 s | 3.96 s | 49.4 MB | 28.0 GB |

  Both are under the plan's 40 GB, and memory does not grow with the number of segments. At 122 tokens
  each chain's output was the whole model's; at 485 the whole model's witness is too large to compute
  for that check. The chain proof is the segments' proofs and the boundaries: 13 MB of the 49 at 485
  tokens are boundaries.
- **Not done:** the 28-block model through the command line. Writing its files from Python and running
  it in tinygrad was not tried; `measure.rs` runs the same library calls in one process. The command
  line's own memory while proving a chain was not measured either. The DeiT-Tiny test asks for a
  machine of 12 GB; in `measure.rs` its four segments peak at 3.8 GB.

## Milestone 24: text encoders, step 1

The plan, and the owner's decisions on it, are in [`TEXT_ENCODERS.md`](TEXT_ENCODERS.md). Step 1 is
Python only; nothing here can be set up or proved yet.

**The four operations** (`quant.py`, `trace.py`, `export.py`, `run.py`, `evaluate.py`)

- `st.product(a, b, shift=)`: `a * b`, rescaled and saturated.
- `st.rotary(x, cos, sin, shift=, half=)`: `cos * x + sin * x'`, where `x'` is the partner channel
  in each run of `2 * half`. `cos` and `sin` are int32 of up to 15 bits, with the sine's sign folded
  in.
- `st.softmax_average(..., mask=)`: a uint8 matrix of queries by keys, part of the model. The
  largest score, the weights and the total are over the kept keys alone, and each query keeps one.
- `st.embedding(ids, rows)`: the model's input is token ids, int32, and this is its first layer and
  the only reader of the ids. `st.export(model, (tokens,), vocab=V)`, and `model.json`'s first
  tensor carries `vocab`.
- The gather of an embedding is done in numpy everywhere. tinygrad's indexing sums over every row of
  the table, tens of billions of operations for Laya's; and a compiled batch function cannot hold a
  numpy step, so batched evaluation takes it before the compiled part and starts from its output.

**The real-number side and the quantizer** (`real.py`, `quantizer.py`)

- `real.embedding`, `real.product`, `real.rotary`, `real.rotary_numbers`, `real.window_mask`, and
  `mask=` on `real.softmax_average`.
- `st.quantize` takes token ids as samples. An embedding's scale is from its whole table, so that no
  row is cut; a rotary's integers are at scale 14; a product is scaled as a channel dot.
- A layer normalization may now begin a residual stream: ModernBERT's does, after the embedding.
  Its gains are divided by the channels' numbers.

**Laya** (`examples/laya.py`)

Its decision model in real numbers, at any size, reading its published weight names. Held to its
reference implementation, Hugging Face's ModernBERT with Laya's head in PyTorch, on a small one with
random weights: `tools/laya_reference.py` made `tests/data/laya_reference.npz` with PyTorch 2.16.0
and `transformers` 5.27.1 in a scratch environment; neither is a dependency. The example matches it
to within 1e-7.

Learned:

- **A reference can fail to test what it is meant to.** With weights as small as initialization
  gives, attention is nearly an even average, and the first reference barely moved when the rotary
  was paired wrongly: 5e-6. Queries and keys 25 times larger make attention sharp; then a wrong
  pairing, window, set of global layers or rotary base each move the scores by 1.3e-4 to 1.7e-3,
  against 7e-8 for the right model. Tests hold that.
- **tinygrad's `LayerNorm` ignores its gains when it has no offsets.** The example first removed the
  offsets of ModernBERT's normalizations, which have none, and the quantizer's check of its record
  caught the difference. `real.layer_norm` now refuses such a layer.
- **Offsets of zero were recorded as offsets.** Where an add reads a normalization, as the residual
  stream does, an offset step cannot be folded into anything and became a convolution of its own: an
  extra rounding after each of ModernBERT's 57 normalizations. Offsets that are all zero are now
  none.
- **Small Laya in int8**, random weights with that sharp attention, least-error scales and numbers
  up to 4: its scores correlate above 0.98 with the real model's, and it gives the same top token
  for 12 of 16 inputs. That checks that the int8 model follows; accuracy is step 2's, on Laya's own
  weights.

## Milestone 24: text encoders, step 2, the measurement

Laya's decision model in int8 against the same model in real numbers, with Laya's own weights
(revision `ed6524f5`, `model.safetensors` SHA-256 `891102d3…8cbc8d86c`). On 2026-12-18.

**Int8 is not enough for Laya.** As the plan decided, it is kept for now; this is the report.

**How**

- **Questions:** `tools/laya_questions.py` builds 460 decision questions from pools of sentences whose
  answers are known by construction: routing a support ticket (90), its urgency (90), whether its
  writer is angry (90), a review's rating (50), whether it reports a delivery problem (50), a fact
  checked against a passage (50) and a message's emotion (40). Each is exactly 128 tokens, built as
  Laya's `build_sequence` builds them, with the sentences the answer rests on checked to survive the
  cut. Another 460, from another seed, were the calibration samples.
- **The real model checked:** `tools/laya_reference.py --laya` scored all 460 with Hugging Face's
  ModernBERT and Laya's head in PyTorch. `examples/laya.py` in tinygrad agrees: the largest
  difference at an option's marker is 3e-4 on scores up to 21, and the chosen option is the same for
  all 460.
- **The int8 model:** `tools/measure_laya.py`, one model for each of the three question types,
  quantized with `st.quantize` at least-error scales on 32 calibration questions of that type, and
  measured on all the held-out questions of that type.

**What the real model gets right** on these questions: 81% of the yes-or-no ones (anger 100%,
delivery 62%, fact checks 66%), 90% of the choices (emotion 100%, routing 86%), 59% of the scores
(ratings 70%, urgency 52%). These are its own errors, and the baseline.

**What int8 gives**

| Type | Questions | Real right | Numbers | Same choice as real | Int8 right | Probability off by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yes or no | 190 | 81% | 1 | 71% | 53% | 0.44 |
| | | | 4 | 75% | 58% | 0.26 |
| choice of 4 | 130 | 90% | 1 | 31% | 32% | 0.64 |
| | | | 4 | 62% | 59% | 0.46 |
| score of 4 or 5 | 140 | 59% | 1 | 23% | 26% | 0.50 |
| | | | 4 | 36% | 36% | 0.43 |

"Probability off by" is the mean, over questions, of the largest difference in any option's
probability, with Laya's temperatures. A yes-or-no question agrees half the time by chance.

**Where it goes wrong.** The residual stream's error, relative to its size, with numbers up to 4:
18% after the first layer, about 33% after the fifth, 64% to 81% after the ninth, and 99% from the
twentieth on. The final scores are uncorrelated or barely correlated with the real ones (0.46 to
0.60 at the markers). Three causes, in order:

1. **Very large values in the middle of the encoder.** At layer 10 the gated feed-forward layer's
   values reach the hundreds: the product and the residual stream go to scale 0, where an ordinary
   value of about 1 is 0 or ±1. The stream's error goes from 35% to 73% in that one layer and does not
   come back.
2. **The spec allows only small numbers at this width.** A layer normalization's variance must fit in
   36 bits, so the squares of the numbers of 1,024 channels can add up to about 4,160, an average of
   about 2. With numbers up to 16 they added to 21,529, and the head's first normalization was
   refused; numbers up to 64 are refused the same way.
3. **Laya's head.** Its attention scores are 81% to 94% saturated, and its residual stream up to 49%,
   at scale 0.

**Found and fixed on the way**

- **The embedding lost almost everything** at one scale: Laya's table has entries up to 2.27, in the
  special tokens' rows, and a typical entry of 0.044, one or two int8 steps. Its error was 103%.
  Read only by a layer normalization, as in ModernBERT, each row is now stretched to fill the int8
  range, which changes nothing the normalization computes. The first normalization's error went from
  15% to 7%.
- **Two limits of the machine, not the package:** the quantizer holds every tensor of a batch, and
  Laya has about 900, so batches of 2 fit in 10 GB of GPU memory; and tinygrad's NV backend refuses one
  of the least-error kernels at this size ("0x3880 does not fit"), which its CUDA backend runs. A
  quantization of the full model on 32 questions takes five to six minutes.

**What would be needed**, none of it in this milestone: wider numbers for the residual stream and
the gated product, item 6 of [`REAL_MODELS.md`](REAL_MODELS.md); or a layer normalization with
more room, so that numbers of 16 or more fit 1,024 channels; or both. Each is a change to the
quantization spec. The measurement can be rerun as it is once one exists.

## Milestone 24: text encoders, step 3, the product

On 2026-12-18. The product of two tensors, element by element, in the prover: the gate of a gated
feed-forward layer.

**What was built.**

- `ProductOp` in `model.rs`, read from a `product` entry of `model.json`: two tensors of one shape, a
  shift of at least 1, and a table. The bound takes both sides at -128, so the accumulator is at most
  2^14 and the quotient needs at most 9 signed bits at a shift of 7.
- A `product` table in `air.rs`, a row for each output element: it reads `a` and `b`, commits to `acc`
  with the one constraint `acc = a · b`, and puts `acc` on the bus for a rescale table, which takes
  accumulators over the bus as it does for a scaled add. Products share one table, which has no
  parameter. It comes between the scaled add tables and the softmax tables.
- The prover's trace keeps a product's three columns beside an add's, in `AddTrace`, which gained an
  `acc`. The product table's `acc` is the witness's accumulator, as the rescale table's is, so a
  witness whose accumulator is not the product is refused by the product table's constraint.
- The arithmetizer name is now `m24`, for the whole milestone. The example models' `model.json`
  files were changed to it; nothing else in them changed.

**Why a column and not an expression.** A scaled add puts its sum on the bus as an expression over
its two values, with no column. A product there would be an expression of degree 2, and the lookup
pairs two entries into one constraint, which would then be above the framework's degree bound. One
committed column with a constraint of degree 2 costs a column per product row.

**Tests.** In the prover: a product by hand, including every int8 value against a few others; the
table list's order and links; an honest square and an honest gated layer, with either way of
proving the dense layers; every hint and every column of the product table altered alone; an
accumulator that is not the product, with the rescale and output that follow, refused by the
constraint, and caught by the bus where the product table hands on the true product; an operand
altered to make a false product come out, caught by its read; every element's first operand taken
from the next element, with everything after it consistent; the two operands exchanged between the
columns; and a commitment with other tables for the product. On the command line,
`tests/test_product_proof.py`: a gated model with two products, set up, proved and verified on each
device but the emulator; altered values; and a description that the spec cannot prove, refused at
setup.

**Removal checks.** 14 conditions removed or altered in turn, in a copy of the repository: the
constraint, the constraint with `a · a`, each read, both reads of one tensor, the rescale's link, the
table's place and kind, the bound, the definition, the refusal of a shift of 0 and the check of the
shapes. 13 were caught on the first run. The one that was not changed the definition only where an
operand was 3, which no test multiplied; a sweep over every int8 value was added to the test by hand,
and the change and a broader one were then caught. The definition is the prover's own witness, not a
condition the verifier relies on.

**Not done in this step.** A product is not measured in `measure.rs` yet, and the search for second
answers is step 7's.

## Milestone 24: text encoders, step 4, the mask

On 2026-12-18. A softmax over the keys a mask keeps, in the prover: attention to tokens at most 64
away, in Laya's local blocks.

**What was built.**

- `SoftmaxOp` gained `mask`, queries by keys, the same for every group, read from `weights.npz` when
  the operation in `model.json` has `"mask": true`. `with_mask` refuses a mask of another size, an
  entry other than 0 or 1, and a query that keeps no key; loading also refuses a mask of another
  shape, so one stored keys by queries is not read as another mask.
- **No new constraint**, as the plan expected. The softmax table already has a flag on each cell, and
  a cell whose flag is off reads no score, looks up no weight, emits none, and is not counted or
  totalled. The dot check table that proves the weighted sums already multiplies each cell by its
  flag. The mask turns off the softmax table's flag where a key is dropped, the dot check's flag on
  the same weight, and the read of that score in the scores' read counts.
- The honest witness takes the largest score, its key and the weights over the kept keys, and gives
  a dropped key a weight of 0. The prover's trace adds up the count and the total over the kept keys
  only, as the constraints do, and the exponential table's uses leave dropped cells out.

**What a dropped key's weight is.** A cell the mask drops is not read, so the weight `witness.npz`
gives it is not part of what is proved, as a spare cell's is not. The Python test shows this: that
weight altered alone is accepted, and a total that counts it is not.

**Tests.** In the prover: honest masks with every number of scores to a table row, against the
softmax by its definition, which now takes a mask; a mask that keeps one key for each query, whose
output is that key's value; read counts and weights where the mask drops a key; the largest score
claimed from a dropped key, with the dropped key or any kept one selected; a weight on a dropped key,
with the average and output that follow; the softmax over every key claimed for the masked model,
and the reverse; masks refused; and another mask, or none, with the same table list and another
root, neither's proof verifying under the other's commitment. On the command line,
`tests/test_mask_proof.py`: a masked attention block set up, proved and verified on each device but
the emulator; what export and setup write; the commitment of another mask; and masks written by hand
that setup refuses.

**Removal checks.** 10 conditions removed or altered in turn, in a copy of the repository: each of
the three places the mask turns a flag or a count off, and all three at once; the refusal of a query
with no key, of other numbers, and of another shape; the honest witness's choice of the largest
score and its zero weights; and the query a row of scores belongs to. 9 were caught on the first
run. The shape check, replaced by a check of the length, was not: the test's mask of another shape
also had another length. A mask stored keys by queries was added to the test, and the change was
then caught.

**Not done in this step.** Scores are still computed for every key, masked or not, as the plan says.

## Milestone 24: text encoders, step 5, the rotary

On 2026-12-18. Rotary position encoding in the prover, as the plan chose it: a table of its own.

**What was built.**

- `RotaryOp` in `model.rs`, read from a `rotary` entry of `model.json` and its `cos` and `sin` in
  `weights.npz`, int32 of the input's shape. Channels are paired in runs of `2 * half`, channel `i`
  of a run with `i + half`. It refuses integers above 2^15 − 1 in size, integers of another shape or
  type, pairs that do not fill the channels, and a shift of 0. The bound takes the largest
  `|cos| + |sin|` of any element against an int8 of 128.
- A `rotary` table in `air.rs`, a row for each element: it reads the element and its partner from
  the one tensor, at its own index and at a preprocessed partner index, holds the row's cos and sin
  as preprocessed columns, and commits to `acc = cos · a + sin · b` with that one constraint. A
  rescale table takes `acc` over the bus. The table comes after the product tables and before the
  softmax tables.
- Each element of the tensor a rotary reads is read twice, once at its own row and once at its
  partner's, and its read count says so.
- The trace keeps the element, its partner and the sum in the columns a product uses.

**Tests.** In the prover: a rotary by hand, including the pairing for two values of `half`,
rounding and every refusal; an honest quarter turn, where -(-128) saturates, and a dense layer
followed by a rotary with random integers, against the definition; every hint and every column
altered; a sum that is not the sum, refused by the constraint, and made to come out with an altered
partner, caught by the partner's read; every element paired with the wrong channel, with everything
after it consistent; other integers, and another pairing, as other models; and a commitment with
other tables. The table list's order, including a rotary of an earlier operation than a product's.
On the command line, `tests/test_rotary_proof.py`: a convolution and a rotary with real angles at
the quantizer's scale of 2^14, set up, proved and verified on each device but the emulator; the
proved sums against the definition; what setup writes; another set of integers as another model;
and descriptions written by hand that setup refuses.

**Removal checks.** 13 conditions removed or altered in turn: the constraint, without its sine, with
the integers exchanged; the partner's read; the pairing; the rescale's link; the table's place and
kind; the bound on the integers, on the pairs and on the integers' shape; the accumulator bound; and
the read counts. 12 were caught on the first run. The one that was not ranked rotary tables with the
product tables: the test's list out of order was also out of order by its operations. A case where
only the kinds' order decides was added, and the change was then caught. The order is the table
list's one form, not a condition the proof's soundness rests on.

**Two mistakes in tests, found while writing them.** A hand-worked output read element 1 as channel
1 where it is channel 0's second position, and an altered column of the quarter turn was expected to
break the constraint, where cos is 0 and only the read can catch it. Both tests were corrected, and
the second checks the read.

## Milestone 24: text encoders, step 6, embeddings and token ids

On 2026-12-18. An embedding in the prover, and token ids as a model's input.

**What was built.**

- `EmbeddingOp` in `model.rs`, read from an `embedding` entry of `model.json` and its `rows` in
  `weights.npz`, int8 of (vocabulary, channels), at most 2^26 entries. A model's input is token ids
  exactly when embeddings read it: then only embeddings read it, they read nothing else, and they
  have one vocabulary. `model.json` must say so on the first tensor, with `vocab`, and nowhere else.
- Two tables in `air.rs`. An **entries** table for each embedding, a row for each entry, its key
  `channel × vocab + id` and its value preprocessed, and how often it is looked up as a witness, as
  for an activation table; a padding row's multiplicity must be zero, or its key and value of zero
  would be an entry. An **embedding** table, shared, a row for each output element: it reads its
  token's id from the input, looks up `(base + id, value)` with `base = channel × vocab`
  preprocessed, and emits the value. The entries take the last free kind of bus tuple.
- **The key's layout.** With the channel first, the key is a preprocessed base plus the id, of degree
  1, and embeddings can share a table. With the id first, the key would be the id times a number of
  channels, which differs between embeddings and would have to be a preprocessed column: degree 2 in
  a lookup. A side effect: an id outside the vocabulary has no entry in its last channel, if too
  large, or in its first, if negative, so every token's lookups cannot all hold.
- **The statement.** The public input is int32 in the prover's types. The commitment's
  `public_input` states the vocabulary's size, and the verifier rejects an id that is negative or not
  below it, as it rejects an int8 value out of range. A model of ids binds the word `ids`, the size
  and each id whole to the transcript; an int8 model's transcript is as it was. `io.npz` and
  `witness.npz` hold ids as int32, which the readers require, and `PublicIo::load` checks the range.
- `st.verify` casts integer ids to int32 where no value changes, so ids as numpy makes them, int64,
  are the same statement; an id that does not fit is left as it is and refused.
- The chain is unchanged in what it proves: its first segment may take ids, and boundaries stay int8.

**Tests.** In the prover: honest embeddings with ids past int8, read counts, the entries looked up,
and two embeddings of one vocabulary sharing a table; an output that is not the id's row, with the
rest of the model consistent; the row of another token, with the id each row reads altered to
match; ids outside the vocabulary, refused by the verifier before it reads the proof, and a witness
for one; ids changed after proving; counts of entries moved, and a padding row of the entries used
as an entry; operations other than embeddings reading ids, embeddings reading other tensors, and
two vocabularies; ids given to a model of int8, and the reverse, including a proof of small ids
checked as int8; and commitments with a vocabulary on the output or of no tokens. The table list's
order and helpers for embeddings. On the command line, `tests/test_embedding_proof.py`: a model of
six ids of a vocabulary of 500 set up, proved and verified on each device but the emulator; what
setup writes; ids out of range through `st.verify`, one of which wraps to the proved id; ids
changed; altered values; int8 for ids and the reverse; and descriptions written by hand. The audit's
random `io.npz` files, `tests/test_npz_reads_as_numpy.py`, now run twice: on the int8 model and on a
model of ids, whose input is an int32 array.

**Removal checks.** 16 conditions removed or altered in turn: the verifier's range check, its
bounds at either end, and the binding of ids to the transcript; the read of the id and the lookup of
the entry; the padding rows' multiplicity; the three rules on which operations read ids; the checks
of `model.json`'s and `io.npz`'s ids; a vocabulary on the output or of no tokens; an embedding without
its entries table; and `st.verify`'s cast. All 16 were caught on the first run.

**Found on the way.** A check that a model of ids has an input of one dimension could never fail,
since an embedding refuses any other shape first; it was removed. Another operation reading the ids
cannot be written in `model.json` past its own shape check, so that refusal is tested in the prover,
where a model is built directly.

**Not done in this step.** The cost of the entries table at Laya's size, 51.6 million entries, is
measured in step 7.

## Milestone 24: text encoders, step 7, the exit test

On 2026-12-18.

**Small encoders, as chains.** `tests/test_text_encoder_chain.py` takes four random models of text,
with an embedding of token ids, rotary on queries and keys, softmaxes with masks and without, gated
products and residual adds, from `st.export` through `st.segment` into two segments or more, setup,
`st.run_chain`, `st.prove_chain` and `st.verify`. Each gives what `st.evaluate_batch` gives, and other
ids or another output are not accepted. `st.run_chain` cast a numpy input to int8, which would have
turned ids above 127 into others; it now checks ids against the vocabulary and keeps them as int32.

**ModernBERT-large's shape.** `measure.rs` gained `modernbert:WIDTH:HEADS:TOKENS:DEPTH:INTER:VOCAB`: the
embedding of 50,368 tokens and its layer normalization, 28 blocks with rotary on queries and keys, a
window of 64 tokens in two blocks of three, the gated feed-forward layer of 2,624 channels, a last
normalization, the mean of the tokens and a dense layer to 3. Random weights, 395 million of them. A
chain's first cut is after the embedding and its normalization. With the `unreviewed-draft-1`
parameters, on 16 threads:

| Tokens | Segments | Cells | Prove | Prepare | Witness | Verify the chain | Proof | Peak, the largest segment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 8 | 5.6 billion | 112 s | 18 s | 45 s | 0.43 s | 12.0 MB | 17.2 GB |
| 512 | 29 | 28.3 billion | 745 s | 83 s | 184 s | 4.3 s | 52.5 MB | 31.2 GB |

At 128 tokens the chain's output is the whole model's. At 512 the model is past the size at which the
measurement holds the whole model's witness to compare, and the comparison was not made. A block at 512
tokens proves in about 26 seconds with a peak of 27 to 31 GB, close to the plan's estimate of 33 GB;
at 128, four blocks to a segment take 14 seconds and 17 GB. The witness is this crate's own integer
forward pass on one thread, a yardstick and not an engine.

**The embedding's table, split.** As one table, the 51.6 million entries, 2^26 rows, could not be
proved within 44 GB: a segment holding the embedding and one block was stopped at that limit. Measured
on smaller vocabularies, the embedding's segment took 4.5 GB with a table of 2^21 rows and 17.5 GB with
one of 2^23, with the library's own part of the proof the most of it. That is the cost the notes of
milestone 9 found: the proof library holds its quotients at the height of the tallest table, for each
sample point, whatever the cells. At 2^26 it would be about 140 GB, where the plan had estimated 10.
With the owner's agreement each embedding's entries are now tables of at most 2^22 rows, part p holding
the keys from p · 2^22, all under the embedding's one bus id, and the commitment's `entries` gained
`part`. The embedding's segment then proves in 16 seconds with a peak of 16.4 GB. The four conditions
of the split were removed in turn; three were caught at once, and the rule that parts are numbered
from 0 in order was caught once a list with a part skipped was added to the test.

**The search for second answers** gained the product and the rotary: 108 and 116 cases, none with a
second answer. See the audit's section on this milestone.

**Not done.** One text through Laya's real weights, proved, was the exit test's third item if step 2
passed. It did not: int8 is not enough for Laya, and that waits for wider numbers.

## Laya at 512 tokens

From 2026-12-21 to 2026-12-22. The reports are in [`LONG_TEXTS.md`](LONG_TEXTS.md), as those of
milestone 25, padding, the second head and wider attention are in their own plans. What is worth
knowing beyond that work:

- **The largest segment decides the peak, so cut for it.** Cutting at the places nearest to equal
  shares let the cuts drift, and left one segment 29% larger than a block. `tools/prove_laya.py` now
  makes the largest segment as small as it can be.
- **A child process's peak memory starts at its parent's** on Linux, as `ru_maxrss` reports it. A
  prover started from a Python that has held 14.7 GB never reports less. Setup alone peaks at 13.1.
- **`measure.rs` reports a higher peak than the command line reached.** For ModernBERT-large's shape at
  512 tokens, padded, it reports 36.2 GB, and the command line proved Laya's chain, with the head on
  top of that shape, at 29.5. In `measure.rs` the memory in use before a segment grows along the
  chain, from 1 to 17 GB. That this is the whole difference was not checked.
- **The self-check needs no loop over scores.** Export compares every layer with the spec's reference.
  At 512 tokens that was the slow and large part, until the channel dot got a form without loops, held
  equal to the reference by a test, and each layer was compared and let go in turn.
- **Quantizing two question types in one process ran out of GPU memory**, from what the first left
  behind. One process for each type avoids it. What held the memory was not found.
- **Agreement with the real model depends on how sure the real model is.** On filler the integer
  model's error was no larger, but score questions agreed 70% of the time against 86%, because the
  real model's own choices were closer.
- **tinygrad's `CUDA` backend works on this machine now.** The list of backends under milestone 1 says
  it did not. All of this was measured with it.

## A small language model: SmolLM2, step 1

From 2026-12-22 to 2026-12-23. The report is in [`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md#step-1-measured).
What is worth knowing beyond it:

- **tinygrad 0.14.0's `tinygrad.llm.model` does not import from an installed copy.** **Run.** It
  imports `tinygrad.llm.kernels.amd`, and the release's `pyproject.toml` lists `tinygrad.llm` among
  its packages but not `tinygrad.llm.kernels`. The file is in the source at the pinned commit.
  `tools/measure_smollm2.py` reads that one file from a checkout with `git show` and gives it to
  Python as the missing module. tinygrad is not changed.
- **Its `Transformer.generate` fails on the `CUDA` backend** with "CUDA Error 1, invalid argument",
  where the compiled function's kernels are put in one graph. **Run.** With `JIT=2`, or on `NV`, it
  works. The cause was not looked into.
- **Its rotary pairs a channel with the one half a head on**, as Hugging Face's Llama does and as
  `real.rotary_numbers` does. **Run.** Its GGUF loader rearranges the weights to that, so weights
  from a safetensors file go in as they are.
- **Its `Transformer` holds keys and values in float16.** **Read**, and seen: the example's scores,
  in float32, differ from its by up to 0.07 where the largest score is 41.
- **RMS normalization is a layer normalization of twice the width.** A tensor joined to its own
  negation has a mean of zero and the tensor's mean square. The negation is `-2x + x`: a
  convolution with a weight for each channel, then an add. A convolution that an add reads is wide,
  so the negation is as wide as the stream, and a join's parts must be of one width. A layer
  normalization of 1,152 channels still takes 16 bits.
- **One position can set the scale of a whole stream.** SmolLM2 has a very large value at the first
  token, in one channel, as other language models are reported to. "Least error" holds it, since
  cutting it would cost more squared error than anything else, and the model needs it: with it cut,
  the model is useless. The scale that holds it is too coarse for every other position. Laya's
  stream had large channels, not a large position, and 16 bits held it.
- **A kernel is compiled for every shape the first time**, and a model of 968 operations has many.
  The first quantization of four texts did not finish in 28 minutes. With the kernels in tinygrad's
  cache, 12 texts took 8 minutes.
- **`st.quantize` ran out of 55 GB on 50 texts at four to a batch, twice, and used 14.7 GB on 48.**
  It was in `_least_error_sizes`, with the main process at 6.6 GB, so the rest was outside it.
  The last batch of 50 has two texts, which is a new shape for every kernel. Whether that is the
  cause was not checked.
- **The model's output is 49,152 scores at each of 128 positions**, 25 MB a text in float32. The
  check that the record gives the model's outputs holds all the samples' at once, in float64 and
  more than once: 13 GB for 48 texts.

## A small language model: SmolLM2, step 2

On 2026-12-23. The report is in [`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md#step-2-measured). What is
worth knowing beyond it:

- **The layers as large as the vocabulary set the memory, not the blocks.** **Run.** Proved alone,
  the output layer, one convolution of 576 channels to 49,152 at 128 positions, peaks at 22.8 GB and
  takes 26 to 32 seconds. A segment of three and a half blocks peaks at 13.4 GB. The embedding with
  the first attention layer peaks at 14.4 GB.
- **`max_elements` counts tensor elements**, and an embedding's output is small: 73,728 elements
  here. What it costs is its table. `tools/prove_laya.py` cuts after the embedding's normalization
  for the same reason. A segment's cost follows its elements only among segments of blocks.
- **An embedding is not "an operation that computes something"** to `st.segment`, so a cut at its
  output is refused. The first place to cut after it here is the end of the first attention layer.
- **A proof was about 2 MB a segment here**, where Laya's were about 1.2. The output layer's, of one
  operation, is 1.0 MB, and the first segment's 2.9. Why these are larger was not looked into.
- **`load_quantized` takes 22 seconds** for 968 operations: it exports the model again and holds
  each layer to the reference.
- **The wheel's package is the repository's**, file for file, at `bcfdf9d`. **Run**: a comparison of
  the two folders found no difference. So the model quantized in step 1 is what the wheel would have
  made, though quantizing was not repeated with it.
- **The reply was made from the sums before rounding**, and the proved int8 scores agree with it as
  far as they can: the reply's token always has the largest score, and shares it at 12 of 177
  positions.

## A small language model: what the accuracy plan found

On 2026-12-23, for [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md). Nothing was built.

- **SmolLM2's large value is written by block 11's feed-forward layer, at the first position
  alone**, and mostly taken away by blocks 28 and 29. **Run**, on the real model. It is in that
  layer's gated product and output as well as in the stream, so three kinds of tensor have their
  scale set by one position.
- **What the first position gives the others is not large.** Its normalized values, keys and
  values are of the others' size. So it can be a constant in the tensors the attention reads.
- **Step 1's guess at the cure was wrong on both counts.** A wider stream is not needed if the
  first position is not computed, and a scale for each weight row gives less than wider weights at
  one scale: 94.9% against 99.0%, simulated.
- **Nothing in the prover's constraints depends on a weight's width.** **Read.** A weight is a
  field element in a preprocessed column. Int8 is in the types, the file checks and the quantizer.
- **A rescale's shift is a constant of its table**, in the constraint and in the number of bytes
  the remainder is split into. **Read.**
- **Int8 at one scale leaves most of this model's weights three bits.** 74% are below 8 in size
  and 0.013% are 64 or more.
- **The feed-forward layer's output convolution is where the weights' width matters most, and it
  is the layer whose bound is full**, since it reads the widest tensor. With it alone at int8 and
  the rest at 12 bits, 88.6%.

## A small language model: the first position as constants

On 2026-12-23, step 1 of [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md#step-1-measured).
What is worth knowing beyond the report:

- **A kernel that joins many tensors costs tinygrad far more than their number.** **Run**, on CUDA
  at the pin, with nothing but the stack: 125 rows 3.7 seconds and 0.3 GB, 250 rows 8 seconds and
  0.4 GB, 500 rows 103 seconds and 25 GB. The quantizer's comment on masks already said that a
  kernel reading hundreds of buffers stalls one backend; the stack of errors was the same thing.
- **tinygrad 0.14.0 prepares new kernels in a pool of processes**, one for each processor thread
  unless `PARALLEL` says otherwise. **Read**, in `tinygrad/engine/worker.py`. So a kernel that
  takes too much memory takes it outside the process that asked, which is why the quantizer's own
  process stayed near 7 GB. Fewer processes did not help: one kernel was the whole of it.
- **The kernel's log shows which process grew.** `journalctl -k` lists each process of the group
  with its size when one is stopped for memory. That is what showed one process at 48 GB.
- **At position 0 the attention is the position's own value.** A softmax over one key is 1,
  whatever the query and the key. So the constants need no rotary and no scores: each block's is
  the stream after the normalization, and the stream goes on by the value and output convolutions
  and the feed-forward layer.
- **A join of a constant with a computed tensor may cost a convolution.** A constant's scale is the
  finest that holds it, with no choice, and a join is at its coarsest input's scale. In five blocks
  of thirty the constant is the coarser, at scale 4 where the normalization's output has 5, and
  the quantizer adds a convolution for each channel to bring the output to it. **Read**, in the
  quantized model's files.
- **The simulation's rounding of the stream alone was too kind.** It gave 99.8% for remedy 1, and
  the integer model lost 5 points more than its weights account for. What the simulation leaves
  exact, the int8 tensors inside a block, is where those are.

## A small language model: wide weights in Python

On 2026-12-23, step 2 of [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md#step-2-measured).
What is worth knowing beyond the report:

- **Nothing in the Python arithmetic knew a weight was int8.** **Run.** The reference works in
  int64 and the tinygrad functions cast weights to int32, so wide weights needed the checks, the
  quantizer and the files, and no change to how a layer is computed.
- **Two losses that overlap look smaller than they are.** With int8 weights the int8 tensors seemed
  to cost 5 points. With the weights made nearly exact they cost 14. A weight's error and a
  tensor's are not independent: both push the same sums off, and one hides behind the other.
- **A simulation that rounds one thing says little about an integer model.** Twice here: 99.8%
  promised for the stream and 79.9% measured; 99.0% promised with the weights and 85% measured.
- **Half the ties at the top of the int8 scores are scores cut at 127.** **Run**, on 12 texts: 41 of
  90 tied positions. "Least error" picks a scale that cuts the few largest scores, and at the top
  those are the ones that matter. With a 16-bit output the top is still shared at 3.7%.
- **`_reader_bits` is asked about every reader on every pass of `_widths`.** With wide weights it
  quantizes a layer's weights once for each width it tries, so the sums of rows are kept between
  calls. For the output layer, 28 million weights, each is about a second.
- **`max_bits=16` on a model that ends up with no wide tensor is refused when it has a scale below
  zero.** **Run**, by a test written for this step and then changed: a single dense layer with a
  large bias. The model is then described as v0, which has no scale below zero. It was so before
  this step. Not fixed.
- **Where wider tensors are asked for with `wide_reads`**, what is still int8 by the spec is a
  layer normalization's output, a rotary's output and a channel dot's scores, and the softmax's
  weights are 8 bits. With 12-bit weights and `wide_reads=16` the integer model is at 87.3%, so
  about 12 points are in those, or in something not thought of.

## A small language model: wide weights in the prover

On 2026-12-23, step 3 of [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md#step-3-built).
What is worth knowing beyond the report:

- **The verifier worked a commitment's spec out from its tables**, and mixed that into the
  transcript, not the name the commitment gave. **Read.** The two were held equal, so it made no
  difference until a spec appeared that no table shows.
- **The released prover is the base to compare with, and it is at hand.** A wheel installed in a
  scratch environment has the binary of the last release. Setting the same files up with both and
  comparing `commitment.json` byte for byte, then having each verify the other's proofs, showed
  that nothing changed without building the old source again.
- **The prover's int8 constructors stayed as they were**, and ones for a stated width were added
  beside them. Making the old ones generic over the weights' type broke type inference at some
  forty call sites that collect straight into an argument.
- **A weight changed by `wrapping_add(1)` in 16 bits leaves int8's range at 127.** Six tests that
  change a weight and make the layer again would have been refused for the width, not for what
  they test. Each now wraps as an int8.
- **serde refuses a field it does not know, and `weight_bits` on a pooling is one.** So a width on
  the wrong kind of operation needs no check in the prover, where the Python reader has one.

## A small language model: the new model proved

On 2026-12-23, step 4 of [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md#step-4-measured).
What is worth knowing beyond the report:

- **Wider weights are 2.9% more committed cells and no more time.** **Run.** 6.53 billion against
  6.34 billion over the ten segments, with 65 more operations and one position fewer. A shift past
  8 bits is one more byte of remainder in a rescale's row.
- **The prover's `setup` prints each segment's committed cells.** That is the quickest way to
  compare two models' cost without proving either.
- **A text shorter than the length proves at the length's cost.** The second text here has 49
  tokens and took the 130 seconds of the first, which has 101: the commitment is for 128.
- **Ten tokens can share the top int8 score.** At one reply position of the second text. Cut at
  127, as step 2 found half such ties are.

## The argmax in Python

On 2026-12-24, the first part of [the design](LANGUAGE_MODELS.md#the-argmax-in-python-built).
What is worth knowing beyond the report:

- **The quantizer sees an argmax as its scores.** A record's layers each have a value that is
  real numbers, and the quantizer measures, rounds and compares those. So in the record the layer
  is the convolution it is made of, and only the model's own output is ids. The record's check
  then compares the largest score with the id, and allows one place in a thousand to differ, since
  two runs of one sum in floating point may break a near tie two ways.
- **`Tensor.arange` takes no device in tinygrad at the pin.** **Run.** The index an argmax
  compares with is made in numpy and moved.
- **A tie rule needs a test whose ties are at the top.** Two rows alike tie everywhere, but with
  random weights neither was ever the largest, and the first version of the test checked nothing.
  The rows that are alike now have weights eight times the others'.
- **A stand-in compiler leaves its kernels in tinygrad's cache.** The CPU backend was tried here
  through gcc for timing continuous integration. After that tinygrad's check of the CPU backend
  passed from the cache, and tests ran on a backend that then failed for want of clang. The
  entries were deleted. A stand-in is given a cache of its own, with `CACHEDB`.
- **It was the top choice for an afternoon.** The design named it so, as one call that took the
  output layer. The owner asked that it be tinygrad's: `real.argmax(real.conv2d(h, layer), axis=1)`,
  with tinygrad's shape, type and rule for equals. The rule was already the same; the shape was
  (positions,) and is now (height, width). **Run.** A test holds the integer function equal to
  `Tensor.argmax` of the same sums on each backend.
- **At the integer level it is still one function**, `st.argmax(x, params)`, with the layer's
  weights. `st.conv2d` gives a tensor rounded to int8, and an argmax of that is another function:
  the sums it must compare are not a tensor of the integer model.
- **Keep to tinygrad's API.** The owner's direction from 2026-12-24 on: where tinygrad has a name
  and a signature for something, the package's is that, and gives what tinygrad's gives.
- **The ids an argmax writes are the model's output in every sense but one**: `Quantized.to_real`
  has nothing to turn them into, and refuses.

## The argmax in the prover

On 2026-12-24 and 25, the second part of [the design](LANGUAGE_MODELS.md#the-argmax-in-the-prover-built).
What is worth knowing beyond the report:

- **An argmax is its own kind of operation in the prover, and holds a layer.** Its dense layer is
  a convolution of one by one with no rescale: shift 0, no table, and of its bound only the
  accumulators'. Every place that proves a layer with the matmul check asks for "the checked
  layer" of an operation, which a dense layer, a convolution and an argmax each have. Making the
  argmax a dense layer with a mark on it was weighed and not taken: a marked layer could have
  reached a rescale table by any path that asks only whether an operation is a layer.
- **The order of powers is a field of the check table's shape**, so that two layers of different
  orders never share a table: sharing goes by shape. The verifier's rule is stricter and simpler:
  the argmax's check table holds it alone.
- **The first run of the removals proved nothing.** The copy of the prover it ran in had no
  toolchain file, every build failed, and a failed build read as a failed test: thirty-seven
  "caught". The run now proves the unaltered copy passes before it removes anything, and names
  the tests that fail.
- **A test that counts a table's constraints fails for any constraint taken out.** It says the
  count, not what a constraint is for. The removal run does not count it: a removal is caught
  only where a test of a false claim fails.
- **Two rules of a table list were implied by the others.** "The argmax is alone in its check
  table" and "alone in its argmax table" could not be removed so that a test failed: a second
  operation of the check table is a layer in the argmax's order, and a second of the argmax table
  an argmax that is not last, and each is refused already. They are out of the code, and the
  comment says why the argmax is alone.
- **A bus entry has two sides.** Taken out of the constraints alone, the trace still has its
  column, and the proof library stops in a worker thread: the test process dies, and no test
  says why. A removal takes the entry out of both.
- **A wrong accumulator does not test the running sum's constraint.** The honest trace builder
  folds whatever accumulators it is given, so the two sums differ and the bus refuses: with or
  without the constraint. The test that tells them apart forges the sum's last value to match.
- **An id that is none of the choices cannot be put in the table**: no row is picked, and the
  largest would be read from an accumulator that is not there. The prover refuses that witness.
  The verifier refuses the id on its own account, and a tampered `io.npz` never reaches a proof.
- **`m26`'s commitments were held against the release's before the name moved.** Once the file is
  written again by the new prover it says only that the prover agrees with itself, so the
  comparison had to come first.
- **`cargo fmt` moves code a script is matching.** The removal run works on a copy taken before
  formatting; a later run would need its patterns checked against the formatted text.

## A reply, proved

On 2026-12-24, [step 4](LANGUAGE_MODELS.md#step-4-measured-a-reply-proved). Beyond the report:

- **The statement needs the picks, not only the text.** At the reply's positions a pick is the
  next token, and could be read off the text. At the prompt's positions and after the reply's end
  it is whatever the model picks there, and the proof is of all 127.
- **The fill token is the end token.** A text shorter than the model is filled with id 2, which is
  also what a reply ends with. Nothing reads a later position, so it changes no pick before it;
  the picks after the end are the model's on a text of end tokens, and mean nothing.
- **A reply said to be longer than it is has an accepted proof.** The ids and the picks are true.
  It is the second check that refuses it: the token after the end is not the pick before it.
- **A chain's cutter has to know what an operation costs the prover.** It counts tensor elements,
  and the argmax is the one operation whose table has far more rows than it writes elements.
  An embedding was the last such surprise (`max_elements` does not know what a vocabulary costs),
  and this is the same lesson from the other end of the model.
- **A tool in a process of its own does not find the package** unless it is told where: a test
  that runs one passes `PYTHONPATH` and `TINYSTARK_PROVER` on.

## The tinygrad backend, step 1

On 2026-12-24, [step 1](TINYGRAD_BACKEND.md#step-1-built-a-pass-through-backend). Read from Stwo
2.3.0's source and then compiled and run against it:

- **`FrameworkComponent<E>` proves on two backends only**, the SIMD and the CPU one. A third
  backend needs its own `ComponentProver` implementation for it, which Rust allows because the
  backend type is ours. Ours hands the call to the SIMD implementation.
- **`accumulate_numerators` only adds to the end of the list it is given**, in the SIMD backend.
  The pass-through relies on it: it hands over an empty list and moves the entries across.
- **Nothing is public for converting a borrowed value between backends**, and `LineEvaluation`,
  `CircleCoefficients`, `BaseColumnPool` and `DomainEvaluationAccumulator` have private fields.
  Hence the views in `backend.rs`.
- **The SIMD backend's search for the proof of work is not in plain order.** At 10 bits both orders
  find the same nonce; at the draft parameters' 22 they need not. A test that compares backends
  must use parameters that can tell.
- **An `unimplemented!` GKR operation was never reached** by any test of either suite.

## The tinygrad backend, step 2

On 2026-12-24, [step 2](TINYGRAD_BACKEND.md#step-2-built-the-kernel-runtime-on-the-fft). About
tinygrad 0.14.0 at the pin, read and then run:

- **A kernel is rendered with no compiler by four calls**: `Tensor.linear_with_vars` gives the
  kernels of a program and their buffers, the output's first; `full_rewrite_to_sink` and
  `ProgramInfo.from_sink` lower one; `do_linearize` and the renderer's `render` write it. The
  next step in tinygrad, `do_compile`, is the one that needs clang. `ClangRenderer` builds its
  compiler object from the target's architecture and runs nothing.
- **`Tensor.empty` on the device `CPU` opens no device**, so none of this needs tinygrad's CPU
  device to work on the machine.
- **`supports_float4 = False` on a renderer turns clang's vector types off.** The default writes
  `ext_vector_type`, which is clang's alone.
- **A CPU kernel's parameters are its buffers in order, then `core_id`** where tinygrad cut it
  into parts: `global_size[0]` is the number of parts, and `NUM_CPU_THREADS` sets it.
- **A function's name is made of its loop sizes** (`E_128_1024_16_2`) and is not unique across
  programs. The exporter gives each its own.
- **`long` is its 64-bit integer in C**, which is 64 bits on Linux and macOS and not on Windows.

About Stwo 2.3.0:

- **The SIMD backend's `TwiddleTree` holds twiddles doubled**, as `u32`; the CPU backend's holds
  them plain, as field elements. `domain_line_twiddles_from_tree` is public and slices either.
- **`circle_twiddles_from_line_twiddles` is private.** Layer 0's twiddles are made in
  `kernels.rs` as Stwo makes them: each `(x, y)` of layer 1 gives `y, -y, -x, x`.
- **Its CPU `evaluate` does 2^1 and 2^2 by hand.** The kernels start at 2^3.

## The tinygrad backend, step 3

On 2026-12-24, [step 3](TINYGRAD_BACKEND.md#step-3-built-merkle-hashing). About tinygrad 0.14.0
at the pin, read and then run:

- **A kernel's buffers are not in the order the program was given them.** `linear_with_vars`
  lists the output's buffer first and then the inputs in an order of tinygrad's own. The
  exporter finds each by identity and writes its role into the manifest.
- **`KernelInfo.opts_to_apply` replaces tinygrad's own choice of loops.** Given
  `(Opt(OptOps.UPCAST, axis, 0),)` it writes that axis out in full. Without it, the eight words
  of a hash stacked along an axis came out four at a time through chains of comparisons, or with
  the whole compression computed twice.
- **`Tensor.full` on a device makes a buffer and a kernel of its own** when a program is
  scheduled without a device to run on. Constants are kept as Python integers, wrapped to 32
  bits by hand before tinygrad sees them.
- **A symbolic size works for a program with no reshape across it**: `Variable("rows", 1, 2**24)`
  as a shape gives one function with `const int` as its last parameter. gcc 15 does not
  vectorize its loop at `-O2` or `-O3`, with any of the vectorizer's cost models.
- **Unsigned 32-bit additions, shifts and exclusive ors render as C's own**, which wrap. The
  fault of step 2's notes is in rules for comparisons and divisions and was not met.

About Stwo 2.3.0:

- **Lifted leaves.** A leaf is the hash of its row of every column in order of size, each value
  four bytes; a column `2^r` times smaller than the tree gives leaf `i` its value at
  `((i >> (r + 1)) << 1) | (i & 1)`. Lifts compose, so the SIMD backend's way of hashing a small
  column once for each of its values, and lifting the states where the size grows, gives the
  same hashes as hashing every leaf's whole row.
- **`BaseColumn::to_cpu` and `as_slice` do not reduce**; `to_array` and `at` do. So the SIMD
  backend's path for columns below 16 values, which goes through `to_cpu`, hashes held words
  like its main path.
- **`lifting_log_size` is `None` in every configuration here**: a tree is as large as its
  largest column, and the final lift of the leaves is not reached by a proof of ours. The tests
  of the kernels reach it.
- **`stwo::prover::backend::simd::blake2s::IV` is public**, and is where the driver takes the
  hash's starting state from.

About the machine:

- **gcc's vectorizer.** A loop over rows that reads sixteen separate columns and writes eight
  words a row is vectorized at `-O2` to 8 lanes. The same compression reading its message as
  sixteen words side by side is vectorized to 4 lanes and is twice as slow; with `-O3` or a
  looser cost model it is eight times as slow.
- **Memory just freed still has what was in it.** A test that makes the same hashes twice, and
  frees the first before making the second, hands the second the first's memory: rows the second
  never wrote read as right. An alteration run found it. The tests of the kernels keep every
  result until all are made.
- **Timings of whole proofs vary by seconds in one phase.** For SmolLM2's argmax segment, the
  time between the main tree's commitment and the interaction tree's, which is this crate's own
  building of lookup columns, was 6.5 to 9.0 seconds over four runs on the SIMD backend. The
  process spends 25 to 41 seconds of system time on 8 to 11 million page faults.

## The tinygrad backend, step 4

On 2026-12-25, [step 4](TINYGRAD_BACKEND.md#step-4-built-the-fft-and-the-out-of-domain-evaluation).
About Stwo 2.3.0's SIMD backend, read and then held to by tests:

- **Where a held value can be `P`.** `PackedM31`'s product is `lo + hi` brought below `P`. The
  high part of a product of two values up to `P` is at most `P - 1`, so the two parts together
  are below `2P` and a product is never `P`. Its sum is `min(c, c - P)`, which is `P` only for
  `P + P`. Its difference is `min(c, c + P)`, which is `P` only for `P - 0`. The CPU backend's
  `M31` gives the same three results.
- **So `interpolate` returns coefficients below `P` always**: it ends by multiplying by the
  inverse of the size. And `evaluate` returns `P` only from coefficients that hold `P`: a
  butterfly's sum is of a value and a product, which is below `P`, and its difference is `P`
  only where the value was. The source's two notes that the FFTs "return a redundant
  representation" are true of what the functions can return and not of what a commitment's
  columns hold.
- **Coefficients above 2^16 terms are kept transposed**: `ifft` ends, and `rfft` begins, with
  the vectors of 16 in the order `transpose_vecs` leaves them in, the high and the low half of
  a vector's index exchanged. `split_at_mid`, `eval_at_point` and `extend` read that order.
- **`evaluate_into` on a domain larger than the polynomial** is one FFT of the polynomial's own
  size for each part of the domain, each with a slice of the larger domain's twiddles of the
  same layer. The CPU backend instead fills the coefficients out with zeros and does one FFT of
  the domain's size: the same values, and the same words from coefficients below `P`.
- **Below 2^5 values the SIMD backend uses the CPU backend's code** for both directions.
- **Layer 0's twiddles are made from layer 1's**: each pair `(x, y)` gives `y, -y, -x, x`, with
  a negation that is `2P - 2t` on the doubled twiddle. The twiddle tree holds every twiddle
  doubled, as an unsigned word up to `2P`.
- **The composition polynomial is interpolated on part of a domain**, with a twiddle tree whose
  `twiddles` are empty and whose `itwiddles` are taken out of the larger tree's.
  `domain_line_twiddles_from_tree` gives the right slices for it as for any domain.
- **`barycentric_eval_at_point` sums whole vectors of 16**: for a column of fewer than 16
  values, what its one vector is filled out with is in the sum. The weights for such a column
  come from the CPU backend through `from_iter`.
- **Out-of-domain values are asked for a column at a time**, from `prove_values`' own parallel
  loop, and the weights once for each size and point, into a map.

About tinygrad 0.14.0 at the pin:

- **The simplifier's fault reaches signed 32-bit.** `((low - P) + high < 0)` was rewritten as
  `low + high < P` with the sum in `int`, which overflows. And in unsigned 64-bit
  `(x + P - m >= P)` was cancelled to a comparison that is always true. Both rendered, compiled
  and gave wrong values.
- **A product of two unsigned 32-bit values cast to unsigned 64-bit renders as that**, and gcc
  compiles it as one widening multiply. From `int` cast to `long` gcc builds the 64-bit product
  from three.
- **A reduction over two axes with a small one inside is written out in full**: the inner
  product's sixteen rows of a vector and four coordinates come as 64 products in one loop.
- **`str(dtypes.uint32)` is `dtypes.uint`.**

About gcc 15.2 at `-O2 -march=native` on this machine: the cost model, `-O3` and
`-fvect-cost-model` made no difference to the layers' speed. A select on 32-bit values is
vectorized eight to a vector. One on 64-bit values that are then narrowed has both the values
and the mask narrowed, with a dozen shuffles for eight values.

About this machine: sixteen threads that each first write a different 128 bytes of the same
pages of new memory are several times slower than sixteen that each write their own pages.

## The tinygrad backend, step 5

On 2026-12-25, [step 5](TINYGRAD_BACKEND.md#step-5-built-fris-quotients-and-folds). About Stwo
2.3.0's SIMD backend, read and then held to by tests:

- **The results of FRI's quotients and folds are always below `P`.** Each ends in a sum or a
  difference of products of the extension field. A product's coordinates are sums and
  differences of products of the base field, which are below `P`; a difference is `P` only for
  `P` less zero and a sum only for `P` and `P`, and neither can be had from values below `P`. A
  fold's first half, `v0 + v1`, is held as `P` where both are, and adding a value below `P` to
  it gives that value. So for these operations there is one right answer, where step 4's had
  to copy where a zero is held as `P`.
- **`fold_line` with a step of `s`** is `s` folds of a pair each, the challenge squared from one
  to the next, with the line's twiddles of layer 0, then 1, and so on. It is done by vectors
  only where `2^4` values or more are left; shorter lines go to the CPU backend's code.
- **`fold_circle_into_line` takes the first of the circle domain's line twiddles** and makes
  each pair's from them as the FFT's layer 0 does: a pair `(x, y)` gives `y, -y, -x, x`. It runs
  on one thread, where the line's fold runs on all.
- **`accumulate_numerators` reads a column's first `2^(log_size - log_blowup)` values**: in
  bit-reversed order the first coset is a domain's first rows. For a sample point it gives the
  sum over its columns of `c v - b`, with `(a, b, c)` from `quotient_constants`, and the sum of
  the `a` beside it.
- **`compute_quotients_and_combine`** adds, at each row of the lifting domain's first coset,
  each point's `(numerators - first y) / denominator`, with the denominator
  `(prx - x) piy - (pry - y) pix` for the point `(prx + pix u, pry + piy u)` and the row's point
  `(x, y)`. It then interpolates each coordinate there and evaluates it on the whole domain.
- **Numerators shorter than the quotient are lifted as a Merkle tree's short columns are**: row
  `r` reads `((r >> (ratio + 1)) << 1) | (r & 1)`. The SIMD backend does it by shuffles of a
  vector, `to_lifted_simd`; the tests hold the two to each other down to numerators of two rows.
- **A line of `2^n` values is on `Coset::half_odds(n)`**, whose twiddles are in the tree of a
  circle domain of `2^(n + 1)`. `LineDomain` has no `==`; its cosets have.

About tinygrad 0.14.0, writing these kernels as C:

- **An output of four coordinates by rows, with the coordinates written out**, is one loop over
  the rows with four stores, each to its own quarter of the buffer.
- **It gathers the constants of `2P - x` terms into one, and negates the terms**, in unsigned 64
  bits. A partial sum may then wrap, and the whole is still right modulo `2^64`, which is all
  the fold that follows needs. No comparison is of such a sum.
- **A circle's fold keeps a loop of four inside its loop**, and chooses a pair's twiddle by
  comparing the inner index. gcc does not make vectors of it.

## The tinygrad backend, step 6

On 2026-12-25, [step 6](TINYGRAD_BACKEND.md#step-6-built-the-constraints). About Stwo 2.3.0's
constraint framework, read and then held to by tests:

- **A table's constraints are whatever its code does to a row type.** `EvalAtRow` asks for two
  types, `F` and `EF`, with a list of operators, and for five methods. A type that records the
  operators is as good a row as a packed field element. The framework has such a type of its
  own, `ExprEvaluator`, which names a relation's elements as formal parameters; the prover's
  own is used here, so that every constant a table puts in is a parameter and a proof's values
  are read off by the same code that recorded the structure.
- **The lookup argument's constraints are made by a macro that is private to the framework**,
  `logup_proxy!`: the entries' fractions are added up batch by batch, each batch but the last
  is a column of running sums across the row, and the last is the running sum down the rows,
  read at the row and at the row before, shifted by the claimed sum over the number of rows.
  It is written again in the recorder, and held to the framework's point evaluator.
- **`add_to_relation` has a default body that is right for any row type**: the entry's
  multiplicity over `relation.combine(values)`. A row type that replaces it cannot read the
  entry, whose fields are private.
- **A component's claimed sum and its table's code are not to be had from a component.** The
  table's code is, through `Deref`. The sum has no way out, so the prover passes it beside.
- **The framework's SIMD code falls back to its CPU code below 2^5 rows of a table**, and gives
  the same values. The kernels take a table of any size whose constraints are evaluated on 32
  rows or more.
- **The inverse of a table's vanishing polynomial is one value on each coset of the table's
  domain**, in bit-reversed order of the cosets, and a row's coset is its index over the
  table's size.
- **`accum.random_coeff_powers` is reversed before it is used**: the first constraint has the
  highest power.
- **The proof library asks for the tables' constraints one after another on the thread that
  makes the proof**, which is what lets a test count its own proof's tables.

About tinygrad 0.14.0:

- **A constant column is a kernel.** `Tensor.full` in the middle of a program made the
  scheduler cut it into as many kernels as there were constants. Numbers kept out of tensors
  until they meet a column are folded as they should be.
- **It writes a kernel of 500 operations in the extension field in 5 seconds**, and gcc takes
  as long over it at `-O2`: a function of 3,500 lines. Without vectors gcc is no faster.
- **The simplifier's fault of step 4 is met by a negative that is then added.** `P - x` plus
  `y`, compared with `P` to bring the sum below it, is rewritten as `y - x` compared with zero,
  which is always true of unsigned numbers. A difference made with `where`, as the kernels'
  subtraction is, is not rewritten that way. The constraint program keeps a negative as what it
  is the negative of and never writes `P - x` into a sum.

## The tinygrad backend, step 7

On 2026-12-25, [step 7](TINYGRAD_BACKEND.md#step-7-built-the-lookup-columns). About Stwo
2.3.0's constraint framework, read and then held to by tests:

- **`LogupTraceGenerator` makes a column from a numerator and a denominator at each row**: it
  inverts the denominators together, multiplies, and adds the column before. The last column is
  summed over its rows for the claimed sum, each row has the claimed sum over the number of
  rows taken from it, and the column is replaced by its inclusive prefix sum.
- **The prefix sum is in the table's own order**, the canonic coset's, and the column is stored
  in the bit-reversed order of a circle domain: row `r` is at
  `bit_reverse(coset_index_to_circle_domain_index(r))`. The SIMD backend does it by sweeps up
  and down the column in place; the plain version beside it says what the result is.
- **What the generator writes is below `P`**, and a table's lookup columns are interpolated
  before anything is hashed, so a kernel need only be right modulo `P`.
- **It makes no column for a table of fewer than 2^4 rows, and none for a table with no
  entry**: both stop the process. The prover has neither.
- **A relation's elements are a field of a struct that the `relation!` macro makes private**
  to the module that calls it. The prover's `Bus` now has a method that gives them.
- **The inverse of a value of the extension field** is the framework's own in two steps:
  `(a + bu)(a - bu) = a^2 - (2 + i) b^2`, a value `x + yi`, whose inverse is its conjugate over
  `x^2 + y^2`.

About tinygrad 0.14.0:

- **`cumsum` over 32 rows is one loop**, each row a sum of the rows up to it picked out by
  comparisons of the two indices. Over many rows it would be a row's work for every row.

## The tinygrad backend, a reading on the card

On 2026-12-25, [a reading on this machine's card](TINYGRAD_BACKEND.md#a-reading-on-this-machines-card),
taken by a probe outside the repository. About tinygrad 0.14.0's CUDA device, as it was found:

- **It compiles with NVRTC, to PTX**, and loads with `cuModuleLoadData`. `nvcc` is not run.
- **A kernel's launch sizes are part of what tinygrad decides**: a grid and a block, in the
  program's description, beside its source. A loader has to be given them; the CPU's kernels
  have none.
- **A copy to the card through tinygrad goes by way of pinned memory it allocates for the
  copy**, a second copy in host memory. The probe calls the driver's copy itself, from the
  memory the values are in.
- **Allocating pinned memory is slow**, 0.67 seconds for a gigabyte; pinning memory already
  held is 29 ms for the same.
- **The pack's inner product is two kernels on the card** for a column of 2^16 rows, and one
  for 2^12: tinygrad sums in two stages there. The pack's exporter refuses a program that is
  not one kernel, so a device's pack would need the sum written in two.
- **Unsigned 32-bit arithmetic that wraps is rendered as it is on the CPU**: `x - P` as
  `x + 2147483649u`. The card's results are the CPU's.

## Discrepancies with DESIGN.md

- **`proof.bin` is not "the library's serialized proof".** Stwo provides serde derives and no format. A serde format crate is needed. `serde_json` is used for the round-trip test and will be needed for `model.json` and `commitment.json` anyway. See DECISIONS.md; the choice for `proof.bin` is open.
- **The matmul check did not replace multiply-accumulate; it joined it.** DESIGN.md said "replaces from milestone 5". Both are kept, chosen at setup, because the exit test needs both and the baseline is the simpler thing to trust. The check is the default.
- **The matmul check has no column of powers.** The design and the milestone 0 probe expected one. The check table's combination is a fixed expression over preprocessed columns, and the rescale table uses Horner's rule, so the only committed challenge-dependent columns are two running sums per layer.
- **The proof carries a value the design did not mention**, the claim that links a checked layer's two tables. This is the one format change since the freeze, agreed by the owner beforehand.
- **Padding is not forced to zero.** DESIGN.md gave a padding row "a preprocessed flag that forces its input value to zero". As built the flag leaves the cell out of the sum and out of the lookups.
- **The matmul check became two-sided with one challenge**, where the design's formula had two. The powers of one challenge do both jobs.
- **"Elementwise add with rescale"** in the milestone table is not what the quantization spec said at milestone 6, and the spec was followed: no rescale. An add that rescales was added to the spec at milestone 14.
- **The model stopped being a chain** one milestone later than the exporter design implied: the design's description of layer functions already included `add`, which needs a graph.
- **"Sharing tables so that columns stop growing with depth"** was the proposal. Built, they grow at about a quarter of the rate: sharing without limit made the prover 70% slower, which the proposal did not foresee.
- **A layer's claim left the proof** one milestone after DESIGN.md recorded it as the one format change since the freeze. The link it made is on the bus.
- **The table list no longer names the tensors a table reads**, except for a multiply table. DESIGN.md's table of what binds what now says they are preprocessed.
- **The command line no longer takes exactly one run.** DESIGN.md gave `prove <model dir> <run dir>`. Since milestone 8 it takes one or more run directories. It is still the one `prove` entry point.
- **"At least 100 bits, sized by the proven FRI bound" cannot be met by choosing parameters.** DESIGN.md treated the level as a property of the parameter set. Milestone 7 found two rounds whose level depends on the proof's size and the field's, and which no parameter of Stwo 2.3.0 moves. DESIGN.md now states the target as the query round's level and the cap separately.
- **"Production parameters are chosen at milestone 7"** became a draft set and a finding. There is no production set.
- **The cost risk was the wrong one to rank first** for the models built so far. The design feared an AIR too slow even with the randomized check. Measured, proving is seconds; proof size and the capped rounds are what the measurements turned up instead.
- **The verifier has one more duty than DESIGN.md listed:** binding the statement to the transcript before challenges are drawn. Added to the design's table.
- **A verdict must survive a verifier panic.** Not in the design. Added as a milestone 2 requirement.
- **`run` takes the description**, and `setup` and `prove` take directories, unlike the first API sketch. DESIGN.md now shows the API as built.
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
- Tests discover working backends at collection time (`tests/conftest.py`). Set `TINYSTARK_DEVICES=NV,PYTHON` to choose explicitly; a named backend that does not work is then an error.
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
- Proof sizes and prover times on any machine but the development one. Milestone 7 measured them there; see `MEASUREMENTS.md`.
- Any security level. The test parameters are named `insecure_test_pcs_config` and give about 13 bits by Stwo's own conjectured accounting, 11 in the model milestone 7 used. The draft set `unreviewed-draft-1` is sized by that model, which has not been checked against the library, and is unreviewed.
