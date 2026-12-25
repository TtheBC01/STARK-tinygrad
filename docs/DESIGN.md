# tinystark: Provable Inference for tinygrad (Project Concept)

Dec 7, 2026 · @Todd · revised Dec 13, 2026 after a review against current library source, and again after milestones 0 to 4

## Summary

tinystark is a Python package and a Rust prover that together prove a quantized tinygrad model's inference was computed correctly. The Python side provides quantized layer functions that execute on tinygrad, records the model description as they are called, and runs the model to produce the witness. The Rust side turns those two into a STARK proof using StarkWare's Stwo library. tinygrad is an unmodified dependency pinned to an exact commit.

The statement proved is:

> The public model identified by this model commitment, on this input, produces this output.

A verifier checks that statement from the model commitment, the input, the output and a proof, without re-running the model.

### Why tinygrad

- **Witness generation is the model's own execution.** The witness is the set of intermediate tensors. tinygrad computes those on any accelerator it targets, so there is no separate witness program to keep in sync with the constraints.
- **Everything fits in int32.** The prover's field is 31 bits wide, so every accumulator is bounded below 2^30 at export. That is also the bound that lets the whole forward pass run in int32, which every tinygrad backend supports natively. int64 is missing on WebGPU and is emulated slowly.
- **Wiring comes from tinygrad's own movement operations.** Applying the same pad, unfold, reshape and permute calls to a tensor of element indices yields the explicit index map the proof needs. No tinygrad internals are parsed.

An earlier draft planned to read the wiring from tinygrad's scheduled graph. That was dropped; the reasons are in [Exporter design](#exporter-design).

### Background

The STARK machinery this builds on (AIR, quotients, FRI, lookups) is explained in the companion primer, [How STARKs Work](https://claude.ai/artifact/KcUZ8kQt2GfJXVyUAPXWqv).

## Scope and non-goals

Version 1 proves inference of quantized integer models with public weights, and nothing else.

| In scope for v1 | Out of scope for v1 |
| --- | --- |
| Inference (forward pass only) | Training |
| Public weights | Private weights |
| Public input and output | Private inputs, which would require a zero-knowledge configuration that Stwo's core does not provide |
| Quantized integer models (int8 activations) | Floating-point semantics |
| Feed-forward layers: linear, convolution, single-input activations | Softmax, layer normalization and attention, deferred to a later milestone |
| CPU prover built on an existing STARK library | A custom or GPU prover |
| Models built from this package's quantized layer functions | Arbitrary tinygrad graphs |
| Verification by a Rust or WASM verifier | Verification on Starknet, which is a later option described below |

Three of these choices carry most of the simplification:

- **Integer-only** makes the computation exact and deterministic, so the statement is well defined. Floating point is non-associative and accelerators reorder reductions, so two honest float runs can differ in the low bits.
- **Public weights and inputs** remove the need for zero knowledge and for a hidden-weight commitment. The proof only has to be sound and succinct.
- **An existing prover library** means the project is an arithmetizer and a bridge, not a cryptography implementation.

## Implementation brief

This section is addressed to whoever implements the project, including a coding agent. The first assignment is milestones 0 to 2 only. Stop and report at the end of each milestone before starting the next.

### Start here

1. **Scaffold the repository** to the layout below, with the licence files, pinned dependencies and a single command that runs every test.
2. **Milestone 0.** In Stwo, prove and verify two tables linked by a LogUp lookup, one of which has a preprocessed column. Then spike one witness column that depends on a mid-proof challenge. Work through the capability checklist below and write what you find to `docs/NOTES.md`.
3. **Milestone 1.** Implement the quantization spec twice: a pure-numpy reference and a tinygrad version. Test that they agree bit for bit on random inputs. Random weights are fine; model accuracy is irrelevant until milestone 4.
4. **Milestone 2.** Build the multiply-accumulate and rescale tables in Rust for one linear layer, fed by a description and witness written by a small Python script. Include the negative tests.

The remaining sections of this document are the design reference for those steps. The milestone table further down has the exit test for each.

### Working rules

- **The source is the authority, not this document.** Library and tinygrad facts here were read from source at the commits listed under [Sources read](#sources-read), but nothing was built or run. Read the pinned source before coding against any API. Where they disagree, follow the source and record the discrepancy in `docs/NOTES.md`.
- **Do not modify tinygrad.** If something cannot be done from outside, stop and report the specific obstacle.
- **Do not implement cryptography.** Fields, FRI, Merkle trees, hashes and the lookup argument come from the prover library. If a needed feature is missing, stop and report; do not write a substitute. **One exception, since 2026-12-24**: the tinygrad backend of [`TINYGRAD_BACKEND.md`](TINYGRAD_BACKEND.md) writes those again as kernels, for the prover alone. The verifier never loads one, the proof library's SIMD backend stays the default, and every kernel has a test that holds it to the library's own result bit for bit.
- **Every constraint gets a negative test in the same change.**
- **Never weaken, skip or delete a negative test to make a build pass.** A tampered input that still verifies is a soundness bug, and it is the most important kind of finding in this project.
- **A range claim is always a lookup.** Never express "this value is below a bound" as an algebraic identity between witness columns. The nearest prior project did, and the identity was a tautology.
- **Make no security claims.** Tests may use reduced proof parameters for speed. Name that configuration so it is obviously insecure. Milestone 7 added a draft of real parameters, named `unreviewed-draft-1` for the same reason. There is no production set yet: see [Security parameters after milestone 7](#security-parameters-after-milestone-7).
- **Keep the prover behind three entry points:** setup, prove and verify, each taking and producing files.
- **Record every decision and deviation** in `docs/DECISIONS.md`, one dated line each.
- **Stop and ask** before: adding a dependency beyond those listed, changing the quantization spec, changing a file format after milestone 4, or switching prover library or library version.

### Capability checklist for milestone 0

**Milestone 0 is complete and every item below was confirmed by a test against Stwo 2.3.0 as published.** The results, with the test that shows each one, are in `docs/NOTES.md`. The table is kept as the record of what was asked.

| Capability | From reading source | Confirm in milestone 0 by |
| --- | --- | --- |
| Several tables of different heights in one proof | Yes. One `FrameworkComponent` per table, each with its own `log_size`; `TraceLocationAllocator` assigns column spans. | The two-table proof |
| Preprocessed columns committed separately from the witness | Yes, as the first Merkle tree. Exactly one preprocessed tree is assumed. | The two-table proof |
| LogUp lookups between tables | Yes: `relation!`, `RelationEntry`, `LogupTraceGenerator`, a claimed sum per component. The cross-component sum check is hand-written by the caller. | The two-table proof |
| A preprocessed column used as a lookup multiplicity | Type-checks (multiplicity is any extension-field expression). No example does it. | Making the table side's multiplicity preprocessed |
| M31 with an extension field for challenges | Yes: M31 only, QM31 for challenges. | The two-table proof |
| Proof serialization to and from bytes | Yes: `StarkProof` derives serde. | A round trip through a file |
| A verifier usable without the prover | Yes: the `prover` feature gates proving. The verifier is `no_std` and builds on stable Rust. | Building verify without the feature |
| Witness columns that depend on a mid-proof challenge | The API allows it: the caller sequences commit, draw and commit, and `next_interaction_mask` reads columns from the later trees. The only precedent is a hand-written example; none mixes custom challenge columns with LogUp in one component. | The spike. This is the go/no-go for the randomized matmul check. |
| Toolchain | The prover needs a pinned nightly (`nightly-2026-01-15` on `proving` main). | Checking which nightly the 2.3.0 tag pins |

Three properties of Stwo's `verify` were confirmed by test, and the project's verifier has to compensate for each:

- [x] `verify` does not compare the preprocessed root in the proof against anything.
- [x] The proof carries its own PCS configuration, and Stwo's examples build the verifier from it.
- [x] `verify` panics on some malformed proofs instead of returning an error.

### Repository layout

```
tinystark/
  README.md           # what this is, an example, how to run it; a test runs the example
  rust-toolchain.toml
  .cargo/config.toml  # builds for the host CPU; says how to build without
  .github/workflows/
    ci.yml            # the Rust and Python suites on a runner with no GPU
    wheel.yml         # builds the wheel and installs it on clean machines
    release.yml       # started by hand: puts the wheel on a GitHub release
  python/tinystark/
    quant.py          # quantization spec v0: numpy reference and tinygrad ops
    trace.py          # the layer functions a model is written with, and the recorder
    export.py         # recorded layer calls -> model description and wiring; self-check
    run.py            # forward pass keeping intermediates, hints
    ptq.py            # post-training quantization: the rules for scales and rounding
    real.py           # the layer functions in real numbers, for a model to be quantized
    quantizer.py      # a trained model in real numbers -> an int8 one; saving and loading
    evaluate.py       # an exported model on a batch, for measuring accuracy
    bridge.py         # invokes the prover binary; setup / prove / verify workflow
  prover/             # Rust crate: tables, constraints, setup / prove / verify CLI
    tests/            # tests that run the built binary
    examples/         # compare_matmul.rs: the same models proved both ways, measured
                      # measure.rs: time, peak memory and proof size against model size
  examples/
    mnist_scale_mlp.py  # a 784-128-64-10 model proved end to end, both ways
    residual_cnn.py     # a small CNN with a residual connection proved end to end
    resnet20.py         # the layers of ResNet-20, with its pooled head, proved end to end
    lenet5.py           # the layers of LeNet-5, with its max poolings, proved end to end
    train_lenet5_mnist.py  # trains LeNet-5 on MNIST with tinygrad and quantizes it
    lenet5_mnist.py     # the trained model proved on MNIST digits
    train_resnet20_cifar10.py  # trains ResNet-20 on CIFAR-10 and quantizes it
    resnet20_cifar10.py # the trained ResNet-20 proved on CIFAR-10 images
    train_mobilenet_cifar10.py  # trains a small MobileNet on CIFAR-10 and quantizes it
    mobilenet_cifar10.py  # the trained MobileNet proved on CIFAR-10 images
    train_transformer_cifar10.py  # trains a small transformer on CIFAR-10, with either normalization
    transformer_cifar10.py  # the two trained transformers proved on CIFAR-10 images
    models/             # the trained, quantized models and what was measured of them
  tests/              # differential and negative tests, driven from Python
  docs/
    DESIGN.md         # this document
    NOTES.md          # findings from reading library and tinygrad source
    DECISIONS.md      # dated decisions and deviations
    PACKAGING.md      # milestone 17: how the package is built and released
    QUANTIZER.md      # milestone 16: how a trained model becomes an int8 one
    TRANSFORMERS.md   # milestones 18 to 22: the plan for transformers
    MEASUREMENTS.md   # milestone 7: the measurements and the four decisions
    measurements/     # the measured numbers, one JSON object per line
  tools/
    soundness_model.py  # the arithmetic behind the draft proof parameters
    third_party_licenses.py  # writes LICENSES-THIRD-PARTY
  pyproject.toml      # tinygrad pinned to an exact commit
  LICENSE-APACHE
  LICENSE-MIT
  LICENSES-THIRD-PARTY  # the Rust libraries compiled into the prover
```

### Toolchain and pins

| Item | Choice |
| --- | --- |
| Prover library | Stwo 2.3.0 from crates.io (`stwo`, `stwo-constraint-framework`), exact versions in `Cargo.toml`, with `Cargo.lock` committed |
| Field | M31, with QM31 for challenges |
| Merkle hash | Blake2s |
| tinygrad | The v0.14.0 release commit, pinned by hash in `pyproject.toml`; record the hash in `docs/NOTES.md` |
| Python | One minor version, 3.11 or later (tinygrad requires 3.11), stated in `pyproject.toml`; numpy and pytest as the only other dependencies |
| Rust | The nightly that Stwo 2.3.0 pins, in `rust-toolchain.toml` |
| Tests | `pytest` drives everything, including building and calling the Rust binary |
| Licence | Dual MIT or Apache-2.0 |

The tinygrad pin was confirmed by the project owner on Dec 13, 2026, in preference to a recent master commit. Two things follow:

- Every tinygrad fact in this document was first read at master, which is about 1,650 commits ahead of the release and has renamed several operations. The integer semantics have since been run against the pinned release. Treat the rest as unconfirmed until they have been.
- A checkout of current master is not a reference for the pin. Read and probe the pinned release itself, installed into the project's own environment.

Do not track moving branches. Stwo's development has moved to a second repository whose unpublished 2.4.0 is incompatible with 2.3.0; see [Maintenance and versions](#maintenance-and-versions). Milestone 0 found that 2.3.0 has every capability the design needs, so the fallback of pinning a commit of that repository is not required.

## Prior art

No tinygrad fork or extension that produces STARK or SNARK proofs turned up in a GitHub search on Dec 13, 2026. The idea has been built on other foundations. One project is close enough to study before writing any code.

| Project | What it is | Relation to this project |
| --- | --- | --- |
| [zk-inference-prover](https://github.com/sg-ai-safety-hub/zk-inference-prover) (sg-ai-safety-hub) | Proves every position of a prompt plus a 512-token greedy continuation of Llama-3.1-8B-Instruct. Python produces the witness; the prover is a vendored Stwo fork with CUDA ([NitrooZK-stwo](https://github.com/AntChainOpenLabs/NitrooZK-stwo)). Apache-2.0, last commit Oct 2026. | **The primary reference.** Same split and same library family as planned here. Its matmul gadget is a Freivalds check against preprocessed weights. A single-model measurement prototype, not a framework. |
| [LuminAIR](https://github.com/gizatechxyz/LuminAIR) (Giza) | Per-operator AIR components on Stwo, linked by LogUp. Fixed point at scale 2^12 in M31. | Dormant: no commit since Sep 2025, pinned to a pre-2.0 Stwo. Has no matmul, ReLU or convolution component. Worth reading for its wiring pattern only, and **not as a soundness reference**: see below. |
| [EZKL](https://github.com/zkonduit/ezkl) | Maps ONNX models to Halo2 circuits. | The established general tool. ONNX-fed and not a STARK. |
| [DeepProve](https://eprint.iacr.org/2026/1112) (Lagrange) | Sum-check and LogUp-GKR proving of LLM inference (GPT-2, Gemma 3). Source-available, not an open-source licence. | The performance frontier, taking a non-AIR route. |
| [Jolt Atlas](https://arxiv.org/abs/2602.17452) | Sum-check lookups with HyperKZG. Reports GPT-2 proved in seconds on CPU. Its README says it is not open source. | Same. |

Take care with the LuminAIR address. The real repository is `gizatechxyz/LuminAIR`. A similarly named `gizatechwz/LuminAIR` exists and looks like a typosquat.

### What the prior art teaches

**From zk-inference-prover:**

- The Freivalds check costs about 0.09 committed cells and 1.03 preprocessed cells per weight. Multiplication is not where the cost is.
- Of roughly 58.5M base cells per position, the Freivalds check is about 1M. Dequantization is 21M and norms and residuals are 21M. **Rescaling and range checks dominate.**
- Measured on one H100 for 4608 positions: 0.80 to 1.19 seconds per position, 73.7 GiB peak GPU memory, 18.5 GiB of proofs, 119 seconds to verify. The authors put this at a thousand times slower than inference on a prompt-heavy request and thirty times slower on a decode-heavy one.
- Static int8 weights and activations raised perplexity by 1397%. Dynamic per-token activation scales raised it by 6.96%.
- At a context of 24,576 its M31 no-wraparound margin is zero bits.

**From LuminAIR:**

- Its wiring is a per-element LogUp relation on (value, tensor id), where the producer carries the consumer count as multiplicity. The element index is not in the tuple, so order within a tensor appears unbound. This project puts the index in the tuple.
- Its "remainder below divisor" check is `rem + (d − 1 − rem) = d − 1`, which holds for every `rem`. Multiply, add, reciprocal, square root and sum attach no range lookup at all. Remainders and overflow are unconstrained.

### What is left uncovered

zk-inference-prover already covers "Python witness plus Stwo prover for a quantized transformer", for one model. What does not appear to exist is a general front end: any model built from a small set of quantized layers, exported and proved without per-model prover work, with the witness computed on whatever accelerator tinygrad targets.

A later, speculative direction is generating the prover's own heavy kernels (constraint evaluation, NTT, hashing) with tinygrad's code generator. It is not planned for v1.

## Architecture

The system is a Python package on top of tinygrad that exports a model description and a per-run witness, and a fixed Rust prover that consumes both. The prover binary never changes per model; the model is data.

```mermaid
flowchart TB
  MODEL(["Quantized model and input"])
  TG["tinygrad<br/>pinned dependency, unmodified"]

  subgraph PY["Python: tinystark package"]
    QUANT["quant.py<br/>quantization spec, quantized layer functions"]
    EXPORT["export.py<br/>record layer calls, derive wiring"]
    RUN["run.py<br/>forward pass, keep intermediates, compute hints"]
  end

  DESC[("Model description<br/>once per model")]
  WIT[("Witness<br/>once per inference")]
  IO(["Public input and output"])
  SETUP["setup (Rust)<br/>build and hash the preprocessed columns"]
  COMMIT[("Model commitment<br/>published alongside the weights")]
  PROVE["prove (Rust)<br/>fill tables, link them with LogUp"]
  PROOF[("Proof")]
  VERIFY["verify (Rust or WASM)"]
  RESULT(["Accept or reject"])

  MODEL --> EXPORT
  MODEL --> RUN
  QUANT --> EXPORT
  QUANT --> RUN
  EXPORT -. runs index tensors .-> TG
  RUN -. executes on any accelerator .-> TG
  EXPORT --> DESC
  RUN --> WIT
  RUN --> IO
  DESC --> SETUP
  SETUP --> COMMIT
  DESC --> PROVE
  WIT --> PROVE
  PROVE --> PROOF
  COMMIT --> VERIFY
  PROOF --> VERIFY
  IO --> VERIFY
  VERIFY --> RESULT
```

Solid arrows are data moving between steps; dotted arrows are calls into tinygrad. The three Rust steps all call the STARK library, which is not drawn. tinystark is a separate package that imports tinygrad at a pinned commit and does not modify it, and the only things crossing from Python to Rust are the model description and the witness.

### Two artifacts with different lifetimes

| Artifact | Produced | Contains |
| --- | --- | --- |
| Model description | Once per model and input shape | Operations, tensor shapes, quantization parameters, weights, and the wiring (which indices each operation reads) |
| Witness | Once per inference | Every intermediate tensor value from one forward pass, plus prover hints |

### The pipeline

| Step | Runs in | When | Produces |
| --- | --- | --- | --- |
| 1. Export | Python, on tinygrad | Once per model | Model description file |
| 2. Setup | Rust | Once per model | Model commitment: the Merkle root of the preprocessed columns, the list of tables with their heights, and the proof parameters |
| 3. Run | Python, tinygrad on any accelerator | Per input | Output and witness file |
| 4. Prove | Rust, on the STARK library | Per input | Proof file |
| 5. Verify | Rust or WASM | Per proof | Accept or reject |

Setup is not a trusted setup. It hashes the public, model-specific columns so that the verifier does not re-read the weights on every proof. The result is the model commitment, which the literature calls a verifying key. It is not a cryptographic key: it holds no secret and nothing is signed. Anyone can recompute it from the public model and check that it matches.

### The model is data, not code

In Stwo a table's constraints are Rust code, parameterized by the table's height and by the identifiers of its preprocessed columns. The prover contains a fixed set of such table types, one per gadget. At run time it instantiates one table per layer from the model description, which determines only how many tables there are, how tall each is and what goes in its preprocessed columns. This is the approach a zkVM takes: the chips are fixed and the program lives in preprocessed columns.

The list of tables and their heights is therefore part of the statement. The verifier takes it from the model commitment and never from the proof.

One thing besides heights reaches the verifier as a parameter: the rescale table's shift and quotient width. They decide how many limb columns that table has, so they cannot be data in a column. They are part of each rescale table's entry in the commitment's table list, which the verifier trusts as it trusts the root, and which is bound to the transcript. Milestone 2 held the shift in preprocessed columns instead; that stopped being possible once the range checks needed a limb layout.

### Exporter design

The exporter does not read tinygrad's graph. A model is written as calls to this package's quantized layer functions (`linear`, `conv2d`, `add`, `activation`). Each function does three things:

1. Computes its result with tinygrad Tensor operations.
2. Appends a record of itself (type, tensor names, shapes, shift, table) to the description being built.
3. For a multiply-accumulate layer, derives the wiring by running the layer's own movement operations on a tensor of element indices.

**As built at milestone 4.**

- A model is a Python function made of `st.linear` and `st.activation`. Called normally they just compute; called while a recorder is active they also note what they did and keep every intermediate tensor, realized.
- `export` records one call of the model on a probe input and names the operations `op0`, `op1`, ... and the tensors `t0`, `t1`, ...
- At milestone 4 a model was a plain chain: each layer read the tensor the layer before it produced, exactly once. Since milestone 6 it is a graph; see below. In both, a tensor is recognised by identity, so a model that applies any tinygrad operation of its own between layers is refused.
- An activation must directly follow the layer whose output it reads, before anything else reads that output, and is folded into that layer. A layer with none is described with the identity table.
- The dense layer's unfold is `quant.dense_unfold`: an `unsqueeze` and an `expand`. The value path multiplies the unfolded input by the weights and sums; the wiring is the same function applied to `arange(n_in)`.
- **The self-check runs on every export.** The description is evaluated in numpy from its exported arrays alone, gathering through the wiring, and every accumulator, quotient, saturated value and output must equal what tinygrad computed on the probe input. A description that disagrees is never returned.

**Why not walk the scheduled graph.** Reading current tinygrad source showed this is the most fragile option available:

- `Tensor.schedule()`, `ScheduleItem` and ShapeTracker no longer exist on master. The schedule entry point has changed more than once since the August release, and several operations were renamed in the same period.
- There is no switch to disable kernel fusion. Kernel boundaries follow realized buffers, and bias, rescale and clamp fuse into the convolution kernel.
- Inside a kernel, movement operations are index arithmetic over loop ranges. Recovering explicit indices means maintaining an evaluator for those expressions.
- An activation table lookup lowers to a 256-way compare-and-sum, which the exporter would have to recognise and turn back into a lookup.

**Why this is safe.** The proof is a statement about the model description. If the exporter's description disagreed with what tinygrad computed, the honest witness would fail the constraints and no proof would be produced. The exporter can cause a failure to prove; it cannot cause a false statement to verify.

**Wiring from index tensors.** For a convolution, the layer function owns its unfold: pad, pool into windows, reshape and permute. It applies exactly the same calls twice, once to the values and once to an int32 tensor holding each input element's flat index, padded with −1. The second result is the input index of every multiply. It does not call `Tensor.conv2d`, whose internals would then have to match.

- A multiply whose input index is −1 reads padding. As built, its cell in the check table has a preprocessed flag that leaves its value out of the sum and makes no lookup. The value is not forced to zero; it is not read at all, so what the prover writes there does not matter.
- The pooling helper tinygrad uses for this is private (`_pool`). Pin it and cover it with a test.

**As built at milestone 6.**

- A model is a graph. The layer functions are `st.linear`, `st.conv2d`, `st.add`, `st.activation` and `st.flatten`. A layer may read the model's input or the output of any earlier layer, and a tensor may be read more than once, which is what a residual connection needs. Every layer's output must be read by something, or be the model's output.
- `st.flatten` is not a layer. It gives the same tensor another shape with its elements in the same order, and nothing is proved about it. A dense layer reads a flattened tensor. An add does not accept one tensor flattened and the other not.
- A convolution reads a (channels, height, width) tensor, with zero padding and a stride. There is no dilation and no batch dimension in version 0. Groups were added at milestone 12.
- The convolution's unfold is `quant.conv_unfold`: tinygrad's `pad`, its pooling helper, a permute and a reshape. The values go through it padded with 0, and at export a tensor of element indices goes through it padded with −1. tinygrad's own `conv2d` is the same two steps followed by a multiply and a sum; it is not called, and a test compares it with this implementation.
- **The wiring is derived twice.** The exporter writes the index array it got from tinygrad's movement operations. Setup computes the same array from the declared kernel, stride and padding alone, and refuses a description whose array differs. So a description cannot say `conv2d` and commit to other wiring.
- The pooling helper is pinned by a test that compares the exporter's wiring with the convolution's definition written as plain loops, on each working backend.
- The exporter checks itself: it gathers values in numpy using the exported wiring, recomputes every accumulator, and compares with what tinygrad produced.

**Keeping intermediates.** Each layer function realizes its output, and the run keeps a reference to it. A realized tensor's buffer stays readable for as long as the tensor is alive. This needs no hook into tinygrad.

### User-facing API

As built at milestone 4, with the `matmul` argument of milestone 5:

```python
from tinygrad import Tensor
import tinystark as st

def model(x):                      # built from st's layer functions
    x = st.activation(st.linear(x, layer0), st.relu_table())
    x = st.activation(st.linear(x, layer1), st.relu_table())
    return st.linear(x, layer2)

# once per model
description = st.export(model, input_shape=(784,))
commitment = st.setup(description, "model/")   # matmul="check" (default) or "rows"

# per inference
x = Tensor(image)
y, witness = st.run(model, x, description)   # normal tinygrad run, intermediates kept
proof = st.prove(description, witness, "model/", "run/")

# anywhere: the commitment, the public input and output, and the proof
assert st.verify(commitment, public_input=x.numpy(), public_output=y.numpy(), proof=proof)
```

Differences from the first sketch: the bridge is files, so `setup` and `prove` take the directories they write to; and `run` takes the description, so that it can refuse a model other than the one exported. `examples/mnist_scale_mlp.py` is this, for a 784-128-64-10 model.

Since milestone 6 a model may have convolutions and a residual connection. `examples/residual_cnn.py` is this:

```python
def model(x):                                  # x has shape (1, 16, 16)
    h = st.activation(st.conv2d(x, stem), relu)
    r = st.conv2d(h, block)
    h = st.activation(st.add(r, h), relu)      # the residual connection
    h = st.activation(st.conv2d(h, down), relu)
    return st.linear(st.flatten(h), fc)
```

### Division of responsibility

| Python (on tinygrad) | Rust (prover crate) |
| --- | --- |
| Record quantized layer calls and emit the model description and wiring | Define the generic tables and their constraints |
| Run the forward pass while retaining every intermediate buffer | Lay witness values into table rows |
| Compute hints, such as the quotient and remainder of each rescale | Compute lookup multiplicities and read counts |
| Own the quantization scheme and its reference semantics | Call the STARK library to commit, prove and verify |
| Check every static bound and refuse to export on failure | Perform the verifier-side checks the library leaves to the caller |

### The bridge

Start with files and a command-line prover: Python writes the description and witness to disk, and a Rust binary reads them. This is slower than an in-process binding but trivially debuggable. Move to a PyO3 binding that shares numpy buffers once the formats settle.

## Arithmetization design

The proof is a multi-table AIR: one table type per gadget, linked by lookup arguments. Integer arithmetic handles the linear parts exactly, and lookups handle everything that is not arithmetic.

### Representing integers in a field

The field is M31, the integers modulo p = 2^31 − 1. Signed integers map to field elements, with a negative value −v stored as p − v. Field arithmetic then equals integer arithmetic as long as no intermediate value reaches the size of the field.

That condition must be enforced, not assumed, and in a 31-bit field the margin is thin. An int8 × int8 product needs 16 bits, and a sum of n such products needs 16 + log₂ n bits. Every accumulator has a static bound, computed at export from the actual weights and checked against the field size. The exact rule is in the [quantization spec](#accumulator-bound).

### One gadget per layer operation

| Operation | Constraint | Notes |
| --- | --- | --- |
| Multiply-accumulate (linear) | acc\_next = acc + w · x, with a preprocessed flag that resets acc to the bias at the start of each output element | Degree 2. One row per scalar multiply. The only way through milestone 4; kept since as the baseline. |
| Randomized matmul check (linear, convolution) | r^T Y s = (r^T W)(X s) for random r and s | Built for dense layers at milestone 5 and for convolution at milestone 6. The default for dense layers; the only way for a convolution. See below. |
| Rescale (shift right by s with rounding; v0 uses power-of-two scales, so there is no multiplier) | Prover supplies q and r. Constrain acc + 2^(s−1) = q · 2^s + r, with 0 ≤ r < 2^s | Division is not a field operation, so the prover supplies the result and the constraint multiplies back. |
| Clamp to int8 | Saturate q to \[−128, 127\] with two selector bits and range lookups; constraints are in the quantization spec |  |
| Single-input activation (ReLU, SiLU, GELU, sigmoid, tanh) | Lookup of (x, y) into a 256-row table | The table is computed once offline in floating point. Cost is the same for every function. |
| Elementwise add (residual connections) | y = saturate(a + b), then the activation table | Both inputs are at the same scale in v0, so there is no rescale: each input was brought to that scale by the layer that produced it. Built at milestone 6. |
| Add with shifts (tensors at different scales, or an output at another) | acc = a · 2^(s\_a) + b · 2^(s\_b), then rescale, clamp and the activation table as for a layer | The left shifts bring the two inputs to one scale; the sum is an accumulator like a layer's. Built at milestone 14. |
| Max pooling | y = the largest element of a window, then the activation table | No rescale and no saturation: the maximum is one of the int8 elements read. A selector for each element of the window says which. Built at milestone 11. |
| Product of two computed tensors (channel dot: attention scores) | The randomized matmul check with both sides read from tensors, then rescale, clamp and the activation table as for a layer | The only way for this operation: there is no table with a row per multiply. Built at milestone 18. |
| Softmax and the product after it (softmax average) | Each score's weight is looked up by its distance from the row's largest; the weighted sums are the check between two computed tensors; then 2 · acc + S = y · 2S + r with 0 ≤ r < 2S, where S is the sum of the row's weights | No saturation: an average of int8 values is one. The probabilities are never rounded. Built at milestone 19. |
| Layer normalization | For each position, with m the sum of its n scaled channels and Q the sum of their squares: ρ² ≤ n · Q − m² < (ρ + 1)², then each channel's deviation times its gain over (ρ + 1) · 2^s, rounded and saturated | Two integers for each channel, both preprocessed. The variance may be wider than the field. Built at milestone 20. |
| Joining tensors, taking part of one | None: an output element is an element of another tensor | A row reads the one and writes the other, and the value is one cell. Which is which is preprocessed. Built at milestone 21. |
| Constant (a tensor that is part of the model) | None | Its elements are preprocessed, so the prover supplies nothing. Built at milestone 21. |
| Movement (reshape, permute, pad, expand, stride) | None | Changes only which index reads which, which is wiring. |

### Tables

| Table | Preprocessed columns | Witness columns |
| --- | --- | --- |
| Input | element index, real-row flag, read count | value |
| Length, a padded model's: a row for each position of its text | the position, a real-row flag, how many cells of the padded softmax tables read its bit | the position's bit, 1 before the text's length and 0 from it on, read from the verifier |
| Multiply-accumulate, one for each dense layer proved by rows | weight; `init` (the bias on an output's first row, else 0); `keep` (0 on an output's first row and on padding, else 1); last flag; output index; input index; real-row flag | input value, acc |
| Matmul check, in place of multiply-accumulate, shared by layers of one shape | weights, a few per row; for each value column the index of the input element it reads and a flag saying whether it reads one; with several rows to a group, two selectors marking a group's first and last row; the bus id of the tensor a row reads; flags for a layer's first and last row and for the first row of each group of a convolution with groups but the first; the layer's key for its sum | input values, a few per row; in the interaction trace, a running sum, and with several rows to a group the group's running weights and running values |
| Dot check, a few rows per channel, shared by channel dots whose two tensors have the same numbers of positions | for each cell of either side the index of the element it reads and a flag saying whether it reads one; two selectors marking a channel's first and last row; the bus ids of the two tensors a row reads; the flags for an operation's first and last row and for the first row of each group but the first; the operation's key for its sum | the elements of both tensors, a few of each per row; in the interaction trace, the channel's running sum of each side, and the running sum of their products |
| Softmax, a few rows per row of scores, shared by softmaxes | the index of a row's first score; a flag for each cell saying whether it holds one, which is 0 too where a mask drops the key; a selector that is 0 on the first table row of each row of scores; how many outputs the row's total divides, on its last table row; the number of the row of scores; the bus ids of the scores, of the operation's weights and totals, and of its exponential table; in a padded table, the key of a row's first cell and a flag for each cell saying whether its key is its query's own | for each cell its score, its weight and a selector; the row's largest score; the number of selected scores so far; the sum of the weights so far; in a padded table, for each cell its key's bit and whether it takes part. See [`PADDING.md`](PADDING.md#the-padded-softmaxs-constraints) |
| Division, a row per output of a softmax, shared by those whose remainders have as many bytes | output index, real-row flag, read count; the two selectors of the running sum; the number of the row of scores whose total divides it; the bus ids of the tensor written, of the activation table and of the operation's totals | acc; the total; byte limbs of r and of 2S − 1 − r; the quotient; the output value; in the interaction trace, a running sum |
| Exponential, one for each different table of weights | distance from the largest score, weight | multiplicity |
| Layer norm, a row per element, shared by layer normalizations whose divisions are checked to one width | element index, real-row flag, read count; flags that mark a position's first and last channel; the number of the position; for the channel its scale, the square of that, its gain, and the product of the two with the number of channels; the bus ids of the tensors read and written, of the activation table and of the operation's roots | the value; the position's sum and sum of squares so far; its whole sum and its divisor; limbs of the two distances that bound the quotient; the saturated quotient; the output value |
| Root, a row per position, shared by layer normalizations | the number of the position, real-row flag; the number of channels, and that modulo 256; two to the shift; the bus id of the operation's roots | limbs of m, of Q, of ρ, of n · Q − m² − ρ² and of 2ρ less that, and of a carry; the divisor |
| Layer norm and root of wide tensors (v1), the same two tables marked `wide`, shared by the layer normalizations that read wide tensors | as above, with the number of channels in place of the scales and the bus id of the positions' shifts | in the layer norm table the value, its two bytes, the running sums of the offset values and of their bytes' products, the position's sum, divisor, 2^t, 2^max(0, t − 9) and ⌊2^(t−1)⌋, and 2^(15 − t); limbs of the shifted numerator, of it times 2^max(0, t − 9), of the shift's remainder and of that times 2^(15 − t); the division's limbs, the quotient and the output. In the root table four bytes each of the three sums, the offset sum, the root and its two distances; seven carries; sixteen selectors of the shift; limbs of the shifted divisor, its remainder, that scaled, and its distance from its least; the divisor. See [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md) |
| Rescale, a row per layer output, shared by layers of one shift, quotient width and output width (also holds saturate and activation columns) | output index, real-row flag, read count; the bus ids of the tensor a row writes, of the activation table it uses and of the multiply table its accumulator comes from. The shift, the quotient width and the width of the output, which the table saturates at, are table parameters. With the matmul check: output index, read count, bias, two selectors for the running sum, and the same two bus ids. | acc; byte limbs of r, of q + 2^(B\_q−1) and of d; b\_lo; b\_hi; saturated value; output value. With the matmul check, a running sum in the interaction trace. |
| Add, shared by adds of one output width and one width of their wider input (also holds their saturate and activation columns) | element index, real-row flag, read count; the bus ids of the two tensors a row reads, of the tensor it writes and of the activation table it uses | both input values, b\_lo, b\_hi, byte limbs of d, saturated value, output value |
| Scaled add, a row per output element, shared by the adds with one pair of input shifts and one pair of input widths | element index, real-row flag; the bus ids of the two tensors a row reads and the id its sum goes under. The two shifts and the two widths are table parameters. | both input values. The sum is not a column: it is an expression over the two, put on the bus for the add's rescale table |
| Product, a row per output element, shared by products | element index, real-row flag; the bus ids of the two tensors a row reads and the id its product goes under | both input values, and their product, which is a column with the one constraint acc = a · b. It goes on the bus for the product's rescale table. An expression of degree 2 in a lookup's tuple would put the lookup's constraint above the framework's degree bound |
| Rotary, a row per output element, shared by rotaries | element index, real-row flag; the index of the element it is paired with, at the same position of the partner channel; the bus id of the tensor both are read from; the row's cos and sin; the id its sum goes under | the element, its partner, and acc = cos · a + sin · b, a column with that one constraint, for the rotary's rescale table |
| Max pooling, a row per output element, shared by poolings with windows of one size (also holds their activation columns) | element index, real-row flag, read count; the bus ids of the tensor a row reads, of the tensor it writes and of the activation table it uses; for each element of the window the index of the input element it reads and a flag saying whether it reads one. The window's size is a table parameter. | for each element of the window its value and a selector; the maximum; the output value |
| Copy, a row per output element, shared by all joins and parts | element index, real-row flag, read count; the bus id of the tensor a row reads and the index of the element; the bus id of the tensor it writes | the value |
| Constant, a row per element, shared by all constants | element index, read count, the bus id of the tensor, the value | none |
| Embedding, a row per output element, shared by embeddings | element index, real-row flag, read count; the index of the token whose id it reads; its channel times the vocabulary's size; the bus ids of the ids, of the tensor it writes and of the embedding's entries | the id, and the value looked up under the key channel · vocab + id |
| Entries, a few for each embedding, a row per entry | the key channel · vocab + id, the entry's value, and a flag that is 0 on padding rows. Part p holds the keys from p · 2^22, at most 2^22 of them: the proof library holds memory in proportion to the tallest table, and one table of Laya's 51.6 million entries would need about 140 GB | multiplicity, which must be 0 on a padding row |
| Activation function, one for each different table of 256 entries, and one for each width of a wide output: the identity on that width, of 2^b rows (v1) | input, output | multiplicity |
| Range | value | multiplicity |

The Activation, Exponential and Range multiplicities are witness columns because they depend on the data. That is safe: the table's values are preprocessed, so the prover can only choose how often each fixed entry is used.

Three choices here differ from the first draft:

- **Weights are preprocessed columns of the table that uses them.** There is no separate weights table and no weight lookup. Which weight a row uses is fixed by the model, so it can be written straight into that row.
- **There are no separate tensor-value tables.** The row that produces a tensor element is the tensor's entry for that element.
- **Read counts are preprocessed.** How many times each element is read is fixed by the wiring, so the prover does not get to choose it.

**Tables are shared.** Since milestone 9, operations whose tables would have the same parameters share one table: each has a run of consecutive rows, in the order of the operations, and the rows after the last are padding. What differs from one operation to the next is in preprocessed columns, which now include the bus ids of the tensors a row reads and writes and of its activation table. The table list says which operations each table holds. See [Shared tables](#shared-tables) for how far tables are shared and what it costs.

Every table is padded to a power-of-two height. Padding rows have every preprocessed column zero, and every constraint and lookup must be written so that a padding row contributes nothing. The constraints wrap from the last row to the first, so the first row's `keep = 0` is what isolates it from the padding.

As built, the multiply-accumulate constraint is acc = keep · acc\_prev + init + w · x, which forces acc to zero on padding rows. A padding row of the rescale table is different: it is an honest rescale of a zero accumulator, with real range and activation lookups, and only its links to other tables switched off by the real-row flag and a zero read count. That needs no gating on the arithmetic.

**One relation.** All lookups share a single LogUp relation, the bus, with tuples (id, a, b). The id says what the tuple is: the public input, a tensor, an operation's accumulators, a softmax's weights, its totals, an activation table, an exponential table, an embedding's entries, or the byte range table. Two kinds of tuple are longer. One is a position's sum, sum of squares and divisor in a layer normalization, which is (id, position, and the three). The other: a checked layer's sum on its way from one table to the other, which is (id, key, and the four coordinates of an extension-field element). One relation means one pair of lookup challenges, which is one of the rules that keeps the Starknet route open.

**Limbs.** A value of k bits is ⌈k/8⌉ byte limbs, least significant first, each looked up in the 256-row range table. When k is not a multiple of 8, the top limb times 2^(8 − k mod 8) is looked up as well, which holds only if that limb fits its share of the bits. The remainder, the shifted quotient and the saturation distance are not columns of their own; they are what their limbs add up to.

### Wiring

AIR constraints relate only adjacent rows, but a multiply-accumulate row needs one specific activation from elsewhere. Wiring is therefore done with lookups.

**The tensor relation.** Every tuple is (tensor id, element index, value). All three parts are needed:

- Without the tensor id, a read could be satisfied by a different tensor.
- Without the element index, values could be reordered within a tensor.
- The tensor id and element index on the producing side are preprocessed. If the prover could choose them, it could list one index twice with two values and show different readers different values.

A producing row (in the Input, Rescale or Add table) puts its tuple into the relation with its preprocessed read count as multiplicity. Each reading row (in a multiply-accumulate or add) takes one tuple out, with its tensor id and input index preprocessed.

**The accumulator relation.** The last multiply-accumulate row of each output element puts (layer id, output index, acc) into a second relation, and the matching Rescale row takes it out. Without this link nothing ties the rescaled value to the accumulated one.

**Public input and output.** The verifier takes part in the tensor relation directly, at a cost linear in the size of the input and output:

- For the input, the verifier adds one producing term per element under a reserved tensor id. The Input table reads each of those once and re-emits the value under the model's input tensor id with its read count.
- For the output, the verifier adds one reading term per element. The final layer's read counts include that read.
- The verifier rejects any input or output value outside \[−128, 127\] before doing this, but for a model whose input is token ids: there it rejects an id that is negative or not below the vocabulary's size, which the commitment states.

Most of the design effort is here, not in the arithmetic.

**An alternative to decide at milestone 3.** zk-inference-prover links components by comparing random-evaluation claims instead of per-element lookups: the producer and the consumer each keep a running sum of their values against powers of a challenge, and the verifier checks the two sums are equal. Where a consumer reads a whole tensor in a fixed order, that replaces one lookup per element. LogUp stays necessary where the index map is arbitrary, as with convolution padding. Milestone 0's challenge-column probe is this mechanism.

### The lookup argument

Lookups use LogUp. Each tuple is compressed to one extension-field element with a random α, and the argument checks that the following holds for a random z, where the left sum runs over every tuple taken out and the right sum over every tuple put in, with multiplicities m:

```latex
\sum_i \frac{1}{z - (a_i + \alpha b_i + \alpha^2 c_i)} = \sum_j \frac{m_j}{z - (t_j + \alpha u_j + \alpha^2 v_j)}
```

If any tuple taken out was never put in, the left side has a pole the right side lacks, and the equality fails for almost every z. The sums are enforced with running-total columns in the interaction trace. In Stwo each table reports a claimed sum, and the caller checks that all claimed sums, plus the verifier's own terms for the public input and output, add to zero.

Two limits follow from the field:

- Challenges come from QM31, which has about 2^124 elements. The base field is far too small.
- Multiplicities are counted modulo p. The exporter must check that the number of reads of any one tuple, and the total number of lookups in a relation, stay below 2^31 − 1.

### What the verifier must check itself

Stwo's `verify` checks that the committed columns satisfy the constraints. It does not know what the statement is. The project's verifier adds these checks, each with its own negative test. Milestone 0 implemented the first four and the transcript binding for a toy statement, and confirmed that each is necessary: see `prover/src/orientation/two_tables.rs`.

| Check | What goes wrong without it |
| --- | --- |
| The preprocessed root in the proof equals the root in the model commitment | The prover substitutes different weights or wiring |
| The list of tables, their heights and their preprocessed column identifiers come from the commitment | The prover proves a different, smaller computation |
| All claimed sums plus the public input and output terms add to zero | The lookups are not actually connected, or the proof is about a different input or output |
| The proof parameters match the commitment's | The prover chooses weak parameters |
| Public input and output values are in int8 range | An out-of-range input breaks the accumulator bound |
| The public input and output are mixed into the transcript before any challenge is drawn | The prover looks at the lookup challenges and then searches for an output whose terms balance |
| A panic inside the library's verifier is reported as a rejection | A malformed proof crashes the verifier, and a caller that treats "did not fail cleanly" loosely accepts it |
| Every field element in the proof is in canonical form, below the modulus | Stwo's field type deserializes any 32-bit value and its arithmetic assumes reduced inputs. No accepted proof was found without this check; it is a second guard, not a known hole. |
| The proof carries exactly one claimed sum for each table of the commitment | A proof with too few makes the verifier panic; one with too many carries bytes that mean nothing. Until milestone 9 the proof also carried a matmul claim for each checked layer, and their number was checked the same way. There are none now: a layer's two tables are linked by the bus. |
| The last FRI polynomial's stored size matches its coefficient count | Stwo stores the size beside the coefficients and never compares them. In a release build a size off by a multiple of 64 changes no verdict, so one proof has several byte strings. Found when a bit-flipped proof was accepted. |
| The tables put fewer entries on the lookup bus than the field has elements | A value that is in no table, looked up exactly 2^31 − 1 times, adds nothing to the lookup sum. Every range check rests on this. Found missing by the [soundness audit](SOUNDNESS_AUDIT.md). |
| The proof's bytes are the ones its contents encode to | The decoder takes padded numbers, so one proof has many files. The same audit found this. |
| `io.npz` is laid out as numpy writes it, with every byte accounted for: the members from the first byte, the directory that lists them, the end record | The verifier checks one output and numpy shows another. A zip reader may start from the end record, a zip64 record or the members' own headers, and numpy takes a file that does not begin with a member for a pickle. |
| The numbers in a commitment are within the spec, compared so that no sum can wrap | A number near 2^32 passes a check that adds first, and the verifier crashes further on in place of refusing |

A chain of segments (milestone 23, [`SEGMENTED_PROVING.md`](SEGMENTED_PROVING.md)) adds its own checks, in `chain.rs`, before each segment's proof is verified as above:

| Check | What goes wrong without it |
| --- | --- |
| The chain proof has one proof for each segment of the commitment and one boundary between each two | A segment is left out, or one is proved twice, and the chain says what its segments do not |
| Each segment is verified against its entry of the chain commitment, in order, on the boundary before it and the boundary after it | Segments are exchanged, or a segment of another model stands in |
| Each boundary is read once and is both segments' public value | What left one segment is not what entered the next, and the segments are each honest while the chain is not |
| The first segment's input is the statement's input, and the last segment's output its output | The chain proves something of other ends |
| Each segment's output is the next one's input, by name, by length and by width | A commitment of segments that do not fit is taken |
| Each boundary is given in the form its width has, int8 or 16-bit values, and inside its width; the chain's own input and output are int8 or token ids | One boundary has two encodings, or a value that a segment's tensor cannot hold enters the next one |
| Every segment has the chain's parameter set | One weak segment stands for the chain |
| The chain proof's bytes are the ones its contents encode to | One chain proof has many files |

### Matrix multiplication: two strategies

**Baseline: one row per multiply.** Simple and local, but the trace is as long as the model's operation count. It is used for dense layers through milestone 4, where an MNIST-scale MLP needs about 2^19 rows. It is never built for convolution, where the count is output channels × kernel size × output positions.

**Randomized check.** Prove a check of the product, not the product. To verify Y = W · X, commit to Y, derive a random vector r from the transcript, and check:

```latex
r^{\top} Y = (r^{\top} W) \, X
```

A false Y passes with probability about 1/|QM31|, because r is drawn from the extension field. Drawn from the base field the error would be 2^−31, which is useless.

Where the saving comes from: for W of size m × k and X with P columns, the baseline costs m · k · P multiplies and the check costs about m · k + k · P + m · P. P is the number of output positions of a convolution, or the batch or sequence length of a linear layer. With a single input vector (P = 1) every weight is still touched once. Even then the cost moves almost entirely into preprocessed cells: zk-inference-prover measures 0.09 committed cells per weight.

How it fits Stwo's three trees: Y is part of the main trace, which is committed before any challenge is drawn. r is derived from the same draw as the LogUp challenges, and the check's columns sit in the interaction trace beside the LogUp columns. No fourth tree and no second challenge round is needed, which matters for the [Starknet option](#verifying-on-starknet). Milestone 0 confirmed this layout works on Stwo 2.3.0 with a smaller instance of the same mechanism (`prover/src/orientation/challenge_column.rs`): powers of a challenge and a running inner product, as extension-field columns in the interaction tree, in one component with a LogUp relation.

Build the baseline first for correctness, then the randomized check, and measure both on the same dense layer. Convolution is built on the randomized check only. Study zk-inference-prover's `prover/src/gadgets/freivalds` before designing the columns.

**As built at milestone 5, for a dense layer.** A layer computes acc\_j = b\_j + Σ\_i W\_ji · x\_i. One challenge r is drawn with the lookup challenges, and output j is weighted by ρ\_j = r^(n\_out − 1 − j). Two tables each prove one side of

```latex
\sum_j \rho_j \, (acc_j - b_j) \;=\; \sum_i x_i \Big( \sum_j \rho_j W_{ji} \Big)
```

and both sides are compared with one value the proof carries, the layer's **claim**:

- **The matmul check table** has one row per input element. The weights are preprocessed, one column per output, so the inner sum is a fixed combination of a row's columns with constants the verifier computes. It is not a committed column. The row reads x\_i from the tensor over the bus, once. A running sum in the interaction trace adds x\_i times the inner sum on every row and gives back an equal share of the claim; the steps are constrained all the way round the cycle, so the products add up to the claim. No selector marks a first or last row.
- **The rescale table** already commits to the accumulators. It folds them, less the preprocessed biases, into a running sum by Horner's rule, and the row of the last output must hold the claim. The accumulators do not cross the bus.

The accumulators, the inputs and the weights are all fixed before r is drawn. If any accumulator is wrong, the difference of the two sides is a nonzero polynomial in r of degree below n\_out, and a random r is a root with probability at most (n\_out − 1)/|QM31|.

What it costs, measured on the development machine with the insecure test parameters (`cargo run --release --example compare_matmul`; best of a few runs):

| Model | Way | Preprocessed cells | Committed cells | Columns | Prove | Verify | Proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 784 → 128 | rows | 921,728 | 798,592 | 72 | 152 ms | 0.6 ms | 19,891 B |
|  | check | 137,600 | 21,888 | 204 | 10 ms | 0.8 ms | 15,893 B |
| 1024 → 1024 | rows | 7,346,944 | 6,334,976 | 72 | 1,226 ms | 0.9 ms | 27,560 B |
|  | check | 1,073,920 | 117,248 | 342 | 38 ms | 1.5 ms | 24,415 B |
| 4096 → 256 | rows | 7,353,856 | 6,323,456 | 72 | 1,226 ms | 1.2 ms | 27,061 B |
|  | check | 1,071,104 | 69,888 | 332 | 33 ms | 1.7 ms | 23,150 B |
| 784 → 128 → 64 → 10 | rows | 987,504 | 859,248 | 188 | 154 ms | 0.9 ms | 26,597 B |
|  | check | 148,240 | 29,296 | 402 | 13 ms | 1.4 ms | 24,091 B |

Committed cells are the main and interaction traces together. The numbers are for whole proofs, so they include the rescale, activation and range tables, which are the same both ways.

- **The prover is 12 to 37 times faster**, and the gap grows with the layer.
- **Committed cells fall to a few per input element.** What remains is about one preprocessed cell per weight, as the prior art found.
- **The cost moved to the column count.** A layer with n outputs had n weight columns at milestone 5, and every column is opened at every query: with 1024 outputs the proof was larger than by rows and verification six times slower. Milestone 6 splits the weights over several rows, as described next, and the table above is from after that change.

**As built at milestone 6, for convolution and for dense layers alike.** To the prover a dense layer and a convolution are the same thing: a matrix product over an unfolded input. With c\_out rows of weights, P output positions, and u\_kp the input element that element k of a window reads at position p (zero for padding):

```latex
acc_{o,p} = b_o + \sum_k W_{ok} \, u_{kp}
```

A dense layer has one position. The check is now two-sided, over outputs and positions, but still with one challenge z: output element (o, p) is weighted by z^(c\_out · P − 1 − o · P − p), which is r^(c\_out − 1 − o) · z^(P − 1 − p) with r = z^P. A wrong accumulator anywhere passes with probability at most (c\_out · P − 1)/|QM31|.

- **The rescale table** is unchanged. It holds the output elements in order, so Horner's rule with z gives exactly these weights.
- **The check table** has a group of rows for each column k of the weight matrix. Over a group's rows it holds that column's c\_out weights, a few per row, and the P input elements the column multiplies, a few per row. Two running columns fold each side by Horner's rule, the weights with r and the values with z, and the group's last row adds the product of the two to the table's running sum. Spare slots come first in a group and hold zeros, which Horner's rule ignores.
- **A group that fits one row has no running columns.** Its two sides are expressions over that row. A dense layer of up to 256 outputs is laid out this way, exactly as at milestone 5.
- **The layout is a choice of the prover**, recorded in the commitment's table list: 16 input values to a row where a layer has that many positions, and at most 256 weight columns. So a dense layer of 1024 outputs now has 4 rows per input and 256 weight columns.
- **A convolution reads an input element once for every window it is in**, each read a lookup. That is the convolution's unfold made explicit, and it is where a convolution's committed cells go.
- **A convolution has no table with a row per multiply.** `--matmul rows` applies to dense layers.

**Convolutions with groups, as built at milestone 12.** With g groups the weight matrix is in g blocks: its rows and its columns are each cut into g equal runs, and row o has weights only in the columns of its own run. The identity being checked is the same one. What changes is that the table holds only the blocks:

- **The check table has the shape of one group.** It still has a group of rows for each column k of the whole matrix, with the P input elements the column multiplies; the column's weights are now the c\_out / g of its own block. A depthwise convolution, with one output channel to a group, has one weight to a column.
- **The running sum steps from one group to the next.** Within a group, output (o, p) is weighted as before, counting o within the group. The outputs of group γ need those weights times z^((g − 1 − γ) · m), with m = c\_out / g · P the outputs of one group. So on the first row of each group but the first, the running sum is multiplied by z^m before the row adds its product: Horner's rule over the groups. A preprocessed flag, `next`, marks those rows, and the constraint is sum = (1 − start + next · (z^m − 1)) · sum\_prev + product.
- **The rescale table is unchanged.** It holds every output element in order and folds them with z, whatever the groups.
- **A table of one shape holds layers with and without groups.** A layer without groups has no row marked `next`. So the step's power comes from the table's shape alone, and the number of groups is in preprocessed columns, not in the table list.
- **The wiring is unchanged.** Groups decide which weights multiply a row of the unfolded input, not what the row reads.

**Between two computed tensors, as built at milestone 18.** A channel dot's accumulators are acc\_ij = Σ\_k a\_ki · b\_kj, where both tensors depend on the input. The identity being checked is the same one, with a\_ki in the place of the weight W\_ik and no bias, and so is the challenge:

- **Both sides are read over the bus.** The check needs the accumulators and the two matrices fixed before the challenge is drawn. A layer's weights are fixed because they are preprocessed. Here both tensors are in the main trace, which is committed before the challenge is drawn, and each cell is tied to its tensor by a lookup. No fourth tree and no second draw is needed.
- **Each element of each tensor is read once**, however many products it is in. For two tensors of C channels and P positions that is 2 · C · P reads for C · P² products.
- **A group of rows is a channel.** It always has its two running columns, even where it fits one row. Both sides have a flag on every cell, and the product of two flagged sides on one row would be a constraint of degree 4, where the tables are limited to 3.
- **Groups step as a convolution's do**, and the rescale table is a checked layer's, with a bias of zero. A channel dot shares it with layers of the same shift and quotient width.
- **The error is a layer's**: at most (g · P\_a · P\_b − 1)/|QM31|, the number of outputs less one.

Measured the same way (the second table's `rows` line is what the multiply tables alone would hold, if they existed):

| Model | Way | Preprocessed cells | Committed cells | Columns | Prove | Verify | Proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN, 1 × 16 × 16 image, 8 channels: 249,856 multiplies | check | 147,792 | 416,112 | 551 | 30 ms | 1.4 ms | 31,774 B |
|  | rows | about 1.8 million | about 1.6 million |  |  |  |  |
| CNN, 1 × 32 × 32 image, 16 channels: 3,768,320 multiplies | check | 1,114,960 | 3,204,144 | 545 | 151 ms | 1.6 ms | 35,612 B |
|  | rows | about 29 million | about 25 million |  |  |  |  |

The CNN is the shape of `examples/residual_cnn.py`: a convolution, a residual block, a strided convolution and a dense layer. For the larger one that is 0.85 committed cells and 0.3 preprocessed cells per multiply.

### Shared tables

**As built at milestone 9.** Until then every operation had tables of its own, about 115 columns for each, and every query of a proof opens every column. A network with the convolutions of ResNet-20 had 3,525 columns and a 2.3 MB proof under the draft parameters, and a deeper one had more.

Operations whose tables would have the same parameters now share a table:

| Table | Shared by |
| --- | --- |
| Matmul check | Layers of one shape: the same output channels, positions and row layout. A convolution with groups counts as the shape of one of its groups |
| Dot check | Channel dots whose tensors have the same numbers of positions, whatever their channels and groups |
| Softmax | Softmaxes, whatever their shapes |
| Division | Softmaxes whose remainders have as many byte limbs. Their weighted sums share dot check tables with channel dots |
| Exponential | Softmaxes that use the same 256 weights |
| Layer norm | Layer normalizations whose divisions are checked to one width |
| Root | Layer normalizations, whatever their shapes |
| Rescale | Layers of one shift and quotient width, proved the same way. A channel dot counts as a layer proved with the check |
| Add | Adds |
| Scaled add | Adds that shift their inputs by the same pair of shifts. Their rescale tables are shared as any rescale table is, by shift and quotient width |
| Max pooling | Poolings whose windows have the same number of elements |
| Copy | Joins and parts, whatever their shapes |
| Constant | Constants |
| Activation | Operations that use the same 256 entries |
| Multiply-accumulate | Nothing: a dense layer proved by rows keeps its own |

- **An operation has a run of consecutive rows in each of its tables**, in the order of the operations. The table's padding follows the last one and is filled as that operation's padding.
- **What differs between two operations of a table is preprocessed**: the weights and wiring as before, and now the bus ids of the tensors a row reads and writes and of the activation table it uses. Which tensors an operation reads is therefore under the root and no longer in the table list.
- **A layer's two tables are linked by the bus, not by a claim.** Each table's running sum restarts on a layer's first row. On the layer's last row the matmul check table puts its sum on the bus, as the four coordinates of an extension-field element under the layer's key, and the rescale table reads its own sum under the same key. The key is the bus id of the layer's output tensor. The proof no longer carries a claim for each checked layer.
- **A false product no longer stops the prover.** With every constraint satisfied, the two sums differ where they meet, the lookup sums do not cancel, and the verifier's sum check rejects the proof. That is how a layer proved by rows has always failed.
- **The table list says which operations each table holds**, and the verifier requires every operation to be in the tables it should be: one multiply, matmul check, dot check, scaled add, add, max pooling, copy or constant table; for a layer one rescale table that proves its products the same way; for a channel dot one that takes a check's sum; for a softmax one softmax, one dot check and one division table, and no other; for a layer normalization one layer norm and one root table; and for an add that shifts its inputs one rescale table that takes accumulators over the bus.

**How far tables are shared is the prover's choice, and it is limited.** Several steps of the proof library cost in proportion to the tallest table, whatever the total number of cells. One table for all the layers of a shape makes that table many times taller, and measured on the ResNet-20 shape it made the prover 70% slower and its memory 67% larger. So:

- An operation joins the latest table with its parameters that has room, and starts another when none has.
- A table has room up to the height of the tallest table any one operation would have on its own, or up to twice that where the taller tables have at most three quarters of the columns. A deep model gets the taller tables; a shallow one, which has little to share, does not.

Both numbers, the doubling and the three quarters, were chosen from the measurements below and are not tuned further.

Measured on the development machine with the draft parameters, milestone 8 against milestone 9 (`docs/measurements/m8.jsonl` and `m9.jsonl`):

| Model | Operations | Tables | Columns | Prove | Verify | Proof | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mlp` | 3 | 11 → 10 | 402 → 413 | 97 → 106 ms | 4.5 → 4.8 ms | 338 → 339 kB | 19 → 19 MB |
| `dense:4096:4096` | 1 | 5 → 5 | 342 → 348 | 357 → 365 ms | 9.9 → 11.3 ms | 565 → 561 kB | 779 → 834 MB |
| `cnn:64:16` | 5 | 16 → 12 | 544 → 460 | 391 → 400 ms | 10.0 → 9.4 ms | 670 → 618 kB | 632 → 685 MB |
| `resnet:1:16:32` | 13 | 38 → 20 | 1,535 → 947 | 222 → 222 ms | 13.5 → 10.3 ms | 1,135 → 787 kB | 283 → 296 MB |
| `resnet:3:16:32` | 31 | 86 → 22 | 3,525 → 1,019 | 390 → 394 ms | 25.4 → 11.7 ms | 2,281 → 897 kB | 643 → 718 MB |
| `resnet:5:16:32` | 49 | 134 → 31 | 5,515 → 1,565 | 557 → 526 ms | 37.7 → 14.6 ms | 3,396 → 1,200 kB | 993 → 1,037 MB |
| `resnet:9:16:32` | 85 | 45 | 2,393 | 796 ms | 19.4 ms | 1,678 kB | 1,660 MB |
| `resnet:18:16:32` | 166 | 78 | 4,339 | 1,399 ms | 30.5 ms | 2,807 kB | 3,040 MB |
| `resnet:3:64:32` | 31 | 86 → 23 | 3,903 → 1,119 | 1,246 → 1,386 ms | 30.6 → 14.6 ms | 2,594 → 1,058 kB | 2,613 → 2,825 MB |
| `resnet:3:32:64` | 31 | 86 → 22 | 3,458 → 1,006 | 2,495 → 2,822 ms | 29.1 → 16.2 ms | 2,388 → 1,053 kB | 4,961 → 5,427 MB |

- **Proofs of the networks of 31 operations and more are 56 to 65% smaller, and verification 1.8 to 2.6 times as fast.** A network of 13 operations gains 31% and one of five about a tenth: a shallow model has little to share.
- **Proving is within 13% of what it was, and peak memory within 12%.** The three networks with the tallest tables are 11 to 13% slower; the others are within 9% either way.
- **Depth is no longer limited to 64 operations.** The limit is 1,024. The shapes of ResNet-56 and ResNet-110, 85 and 166 operations, prove in 0.8 and 1.4 seconds.
- **Columns still grow with depth, at about a quarter of the rate.** They would stop growing only with no limit on table height. That was measured too: the ResNet-20 shape then has 680 columns and an 807 kB proof, and takes 659 ms and 1,072 MB where the limit gives 394 ms and 718 MB.
- **With no table taller than an operation's own**, the prover is as fast as with a table for every operation, and the ResNet-20 shape's proof is 1,326 kB.

## Quantization spec v1

This is the exact integer semantics that both the tinygrad run and the constraints implement. The pure-numpy reference in `quant.py` is normative: where prose and reference disagree, fix the prose.

**v1 and v0.** Spec v1 came with milestone 25, under the owner's approval of the plan in [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md). It adds two things to v0: a tensor may be 9 to 16 bits wide, and a scale may be below zero. Every model of v0 is a model of v1 that computes the same. A model that uses neither is still written as `tinystark-quant-v0`, so its files are as they were. The prover proves v1 since milestone 25's step 3, a layer normalization of a wide tensor since step 4, and a chain whose boundary is wide since step 5.

### Values

| Quantity | Type | Meaning |
| --- | --- | --- |
| Weights and activations | Signed 8-bit integer in \[−128, 127\] | Symmetric quantization: the zero point is always 0 |
| A wide tensor (v1) | Signed integer of b bits, 9 ≤ b ≤ 16, in \[−2^(b−1), 2^(b−1) − 1\]; held as int16 | What writes it saturates at its bounds, and has no activation, except a dense layer or a convolution's table of its width. Weights stay int8. |
| Scale of a tensor | An integer f, its number of fractional bits: at least 0 in v0, at least −24 in v1 | Real value = integer × 2^(−f) |
| Bias | Signed 32-bit integer | Stored at scale f\_w + f\_x, so it adds directly to the accumulator. Its magnitude counts against the accumulator bound. |
| Accumulator | Signed 32-bit integer | Must satisfy the bound below, which keeps it well inside int32 |

### Operations

**Linear and convolution.** For each output element, with n the number of terms:

```latex
acc = b + \sum_{i=1}^{n} w_i \, x_i
```

**Rescale and saturate.** With shift s = f\_w + f\_x − f\_y, and s ≥ 1 required in v0:

```latex
q = \left\lfloor \frac{acc + 2^{s-1}}{2^{s}} \right\rfloor, \qquad y = \min(\max(q, -128), 127)
```

The floor is toward negative infinity, which is Python's `//` and an arithmetic right shift, not C's truncating division. The effect is round-half-up.

**Widths (v1).** What ends in a rescale may write a wide tensor of b bits: a dense layer, a convolution, an add and a product. It saturates at −2^(b−1) and 2^(b−1) − 1 in place of −128 and 127, and has no activation table, but a dense layer or a convolution may have one of 2^b entries of b bits, applied after its saturation. A join and a part copy: what they write is as wide as what they read, and what a join reads is of one width. A dense layer, a convolution, an add and a layer normalization may read a wide tensor; each is told the widths it reads, and its bounds use them. Since wider attention ([`WIDER_ATTENTION.md`](WIDER_ATTENTION.md)), so may a product, either side; a rotary, whose output stays int8; and a softmax, as its values, whose average then has their width, with at most 8,192 / 2^(b−8) keys so that its sums stay below 2^28. The prover does not take these yet. Everything else reads int8 alone: a channel dot, a softmax's scores and a pooling. A model's input is int8 or token ids, and its output int8; a segment of a chain may begin or end at a wide tensor.

**Activation.** y = T\[x + 128\], where T is a 256-entry int8 table stored in the model description, so entry 0 is the value for x = −128. For ReLU the entry for x is max(x, 0). For any other function g, with input scale f\_in and output scale f\_out, the entry for x is saturate(⌊g(x · 2^(−f\_in)) · 2^(f\_out) + 0.5⌋), computed once at export in float64. That is round-half-up, the same rule as the rescale. The stored table values are normative, not the formula, so floating-point differences between machines cannot affect a proof.

**Elementwise add.** With no shifts, both inputs have the same scale: q = a + b, then saturate. An activation table may follow, as it may follow a linear layer.

**Add with shifts**, added to the spec at milestone 14 with the owner's agreement, for inputs at different scales or an output at another. An add has two input shifts s\_a and s\_b, each 0 or more, and a shift s:

```latex
acc = a \cdot 2^{s_a} + b \cdot 2^{s_b}, \qquad q = \left\lfloor \frac{acc + 2^{s-1}}{2^{s}} \right\rfloor, \qquad y = T[\min(\max(q, -128), 127)]
```

- **With all three shifts 0 it is the add above**, with no rescale.
- **Otherwise s is at least 1**, and the sum is rescaled, saturated and passed through the table exactly as a layer's accumulator is.
- **The accumulator bound applies**, with 128 · (2^(s\_a) + 2^(s\_b)) for the size of the accumulator. An input shift is at most 21, so that the sum is at most 2^29 in size. An input of b bits (v1) counts 2^(b−1) in place of 128, and its shift is at most 29 − b, which is 21 for int8.
- **For scales f\_a, f\_b and f\_y** the shifts are s\_a = F − f\_a, s\_b = F − f\_b and s = F − f\_y, with F the largest of f\_a, f\_b and f\_y + 1. The extra bit is what gives the rescale a shift of at least 1 where the output is as fine as the finer input. `ptq.add_shifts` computes them.

**Convolution** is the linear layer's formula at every output position: each output element sums one window of the input, and a window element that falls on padding contributes nothing. The accumulator bound is taken over one whole window per output channel; padding only removes terms, so it holds at the borders too.

**Groups**, added to the spec at milestone 12 with the owner's agreement. A convolution may have g groups, with g at least 1. The input channels and the output channels are both multiples of g, and each is cut into g equal runs: an output channel reads only the input channels of the run with its own number. The weight has shape (c\_out, c\_in / g, kernel height, kernel width). Everything else is as for a convolution with one group, which this is when g = 1. The accumulator bound is taken over the window an output channel reads, which is its own group's. A depthwise convolution is the case g = c\_in.

**Average pooling** is not an operation of its own. It is the convolution with a group for each channel, so that each output channel reads its own input channel, with one weight m at every element of the window, no bias and a shift s. It was added to the package at milestone 10, as a convolution without groups whose weights between different channels were zero; since milestone 12 it has groups and holds no zeros:

- For a window of 2^k elements, m = 1 and s = k. The result is the average of the window exactly, rounded half up.
- For any other window of N elements, s is the largest shift with 2^s ≤ 127 · N and m is 2^s / N rounded to the nearest integer, which is between 64 and 127. Then m / 2^s is 1 / N to within one part in 127: 0.49% high for a 7 × 7 window, 0.20% high for 3 × 3. The spec has power-of-two scales only, so this is the nearest average it can state.
- Padding is zero padding and counts in the average: the divisor is always the whole window.

Nothing about it is special to the prover, the exporter or the file formats. Its weights are in the model like any others.

**Max pooling**, added to the spec at milestone 11 with the owner's agreement. It reads a (channels, height, width) tensor, and each output element is the largest element of one window of its channel:

```latex
y_{c,i,j} = \max \{\, x_{c,\; i \cdot s_h + k_h - p_h,\; j \cdot s_w + k_w - p_w} \,\}
```

over the kernel offsets (k\_h, k\_w) whose element is inside the input.

- **Padding does not count.** A window element that falls on padding is left out of the maximum. It is not a zero, as it is for a convolution: a window of negative elements beside padding has a negative maximum.
- **Padding is smaller than the kernel**, in each direction. Then every window has at least one element inside the input, and the maximum is never over nothing.
- **There is no rescale and no saturation.** The output has the input's scale, and the maximum is an int8 because it is one of the elements.
- **An activation table may follow**, as after any layer.
- **A window has at most 256 elements.** The stride defaults to the kernel in the package; the files always state it.

**Channel dot**, added to the spec at milestone 18 with the owner's agreement. It reads two tensors that the model computes, a of shape (c, h\_a, w\_a) and b of shape (c, h\_b, w\_b), with the same channels. With i and j numbering the positions of each, rows first, and g groups:

```latex
acc_{\gamma, i, j} = \sum_{k \in K_\gamma} a_{k,i} \, b_{k,j}
```

- **K\_γ is the γ-th of g equal runs of the channels**, so g divides c. In a transformer a holds the queries, b the keys, and the groups are the attention heads.
- **The output has shape (g, h\_a · w\_a, h\_b · w\_b)**, and is rescaled by a shift s of at least 1, saturated and passed through the activation table exactly as a layer's accumulator is. For scales f\_a, f\_b and f\_y, s = f\_a + f\_b − f\_y.
- **There is no bias.**
- **The two tensors may be the same one.**
- **The accumulator bound applies**, with 2^14 · c / g for the size of the accumulator.

**Softmax average**, added to the spec at milestone 19 under the owner's agreement to the plan in [`TRANSFORMERS.md`](TRANSFORMERS.md). Softmax and the product after it are one operation. It reads scores s of shape (g, m, n), which is what a channel dot writes, and values v of shape (c, h, w) with h · w = n and g dividing c. It has a table W of 256 weights between 0 and 255, with W[0] at least 1. For each channel k, in group γ, and each row i of the group's scores:

```latex
M = \max_j s_{\gamma,i,j}, \quad e_j = W[M - s_{\gamma,i,j}], \quad S = \sum_j e_j, \quad acc = \sum_j e_j \, v_{k,j}, \quad y = T\!\left[\left\lfloor \frac{2 \, acc + S}{2 S} \right\rfloor\right]
```

- **The quotient is acc / S rounded to nearest, halves up**, the rule every other operation has. It lies between the smallest value and the largest, so it is an int8 and nothing saturates.
- **S is never zero**, because the largest score's weight is W[0].
- **The output has shape (c, h', w') with h' · w' = m**, which `model.json` gives as the output tensor's shape, and the values' scale.
- **For scores at scale f and a temperature t** the weights are W[d] = ⌊255 · exp(−d · 2^(−f) / t) + 0.5⌋, computed once at export in float64. For attention with heads of k channels t is √k. As for an activation table, the stored weights are normative and the formula is not. `quant.softmax_weights` computes them.
- **A row has at most 8,192 scores.** See [the bound below](#accumulator-bound).

**Padding**, added to the spec in step 1 of the plan in [`PADDING.md`](PADDING.md), under the owner's go-ahead on 2026-12-20. A model of text may be padded: its embedding has a padding token p. Its input is then a text of n tokens, 1 ≤ n ≤ N, then p to the end: n is the position of the first p, every id from there on must be p, and the text holds no p. Every softmax average of a padded model is padded, and takes for query i only the keys j its mask keeps with

```latex
j < n \quad \text{or} \quad j = i
```

- **The maximum, the weights and the total are over those keys alone**, as with a mask. A query past the text keeps its own key, so that it has one.
- **Nothing else in a padded model mixes positions**: no dense layer, no pooling, no convolution but 1 × 1 ones with a stride of 1 and no padding, no join or part along the positions, and a channel dot's scores are read by softmaxes alone. A padded softmax's queries and keys are the same N positions, and its mask keeps each query's own key.
- **So the outputs at the first n positions are what the model gives for the text alone**, as a model for exactly n tokens. The outputs past them are computed and mean nothing.
- **The prover proves it** since step 3 of the plan, with the constraints in [`PADDING.md`](PADDING.md#the-padded-softmaxs-constraints): the verifier finds the length from the ids, checks the padding, and gives a length table each position's bit. Since step 4 a padded model may be a chain: a segment after the first with a padded softmax is given the text's length with its statement, by the chain's verifier.

**Layer normalization**, added to the spec at milestone 20 with the owner's agreement. It reads a tensor x of shape (n, h, w) and normalizes the n channels of each position. Each channel k has two integers, a scale a\_k from 1 to 65,535 and a gain g\_k, and the operation has a shift s of 0 or more. For each position:

```latex
m = \sum_k a_k x_k, \quad Q = \sum_k (a_k x_k)^2, \quad \rho = \left\lfloor \sqrt{n Q - m^2} \right\rfloor, \quad d = (\rho + 1) \, 2^{s}
```

```latex
q_k = \left\lfloor \frac{2 (n a_k x_k - m) \, g_k + d}{2 d} \right\rfloor, \qquad y_k = T[\min(\max(q_k, -128), 127)]
```

- **n Q − m² is n² times the variance**, so the quotient is the channel's deviation from the mean over the standard deviation, times g\_k / 2^s, rounded to nearest, halves up. The standard deviation is the one thing not exact: its root is rounded up, so that it is never zero. A position whose channels are all the same gives zeros.
- **The gain holds the model's own, at the output's scale**: g\_k is γ\_k · 2^(f\_y + s) rounded, for a learned gain γ\_k and an output at scale f\_y. The scale of the input does not matter, because normalizing removes it.
- **The learned offset is not here.** It goes into the bias of the layer that reads the output.
- **The scales let a tensor hold its channels at different scales.** Channel k stands for a\_k · x\_k. Where a residual stream keeps the same a\_k throughout, its adds are as they were, the layers that write to it have their rows of weights divided by a\_k, and only the normalizations that read it need to know. All 1, they change nothing. `ptq.channel_scales` chooses them. DeiT-Tiny needs them for a few channels that are far larger than the rest.
- **The bounds are in** [the section below](#accumulator-bound). `ptq.quantize_layer_norm` chooses the largest shift up to 6 that they allow.

**Layer normalization of a wide tensor (v1).** Every channel's scale is 1, and none is stored. For each position, with x of b bits:

```latex
m = \sum_k x_k, \quad Q = \sum_k x_k^2, \quad \sigma = \left\lfloor \sqrt{n Q - m^2} \right\rfloor + 1, \quad t = \max(0, \mathrm{bits}(\sigma) - 12)
```

```latex
\sigma' = \lfloor \sigma / 2^t \rfloor, \quad N_k = \left\lfloor \frac{n x_k - m + \lfloor 2^{t-1} \rfloor}{2^t} \right\rfloor, \quad d = \sigma' \, 2^{s}, \quad y_k = T\left[\min\left(\max\left(\left\lfloor \frac{2 N_k g_k + d}{2 d} \right\rfloor, -128\right), 127\right)\right]
```

- **bits(σ) is its bit length**, and ⌊2^(t−1)⌋ is 0 where t is 0. The position's shift t brings the divisor down to 12 bits and the numerators with it, rounded to nearest, halves up, so that the division fits the field however large the variance. With t = 0 this is the operation above with every scale 1. The output is int8, and is looked up in its activation table as above.
- **Its bounds**: n Q − m² below 2^52, which with 16 bits is up to 2,047 channels; and 2 · max|g| · (⌊√((n − 1) · 2^24)⌋ + 2) + 258 · 2^(12 + s) at most 2^30 − 2, for the division. No channel is more than √(n − 1) standard deviations from the mean, which is what bounds the numerators.

**Joins, parts and constants**, added to the spec at milestone 21 under the approval of the plan in [`TRANSFORMERS.md`](TRANSFORMERS.md). None of them computes anything, and none has an activation or a scale to choose. A (channels, height, width) tensor is a matrix of channels by positions here, and each works along one of the two:

- **A join** takes two tensors or more. By channels, they have one height and width, and the output has the channels of each in turn. By positions, they have as many channels, and each channel of the output has its positions from each tensor in turn, in row-major order.
- **A part** is the channels, or the positions, from a start up to but not including a stop.
- **A constant** is an int8 tensor of the model's own, the same for every input.

Where positions are joined or taken, the output's height and width are the model's to say, as long as their product is right. What is joined must be at one scale. The spec does not check that, because it does not know what an integer stands for; `st.quantize` sees to it.

A model must have a layer that computes something, because every proof has an activation table and one that only moved elements about would have nothing to put in it.

### Rules for the tinygrad implementation

Each of these was confirmed by running the pinned release at milestone 1, on the NVIDIA backend and on tinygrad's Python emulator. `tests/test_tinygrad_semantics.py` pins the behaviour down, and breaking any rule in `quant.py` makes the differential tests fail.

- **Cast to int32 before every multiply.** int8 × int8 stays int8 in tinygrad, and `dot` multiplies in the input type before the sum widens: the dot product of two int8 vectors came out as −8 where the true value was 32504. Overflow must not be relied on to wrap: the LLVM backend marks it undefined.
- **Do all arithmetic in int32.** A Python integer constant takes the tensor's type, so adding 256 to an int8 tensor wraps the constant and changes nothing.
- **Index activation tables with an int32 index.** Compute x + 128 in int32, then index. With an int8 index the lookups returned wrong values, with no error.
- **Rounding.** At the pinned release `>>` on signed int32 is an arithmetic shift and `//` floors, which is what the spec needs. The implementation uses `>>`.
- **Do not use tinygrad's ONNX quantized operators.** They accumulate exactly but rescale in floating point. (Read on master, not run.)
- **Refuse, never convert.** Every function checks its input's type and raises on anything that is not exactly int8 (or int32 for an accumulator). A silent cast is how a value outside int8 would enter a statement about int8 values.

### Accumulator bound

Weights are public and fixed, so the bound uses them instead of a worst case. For every output element the exporter computes:

- A = 128 · Σ|w\_i| + |b|, which bounds |acc| because every |x\_i| ≤ 128. For an input of b bits (v1), 2^(b−1) in place of 128; for an add, 2^(b−1) shifted by each input's shift.
- T = A + 2^(s−1), which bounds |acc + 2^(s−1)|.
- Q = ⌈T / 2^s⌉, which bounds |q|, and B\_q, the smallest signed bit width that holds ±Q: one more than the bit length of Q.

It refuses to export unless **B\_q + s ≤ 30**. Under that rule both sides of the rescale equation are at most 2^29 in absolute value, so their difference is below p and equality in the field implies equality over the integers.

With worst-case weights (every w\_i = −128, no bias) the largest accepted fan-in is just under 2^15; a test finds the exact limit and checks the next size is refused. Real weights are far from worst case, so the practical limit is higher: a layer of 60,000 unit weights is accepted. A layer that fails the check is refused in v0, and the check runs when the layer's parameters are constructed, so no layer that fails it can be run at all. The later fix is to split its accumulator into limbs.

A channel dot has no fixed side, so its bound is the worst case: 128 · 128 for each channel of a group. That allows just under 2^15 channels to a group, against 64 in DeiT-Tiny.

A softmax divides by S, which depends on the input, so its bound is on the number n of scores in a row. S is at most 255 · n and |acc| at most 128 · 255 · n. The two sides of 2 · acc + S = y · 2S + r are then together at most 130,815 · n plus the remainder's limbs, which are two bytes for n up to 128 and three beyond. For n up to 8,192 that is below p, so equality in the field implies equality over the integers.

A layer normalization has four bounds, from its actual scales and gains:

- **The squares**: 2^14 · Σ a\_k² below 2^30, so that Q is below the modulus.
- **The variance**: n · 2^14 · Σ a\_k² below 2^36. With every scale 1 that is up to 2,047 channels.
- **The sum**: 128 · Σ a\_k below 2^23.
- **The division**: 2 · N + 258 · D at most 2^30 − 2, where N bounds |(n a\_k x\_k − m) g\_k| and D bounds d. The two distances the prover range-checks, 2 · num + d − y · 2d and its complement, are at most that in size, and so is the width they are checked to.

The bound is tight. On the worst-case input the accumulator reaches at least 127 · Σ|w\_i| + |b|, so the bound is loose by at most Σ|w\_i|.

### Constraints

Signed values are range-checked by adding an offset: v in \[−2^(B−1), 2^(B−1)) is checked by decomposing v + 2^(B−1) into 8-bit limbs and looking each limb up in a range table. A top limb narrower than 8 bits, say k bits, is checked with two lookups: the limb itself, and the limb times 2^(8−k). The second lookup succeeds only if the limb is below 2^k.

| Gadget | Witness supplied by the prover | Constraints |
| --- | --- | --- |
| Multiply-accumulate | x, acc per row | acc starts at b on a reset row; acc\_next = acc + w · x; x read from its producer over the bus at a preprocessed index; the final acc put on the bus |
| Rescale | limbs of r and of q + 2^(B\_q−1) | acc read from the bus; acc + 2^(s−1) = q · 2^s + r; every limb in the range table, and the scaled top limb where the width is not a whole number of bytes |
| Saturate | bits b\_lo, b\_hi; limbs of d | For an output of b bits, with H = 2^(b−1) − 1 and L = −2^(b−1), 127 and −128 for int8: each bit is 0 or 1; y = (1 − b\_lo − b\_hi) · q + H · b\_hi + L · b\_lo; d = b\_hi · (q − H − 1) + b\_lo · (L − 1 − q); d in \[0, 2^(B\_q)) by limb lookups. With both bits clear the activation lookup holds y to the width: a wide output's table is the identity on it |
| Activation | none beyond x and y | (x, y) is in the activation table |
| Matmul check | the input values; in the interaction trace, running sums | every input value that is read is its producer's, over the bus at a preprocessed index; the layer's products, weighted by powers of a challenge, add up to the layer's claim; so do the rescale table's accumulators less their biases |
| Dot check | the elements of both tensors; in the interaction trace, running sums | every element that is read is its tensor's, over the bus at a preprocessed index; u = keep · r^m · u\_prev + Σ r^t · a and the same for v over b, which fold a channel's elements of each tensor; on a channel's last row u · v is added to a sum that restarts on an operation's first row and is multiplied by a power of the challenge where a group begins; the sum is the rescale table's, over the bus under the operation's key |
| Softmax | for each score its value s, its weight e and a selector b; the largest score M | s read from its tensor over the bus; (M − s, e) in the exponential table; each b is 0 or 1; over a row of scores M does not change and the b add up to 1; Σ b · (M − s) = 0; the running sum of the e; each e and the final sum S put on the bus |
| Division | acc, S, limbs of r and of 2S − 1 − r, the quotient | S read from the softmax table over the bus; 2 · acc + S = y · 2S + r; r + (2S − 1 − r) = 2S − 1, with both made of limbs in the range table; the activation lookup on the quotient; acc folded into a running sum that must be the dot check table's |
| Layer norm | x; m and d; limbs of u and v; y | x read from its tensor over the bus; a · x and a² · x² added up along a position; m equal to the first at its end; m and d the same for all its channels; with rest = 2 · (n a x − m) g + d − y · 2d: (y + 128) · (rest − u) = 0 and (y − 127) · (2d − 1 − rest − v) = 0, with u and v limbs in the range table; the activation lookup on y; m, the squares and d put on the bus for the root table |
| Root | limbs of m, Q, ρ, α, β and a carry t; d | m, Q and d read over the bus; n · Q − m² − ρ² = α in the field; the same of the lowest bytes, equal to 256 · t; α + β = 2ρ; d = (ρ + 1) · 2^s; every limb in the range table, with ρ below 2^18 |
| Add | both input values; b\_lo, b\_hi, limbs of d | each input read from its producer over the bus at the element's own index; the saturate gadget on a + b, with d checked to the width of the wider input, a single byte for int8; the activation lookup |
| Add with shifts | both input values; then everything a rescale supplies | each input read from its producer over the bus at the element's own index; a · 2^(s\_a) + b · 2^(s\_b) put on the bus under the operation's accumulator id; the rescale, saturate and activation gadgets on it, in a rescale table that reads it there |
| Max pooling | the value x\_t of each element of the window; a selector s\_t for each; the maximum m | each x\_t that is not on padding read from its producer over the bus at a preprocessed index; m − x\_t in the range table for every t; each s\_t is 0 or 1; the s\_t of the elements that are read add up to 1; Σ s\_t · (m − x\_t) = 0; the activation lookup on m |

The hints are defined in the reference (`rescale_hints_ref`, `saturate_hints_ref`): r = acc + 2^(s−1) − q · 2^s; b\_hi = 1 exactly when q > 127; b\_lo = 1 exactly when q < −128. A test checks that they satisfy every equation in the table above.

The saturate gadget is now built and tested as constraints. How it works: with both bits clear, y = q, and the activation lookup forces q into int8 range, because the activation table has entries for int8 inputs only. With b\_hi set, d = q − 128 must be non-negative, so q ≥ 128. With b\_lo set, d = −129 − q must be non-negative, so q ≤ −129. A negative d is a field element near p and fails the range lookup.

Testing it changed the gadget in three ways from the first proposal:

- **The bit constraints are essential, and needed a forgery to show it.** Left free, the two selectors are two unknowns in two linear equations, and can be solved to make the saturated value anything. Even one free selector is enough when the quotient is wide: among millions of allowed distances a few make the saturated value land on a wrong int8. A test searches for such a forgery, in which every other constraint and lookup holds, and checks that the prover cannot prove it.
- **The constraint b\_lo · b\_hi = 0 was dropped.** With both bits set the equation for d gives −257 whatever q is, and the range check on d rejects it. No test could be written that only this constraint catches, which is what showed it was redundant.
- **The lookup of y + 128 was dropped.** The activation lookup already forces the saturated value into int8. Every layer has an activation table; a layer with no activation uses the identity table. An operation without a table would need this lookup back. A wide output (v1), which has no activation, is looked up in the identity on its width instead: one table of 2^b rows for each width a model's wide outputs have, and that lookup is its range check.

**The max pooling gadget**, built at milestone 11. Three facts make m the maximum:

- **m is at least every element.** Each m − x\_t is looked up in the range table, so it is between 0 and 255.
- **Exactly one element that is read is selected.** Each selector is a bit, and the bits of the elements that are not on padding add up to 1.
- **m is the selected element.** Σ s\_t · (m − x\_t) is a sum of bits times values from 0 to 255, at most 256 of them, so it is zero in the field only if every selected term is zero.

So m is an element of the window and no element is larger. Points that tests settled:

- **The bit constraints are essential here too.** With selectors of −1 and 2 on elements of 33 and 34, one element is selected by count and the sum for a claimed maximum of 35 is zero. A test makes that forgery, in which every lookup holds, and checks that the prover cannot prove it.
- **A cell on padding is the prover's to fill.** It is read from no tensor. It must still pass its range lookup, which it can with any value from m − 255 to m, and it cannot be the one element the count requires, because that one is read. A selector set on it as well only demands that the cell equal m.
- **Which element is selected is a hint, not part of the statement.** Where several elements hold the maximum, any of them is accepted. The run names the first.
- **The maximum needs no range check of its own.** It is an element read from a tensor, and the activation lookup has entries for int8 inputs only.
- **A padding row** reads nothing and emits nothing. Its bits are still bits, its distances are still looked up and its output is still the activation of its maximum.

**The softmax gadgets**, built at milestone 19. The largest score is proved as a max pooling's maximum is, with one difference: there is no range lookup for M − s\_j. The weight's own lookup does that work, because the table has entries for distances 0 to 255 only. Points that tests settled:

- **M must be one of the scores, not only at least all of them.** The weights depend on M. With true exponentials the proof would lose less than it seems without this: a larger M scales every weight alike and the average moves only by rounding. But the weights are a table, which may hold anything.
- **The flag of a spare cell is inside the sum Σ b · (M − s).** A cell past the end of a row reads no score, so its value is the prover's. Left in the sum, it could cancel a selected score's distance.
- **S and acc come by different roads.** Each output reads S over the bus. The sums acc cross it all at once, as a checked layer's accumulators do. The weights in the dot check are the softmax table's, read over the bus one at a time.
- **2S − 1 − r is in limbs of its own**, because a range check can only bound a number by a fixed one, and here the bound is S.
- **The quotient's range check is the activation lookup**, as it is for a saturated value.

**The layer normalization gadgets**, built at milestone 20. Two things in them are new.

*A number wider than the field.* n · Q − m² can need 36 bits, and the field has 31. In the field alone its root could be forged: the root of the variance less the modulus satisfies the equation and both bounds. So the equation is checked twice, in the field and modulo 256. The second uses the lowest byte of each term, which the limbs already have, and a carry that is range-checked, so it holds over the integers. Numbers that agree modulo both differ by a multiple of 256 · (2^31 − 1), nearly 2^39. n · Q and m² are below 2^36 by the spec's bound, ρ² is below 2^36 because ρ is checked to 18 bits, and α has 24. Their difference cannot reach 2^39, so it is zero. A test builds the forgery, for every root it could have.

*Saturation without selectors.* The saturate gadget above has two bits that say which side of int8 a quotient is past. Here y itself says it. The unsaturated quotient is at least y where rest ≥ 0, and at most y where rest < 2d. Each bound is required unless y is the end of int8 on its own side, and a factor that is zero there says so. A quotient past 127 can then only be claimed as 127, and one within cannot be claimed as 127, because the lower bound still holds. Neither factor needs a witness.

Points that tests settled:

- **m is on every row of a position**, because each channel needs the whole sum before the rows have added it up. It is compared with the running sum at the position's last row.
- **The root table proves one row for a position, whatever the channels.** Its 19 columns cost next to nothing.

**The copy and constant tables**, built at milestone 21, have no constraints but their lookups.

- **A copy's value is one cell.** The row reads it from the bus as an element of one tensor and puts it there as an element of another, so there is nothing to hold equal. Which element it reads is preprocessed, with its tensor's bus id on every row, because the rows of one join read several tensors.
- **A constant's table has no witness columns at all.** A false constant has nowhere to go. A prover can only have the operations that read it claim that they read something else, and their reads then find nothing.
- **An element may be read by nothing**, as where a part is taken and the rest is not used. Its read count is zero, and what it holds is not in the statement.

**The add with shifts**, built at milestone 14, has no gadget of its own. Its table has two columns, the values read, and its only output is their shifted sum on the bus. From there it is a layer: the rescale table that already took a dense layer's accumulators over the bus, one at a time, takes these. Two points:

- **The sum is an expression, not a column.** Both values are of their tensors' widths, int8 or up to 16 bits, because they are read from tensors, and the shifts are constants of the table, small enough for those widths, so the sum is the integer sum and needs no range check.
- **The verifier bounds the shifts itself.** The table list gives them, and the widths of the two inputs, and a list with an input shift above 21, or above 29 − b for an input of b bits, is refused. Without that, a sum of 2^31 or more could pass for another in the field. The shift of the rescale is bounded as for any rescale table.

## File formats v0

The formats were free to change until milestone 4. Since then a format change needs the owner's agreement, as the working rules say. The current formats are schema version 1, proof format version 3 and arithmetizer `tinystark-air/m26`. Until 2026-12-22, when the project was renamed, the arithmetizer and the quantization specs were named `stark-tinygrad-air/…` and `stark-tinygrad-quant-…`, and files with those names are refused. Each file carries a `schema_version` so the prover can reject a mismatch.

Thirteen changes have been agreed since the freeze:

- **Milestone 5.** The proof carries one matmul claim per checked layer, which took `proof.bin` from version 1 to 2; the commitment's table list gained the `matmul_check` table and a `matmul` field on the rescale table; and the arithmetizer name moved from `m4` to `m5`.
- **Milestone 6, additions only.** `model.json` gained two operation types, `conv2d` (with `kernel`, `stride` and `padding`) and `add` (with `inputs`, two tensor names, in place of `input`, and no `shift`), and a tensor's shape may have three dimensions. `wiring.npz` gained one array per convolution, `<operation>.unfold_index`. `witness.npz` holds an add's `pre`, `b_lo`, `b_hi` and `d`, and no accumulator or rescale hints for it. The commitment's table list gained the `add` table; the `mac` and `matmul_check` tables name the tensor they read, and `matmul_check` has `c_out`, `positions`, `w_cols` and `x_cols` in place of `n_out`; each entry of `info` has a `kind`. The arithmetizer name moved to `m6`. `proof.bin` kept its layout and its version. What a dense-only model's files contain did not change, apart from the arithmetizer name.

- **Milestone 9, shared tables.** In the commitment's table list a `matmul_check`, `rescale` or `add` entry has `ops`, the operations whose rows the table holds, in place of `op`; it no longer names the tensors read, which are in preprocessed columns; an `activation` entry has `id`, the number of an activation table, in place of `op`; and tables come kind by kind. The proof no longer carries matmul claims, which took `proof.bin` from version 2 to 3. The arithmetizer name moved from `m6` to `m9`. A commitment or proof made before does not verify, as after any change to the constraints.

- **Milestone 11, additions only.** `model.json` gained the operation type `max_pool2d`, with `input`, `output`, `table`, `kernel`, `stride` and `padding`, and no `shift`. `wiring.npz` gained one array for each max pooling, `<operation>.unfold_index`, laid out as a convolution's. `witness.npz` holds a max pooling's `pre`, which is the maximum, and `arg`, int64, which says for each output element which element of its window the maximum is, counted along the kernel's rows; it holds no accumulator, rescale or saturate hints for it. The commitment's table list gained the `max_pool` table, with `ops`, `log_size` and `window`, between the `add` tables and the `activation` tables, and an entry of `info` may have the kind `max_pool2d`. The arithmetizer name moved from `m9` to `m11`. `proof.bin` is unchanged. A commitment made before does not verify, as after any change to the constraints.

- **Milestone 12, groups.** In `model.json` a `conv2d` operation has the integer field `groups`, always written. `weights.npz` holds a convolution's weight in the shape (c\_out, c\_in / groups, kernel height, kernel width), which is the shape it had when groups is 1. In the commitment's table list a `matmul_check` table's `c_out` counts the output channels of one group. The arithmetizer name moved from `m11` to `m12`. `wiring.npz`, `witness.npz` and `proof.bin` are unchanged. A commitment made before does not verify: every matmul check table gained a preprocessed column.

- **Milestone 14, an add's shifts.** In `model.json` an `add` operation has `input_shifts`, two integers, and `shift`, always written; all zero is the add as it was. `witness.npz` holds `acc`, `q` and `r` for an add that shifts, as for a layer, beside its `b_lo`, `b_hi` and `d`. The commitment's table list gained the `scaled_add` table, with `ops`, `log_size`, `shift_a` and `shift_b`, between the `matmul_check` tables and the `rescale` tables; an add that shifts is also in a `rescale` table whose `matmul` is `rows`; and its entry of `info` has a `shift` and `q_bits`. The arithmetizer name moved from `m12` to `m14`. `weights.npz`, `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify.

- **Milestone 18, additions only.** `model.json` gained the operation type `channel_dot`, with `inputs`, two tensor names, `output`, `shift`, `groups` and `table`. It has no weights and no wiring: element (k, i) of a side is element k · P + i of its tensor, where P is that tensor's number of positions. `witness.npz` holds for it what it holds for a layer. The commitment's table list gained the `dot_check` table, with `ops`, `log_size`, `a_positions`, `b_positions`, `a_cols` and `b_cols`, between the `matmul_check` tables and the `scaled_add` tables; a channel dot is also in a `rescale` table whose `matmul` is `check`; and its entry of `info` has the kind `channel_dot` and `n_in_b`, the elements of the second tensor, beside `n_in`. The arithmetizer name moved from `m14` to `m18`. `weights.npz`, `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify, because the name is part of what a proof is bound to.

- **Milestone 19, additions only.** `model.json` gained the operation type `softmax_average`, with `inputs`, the scores and the values, `output`, `weights`, 256 integers from 0 to 255, and `table`. It has no shift, no arrays in `weights.npz` and no wiring. `witness.npz` holds for it `acc` and `r`, one for each output; `max`, `arg` and `total`, one for each row of scores; `weight`, one for each score; and `pre`, the quotient. All but `pre` are int64. The commitment's table list gained the `softmax` table, with `ops`, `log_size` and `cols`, between the `scaled_add` and the `rescale` tables; the `division` table, with `ops`, `log_size` and `limbs`, between the `rescale` and the `add` tables; and the `exponential` tables, with `id`, between the `activation` tables and `range`. A softmax is also in a `dot_check` table, whose two sides are its values and its weights. Its entry of `info` has the kind `softmax_average` and an `n_in_b`. The arithmetizer name moved from `m18` to `m19`. `weights.npz`, `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify: the numbers that keep the kinds of bus tuple apart changed.

- **Milestone 20, additions only.** `model.json` gained the operation type `layer_norm`, with `input`, `output`, `shift` and `table`. `weights.npz` holds for it `<operation>.scale` and `<operation>.gain`, both int32 with one entry for each channel. It has no wiring. `witness.npz` holds for it `sum`, `squares` and `root`, int64 with one entry for each position, and `pre`. The commitment's table list gained the `layer_norm` table, with `ops`, `log_size` and `bits`, and after it the `root` table, with `ops` and `log_size`, between the `division` and the `add` tables. Its entry of `info` has the kind `layer_norm`. The arithmetizer name moved from `m19` to `m20`. `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify.

- **Milestone 21, additions only.** `model.json` gained three operation types, none with a `table`. `concat` has `inputs`, two tensor names or more, `output`, and `axis`, which is `channels` or `positions`. `take` has `input`, `output`, `axis`, `start` and `stop`. `constant` has `output` alone, and `weights.npz` holds its elements as `<operation>.value`, int8 of shape (channels, height, width). None has wiring. `witness.npz` holds the output of each and nothing else, so no `pre`. The model's input is the first tensor an operation reads that none before it has written, which is what the first operation reads unless that is a constant. The commitment's table list gained the `copy` table and after it the `constant` table, each with `ops` and `log_size`, between the `max_pool` and the `activation` tables. An entry of `info` may have the kind `concat`, whose `n_in` counts all it joins, `take`, or `constant`, whose `n_in` is 0. The arithmetizer name moved from `m20` to `m21`. `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify.

- **Milestone 23, chains, additions only.** A model may be proved as a chain of segments. A chain's model directory holds `segments/000`, `segments/001` and so on, each a model directory as before with its own `commitment.json`, and no `model.json` of its own; its run directory holds the runs of the segments the same way, and `io.npz`, the chain's public input and output. The chain's `commitment.json` has `schema_version` 2, `field`, `hash`, `quantization`, `statement` `inference-chain`, `parameters`, `config`, and `segments`, the segments' commitments in order, each a schema 1 commitment. The chain's `proof.bin` is the marker `STGC`, format version 1, then the postcard encoding of `links`, one between each two segments, and `proofs`, each the bytes of a segment's `proof.bin`. A link is `Public`, the boundary tensor's int8 elements. A single model's files and proofs are unchanged.

- **Milestone 24, text encoders, under way.** Step 3, the product: `model.json` gained the operation type `product`, with `inputs`, two tensor names of one shape, `output`, `shift` and `table`. It has no weights and no wiring. `witness.npz` holds for it what it holds for a layer. The commitment's table list gained the `product` table, with `ops` and `log_size`, between the `scaled_add` and the `softmax` tables; a product is also in a `rescale` table whose `matmul` is `rows`; and its entry of `info` has the kind `product`, a `shift` and `q_bits`. The arithmetizer name moved from `m21` to `m24`, once for the whole milestone. Step 4, the mask: a `softmax_average` operation may have `mask`, `true` when `weights.npz` holds `<operation>.mask`, uint8 of shape (queries, keys), 1 for a key a query takes; it is left out, or `false`, for a softmax over every key. A mask is in the preprocessed columns, so it changes the commitment's root and nothing in its table list. `witness.npz` gives a key the mask drops a weight of 0; the proof does not read it. Step 5, the rotary: `model.json` gained the operation type `rotary`, with `input`, `output`, `shift`, `half` and `table`; `weights.npz` holds for it `<operation>.cos` and `<operation>.sin`, int32 of the input's shape, at most 2^15 − 1 in size. `witness.npz` holds for it what it holds for a layer. The commitment's table list gained the `rotary` table, with `ops` and `log_size`, between the `product` and the `softmax` tables; a rotary is also in a `rescale` table whose `matmul` is `rows`, and its entry of `info` has the kind `rotary`. Step 6, embeddings and token ids: `model.json` gained the operation type `embedding`, with `input` and `output`, and `weights.npz` holds its `<operation>.rows`, int8 of (vocabulary, channels). A model's first tensor may have `vocab`, the vocabulary's size, when its input is token ids; only embeddings may read it, and they read nothing else. `io.npz` and `witness.npz` then hold the ids as int32. The commitment's `public_input` has `vocab` for such a model, and the table list gained the `embedding` table, with `ops` and `log_size`, between the `constant` and the `activation` tables, and `entries` tables for each embedding, with `op`, `part` and `log_size`, after the `exponential` tables: part p holds the keys from p · 2^22, no part has more than 2^22 rows, and an embedding's parts are numbered from 0 in order; an entry of `info` may have the kind `embedding`. The statement is then the committed model, on these token ids, producing this output; the verifier checks each id against the vocabulary's size, and binds the ids and the size to the transcript. `wiring.npz` and `proof.bin` are unchanged. A commitment made before does not verify.

- **Milestone 25, wider numbers.** Step 1 wrote quantization spec v1 in the Python package; step 3 proves it. A model with a wide tensor has `quantization` `tinystark-quant-v1` in `model.json` and in its commitment, and one without has `tinystark-quant-v0`, so its files are as they were. In `model.json` a tensor may have `bits`, from 9 to 16, and is int8 without it; its `scale` may be as low as −24 under v1. A dense layer, a convolution, an add or a product that writes a wide tensor has no `table`. `witness.npz` holds a wide tensor and its writer's `pre` as int16. In the commitment's table list a `rescale` and an `add` table may have `bits`, the width they saturate at, an `add` table `distance_bits`, the width its saturation distance is checked to, a `scaled_add` table `bits_a` and `bits_b`, the widths of the tensors it reads, and an `activation` table `bits`, with 2^bits rows; each is left out where it is 8. The arithmetizer name moved from `m24` to `m25`, once for the whole milestone. A layer normalization of a wide tensor has `<operation>.gain` in `weights.npz` and no `scale`, and the `layer_norm` and `root` tables that hold it have `wide: true`, left out where it is false. A segment of a chain may begin or end at a wide tensor: its commitment's `public_input` or `public_output` has `bits`, left out where it is 8, and its `io.npz` holds that tensor as int16. A chain's `proof.bin` with a wide boundary is of format version 2, and its link for that boundary is `Wide`, the elements as 16-bit values; a chain whose boundaries are all int8 keeps version 1. `weights.npz`, `wiring.npz` and a single model's `proof.bin` are unchanged. A commitment made before does not verify.
- **Wider attention ([`WIDER_ATTENTION.md`](WIDER_ATTENTION.md)), under way, additions only.** Step 1, the spec in the Python package: in `model.json` a `product`, a `rotary` or a `softmax_average` may read a tensor with `bits`, and a softmax's output has its values' `bits`. A `linear` or `conv2d` that writes a wide tensor may have a `table`, of 2^bits integers of that width. Nothing else in the files changes. The prover refuses such a model until steps 2 and 3.
- **Wide weights ([`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md)), under way, additions only.** Step 2, quantization spec v2 in the Python package: in `model.json` a `linear` or a `conv2d` may have `weight_bits`, from 9 to 16, and has int8 weights without it. Its `<operation>.weight` in `weights.npz` is then an int16 array, every value within that width; its bias is int32 as before, and its `shift` is larger by as many bits as its weights' scale is. A model with such a layer has `quantization` `tinystark-quant-v2`, and one without has what it had, so its files are as they were. A file that states a width for anything else, states one under v0 or v1, states 8, or holds a weight outside its width is refused, and so is a model of v2 with no wide weight. Nothing changes in `witness.npz`, `io.npz` or a proof. Step 3, the prover: it reads `weight_bits` and the int16 array, holds every weight to its stated width, and refuses what the Python package refuses. No constraint, table or column changes: a weight is a field element in a preprocessed column, and the accumulator's bound is computed from the weights as they are. A commitment's `quantization` is `tinystark-quant-v2` for a model with a wide weight, and a chain's where a segment's is. No table shows a weight's width, so the verifier, which before required a commitment's `quantization` to be what its tables and public tensors are of, now takes that or `tinystark-quant-v2`, and no other. The name a commitment gives is what goes into a proof's transcript, where before it was the name worked out from the tables: the same text for every model of v0 or v1, so their commitments and proofs are byte for byte what they were, and the arithmetizer's name stays. A proof made under one name is refused under another.
- **The argmax ([`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md#step-3-designed-the-argmax)), under way, additions only.** First part, the spec in the Python package: `model.json` gained the operation type `argmax`, with `input`, `output`, and `weight_bits` where its weights are wide; it has no `shift` and no `table`. `weights.npz` holds for it `<operation>.weight`, of (choices, channels), and `<operation>.bias`. It is a model's last operation. The tensor it writes has `choices`, how many it chooses among, and no `scale` or `bits`; its shape is (height, width), what the operation read less the channels, as tinygrad's argmax along the channels has. That tensor is ids, int32 in `witness.npz` and `io.npz`. `witness.npz` holds `<operation>.acc`, int64, of choices times positions in that order, and nothing else for it. Second part, the prover: `commitment.json`'s `public_output` has `vocab`, how many the argmax chooses among, where the model ends in one, and the public output is then ids, int32, each below it. The table list gained the `argmax` table, with `ops`, `log_size` and `d_bits`, after the `rescale` tables, and a `matmul_check` table may have `by_position`, true for the argmax's and left out for every other. A list with an argmax may have no `activation` table. An entry of `info` may have the kind `argmax`. A chain's last segment may end in an argmax, and no other. The arithmetizer name moved from `m26` to `m27`: a commitment made before does not verify, as after any change to the constraints. `proof.bin` is unchanged. What a model with no argmax commits to did not change, apart from the arithmetizer name.
- **Padding ([`PADDING.md`](PADDING.md)), additions only.** Step 1, the spec: in `model.json` an `embedding` may have `pad`, the padding token's id, and a `softmax_average` may have `padded`, `true`, left out where it is not padded. A model has both or neither: an embedding with `pad`, and every softmax `padded`. `io.npz` is unchanged: the ids say the text's length. Step 3, the prover: the commitment's `public_input` may have `pad`, the padding token, beside `vocab`. The table list may have a `length` table, with `log_size`, second, after the `input` table; a `softmax` table may have `padded`, `true`, left out where false. A commitment has the length table exactly where it has a padded softmax table, and both only with a padding token. Bus tuples of fixed ids 3 and 4 are new: `(LENGTH, position, bit)` and `(LIVE, position, bit)`. The verifier checks that the ids are a text then the padding token, binds the padding token to the transcript with the ids, and supplies each position's bit. The arithmetizer name moved from `m25` to `m26`, once for the padding work. `weights.npz`, `wiring.npz`, `witness.npz` and `proof.bin` are unchanged. A commitment made before does not verify. Step 4, chains: a segment of a padded model after the first that has a padded softmax is a part of the padded text, and its `model.json`'s first tensor has `padded`, `true`; its `io.npz` holds `length`, int32 of shape (1,), the text's length; its commitment's `public_input` has `tokens`, the text's number of positions, and its statement is then the committed segment, on this input and a text of this length, producing this output. The length is bound to the transcript with the input. A chain's verifier finds the length from the chain's ids and the first segment's padding token, and gives it to each such segment; a chain's commitment is refused where such a segment's `tokens` is not the number of the chain's ids, or the first segment has no padding token. The chain's `proof.bin` is unchanged.

**As built**, the arrays are in `.npz` archives as the table says, with three rules the table does not state:

- **Archives are uncompressed.** They must be written with `numpy.savez`. The prover is built without any decompression code and refuses a `savez_compressed` archive. The verifier will read an archive from an untrusted party from milestone 3, so the less parsing code it carries the better.
- **Each archive holds exactly the arrays expected.** A missing array is unusable; an extra one usually means a misspelled key, so it is refused too.
- **Every array's element type is checked on read and never converted.**

Array keys are `<operation>.weight`, `<operation>.bias`, `<operation>.weight_index`, `<operation>.input_index`, `<operation>.reset`, `<operation>.unfold_index`, the tensors' names, and `<operation>.pre`, `.acc`, `.q`, `.r`, `.b_lo`, `.b_hi`, `.d`, `.arg`, `.max`, `.weight`, `.total`, `.sum`, `.squares` and `.root`, for a layer normalization `.scale` and `.gain`, and for a constant `.value`. A dense layer's weight has shape (n\_out, n\_in) and a convolution's (c\_out, c\_in / groups, kernel height, kernel width). Every other array has one dimension: a tensor is its elements in row-major order, whatever its shape, and the shape is in `model.json`.

The proof file's version byte is bumped whenever the bytes after it change meaning, which includes any Stwo upgrade that changes its proof type. The decoder refuses an unknown version, a wrong marker, and any bytes after the proof.

| File | Format | Written by | Contents |
| --- | --- | --- | --- |
| `model.json` | JSON | Python export | Schema and arithmetizer versions, field, quantization identifier, the list of tensors (name, shape, scale), the list of operations (type, input and output tensor names, shift, activation table; for a convolution and for a max pooling its kernel, stride and padding; for a convolution its groups; for an add its input shifts and shift; for a channel dot its groups; for a softmax its weights; for a join its axis, and for a part that and its start and stop) |
| `weights.npz` | numpy archive | Python export | int8 weight arrays and int32 bias arrays, keyed by tensor name |
| `wiring.npz` | numpy archive | Python export | For each dense layer: the weight index, input index and reset flag of every multiply, as explicit integer arrays. For each convolution and each max pooling: for every element of a window and every output position, the input element read, or −1 for padding |
| `witness.npz` | numpy archive | Python run | Every intermediate tensor keyed by name; for each dense layer, convolution and channel dot the accumulators and the hints q, r, b\_lo, b\_hi and d; for each add the hints b\_lo, b\_hi and d, and for an add that shifts its accumulators and q and r as well; for each max pooling which element of its window each maximum is; for each softmax its largest scores and where they are, its weights, totals, weighted sums and remainders; for every operation with an activation the value before it, which is the saturated value or a pooling's maximum |
| `io.npz` | numpy archive | Python run | The public input and output tensors |
| `commitment.json` | JSON | Rust setup | The preprocessed root in hex, the list of tables with their heights, the proof parameters, and the field, hash and versions they depend on |
| `proof.bin` | Four marker bytes `STGP`, one format-version byte, then the postcard encoding of the proof. Stwo provides serde derives and no byte format of its own, so the encoding is this project's. | Rust prove | The proof |

Explicit index arrays in `wiring.npz` are large but leave nothing to interpret. Setup derives read counts by counting how often each index appears. A compact symbolic form can replace the arrays once the exporter exists.

The prover is a command-line binary with three subcommands, each taking a directory of the files above:

```
tinystark-prover setup   <model dir>              -> commitment.json
tinystark-prover prove   <model dir> <run dir>    -> proof.bin
tinystark-prover verify  <commitment.json> <io.npz> <proof.bin>   -> exit code 0 or 1
```

Verify takes only the commitment, the public input and output, and the proof. It must not read the weights or the witness. It exits 1 for any proof it does not accept, including one it cannot parse and one that makes the library panic. Exit status 2 is reserved for a command line it does not understand, so a usage error can never be read as a verdict.

As built:

```
tinystark-prover setup   <model dir> --params <name> [--matmul rows|check]
tinystark-prover prove   <model dir> <run dir>... [--allow-commitment-mismatch]
tinystark-prover verify  <commitment.json> <io.npz> <proof.bin>
```

- **How a dense layer's products are proved is chosen at setup.** `check` is the randomized matmul check and the default; `rows` is one row per multiply. A convolution is always proved with the check. The choice is recorded in the commitment's table list and `prove` reads it from there. It is not in `model.json`: the two choices are two commitments to the same model, and a proof made under one is not accepted under the other.
- **`prove` takes one run directory or several.** It prepares the model once, which is the part of proving that depends on the model alone, checks it against the commitment, and writes `proof.bin` into each run directory in the order given. It stops at the first run it cannot prove and says which. Proving runs together gives the same proofs as proving them one at a time.
- **Proof parameters are chosen by name.** There are two sets: `insecure-test`, and since milestone 7 `unreviewed-draft-1`. A commitment cannot carry parameters as bare numbers, and its name and numbers must agree.
- **The statement is `io.npz`, separately from the witness.** `prove` reads both. If they disagree it still runs, and the proof does not verify.
- **The public values' range check is their element type.** `io.npz` must hold int8 arrays of the committed lengths, under the tensor names the commitment gives.
- **`prove` checks that the model files still match `commitment.json`** and stops if they do not. `--allow-commitment-mismatch` skips that check; it exists so tests can make the proof a dishonest prover would.
- **A chain is told by its model directory, and its commitment.** `setup` on a directory of segments sets each up in turn and writes the chain's commitment. `prove` proves the segments in order, each prepared once for every run and let go, skips a segment whose `proof.bin` is already accepted, and writes each run's chain proof. `verify` reads the commitment's `schema_version`. The three entry points stay three.
- **`setup` enforces the spec itself**: the accumulator bound, the activation table's size and range, and that the wiring arrays really describe a dense layer. Anyone recomputing a commitment relies on setup for that, so it cannot be left to the Python side.
- **The activation table is in `model.json`**, as 256 integers per operation. A layer with no activation is written with the identity table.

## Design decisions

Each decision below has a chosen default for v1 and the main alternative. The defaults favour getting a correct end-to-end proof early over proving speed.

| Decision | Default for v1 | Main alternative | Reason for the default |
| --- | --- | --- | --- |
| Prover library | [Stwo](https://github.com/starkware-libs/stwo) 2.3.0 | [Plonky3](https://github.com/Plonky3/Plonky3) | The randomized matmul check needs challenge-dependent witness columns. Stwo's API allows them; Plonky3's multi-table prover does not without a fork. The closest working precedent is on Stwo. Details below. |
| Field | M31, fixed by the library | Goldilocks, with Plonky3 | int8 accumulators fit natively under the export bound, and the same bound keeps the forward pass in int32. |
| Quantization | int8 weights and activations, int32 accumulators, power-of-two scales, one fixed rounding rule | Arbitrary fixed-point multipliers per channel | With power-of-two scales the rescale is a pure shift, with no multiplier. |
| Matrix multiplication | One row per multiply for dense layers, then the randomized check, then convolution on the randomized check | Sum-check based matmul | Simplest path to a correct proof; the randomized check stays inside the AIR model. |
| Export level | This package's quantized layer functions | Walking tinygrad's graph | Uses only public Tensor methods. The graph route depends on internals that changed within four months. |
| Model commitment | One preprocessed root, with weight-file hashes published beside it | Separate roots for weights and wiring | Stwo and its downstream verifiers assume a single preprocessed tree. |
| Python to Rust bridge | Files and a command-line prover | PyO3 binding | Debuggability while formats are still changing. |
| Proof encoding | postcard, behind a versioned header | JSON; a hand-written fixed-width format | About 3.5 times smaller than JSON. Serde-based, so there is no hand-written code to keep in step with Stwo's proof type. Works without the standard library. |
| Hash function | Blake2s | Poseidon252 | Faster on CPU. An algebraic hash only pays off once proofs are verified in Cairo. |
| Security parameters | The query round sized to 100 bits by the proven unique-decoding bound. The level of a whole proof is that or the cap its size sets, whichever is lower. | Conjectured-bound parameters | The strongest form of the conjecture behind the more aggressive parameters was disproved in November 2025, and Stwo's own accounting is the conjectured formula. The original default here was "at least 100 bits"; milestone 7 found that out of reach for larger models. See [below](#security-parameters-after-milestone-7). |

### Why Stwo

| Question | Stwo | Plonky3 |
| --- | --- | --- |
| Custom challenge-dependent witness columns | The caller sequences commit, draw and commit, and can read later trees | Neither prover offers them. In `batch-stark` the post-challenge trace comes only from the built-in LogUp gadget. |
| Tables of different heights, preprocessed columns, LogUp between tables, serde proofs | Yes | Yes, in `batch-stark` |
| Preprocessed commitment | One tree; the caller pins the root | One commitment; no ready-made verifying key, so it is assembled by hand |
| Field | M31 only | Goldilocks is available, but `batch-stark`'s tests never use it |
| Working precedent for this design | zk-inference-prover | None found |
| Toolchain | Pinned nightly for the prover; stable, `no_std` verifier | Stable |
| Route to a chain | A Cairo verifier core exists; nothing is deployed | None found in the repository |

### Maintenance and versions

Both libraries carry risk here, of different kinds.

- **Stwo.** The crates.io release is 2.3.0, from June 2026. At the end of July 2026 development moved from `starkware-libs/stwo` to [`starkware-libs/proving`](https://github.com/starkware-libs/proving), which was active through Dec 3. That repository's version is an unpublished, untagged 2.4.0 whose configuration types and transcript differ from 2.3.0. The S-two book's custom-AIR walkthrough targets a pre-2.0 commit, so the `crates/examples` directory is the current reference.
- **Plonky3.** The latest stable release is 0.8.0, from September 2026. Releases through 2026 were all breaking. The main branch has had no commit since Oct 26, 0.9.0 has sat at a release candidate since mid-October, and two people account for nearly all recent commits. Its only audit predates the multi-table prover and the lookup crate.

### Verifying on Starknet

Stwo was favoured partly to keep open the option of posting proofs to Starknet. That option is real but distant. As of this review there is no way to verify a custom Stwo AIR on Starknet.

| Component | State |
| --- | --- |
| In-protocol proof verification (SNIP-36) | Live on mainnet since April 2026, but only for proofs of known Starknet OS programs |
| Stwo's Cairo verifier | A Cairo executable, not a contract. Its core is generic over an AIR trait, but assumes three trees and one shared LogUp challenge. The only AIR implemented on main is StarkWare's own. |
| Herodotus Integrity | Verifies Stone proofs only |
| A deployed generic Stwo verifier contract | Not found |
| A third party verifying a custom Stwo AIR on Starknet | Not found. LuminAIR planned one and did not ship it. |

Proof size rules out direct submission in any case: the proposal describes proofs of tens of thousands of field elements against a calldata cap of five thousand. The realistic route has three steps:

1. Implement this project's AIR against the Cairo verifier core's AIR trait.
2. Prove one run of that verifier as a Cairo program.
3. Verify that Cairo proof on Starknet. This needs a Stwo proof verifier that contracts can call, which does not exist today.

Three design rules keep the route open at no cost now:

- Use exactly three trees: preprocessed, main, interaction.
- Keep one preprocessed root.
- Derive every challenge from the single draw made after the main trace is committed.

### Decisions that are deliberately reversible

- **AIR versus sum-check.** *Milestone 7 decided to stay with the AIR: for dense and convolutional models cost is not the bottleneck, and no open-source sum-check stack fits this field. The conditions for looking again are in [`MEASUREMENTS.md`](MEASUREMENTS.md#decision-1-air-or-sum-check).* Current zkML systems such as DeepProve and Jolt Atlas use sum-check with lookups, which proves a matrix product without one row per multiply, and they prove 0.1 to 0.5 billion parameter transformers in seconds to minutes on CPU. This project starts with AIR because it is the better-understood path. If cost is still the bottleneck after the randomized check, the model description, quantization scheme and witness pipeline all carry over to a sum-check back end. Stwo contains GKR, sum-check and multilinear code, but it is experimental and the main prover does not call it. Keep the prover behind a narrow interface so this stays cheap.
- **Prover library.** If milestone 0 shows Stwo cannot host the randomized check, the alternative is Plonky3 with a forked multi-table prover. Everything on the Python side and every file format except the proof carries over.

## Publishing model commitments

Verifiers get the model commitment from the same place they get the weights: it is published as a file in the model's Hugging Face repository. The verifier's trust anchor is then a source they already rely on, and the commitment is checkable by recomputation.

### What the commitment depends on

The root is specific to everything that shapes the preprocessed columns, so a bare root is not enough. One model has many valid commitments.

| Input to the commitment | Changes when |
| --- | --- |
| Weights | The model changes |
| Quantization scheme and rounding rule | The quantization spec changes |
| Wiring and table heights | The input shape changes |
| Field, hash function, table layout, proof parameters | Prover configuration changes |
| Arithmetizer version | Any release that alters how tables are laid out |

### One root, bound to the weights by hash

The first draft split the commitment into weight roots, stable across input shapes, and wiring roots. Stwo commits all preprocessed columns in one tree, and its downstream verifiers assume that. The published file therefore holds one root per configuration, and binds it to the weights by ordinary file hashes.

The cost is that a new input shape needs a new root. The mitigation is that setup is deterministic and cheap, so a verifier can derive the root for any configuration from the published weight hashes. A separate weight root would need a second preprocessed tree. That is deferred until there is a demonstrated need. zk-inference-prover does have two: a weights tree compared with a published manifest, and a "shape tree" of selectors and wiring that the verifier rebuilds itself. It runs on a modified Stwo, so this is a precedent for the idea and not evidence that vanilla 2.3.0 supports it.

### Contents of the published file

| Field | Purpose |
| --- | --- |
| For each configuration: input shape, preprocessed root, table list and heights, proof parameters | The commitment itself |
| SHA-256 of each weights file, and the repository revision | Binds the roots to exact bytes |
| Quantization scheme identifier and parameters | States which integer semantics the roots assume |
| Field and hash function | Needed to interpret the roots |
| Arithmetizer name and version | Identifies the table layout |

### Reproducibility

Setup is deterministic and uses no secret, so the project ships a command that recomputes a model's commitment from its files and compares it with a published one: `python -m tinystark check-commitment <commitment.json> <model dir>`, or `st.check_commitment`. This makes trust in the publisher optional. It matters most for commitments published by someone other than the model's author, which carry no endorsement and are credible only because anyone can check them.

### Which models

A proof certifies this project's integer semantics bit for bit, and existing quantized models on Hugging Face use their own conventions for scale, zero point and rounding. There are two paths:

1. **Publish new quantized variants** in this project's scheme, with commitments. This is the path for the early milestones.
2. **Match an existing quantized format's semantics exactly**, so commitments can be published for models people already run. This is the path that makes the commitments useful, and it may rule out power-of-two scales.

Choose a target format for path 2 before the quantization spec hardens, even though the work comes later.

The v0 scheme will not carry to transformers. zk-inference-prover found that static int8 weights and activations destroy accuracy on an 8-billion-parameter model, and that dynamic per-token activation scales are what make int8 usable there. Any extension toward language models has to revisit the scale rules, not only add operators.

## Milestones

The plan reaches a real end-to-end proof of a small model at milestone 4, before any performance work. Each milestone has an exit test that is either passed or not.

| # | Milestone | Deliverable | Exit test |
| --- | --- | --- | --- |
| 0 (done) | Orientation | Notes on zk-inference-prover's statement and Freivalds gadget; two Stwo tables linked by LogUp, with a preprocessed column and a preprocessed multiplicity; a spike of one challenge-dependent witness column; the capability checklist | The two-table proof verifies; a wrong public value is rejected; a proof with a substituted preprocessed root is rejected; the spike either verifies or is reported as a blocker |
| 1 (done) | Quantized reference | Integer-only inference in tinygrad for a small MLP, with a written spec of scales, rounding and clamping | Output is bit-identical to an independent pure-numpy implementation of the spec |
| 2 (done) | First gadget | Multiply-accumulate and rescale tables in Rust, fed by a hand-written description and witness for one linear layer | The proof verifies; a witness with one altered value is rejected; a witness with one altered hint is rejected |
| 3 (done) | Lookups and wiring | The tensor and accumulator relations, the Input table, range and activation tables, saturate, and the public input and output binding | Linear layer plus ReLU verifies. Rejected: any altered witness value or activation output; one altered element of the public input or of the public output; a description with an altered weight or index, checked against the original commitment |
| 4 (done) | Exporter | Layer functions that record the description and derive wiring from index tensors; a run mode that retains intermediates and computes hints | An MNIST-scale MLP is proved from a Python script with no hand-written files, and the numpy re-evaluation of the exported description matches tinygrad |
| 5 (done) | Randomized matmul check | The check built with challenge-dependent columns, for a dense layer | Same layer proved both ways; measured cells and prover time for each; a false product is rejected |
| 6 (done) | Convolution and residuals | Convolution on the randomized check, with padding; elementwise add with rescale | A small CNN with a residual connection is proved end to end |
| 7 (done) | Measure and decide | Prover time, peak memory and proof size against model size | A written decision on AIR versus sum-check, on production proof parameters, on whether to pursue a GPU prover, and on whether the Starknet route is worth starting |
| 8 (done) | Use the CPU | This project's own column building on threads; the preprocessed tree built once for a model and reused; `prove` taking several runs; a build for the host CPU | Proofs byte for byte those of milestone 7; measured again on the same models |
| 9 (done) | Shared tables | Operations with the same table parameters share a table; a layer's two tables linked by the bus; the limit of 64 operations raised | Proofs of the deeper networks 56 to 65% smaller with the prover within 13%; a layer of a shared table cannot use another's rows, tensors, sums or activation table |
| 10 (done) | Average pooling | Average pooling as a convolution with constant weights, with a reference written from the definition of an average; an example with the layers of ResNet-20 | The layers of ResNet-20 are proved from a Python script, and the pooled tensor in the proof is the average |
| 11 (done) | Max pooling | Max pooling as an operation of the spec, with a table and constraints of its own, a reference, and export and run support; an example with the layers of LeNet-5 | The layers of LeNet-5 are proved from a Python script, and the pooled tensors in the proof are the maxima |
| 12 (done) | Convolution with groups | Groups in the spec, the model and the matmul check, whose table holds one group's weights and whose running sum steps from group to group; average pooling as a convolution with a group for each channel | A network with depthwise and grouped convolutions and a pooled head is proved from Python, and a false product in any group is not accepted |
| 13 (done) | A trained model | A LeNet-5 trained on MNIST with tinygrad; post-training quantization to the spec; the quantized model stored with what was measured of it; its accuracy measured in the integer arithmetic the proofs are about | Inferences of the trained model on digits of MNIST's test set are proved, and the digit each proved output names is the image's label |
| 14 (done) | An add at two scales | An add with two input shifts and a rescale, in the spec, the model and the package; a scaled add table that hands its sums to a rescale table; the shifts three scales call for | A network with residual adds at two scales is proved from Python, and a false sum with everything after it consistent is not accepted |
| 15 (done) | A trained residual network | A ResNet-20 trained on CIFAR-10 with tinygrad; batch normalization folded into the convolutions; scales chosen for residual adds at two scales; the quantized model stored with what was measured of it | Inferences of the trained ResNet-20 on images of CIFAR-10's test set are proved, and what each proved output names is what the model names |
| 16 (done) | A quantizer | `st.quantize`, which turns a trained model in real numbers, written once, into an int8 one; real-valued layer functions and their recorder; batch evaluation of any exported model; a trained MobileNet. Its design is in [`QUANTIZER.md`](QUANTIZER.md) | The quantizer gives exactly the hand-written conversions of LeNet-5 and ResNet-20 from the same trained weights; a trained MobileNet is quantized with no conversion code of its own, loses at most one point of accuracy, and its inferences are proved from Python |
| 17 (done) | Packaging | A wheel with the package and the prover, built by maturin; an installed prover found; a warning about the default parameters; a workflow that tests the wheel on clean machines and one that releases it. Its design is in [`PACKAGING.md`](PACKAGING.md) | On a CI runner with no Rust and no copy of the repository, the wheel and its dependencies install with `pip`, and the README's example is proved and verified from an empty folder, on the oldest and newest Python supported |
| 18 (done) | The product of two computed tensors | A channel dot in the spec, the model and the package; a dot check table that reads both sides of the randomized check over the bus, with heads as groups. The plan for milestones 18 to 22 is in [`TRANSFORMERS.md`](TRANSFORMERS.md) | A network with attention scores is proved from Python, and a false product is rejected |
| 19 (done) | Softmax | Softmax and the product after it as one operation of the spec, with a table that finds each row's largest score and looks up the weights, and one that divides by a computed number; a small transformer trained on CIFAR-10 | The trained transformer is proved from Python, and a false maximum, weight, sum or quotient is rejected |
| 20 (done) | Layer normalization | Layer normalization in the spec, with a scale and a gain for each channel; a table for its sums and divisions and one for its roots, which checks an equation wider than the field; the cost of a whole model of DeiT-Tiny's shape | A small transformer trained with layer normalization is proved from Python, and a false root, sum or quotient is rejected. Cost is measured at DeiT-Tiny's shape |
| 21 (done) | The quantizer takes transformers | `st.quantize` takes attention scores, softmax, and layer and batch normalization wherever they come; joining tensors, taking part of one and constants, in the spec, the prover and the package; both small transformers quantized by it | `st.quantize` reproduces both small transformers with no conversion code of their own |
| 22 (done) | A pre-trained model | DeiT-Tiny's published weights read into a network written with this package; scales of least error, and whole numbers for the channels of a residual stream, in `st.quantize` | Pre-trained weights are quantized and proved on real images, losing at most 5 points against the real model on Imagenette |

Milestone 7's measurements and decisions are in [`MEASUREMENTS.md`](MEASUREMENTS.md). In short, on the development machine with the draft parameters: a network with the convolutions of ResNet-20 proved in 1.1 s with a 2.3 MB proof, and the largest network measured, 650 million multiplies, in 6.6 s and 4.6 GB. Milestone 8 then made the prover 2.1 to 3.0 times faster without changing a proof: 0.39 s and 2.5 s for the same two networks. Milestone 9 shared tables between layers, which cut those two proofs to 0.9 MB and 1.1 MB with the prover at 0.39 s and 2.8 s. Milestone 10 added average pooling, so that the layers of ResNet-20 as they are, pooled head included, prove in 0.39 s with a 0.9 MB proof. Milestone 11 added max pooling: the layers of LeNet-5 prove in 0.13 s with a 0.65 MB proof, and a VGG-style network of 153 million multiplies in 0.48 s. Milestone 12 added groups: a depthwise-separable network of 24 million multiplies proves in 0.58 s, and the ResNet-20 layers hold 276 thousand weights where the pooled head alone had taken them to 534 thousand. Milestone 13 trained a real model: a LeNet-5 that is 98.88% right on MNIST's test set in int8, one image in ten thousand fewer than before quantization, with each inference proved in 0.13 s. Milestone 14 let an add take tensors at different scales: with such an add on every residual connection the ResNet-20 layers prove in 0.44 s with a 1.0 MB proof. Milestone 15 trained a residual network: a ResNet-20 that is 90.26% right on CIFAR-10's test set in int8, two tenths of a point below its accuracy before quantization, with six of its nine residual adds at two scales. Milestone 18 multiplied two computed tensors: the attention scores of one block of DeiT-Tiny, queries and keys included, prove in 0.47 s with a 0.6 MB proof. Milestone 19 added softmax, and a trained transformer of 0.9 million weights that is 88.63% right on CIFAR-10's test set in int8, a third of a point below its accuracy before quantization, with each inference proved in 0.60 s. Milestone 20 added layer normalization, and measured a model of DeiT-Tiny's shape with random weights: 5.7 million weights and 1.2 billion multiplies prove in 8.1 s and 12.2 GB, with a 1.5 MB proof. Milestone 21 completed that shape with a class token and a position embedding, at 8.2 s, and gave both small transformers to `st.quantize`. Milestone 22 took DeiT-Tiny as its authors trained it: 73.48% right on Imagenette in int8 against 75.97% before quantization, with each photograph proved in 9.4 s. The numbers are in `docs/NOTES.md` and in `docs/measurements/m8.jsonl` to `m21.jsonl`. The decisions are to stay with the AIR, not to pursue a GPU prover or the Starknet route now, and to treat the parameters as a draft. The project owner confirmed them on Dec 14, 2026.

### Security parameters after milestone 7

The original default was at least 100 bits by the proven FRI bound. Milestone 7 did the sizing and found that the parameters control only part of it.

- **The parameters set the query round.** `unreviewed-draft-1` is 22 bits of proof of work, blowup 4 and 116 queries, which is the fewest queries that give that round 100 bits under the proven unique-decoding bound. Stwo's own formula calls the same set 254 bits.
- **The rounds before the queries are capped by the 124-bit challenge field.** Stwo combines every opened value with powers of one challenge, and the lookup argument has one challenge for every entry. In the published model used for the sizing, the weaker of the two is about 122 bits less the base-2 log of a proof's committed cells. More queries, more blowup and more proof of work do not move it.
- **So the level depends on the model.** The model gives a small network 100 bits, the ResNet-20 shape 97 and the largest network measured 94.
- **Lifting the cap needs the library**: proof of work on the batching and out-of-domain challenges, batching with independent coefficients, or a larger field. Stwo 2.3.0 has none of these. Proof of work before the lookup challenges can be added here with the library's own grinding; it lifts that round only, and it changes `proof.bin`.
- **None of this is a security claim.** The model is of Reed–Solomon codes and a textbook protocol, and has not been checked against Stwo's circle codes and commitment layout. The arithmetic is in `tools/soundness_model.py` and has had no outside review.

### What a proof states

An accepted proof is a statement about an inference: the committed model, on the public input, produces the public output. The model is a graph of dense layers, convolutions, adds, max poolings, channel dots, softmaxes and layer normalizations, each with a table activation, and of joins, parts and constants.

| Edge | How it is bound |
| --- | --- |
| Weights, biases, constants, wiring indices, read counts and activation tables into the tables | Preprocessed columns under the committed root |
| Each rescale table's shift and quotient width, each matmul check and dot check table's shape, the list and order of tables, and which operations each table holds | The commitment's table list |
| The public input into the Input table | The verifier puts each (index, value) on the bus; the Input table reads it |
| A tensor into every operation that reads it: multiply rows, a matmul check or dot check table's cells, an add's two columns | The bus, with the tensor's id and the element index in the tuple, and on the side that emits it a preprocessed read count that is the total over all its readers |
| Which tensors each operation reads and writes | Preprocessed columns of the operation's rows, which hold the tensors' bus ids. A multiply table, which is one operation's own, names its tensor in the table list. |
| Which rows of a shared table are which operation's | Preprocessed columns: the bus ids differ from one operation's rows to the next, and flags mark where a layer's running sum starts and where it is handed over |
| Which input element each multiply of a convolution reads, and which read nothing | Preprocessed columns of the check table. Setup requires them to be the wiring of the declared kernel, stride and padding. |
| An add's sum | Constraint: the saturate gadget is applied to a + b directly, with both read from their tensors |
| By rows: each accumulator step, acc = acc\_prev + w · x | Constraint |
| By rows: each output's final accumulator into its rescale row | The bus, with the operation's id and the output index in the tuple |
| With the matmul check: every accumulator of a layer or convolution at once | Running sums against powers of a challenge, restarted for each layer: in the check table over the input values and the weights, and in the rescale table over the accumulators and biases. The two meet on the bus under the layer's key. Sound up to (c\_out · P − 1)/\|QM31\| per layer. |
| A softmax's weights | Lookups in its exponential table by the distance from the row's largest score, which constraints make one of the row's scores |
| A softmax's weights and totals into the sums and the divisions | The bus, with the operation's id |
| A position's sum and sum of squares, and the divisor they give | Constraints along the position's rows, then the bus to the root table, whose equations hold modulo the field and modulo 256 |
| A normalized value | Constraints and range lookups on its two distances, and the activation lookup |
| Every accumulator of a channel dot, or weighted sum of a softmax, at once | The same, with the elements of one tensor, read over the bus, in the place of the weights |
| Which way each layer is proved | The commitment's table list |
| The rescale equation, and r and q in range | Constraint, and range lookups on the limbs |
| Saturation | Constraints, and the range lookup on d |
| The saturated value into the operation's output | Lookup in the operation's activation table. Which table that is, is a preprocessed column of the row. |
| The last layer's output into the public output | The last rescale table puts each (index, value) on the bus under the output tensor's id; the verifier reads it |
| The public values are int8 | The verifier reads them as int8 arrays |
| The statement itself | Mixed into the transcript before any challenge is drawn |

Milestone 2 left five of these unbound and marked its proofs as partial. The three `known_gap_m2_...` tests that recorded those gaps became rejection tests at milestone 3.

### Deferred until after milestone 7

Milestone 7 proposes an order for what comes next, in [`MEASUREMENTS.md`](MEASUREMENTS.md#what-to-do-next): use the CPU fully, share tables between layers, decide on proof of work before the lookup challenges, then the operations a first real model needs. The list below is the original one and is still deferred.

- Softmax, layer normalization and attention, built from exp lookups, sums, the quotient-and-remainder hint, and a square-root hint.
- Dynamic activation scales, which transformers need.
- Limb-decomposed accumulators for layers that fail the fan-in bound.
- An in-process PyO3 binding.
- Merging proofs by recursion. Segmenting a model into a chain of proofs was built at milestone 23.
- A Cairo implementation of this AIR for Starknet verification.
- GPU proving, including the experiment of generating prover kernels with tinygrad.
- Private inputs, which need zero-knowledge blinding that Stwo's core does not have.

### Testing from day one

The Python run and the Rust constraints must agree bit for bit, so the test harness is part of milestone 2, not an afterthought.

- **Differential tests.** For each gadget, run random small tensors through tinygrad and through the prover, and require the proof to verify.
- **Negative tests on the witness.** For each gadget, tamper with one witness value and one hint, and require each tampered proof to be rejected.
- **Negative tests on the statement.** Alter one element of the public input and one of the public output, and require rejection. Alter one weight and one wiring index in the description without re-running setup, and require verification against the original commitment to fail.
- **Negative tests on the verifier's own checks.** One per row of [What the verifier must check itself](#what-the-verifier-must-check-itself).
- **Padding tests.** Prove a layer whose tables are not a power of two tall, and a convolution with padding.

A missing constraint lets a false statement be proved and produces no error on honest inputs, so only negative tests find it.

## Risks and open questions

The largest risk is cost: an AIR may be too slow for models of useful size even with the randomized check, and milestones 5 and 7 exist to find that out early.

### Risks

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Cost | The nearest precedent is thirty to a thousand times slower than inference on a data-centre GPU, and rescaling dominates its cells | Randomized matmul check early; measure at milestone 7; a sum-check back end behind the same interface. Measured at milestone 7: seconds for convolutional networks of up to 650 million multiplies. Transformers are not measured, because they cannot be built yet. |
| The security level is capped by the field | In the model used for sizing, a proof gets about 122 bits less the base-2 log of its committed cells, whatever the parameters. A large model falls below 100. | State the level per model, never per parameter set; follow the library for proof of work on more rounds; outside review |
| Proof size | Megabytes at real parameters: every query opens every column | Tables are shared between layers since milestone 9, which more than halved it for deep models. It still grows with depth, at about a quarter of the rate. Recursion if proofs must be small. |
| Under-constrained gadgets | A missing constraint lets a false statement be proved, with no visible symptom. The nearest prior project has exactly this fault in its range checks. | Negative tests per gadget; range claims only by lookup; keep the gadget set small; outside review before any security claim |
| Verifier-side checks | The library leaves the root, the table list, the sum check and the parameters to the caller | One negative test per check |
| Wraparound | The field is 31 bits. A value reaching it silently breaks soundness, and the precedent reports zero bits of margin at long context. | Static bound on every accumulator from the actual weights, checked at export; refuse layers that fail |
| Index path diverges from value path | The exporter's wiring would not match what tinygrad computed | One unfold function used for both; the numpy re-evaluation check; this can only cause a failure to prove |
| tinygrad internals change | The package uses one private helper and relies on integer semantics that were renamed recently | Pin a tinygrad commit; the differential test runs on every pin change |
| Library churn | The published Stwo release lags the development repository, which is already incompatible | Pin exact versions; keep the prover behind a narrow interface |
| The Starknet option never materializes | It depends on verifier infrastructure StarkWare has not shipped for custom AIRs | Treat it as an option, not a requirement; the three design rules cost nothing |
| Quantization does not carry to transformers | Static int8 wrecks accuracy on large language models | Decide the path 2 format before the spec hardens |
| Overlap with zk-inference-prover | It already proves a quantized transformer on the same library family | Build the general front end, which it does not have |

### Open questions

- [x] Should clang be installed so that tinygrad's CPU backend can be tested? Not on the development machine: CI tests the CPU backend, with clang 18, since December 15, 2026. The GPU backends are tested on the development machine alone, and will not be in CI: the project owner does not want to pay for GPU runners.
- [ ] Should the range table have 16-bit entries? Byte limbs cost up to five lookups per range-checked value. A 65,536-row table would cut that to three, at the price of a large table in every proof.
- [ ] Does the verifier-only build compile on stable Rust? Not tested; no stable toolchain was installed.
- [ ] Which existing quantized format should the v0 quantization spec later be extended to match, so that published models can be imported?
- [ ] Is the check table's default layout the right one? Milestone 6 splits a layer's weights and input values over several rows: 16 input values to a row, and at most 256 weight columns. That fixed the wide-layer cost found at milestone 5. The two numbers were chosen by judgement and one measurement each, not tuned.
- [x] Should an add accept inputs at different scales? Yes: decided by the project owner on Dec 14, 2026, and built at milestone 14. An add has two input shifts and a rescale; with none it is the add as it was.
- [ ] Which operations does the first real model need next? Average pooling was added at milestone 10, max pooling at milestone 11 and groups, which make depthwise convolutions and a cheap average pooling, at milestone 12. An add of tensors at different scales was added at milestone 14. Not built: batch dimensions, dilation, concatenation.
- [x] Should a real MNIST classifier be trained and quantized now? Yes: decided by the project owner on Dec 14, 2026, and done at milestone 13. A LeNet-5 trained with tinygrad is 98.88% right on MNIST's test set in int8, against 98.89% before quantization, and its inferences are proved. The dataset was already in tinygrad's download cache, so nothing was fetched.
- [ ] Should a few MNIST digits be kept in the repository, so that the test of proofs on real digits runs on a machine without the dataset? It is skipped there now, and a test on made-up images runs in its place. MNIST's licence is not this project's.
- [x] Does a trained model need more of the quantizer than milestone 13 had? For ResNet-20, a little: decided by building it at milestone 15. Batch normalization is folded into the convolutions; each residual add gets shifts from the scales of its two inputs and of its sum; and how large a tensor gets is a high percentile of its magnitudes, chosen on images kept out of training. With that the int8 network is 90.26% right on CIFAR-10's test set against 90.47% before quantization.
- [ ] Would training that knows about the quantization, or scales for each channel, be worth their cost? Not on the evidence so far. One power-of-two scale a tensor cost the trained ResNet-20 two tenths of a point, and at milestone 16 a trained MobileNet, whose depthwise convolutions were the likely place for it to cost more, 0.15. Both are small networks on CIFAR-10.
- [x] Should the Python package be installable? Yes: decided by the project owner on December 15, 2026, and built at milestone 17, with maturin. It is released on GitHub and not on PyPI.
- [ ] What is the first model worth proving beyond MNIST, and who would verify the proof?
- [ ] Is on-chain verification a requirement or an option? Milestone 7 decided not to start the Starknet route. If on-chain verification becomes a requirement, that decision has to be looked at again.
- [ ] Should a rescale table's quotient width be rounded up so that more layers share one? Layers of one shift often differ by a bit of width, which comes from their weights, and then do not share. Rounding up is within the spec's bound and proves a looser range for the quotient.
- [ ] Who reviews the constraints and the parameter arithmetic before anything is called secure?

Answered by the review, and recorded here so they are not reopened without cause:

- *Should the prover do proof of work before the lookup challenges?* Not now. In all 15 models measured at milestone 9 the batching round is the weakest, 1.3 to 4.4 bits below the lookup round, so lifting the lookup round would change no model's level, and it would add 0.1 to 0.2 s to every proof and a nonce to `proof.bin`. Decided by the project owner on Dec 14, 2026. To be looked at again when the library can lift the batching round.
- *How far should tables be shared?* As built at milestone 9: a shared table may be as tall as the tallest table of one operation, or twice that where it cuts the columns by a quarter. Sharing without limit gave proofs 7 to 29% smaller on the three models measured, for a prover 1.7 to 2.2 times slower and up to 1.8 times the memory. Decided by the project owner on Dec 14, 2026. To be looked at again if proof size comes to matter more than prover cost, or for very deep models, where the gap widens.
- *Should the default build target the host CPU?* Yes. It was part of the CPU work the project owner asked for on Dec 14, 2026, and milestone 8 did it. `.cargo/config.toml` says how to build a binary for other processors.
- *Are milestone 7's four decisions accepted?* Yes: stay with the AIR; no production parameter set, with `unreviewed-draft-1` kept as a draft and the security target restated; no GPU prover now; do not start the Starknet route. Confirmed by the project owner on Dec 14, 2026.
- *Does Stwo 2.3.0, as published, expose everything the randomized check needs?* Yes. Confirmed by test at milestone 0.
- *Does a preprocessed column work as a LogUp multiplicity?* Yes. Confirmed by test at milestone 0.
- *Does the proof carry its own PCS configuration?* Yes, and Stwo's examples trust it. The verifier compares it with the commitment's before anything else.
- *Can the exporter work without touching tinygrad's internals?* Yes. It records the package's own layer calls, derives wiring by applying each layer's unfold to element indices, and checks the result against tinygrad's values. Confirmed at the pin on both working backends at milestone 4.
- *Should dense layers be wired by random-evaluation claims instead of per-element lookups?* For the accumulators, yes: since milestone 5 a checked layer's matmul table and rescale table are linked by a claim and nothing else. For tensors, no: a table still reads a tensor over the bus, one lookup per element, which is the mechanism convolution's padding needs anyway.
- *Which encoding should `proof.bin` use?* postcard, behind a marker and a version byte. Decided by the project owner on Dec 13, 2026.
- *One `.npy` per array, or `.npz` archives?* `.npz` archives, uncompressed. Decided by the project owner on Dec 13, 2026.
- *Do the tinygrad integer rules hold at the pinned release?* Yes, all of them. Confirmed by test at milestone 1.
- *Which tinygrad version is pinned?* The v0.14.0 release, not a master commit. Decided by the project owner on Dec 13, 2026.
- *Where should the exporter hook into tinygrad?* Nowhere. It records this package's own layer calls.
- *Can intermediate buffers be retained without modifying tinygrad?* Yes, by realizing each layer output and keeping a reference.
- *Does the library support randomized columns and cross-table lookups in the multi-table prover?* Stwo: lookups yes, challenge-dependent columns by API with no worked example. Plonky3: lookups yes, challenge-dependent columns no.

## References

Prior art:

- [sg-ai-safety-hub/zk-inference-prover](https://github.com/sg-ai-safety-hub/zk-inference-prover)
- [AntChainOpenLabs/NitrooZK-stwo](https://github.com/AntChainOpenLabs/NitrooZK-stwo)
- [gizatechxyz/LuminAIR](https://github.com/gizatechxyz/LuminAIR)
- [Giza x S-two: Powering verifiable ML with LuminAIR](https://starkware.co/blog/giza-x-s-two-powering-verifiable-ml-with-luminair/)
- [EZKL](https://github.com/zkonduit/ezkl)
- [DeepProve: Verifiable End-to-End Large Language Model Inference, ePrint 2026/1112](https://eprint.iacr.org/2026/1112)
- [Jolt Atlas: Verifiable Inference via Lookup Arguments in Zero Knowledge](https://arxiv.org/abs/2602.17452)

Prover libraries:

- [starkware-libs/stwo](https://github.com/starkware-libs/stwo)
- [starkware-libs/proving](https://github.com/starkware-libs/proving)
- [starkware-libs/stwo-cairo](https://github.com/starkware-libs/stwo-cairo)
- [zksecurity/stwo-book](https://github.com/zksecurity/stwo-book)
- [Introducing S-two 2.0.0 for Developers](https://starkware.co/blog/s-two-2-0-0-prover-for-developers/)
- [Plonky3](https://github.com/Plonky3/Plonky3)

Background:

- [How STARKs Work: A Primer for the Computationally Minded](https://claude.ai/artifact/KcUZ8kQt2GfJXVyUAPXWqv)
- [Proximity Gaps: What Happened and How Does It Affect our SNARKs, zkSecurity](https://blog.zksecurity.xyz/posts/proximity-conjecture/)

### Sources read

Read on Dec 13, 2026 from raw repository files. Nothing was cloned, built or run.

| Repository | Reference read |
| --- | --- |
| `starkware-libs/stwo` | dev `d5a6afa` (Nov 30, 2026); tag v2.3.0 `3e233e8` |
| `starkware-libs/proving` | main `d1f0497` (Dec 3, 2026) |
| `starkware-libs/stwo-cairo` | `stwo_cairo_verifier/` on main |
| `Plonky3/Plonky3` | main `0d80373` (Oct 26, 2026); tag v0.8.0 `a21e3ed`; branch 0.9.0-rc.2 `fe5e46d` |
| `Plonky3/Plonky3-recursion` | main `3a69ba6` (Oct 17, 2026) |
| `tinygrad/tinygrad` | master `840de9f` (Dec 13, 2026); tag v0.14.0 `6f87158d` |
| `gizatechxyz/LuminAIR` | main, last commit Sep 3, 2025 |
| `sg-ai-safety-hub/zk-inference-prover` | main, last commit Oct 19, 2026, with its companion results repository |

Since then, milestone 0 built and ran Stwo 2.3.0 from crates.io, and read `docs/statement.md` and `prover/src/gadgets/freivalds/mod.rs` of zk-inference-prover. `docs/NOTES.md` separates what was run from what was only read.

For milestone 7, on Dec 14, 2026: the source of the Ethereum Foundation's soundness calculator and Stwo 2.3.0's FRI and commitment code were read directly. The proximity-gap papers, the Stwo GPU forks and the sum-check systems were read in a research pass. [`MEASUREMENTS.md`](MEASUREMENTS.md#sources) lists them, and what could not be read.

Limits of this reading:

- The tinygrad facts were first read at master, not at the v0.14.0 pin. Milestone 1 has since established the integer semantics at the pin by test. The exporter's index-tensor technique was established at the pin at milestone 4, for dense layers. The private pooling helper that convolution needs is still a reading of master.
- Most Stwo facts were first read in `proving`, not at the 2.3.0 tag. Milestone 0 has since established the ones the design depends on at the pin.
- The Starknet protocol facts come from documentation, not code.
- DeepProve's figures are second-hand; its paper page could not be fetched.
- The arithmetization, the bound and the gadgets are reasoning from standard techniques and have not been validated by implementation.
