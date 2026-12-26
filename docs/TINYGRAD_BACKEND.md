# A tinygrad backend for Stwo: a plan

Written on 2026-12-24, at the owner's request, and **approved by the owner the same day** with the
eight decisions as recommended and the CPU first. Steps are built one at a time, each on the
owner's word. It rests on a proof
of concept the owner had made on 2026-12-22, on a reading of Stwo 2.3.0 and tinygrad 0.14.0 at
the versions pinned here, and on measurements of this machine on the day. Where a statement comes
from reading source and was not run, it says so.

**Changed the same day, at the owner's direction: the CPU first.** A proof does not fit this
machine's 10 GB card, so tinygrad renders the kernels for this machine's CPU, and an accelerator
waits for a machine with a larger one. What that changes is marked below.

## The short version

**The aim.** The heavy arithmetic of a proof runs on any accelerator tinygrad has a backend for.
tinygrad writes the kernels once, ahead of time, and the Rust prover loads and launches them: no
Python runs while a proof is made.

**The shape proposed.** A third Stwo backend beside its CPU and SIMD ones, built in stages:

1. **A pass-through backend**: a new backend type that hands every operation to the SIMD one and
   gives the same proofs, byte for byte. No kernel yet; it settles the Rust plumbing.
2. **A kernel runtime**: tinygrad's kernels written to a file at setup, and loaded and launched
   from Rust. Proved on the circle FFT of the proof of concept, rendered as C for this machine's
   CPU.
3. **One operation at a time, in the order of what costs most**: Merkle hashing, the
   out-of-domain evaluation, the FFTs, then quotients, FRI folds and the constraints. Columns stay
   in host memory and are sent to the device in pieces that fit it.
4. **Later, on a machine with a larger accelerator**: a loader for it, the same tests, and the
   timings that say whether any of this is faster.

**The test at every step is one line**: the proof is the SIMD backend's, byte for byte. A proof is
deterministic, so nothing weaker is needed, and soundness is never in play: the verifier is
untouched and stays on the CPU, so a wrong kernel makes a proof that does not verify, never a false
one that does.

**What to expect on the CPU: correct, and not faster.** tinygrad's C, compiled by clang, stands
against Stwo's SIMD backend, which is written by hand for AVX2. Level with it would be a good
result, and slower is likely. What the CPU stage buys is everything but the speed: the backend,
the runtime, every kernel held to Stwo's bytes, and tests that run in continuous integration. An
accelerator is then a loader and a measurement away.

**What to expect on an accelerator, later.** The circle FFT, which the proof of concept made four
times faster, is 10 to 20% of a proof's time here. Merkle hashing and the out-of-domain evaluation
are over half. If the parts a device can take all ran four times faster, a proof of SmolLM2's
largest segment would go from 21 seconds to about 7; with transfers, something nearer two times
is the honest guess. **That is unmeasured until there is such a machine**, and the plan says where
a cheap early reading can be had. *That reading was taken on 2026-12-25*: see
[a reading on this machine's card](#a-reading-on-this-machines-card).

**It needs the owner to lift a rule.** "Do not implement cryptography" has held since the design
was written. A backend is field arithmetic, an FFT, a hash and FRI's folds, written again as
kernels. [The decisions](#decisions-for-the-owner) say what bounds would replace the rule.

## What the proof of concept shows

`/home/todd/code/experiments/m31-circle-fft`, read and run again on 2026-12-24.

| | |
| --- | --- |
| What it is | Stwo's `evaluate`, the forward circle FFT over M31, in 73 lines of tinygrad |
| Checked against | Stwo's CPU backend, bit for bit, at 2^3, 2^10, 2^16, 2^20 and 2^22. Identical again today |
| Timed against | Stwo's SIMD backend on 16 threads. 16 columns of 2^22: 21 ms against 77 ms today, 3.7 times |
| Device | An RTX 3080 through tinygrad's CUDA backend |

It establishes that tinygrad can express the field arithmetic exactly and that a device is several
times faster at it. What it does not establish:

- **One operation of about twenty**, and not the costliest.
- **It runs through Python.** `TinyJit` replays the kernels; nothing is exported.
- **One device.** Nothing was tried on Metal, WebGPU, OpenCL or AMD.
- **Data already on the device.** Transfers were not timed, and a proof's columns do not fit this
  card: see [memory](#memory).
- **Signed 64-bit arithmetic**, to step round a fault in tinygrad's simplifier, which treats
  unsigned arithmetic as if it never wraps. That costs on devices with no 64-bit integers.
- **A new buffer for every layer.** It had to realize each layer to fit 2^22 at all.

Two things it found that the plan keeps: the SIMD backend holds a large polynomial's coefficients
in an order of its own, so the CPU backend is the reference for single operations; and the
unsigned fault, which shaped the arithmetic.

One file is stale: `tinygrad/ops_test.py` imports `reduce_once`, which `circle_fft.py` no longer
has.

## Where a proof's time goes today

Measured on 2026-12-24 with a harness outside the repository that times the prover's four parts
and the proof library's own spans. Three of SmolLM2's ten segments, `unreviewed-draft-1`
parameters, 16 threads. Single runs. Spans nest, so the rows are not a partition.

| Seconds | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| **One proof** | **18.2** | **9.5** | **21.3** |
| Merkle hashing, every tree and FRI layer | 6.5 | 2.5 | 7.9 |
| Evaluating the columns out of domain | 4.8 | 2.1 | 5.5 |
| The composition polynomial: the constraints | 3.8 | 2.0 | 2.7 |
| Circle FFTs: interpolation and extension | 2.5 | 2.0 | 1.9 |
| FRI quotients | 0.6 | 0.2 | 0.6 |
| Proof of work | 0.1 | 0.1 | 0.1 |
| Outside the proof: building the traces | 1.0 | 0.8 | 1.0 |
| Outside the proof, once for a model: the preprocessed tree | 2.9 | 1.3 | 2.7 |
| Peak memory | 25.3 GB | 13.7 GB | 21.6 GB |

- **Merkle hashing is the largest part**, a quarter to over a third.
- **The out-of-domain evaluation is second**, about a quarter. Stwo does it from the evaluations,
  as an inner product of each column with a vector of weights: work a device does well.
- **The FFT is 10 to 20%.** Making it four times faster alone would shorten a proof by a tenth.
- **Our own work is in there too.** The interaction trace takes 3 to 7 seconds of each proof, and
  part of that is the lookup columns, built on the host with the SIMD backend's own generator.

So the order of work is Merkle, out-of-domain, FFT, constraints, and not the order the proof of
concept suggests.

## What a Stwo backend is

From reading Stwo 2.3.0 and its constraint framework; not compiled against.

**What must be implemented.** A backend is a type with these operations:

| Trait | Operations | Used when we prove |
| --- | --- | --- |
| Columns | allocate, read and write an element, copy to the host, bit-reverse | Yes |
| `PolyOps` | interpolate, evaluate, extend, twiddles, the two out-of-domain evaluations, split | Most |
| `QuotientOps` | accumulate numerators; compute and combine quotients | Yes |
| `FriOps` | fold a line, fold the circle into a line, decompose | The two folds |
| `AccumulationOps` | add columns, powers of a challenge, lift and add | Two of three |
| `MerkleOpsLifted` | hash the leaves, hash the next layer | Yes |
| `GrindOps` | the proof-of-work search | Yes |
| `GkrOps` | four operations of another lookup argument | **No**: required, never called |

- **Two operations take whole batches**: `interpolate_columns` and `evaluate_polynomials` have
  default bodies that loop over columns, and a backend may replace them. That is where a device
  takes many columns at once.
- **The proof of work must search as the SIMD backend does**, or the nonce differs and the proof
  with it. It can be handed to the SIMD backend's own search.

**What crosses back to the host, and when.** Roots, 32 bytes after each tree; one extension-field
value for each column at each sample point; the last FRI layer, 4 values; and at the end the
openings, which Stwo reads one element at a time for every column at each of the 116 queries. So
every committed evaluation and every Merkle layer has to stay readable until the end of the proof.
FRI's layers are strictly in turn: each fold needs a challenge drawn from the root before it.

**The constraints are not a backend operation.** The framework evaluates them itself, and has code
for the CPU and SIMD backends only. A third backend supplies its own: what to compute is public
and is 30 lines in its scalar form; the helpers around it are private and have to be written
again. The framework can also give a table's constraints as symbols, lookups and neighbouring rows
included, which is what a kernel would be generated from.

**How tied our prover is to the SIMD backend.** Less than its 17,000 lines suggest. Traces are
built as plain vectors. The ties are the lookup columns, about 110 lines; the commitment scheme's
set-up and the final call; one helper module; and one method that names the backend. Stwo's lookup
generator is written for SIMD alone.

## What tinygrad gives

From reading the installed package and its repository at the pinned commit, with rendering probes
that wrote nothing; nothing was run on a device beyond the proof of concept.

- **There is no supported way to export kernels at this version.** `TinyJit` captures a list of
  programs, each with its source text, its compiled binary, its launch sizes and its arguments.
  The repository's `extra/export_model.py` is not in the installed package and drops kernels whose
  names collide. An exporter of our own, of about a hundred lines, reads the capture.
- **Each device has its own kernel language and its own way to launch.** CUDA: PTX, loaded with
  two calls to the driver and launched with one. The CPU: C, which is compiled and called. OpenCL
  and WebGPU: source handed to the driver. Metal: its shading language. The Rust side needs a
  loader for each device it supports.
- **The unsigned fault is real, and fixed upstream after our pin.** The rule that moves a constant
  across a comparison ignores wraparound, and the range analysis ignores it for signed numbers
  too. The fixes are from 19 to 29 October 2026; the pin is older. Forms that avoid the rule
  render correctly, and so does signed 64-bit.
- **64-bit integers** are native everywhere but WebGPU, where tinygrad emulates them with pairs of
  32-bit words: about 14 more operations for each field product. `%` must not be used there.
- **A kernel is for one size.** Symbolic sizes exist but not for the reshapes an FFT needs, so
  there is a kernel for each power of two in use: a few dozen files, written at setup.
- **Hashing fits.** A whole BLAKE2s compression renders as one kernel, 41 kB of source. How long a
  device's compiler takes over it is not known.
- **Gather is one indexed load; scatter is quadratic.** Openings are gathers. Nothing here needs a
  scatter.
- **In place is possible.** An FFT layer written with `Tensor.custom_kernel`, which tinygrad marks
  as alpha, is one kernel that writes back into its input. Up to three layers fuse into one
  kernel.
- **A realized buffer may be in an order of its own** unless the program ends in `.contiguous()`.

## The design

### Kernels are written at setup, and launched from Rust

Python is present at setup, where `st.setup` already runs. There a module of the package builds
each kernel the model's tables need as a tinygrad program, for the chosen device, and writes a
**kernel pack** beside the commitment:

- for each program: its source or compiled form, its name, its launch sizes, and its arguments in
  order with their sizes and types;
- keyed by a hash of the source, so that two kernels never pass for one;
- with a note of the device and of the tinygrad version that wrote it.

The Rust prover has a small runtime: allocate a buffer, send, fetch, launch. One implementation
for each device kind. A kernel pack is not part of the commitment and not part of a proof: it is
how the prover computes, and the proof is checked without it.

### When the kernels are made

**Not when the package is installed.** A wheel runs nothing on installation, and at that moment
three things a kernel depends on are not known: the device, which the user picks when they run;
the model, whose table sizes decide which kernels are needed; and whether the device's compiler
is there at all.

**When `st.setup` runs with this backend chosen**, which is code the user already writes. A user
who does not choose it gets the SIMD backend and no kernels.

- **Kernels that do not depend on the model**, the FFTs, the hashing and the folds at each size,
  are kept in a cache on the machine, under the device and the tinygrad version. They are made
  the first time a size is needed and read back after.
- **Kernels that do**, the constraints of each table, are made for the model and kept with it.
- **`python -m tinystark kernels`** makes them ahead of time, for a machine image or a build
  step, so that the first `setup` does not wait.
- **Proving later needs no Python**: the pack is on disk from `setup`. A pack that is missing, or
  was made by another tinygrad version or for another device, is refused with a message that says
  to run `setup` again; the prover does not fall back in silence.

How long the first making takes is not known. From rendering alone, a few dozen kernels at one to
two seconds each, and then the compiler: a minute or two is a guess, once for a machine.

### The CPU first

| Device | Kernel | Loaded by | When |
| --- | --- | --- | --- |
| The CPU | C | compiled once at setup, opened as a library | Now. It needs no accelerator, so every kernel is tested here and in continuous integration, on standard runners |
| CUDA | PTX | the NVIDIA driver, three calls | With a larger card. A loader and the same tests |
| Metal, WebGPU, OpenCL, AMD | each its own | each its own | After, one at a time |

"Any accelerator tinygrad supports" is the direction; each one is work and is claimed when it
passes.

**One thing the owner may want to know.** The design below keeps columns in host memory and sends
a device pieces that fit it, so a 10 GB card is not an obstacle to it: a whole proof would run
through this machine's card that way. What does not fit is a proof living on the card. So a CUDA
loader could be written and timed here if an early reading of the gain is wanted. The plan does
not depend on it and does not include it. *A reading was taken on 2026-12-25, from Python and
with no loader written:* [a reading on this machine's card](#a-reading-on-this-machines-card).

### A backend that starts as the SIMD one

The new backend's columns are the SIMD backend's own column types, in host memory. Every operation
begins as a call to the SIMD backend's. Then operations are replaced one at a time: send what the
kernel reads, launch, fetch what it wrote.

- **Every step has the whole prover working**, and the whole-proof test.
- **Stwo's element-at-a-time reads cost nothing new**: the columns are on the host.
- **A device smaller than the proof is no obstacle**: a tree's columns are sent in pieces.
- **What it gives up**, on an accelerator, is the time transfers take, which columns living on
  the device would remove. On the CPU there is nothing to transfer.

### Memory

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Cells committed, over the three trees | 955 million | 649 million | 348 million |
| As evaluations at a blowup of 4, 4 bytes each | 15.3 GB | 10.4 GB | 5.6 GB |

This machine's card has 10 GB. Two of the three do not fit as evaluations alone, before any
Merkle layer. So columns living on a device is not where this starts, and a model would have to
be cut finer for it; two of SmolLM2's segments cannot be cut. It is why the owner chose the CPU
first.

### Arithmetic

Signed 64-bit, as the proof of concept has it, until the pin moves: it is correct at the pin and
native on every device but WebGPU. Every kernel is checked against Stwo's own result, so a
simplifier fault shows as a failed test and not as a wrong proof.

### Constraints

A table's constraints are taken as symbols at setup and written as a tinygrad program over the
table's columns: one kernel for each table kind and size. The matmul challenge and the lookup
challenges are arguments, not constants, so that a kernel serves every proof.

## Steps

Each ends with its tests passing and a report, and none starts without the owner's word.

| # | Step | Done when |
| --- | --- | --- |
| 1 | **A pass-through backend.** The prover takes a backend as a parameter; a new backend type hands everything to SIMD. **[Built](#step-1-built-a-pass-through-backend)** | Every existing Rust and Python test passes with it, and proofs are byte for byte the SIMD backend's |
| 2 | **The kernel runtime**, on the proof of concept's FFT. The exporter, the pack and the CPU loader. **[Built](#step-2-built-the-kernel-runtime-on-the-fft)** | The FFT runs from Rust with no Python, identical to Stwo's at 2^5 to 2^22 |
| 3 | **Merkle hashing**: leaves and layers, BLAKE2s. **[Built](#step-3-built-merkle-hashing)** | Roots identical for every tree of the test models and of SmolLM2's three segments. Timed |
| 4 | **The out-of-domain evaluation and the FFTs**, as batches. **[Built](#step-4-built-the-fft-and-the-out-of-domain-evaluation)** | Whole proofs identical. Timed against SIMD: **the owner decides whether to go on** |
| 5 | **Quotients and FRI's folds**. **[Built](#step-5-built-fris-quotients-and-folds)** | Whole proofs identical. Timed |
| 6 | **The constraints**, generated from each table's symbols. **[Built](#step-6-built-the-constraints)** | Whole proofs identical for every table kind. Timed |
| 7 | **The lookup columns**. **[Built](#step-7-built-the-lookup-columns)** | Whole proofs identical. Timed |

Waiting for a machine with a larger accelerator, and not part of what is approved now:

| # | Step | Done when |
| --- | --- | --- |
| 8 | **A CUDA loader**, then other devices one at a time | The same tests on each, and the timings |
| 9 | **Columns that live on the device**, if the timings say transfers are what is left | Its own plan |

*From [the reading on this machine's card](#a-reading-on-this-machines-card), 2026-12-25:*
transfers are what is left. With host columns a loader gains little, and step 9 is where a
device's gain is.

**The decision at step 4.** On the CPU there is no speed to win, so the bar is not a speed-up.
*Recommended:* the owner looks at how far the three kernels are from the SIMD backend's times and
decides whether the rest is worth building before an accelerator has been measured. A whole
proof more than about three times slower than SIMD would say the kernels need work first.

### Tests

- **Each kernel against Stwo's own operation**, on the CPU device, at small sizes: light, and in
  continuous integration.
- **Whole proofs against the SIMD backend**, byte for byte, for the models the tests already
  prove.
- **A changed kernel must fail a test.** For each kernel, one alteration that keeps it running and
  makes it wrong, as the removals in turn do for constraints.
- **No accelerator in any test for now.** Continuous integration has none and gets none: no paid
  runners.
- **The Rust tests need no Python**: small CPU packs are kept in the repository, and a Python test
  holds them to what the exporter writes today.

## Step 1, built: a pass-through backend

On 2026-12-24. No kernel yet, no tinygrad, no change to what is proved, to a file or to the
verifier.

**What there is now.**

- `prover/src/backend.rs`. `ProverBackend` is what the prover asks of a backend, and
  `TinygradBackend` is the second one, behind the Cargo feature `tinygrad-backend`. The feature is
  off by default, so the wheel and continuous integration build without it.
- `TinygradBackend` holds its columns as the SIMD backend does and hands all of its 26 operations
  to the SIMD backend, counting each call. The three operations of the other lookup argument
  (GKR), which no proof of ours reaches, stop with a message.
- A prepared model (`ModelProver`) holds its preprocessed tree on one backend, and proves on it.
  `ModelProver::on_backend` names the backend. Unasked, it is the one the environment variable
  `TINYSTARK_BACKEND` names, `simd` or `tinygrad`, and the SIMD backend where the variable is not
  set. A name the prover was not built with is refused with a message.
- This crate's own column building is as it was: on the host, with the SIMD backend's types, and
  moved to the chosen backend without a copy.

**It is the SIMD backend's proof, byte for byte.**

| What was compared | Result |
| --- | --- |
| 11 test models that between them have 15 kinds of table, the argmax's and a padded text model's among them: commitment, proof, and a second input's proof | The same |
| Six of them under the draft parameters, for the proof of work | The same, and at least one nonce is one a plain search would not find first |
| A false claim, on each backend | Refused alike |
| SmolLM2's segment 004 (2,080,261 bytes of proof) and its last, with the argmax (1,027,920) | The same on both backends, and the same as the proofs on disk from before this change |
| The whole Rust suite with `TINYSTARK_BACKEND=tinygrad`, release and debug | 472 pass, as 467 do without the feature |
| The whole Python suite with the prover built with the feature and the variable set | 1,822 pass, 29 are skipped as always, and 2 failed for the test helper's reason below; with it mended they pass |

The times are the SIMD backend's, as they should be: segment 004's proof in 4.5 seconds against
4.6, the last segment's in 12.4 against 12.6, with other work running beside both.

**A test that the second backend ran.** Two backends that give the same proof say nothing if one
never ran, so the calls are counted and a test holds 17 operations to having been asked. With
them, nine alterations were made one at a time in a copy: a swapped hash in a Merkle layer,
swapped leaves, another fold challenge, another evaluation point, other powers, swapped
polynomials, the other backend's search for the proof of work, and the tinygrad name giving the
SIMD backend. Eight were caught at once. **The ninth was not**: with the test parameters' 10 bits
of work, both orders of search find the same nonce. The test under the draft parameters was
added for it, and catches it.

**What step 1 was for: is the pass-through as thin as it reads? No, in one respect.**

- **It needs `unsafe`, the crate's first.** Stwo's types carry the backend as a parameter:
  `CircleEvaluation<B, ..>`, `TwiddleTree<B>` and seven more. An owned value is moved field by
  field through the library's constructors. A borrowed one cannot be, and most operations take
  them borrowed. So where an operation is handed to the SIMD backend, a `&X<TinygradBackend>` is
  read as a `&X<SimdBackend>`. The two have fields of the same types, because this backend's
  column types are the SIMD backend's.
- **What holds it.** Rust does not promise two such types the same layout. The compiler checks, on
  every build, that each pair has the same size and alignment, and that every field that can be
  named from outside the library is at the same offset. That fixes all of them but the constraint
  accumulator, whose fields are private. And every proof compared above went through these views.
- **It shrinks.** A view is needed only for an operation still handed to SIMD. One the backend does
  itself reads the fields directly. The last to go are the constraints, at step 6.
- **The alternative** is to copy every borrowed column at each call: gigabytes a proof, for a stage
  whose point is to change nothing.

**Found on the way, and useful later.**

- **Nine of the 26 operations are never asked for** by a proof of ours, small or SmolLM2-sized:
  evaluation at a point from coefficients, evaluation by folding, `extend`, the two single
  `evaluate`s, `decompose`, `accumulate`, the packing of leaves, and bit reversal. They need no
  kernel.
- **The FFTs arrive as batches.** Four `evaluate_polynomials` and three `interpolate_columns` a
  proof, plus four single interpolations, whatever the model's size. A kernel is launched per
  batch, as the plan wanted.
- **The out-of-domain evaluation arrives one column at a time**: 3,154 calls for segment 004.
  As a kernel it must be gathered into batches, or it is 3,154 launches.
- **Merkle hashing is 23 calls for leaves and 312 for layers** in that segment: a layer a call.
- **The proof of work must be searched in the SIMD backend's order**, as the plan said: under real
  parameters another order gives another proof.
- **The lookup columns are not the backend's.** This crate builds them with Stwo's SIMD generator
  before the backend sees them. That is step 7, as planned.

**Not done, and where it goes.**

- **No choice at `st.setup` yet**, only the environment variable. The choice belongs with the
  kernel pack, which `st.setup` makes at step 2.
- **Continuous integration does not build the feature**, so nothing there would notice the new
  backend breaking. Adding it is the owner's call: one more build of the Rust tests.
- `tests/conftest.py` reads `TINYSTARK_CARGO_FEATURES`, so the Python suite can be run on a
  prover built with the feature. The two failures above were two tests that build the
  measurement program themselves, which the first version of this left without the feature; now
  every build the tests make takes it. They were run again alone, not the whole suite.

## Step 2, built: the kernel runtime, on the FFT

On 2026-12-24. Nothing in a proof uses a kernel yet: the FFT is run on its own and compared with
the proof library's. No change to what is proved, to a file a proof or a commitment is made of,
or to the verifier.

**What there is now.**

| | |
| --- | --- |
| The programs | `python/tinystark/kernels.py`: the field product, the butterfly and one layer of `evaluate`, as tinygrad programs over whole columns |
| The exporter | The same module. tinygrad renders each layer of each size as a C function. `python -m tinystark kernels <dir> --log-sizes 5-22` |
| A kernel pack | Two files. `kernels.c`, every kernel as tinygrad wrote it; `kernels.json`, for each its operation, size, function, how many times it is launched and its arguments, with the device, the tinygrad version and a hash of the source |
| The loader | `prover/src/kernels.rs`, behind the Cargo feature. It reads the manifest, holds the source to its hash, compiles it once with the system's C compiler, opens the library and launches the functions. No Python |
| The FFT | `KernelPack::evaluate`: a layer a kernel, two buffers written in turn, the twiddles taken from the proof library's own tree |
| A small pack in the repository | `prover/tests/data/kernels`: 36 kernels, sizes 2^3, 2^5, 2^10 and 2^18, 67 kB. A Python test holds it to what the exporter writes today |

*Step 4 wrote this again: the kernels, the pack's format and the driver here were replaced, and
what follows is as step 2 left it.*

**It is the proof library's FFT, value for value.**

| What was compared with Stwo's CPU backend | Result |
| --- | --- |
| Every size from 2^5 to 2^22, from a pack written for them: 18 sizes, two columns each, on threads and on one | The same |
| The four sizes of the small pack, six columns each: the largest element everywhere, zero everywhere, patterns, random | The same |
| A polynomial of fewer coefficients than the domain has points, and a twiddle tree larger than the domain, as the prover has them | The same |
| A sum of exactly P and a difference of exactly 0, made on purpose in the first layer and in the last | The same |
| The low layers done a block at a time, for every block size | The same |

- **Rust**: 15 tests of the kernels, with the 472 and 5 from before. Format, lint with and without
  the feature, and the verifier-only build are clean.
- **Python**: 8 tests, one slow. The light ones were also run on tinygrad's CPU device with
  continuous integration's time limit: the slowest is 1.5 seconds.
- **Forty things made wrong, one at a time, in a copy.** Thirteen in the exporter's arithmetic,
  with the pack written again each time as a user's would be; twenty-seven in the loader and the
  FFT's driver. Thirty-six were caught at once. **Four were not**: two survived, and two had not
  been applied as written, one of which then survived too. They showed three weak spots. A value
  of P left unreduced is put right by the layers after it, so only the last layer shows it. A
  pack with one layer missing was never tried. And one test depended on which test ran first.
  Two tests were added and one mended. All forty are caught now, in one run.

**Writing a pack needs no compiler and no device.** The exporter calls the steps tinygrad takes to
turn a kernel into source and stops before the one that compiles. 243 kernels, for 2^5 to 2^22,
take 9 seconds to write and are 312 kB of C. The prover compiles them once, in 2.6 seconds with
gcc, and keeps the library.

**The first speed figure: as fast as Stwo's CPU backend, and 3 to 10 times slower than its SIMD
backend.** This machine, an 8-core Ryzen 7 3700X with AVX2, in milliseconds, best of three:

| Column | tinygrad's kernels | Stwo, CPU backend | Stwo, SIMD backend | Kernels against SIMD |
| --- | ---: | ---: | ---: | ---: |
| 2^10 | 0.006 | 0.007 | 0.002 | 3.0 times slower |
| 2^14 | 0.12 | 0.12 | 0.031 | 3.9 |
| 2^16 | 0.38 | 0.67 | 0.14 | 2.7 |
| 2^18 | 1.4 | 2.9 | 0.24 | 5.7 |
| 2^20 | 4.2 | 12.4 | 0.86 | 4.9 |
| 2^22 | 30.7 | 69.2 | 3.1 | 9.9 |
| 16 columns of 2^20 | 97 | | 11.6 | 8.3 |
| 16 columns of 2^22 | 423 | | 44.7 | 9.5 |

All 18 sizes are in `docs/measurements/tinygrad_backend.jsonl`. No speed-up was asked of the CPU
stage, and this says nothing about an accelerator, where the proof of concept was 3.7 times
faster than SIMD. But it is far from the SIMD backend:

- **Why.** gcc does vectorize the loops. The arithmetic is in 64-bit, so a vector holds four
  butterflies where Stwo's 32-bit code holds eight. Each of the top layers is a pass over the
  whole column, eight of them at 2^22, where Stwo does three layers a pass. And every column gets
  two new buffers.
- **What it means for step 4's bar.** The FFTs are 10 to 20% of a proof. Ten times slower there
  alone would make a proof two to three times slower, before the other kernels. So these kernels
  need work before that bar is met, or the bar is the wrong one for a CPU stage.
- **One thing was done about it, in the launcher and not in the kernels.** Below layer 14 a column
  is blocks of 2^14 values that have nothing to do with one another, so each block is taken
  through the low layers by the kernels of size 2^14 and stays in the processor's cache. No new
  kernel, the same values, and 1.5 times faster at 2^22: 47 ms became 31, and 807 became 423 for
  sixteen columns.
- **Not tried:** fusing the top layers three to a kernel, which tinygrad can do; 32-bit
  arithmetic, which needs a way round the unsigned fault or a newer pin; reusing buffers.

**Found on the way.**

- **tinygrad's C for the CPU is clang's dialect**: it writes clang's vector types, which gcc does
  not take, and this machine has no clang. With one switch on the renderer it writes plain loops,
  and the compiler vectorizes them. The pack is plain C.
- **tinygrad cuts a large kernel into parts for threads itself**, from 2^18 here, and the number
  of parts is fixed when the kernel is written. The pack says how many, and the prover runs them
  on threads or one after another.
- **One reduction after a product is enough.** The proof of concept had two. For factors up to P
  the sum of the two halves is below 2P; the bound is in the code, and a test has the largest
  element everywhere.
- **The SIMD backend's twiddle tree holds every twiddle doubled.** The kernels take plain ones, as
  the CPU backend holds them. At step 4 the backend needs plain twiddles of its own.
- **The exporter leans on tinygrad's insides**: four functions of its code generator that are not
  a public interface. A move of the pin may break them; the Python test that writes the small
  pack again would say so.
- **A copy's file times can hide a change from cargo.** The second alteration run began on a stale
  build and was stopped by its own first check, which runs the unaltered copy.

**What a pack is.** Code. Opening one compiles and runs what is in it with the prover's own
rights, and the hash in the manifest is against accidents, not against whoever wrote the pack. A
pack and the directory its library is built into belong where the prover's binary does. The
library is built with `-march=native`, so a build directory is one machine's.

**More `unsafe`.** The loader declares four functions of the system's loader by hand, as decision
5 has it, turns an address into a function, and calls it with pointers into the columns. What
holds it: the manifest is refused unless every kernel's arguments are exactly what its operation
takes, the buffers' sizes are checked at every launch, and the values are compared with Stwo's.
It is Linux and macOS only.

**Not done, and where it goes.**

- **No choice at `st.setup`, and no pack made by it.** Step 1's report put that here. Nothing in a
  proof uses a kernel yet, so there is nothing for `setup` to choose. It comes with the first
  kernel a proof runs, at step 3.
- **Decision 8, the in-place FFT layer with tinygrad's alpha `custom_kernel`, is not used.** Two
  buffers written in turn cost a column's worth of memory, which the CPU has. It matters on a
  device, and waits for one.
- **Continuous integration does not run the Rust tests of the kernels**: it does not build the
  feature. It does run the light Python tests, which will say whether its tinygrad writes the
  same C as this machine's. That is not known until a push.
- **Only x86-64 Linux was run.** The loader is written for macOS too, and was not tried there.

## Step 3, built: Merkle hashing

On 2026-12-24. **The first kernel a proof uses.** On the tinygrad backend every Merkle tree of a
commitment and of a proof is hashed by a BLAKE2s kernel that tinygrad wrote. No change to what is
proved, to a file a proof or a commitment is made of, or to the verifier: the hashes are the
same hashes.

**What there is now.**

| | |
| --- | --- |
| The program | `blake2s_compress` in `python/tinystark/kernels.py`: BLAKE2s's compression function from RFC 7693, on unsigned 32-bit words, for many rows at once |
| The kernels | One operation, `blake2s_compress`, written for 1, 8 and 1,024 rows. Every pack has them: hashing does not depend on a model's sizes. 150 kB of C, written in 3 seconds and compiled by gcc in 1.3 |
| The driver | `prover/src/kernels/blake2s.rs`: a tree's leaves and its layers, on that one kernel. It hands the kernel blocks of rows on the prover's threads, and moves values to where the kernel reads them. It does no arithmetic |
| The backend | `TinygradBackend`'s two Merkle operations call the driver, and no longer the SIMD backend. The other 24 operations are still the SIMD backend's |
| The choice at setup | `st.setup(..., backend="tinygrad")` has tinygrad write the pack into the model's directory, in `kernels/`, and computes the commitment with it. `st.prove` and `st.prove_chain` with the same `backend` find it there and need no tinygrad |
| By hand | `TINYSTARK_BACKEND=tinygrad` with `TINYSTARK_KERNEL_PACK=<pack directory>`. The library is built into `build/` inside the pack |

**The proofs are the SIMD backend's, byte for byte.**

| What was compared | Result |
| --- | --- |
| The 11 test models, with every kind of table: the commitment, a proof, and a proof of a second input | The same |
| The proof of work under the draft parameters, six models | The same |
| SmolLM2's three segments under the draft parameters: the embedding and four blocks, a middle segment, the argmax. Proofs of 3.0, 2.1 and 1.0 MB | The same as the SIMD backend's, and as the proofs on disk from before the change |
| Every Rust test of the prover with every proof hashed by the kernels, optimized and with debug checks | 507 pass |
| The light Python suite with every proof hashed by the kernels | 1,755 pass |

A proof that is the same bytes has the same root for every tree in it. Between them the three
segments' proofs are 1.1 billion compressions by the kernels.

**Each piece against the proof library**, in `prover/tests/kernels_blake2s.rs`, with the CPU
backend, which hashes a leaf at a time with the `blake2` crate, and the SIMD backend:

- **Leaves**: 1 to 50 columns of one size, at every size from 2 values to 8,192; trees larger
  than their columns; columns of many sizes, in nine arranged cases and forty random ones, where
  a size changes inside a hash's block and exactly at its end.
- **Values as they are held**: zero held as `P`, every bit set, where every addition of the hash
  wraps.
- **Layers** of 2 to 32,768 hashes, and a whole tree, layer for layer, to its root.
- **On one thread and on several, and with any of the kernels left out** but the one for a
  single row: the same hashes.

**Speed: about twice as fast as the SIMD backend, on this machine.** An 8-core Ryzen 7 3700X,
16 threads, milliseconds, best of three:

| | tinygrad's kernel | Stwo, SIMD backend | |
| --- | ---: | ---: | --- |
| Leaves, 64 columns of 2^20, 16 threads | 16.9 to 20.6 | 45.7 to 47.1 | 2.2 to 2.8 times faster |
| The same on one thread | 146 | 278 | 1.9 |
| Leaves, 300 columns of 2^16, 16 threads | 5.2 | 9.2 | 1.8 |
| Leaves, 64 columns of 2^14, 16 threads | 1.2 | 0.8 | 1.5 times slower |
| A layer of 2^19 hashes, 16 threads | 3.7 | 4.4 | 1.2 times faster |
| A layer of 2^13 hashes, 16 threads | 0.36 | 0.10 | 3.7 times slower |

And in whole proofs of SmolLM2's segments, in seconds, two runs each:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Merkle hashing in a proof, SIMD | 5.8 | 1.9 | 7.5 |
| The same by the kernels | 3.3 | 1.3 | 3.6 |
| One proof, SIMD | 18.1, 17.9 | 9.0, 8.9 | 22.9, 22.7 |
| One proof, hashing by the kernels | 16.3, 16.2 | 8.6, 8.7 | 21.9, 22.2 |

- **Why it is faster, and why that is this machine's.** Stwo's SIMD code is written for vectors
  of 16 words, which is AVX-512. This processor has AVX2, vectors of 8, so each of its operations
  is done in two halves. gcc turns tinygrad's plain loop into AVX2 code of 8 hashes at a time:
  35 ns a compression on one core against 66. On a processor with AVX-512 the SIMD backend
  would be expected to win; that was not measured.
- **Small trees are slower.** The driver starts threads for each call, and Stwo keeps a pool of
  them. Below 2^14 rows that costs more than it saves, and the driver hashes on the calling
  thread. Most of the 300 to 400 layers a proof asks for are that small; what they cost
  together was not timed apart.
- **The argmax's proof gains less than its hashing does.** Its hashing is 3.9 seconds shorter and
  its proof about 1. The part of that proof where the prover builds its own lookup columns,
  which no backend touches, varied from 6.5 to 9.0 seconds between runs on the SIMD backend and
  was 8.0 to 9.9 on the runs of this one. The cause was not found. The whole process used less
  processor time with the kernels, 179 seconds against 210, and the same memory.

**Sixty-seven things made wrong, one at a time, in a copy.** Twenty-six in the hash as tinygrad
is given it, with the pack written again each time as a user's would be; thirty-four in the
driver; seven in the manifest's reading and the backend. Fifty-nine were caught at once.
**Eight were not**, and they showed these weak spots:

- **The threads were not tested.** A threshold was raised after the tests were written, and no
  test had enough rows left to start a second thread. Worse, hashes are written into memory that
  is new to the driver, and memory that a right result was just freed from still holds the right
  hashes: a driver that left half the rows unwritten passed. The tests now have enough rows, and
  keep every result until all are made.
- **The count of compressions could not tell leaves from layers**, so a backend that hashed its
  leaves with the SIMD backend's code and only its layers with the kernels passed. They are
  counted apart, and a test of the kernels holds the counts exactly.
- **A layer of the FFT whose record names no layer** was never tried. A case was added.
- **A block of states written over itself gives the same hashes.** It breaks the promise made to
  the C compiler that a kernel's buffers do not overlap. The driver now checks it at every call.
- **Two guarded against nothing.** The exporter wraps a sum of constants to 32 bits, and no
  kernel in a pack sums two constants; a Python test now does. And one branch of the driver could
  not be reached, and is removed.
- One had not been applied as written, and is caught as written again.

The eight were run again and are caught; the sixty-seven were not all run a second time.

**What it means for step 4's bar.** Hashing was the largest part of a proof, and on this machine
the kernels do it faster than the SIMD backend, not slower. The FFT of step 2 is still 3 to 10
times slower than SIMD, and is not in a proof yet.

**Found on the way.**

- **The pinned tinygrad's fault with unsigned numbers does not touch BLAKE2s.** The fault is in
  rules about comparisons and divisions; the hash adds, shifts and takes exclusive ors, and every
  shift is of an exclusive or's result. Unsigned 32-bit was right at the first run, against
  Python's own BLAKE2s and then against Stwo's. Signed 64-bit, as the FFT has it, would have
  halved the speed.
- **tinygrad had to be told how to write the eight words of a hash.** Left to itself it wrote
  them four at a time, each chosen by a chain of comparisons, or computed the whole compression
  twice. The exporter now names the axis to write out in full; the kernel is one loop over the
  rows with eight plain stores in it.
- **A kernel of any number of rows was tried and dropped.** tinygrad can write one function with
  the number of rows as an argument. gcc does not vectorize it: 117 ns a compression against 30.
  So the pack has three fixed sizes and the driver hashes in blocks.
- **gcc's vectorizer is easy to lose.** A kernel that read the two hashes of a pair side by side
  was half the speed, and a fifth with `-O3`. The driver gives the one kernel its sixteen message
  words as sixteen columns, and for a layer of a tree it first spreads each pair of hashes out
  into them: a pass over 64 kB that is in the cache.
- **A function's inputs are in an order of tinygrad's choosing**, not the order they were given
  in. The manifest gives each argument's role, and the driver hands them over by role.
- **Stwo's small-tree path hashes the same bytes.** For columns below 16 values the SIMD backend
  goes through its CPU backend. That path copies the held words too, so "hashed as held" is one
  rule at every size.

**The pack's format is now `tinystark-kernels/2`.** A kernel's record may have no `layer`, and
the compression's has none. Packs of format 1 are refused with a message that says to write the
kernels again. Format 1 was never in a release.

**A missing pack is said, not worked round.** With the tinygrad backend chosen and no kernels,
`setup` and `prove` stop with a message that names `TINYSTARK_KERNEL_PACK` and the command that
writes a pack. They do not go on with the SIMD backend's code. A model set up without the
backend cannot be proved with it until it is set up with it.

**More `unsafe`, and state for the process.**

- The driver calls the kernel with nineteen pointers. The manifest is refused unless the kernel
  takes exactly the states out, the states in, sixteen message words and two parameters, each
  once, of the sizes for its number of rows; the slices' bounds are checked before every call.
- Hashes are written straight into the vector the proof library is handed, before its length is
  set. A hash is 32 bytes with no padding, and the code refuses to build on a machine that does
  not keep a word's low byte first.
- **The backend's kernels are the process's**: Stwo asks a backend for an operation by its type
  alone, so there is nothing of the caller's to carry a pack in. `TinygradBackend::use_kernels`
  gives them, and `ready` opens the environment's pack if none was given.

**The tests.** Rust: 13 of the hashing, one of how the backend comes by its kernels, one more of
the backend in a proof, and the FFT's 15, with the 472 from before. Python: 11 of the kernels,
one slow, and 6 of the backends, of which 3 need a prover built with the feature. Format, lint
with and without the feature, and the verifier-only build are clean.

**Not done, and where it goes.**

- **The machine's cache of kernels**, which the plan has for kernels that do not depend on the
  model. `setup` writes the three hashing kernels again each time, 3 seconds. It can wait until
  there are enough kernels for the time to matter.
- **Spreading a pair of hashes into columns is done in Rust**, not by a kernel. On the CPU it is
  a copy inside the cache. On a device it would be a kernel of its own, or a second layout of
  the same compression.
- **A pool of threads.** Stwo has one through `rayon`, which is already built into the prover
  but is not a dependency this crate names. Using it would make the small trees as fast as
  Stwo's. It is the owner's decision, as a dependency is.
- **Continuous integration still does not build the feature**, so none of the Rust tests of the
  kernels run there. The light Python tests do, and add about ten seconds.
- **Only x86-64 Linux with gcc was run.**

## Step 4, built: the FFT and the out-of-domain evaluation

On 2026-12-25. On the tinygrad backend a proof's columns are now interpolated, evaluated on
their larger domains and evaluated at a point outside them by kernels that tinygrad wrote, as
well as hashed. No change to what is proved, to a file a proof or a commitment is made of, or to
the verifier: the columns, the hashes and the proofs are the same bytes.

**This step ends with the owner's decision**: whether to build steps 5 to 7 before an
accelerator has been measured. What the plan asked to be looked at is first.

**Whole proofs are within a tenth of the SIMD backend's, one way or the other.** SmolLM2's three
segments under the draft parameters, 16 threads, seconds, two runs of each backend in turn:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| **One proof, SIMD** | **17.7, 17.7** | **8.9, 8.7** | **22.2, 22.6** |
| **One proof, the tinygrad backend** | **17.7, 17.7** | **9.3, 9.2** | **20.5, 20.7** |
| Merkle hashing, SIMD and then the kernels | 7.6, 4.3 | 2.4, 1.6 | 9.8, 4.7 |
| Evaluating columns on the larger domain | 2.9, 3.9 | 2.1, 2.5 | 2.0, 2.6 |
| Interpolating columns | 0.4, 0.9 | 0.3, 0.7 | 0.3, 0.5 |
| Evaluating columns out of domain | 4.5, 5.1 | 1.9, 2.2 | 5.5, 5.4 |

The plan's mark was a proof three times slower than SIMD. The slowest of the three is 1.05 times
slower, and the argmax's is 1.09 times faster.

- **The two FFTs are slower than SIMD's**: evaluating by 1.2 to 1.4 times, interpolating by 1.7
  to 2.4 times. Together they cost 0.8 to 1.6 seconds of a proof.
- **Hashing is faster by more than that**, as [step 3](#step-3-built-merkle-hashing) found: 0.8
  to 5.2 seconds of a proof.
- **The out-of-domain evaluation is level or a little slower**: 0.99 to 1.14 times the SIMD
  backend's.
- **This is one machine**, whose processor has AVX2 and not the AVX-512 the SIMD backend is
  written for. On AVX-512 the SIMD backend would be expected to be ahead on all three; that was
  not measured.

**The proofs are the SIMD backend's, byte for byte.**

| What was compared | Result |
| --- | --- |
| The 11 test models, with every kind of table: the commitment, a proof, and a proof of a second input | The same |
| The proof of work under the draft parameters, six models | The same |
| SmolLM2's three segments under the draft parameters. Proofs of 3.0, 2.1 and 1.0 MB | The same as the SIMD backend's, and as the proofs on disk from before the tinygrad backend was begun |
| Every Rust test of the prover with every proof made on the backend, optimized and with debug checks | 520 pass |
| The light Python suite with every proof made on the backend | 1,775 pass. The one that did not is the fault in this step's own tests described below, and passes with it mended |

**What there is now.**

| | |
| --- | --- |
| The programs | In `python/tinystark/kernels.py`: the proof library's two butterflies, a layer of the FFT in each direction, `scale`, which multiplies a column by one value, and `inner_product`, the sum of a column's values each times a weight in the extension field |
| The kernels | 212, the same for every model: 3 of the hash, 95 layers of the FFT in each direction for columns of 2^5 to 2^14, 10 of `scale`, and 9 of the inner product for 2^4 to 2^12 rows. 630 kB of C, written in 12 seconds and compiled by gcc in 4.5 |
| The FFT's driver | `prover/src/kernels/fft.rs`: `interpolate` and `evaluate` for a column of any size, and for many columns at once. It moves values to where a kernel reads them and hands pieces to threads. It does no arithmetic |
| The sum's driver | `prover/src/kernels/sum.rs`: a column a block at a time, each sum carried into the next |
| The backend | Eight of `TinygradBackend`'s 26 operations are done with kernels: the two of Merkle trees, `interpolate`, `interpolate_columns`, `evaluate`, `evaluate_into`, `evaluate_polynomials`, and the evaluation of a column at a point from its values. The other 18 are still the SIMD backend's |

**A column of any size, with kernels of at most 2^14 values.** Step 2 had a kernel for every
layer of every size, each a pass over the whole column: eight passes over memory for the top
layers of a column of 2^22. Now:

- The lowest 14 layers only combine values inside a block of 2^14, so each block is taken
  through all of them by the kernels of that size, inside a core's own cache.
- The layers above combine values far apart, and their twiddles do not depend on a value's low
  bits. Up to ten are done together: the rows they combine are gathered side by side into a
  buffer of 2^14 values, the same kernels are run on it, and the values are put back.
- So a column of 2^22 is read and written twice, and not 22 times; and no kernel depends on a
  model's sizes. `--log-sizes` and `--threads` are gone from `python -m tinystark kernels`: every
  pack is the same pack.

**Word for word, and not only value for value.** The SIMD backend holds values in `[0, P]`,
where `P` stands for zero, and hashes what it holds. A kernel that gave zero where that backend
has `P` would give another Merkle root. Reading its arithmetic settled where `P` can be:

- **A product is always below `P`.** A sum is `P` only where both values were `P`. A difference
  is `P` only for `P` less zero.
- **So interpolation always gives coefficients below `P`**, whatever was held, because it ends
  with a product. And evaluation from coefficients below `P` gives values below `P`. A
  commitment's columns, which are interpolated and then evaluated, never hold `P`.
- **The kernels are the same functions all the same.** Each butterfly returns `P` exactly where
  the SIMD backend's does, and the tests give them columns that hold `P`: evaluated directly,
  such coefficients come out with `P` in some places and zero in others, and the kernels agree
  in every word.
- **Coefficients are kept in the SIMD backend's order.** Above 2^16 terms that backend keeps a
  polynomial's coefficients with its vectors of 16 transposed. The driver writes and reads them
  that way, so a polynomial is the same bytes on both backends, and the operations still handed
  to the SIMD backend read it as their own.

**Each piece against the proof library's SIMD backend**, in `prover/tests/kernels_fft.rs`,
`kernels_sum.rs` and `backend_polys.rs`:

- **Both directions at every size from 2^5 to 2^19**, ten columns each: the largest element
  everywhere, zero, zero held as `P`, the two in turn, mostly zeros of both kinds, random. On one
  thread and on five.
- **Evaluation on a domain two and four times the polynomial's size**, which is how a
  commitment evaluates; a twiddle tree larger than the domain; a column of 2^25, which takes
  three passes.
- **Interpolation on part of a larger domain** with that part's share of the twiddles, which is
  how the proof library interpolates the composition polynomial.
- **Sixteen columns of twelve sizes as one batch**, on 1, 3, 16 and 64 threads.
- **The inner product from 16 rows to 2^16**: with every product and the sum as large as they
  get, with weights of one coordinate at a time, and with the proof library's own weights for a
  point, against its value from the coefficients too.
- **The backend's own operations** on columns of 2 values to 2^17, into buffers that hold other
  values and buffers from a pool, with the count of values the kernels took held exactly: a
  backend that handed a column to the SIMD backend's code would give the same words.

**The kernels alone: about three times slower than the SIMD backend's arithmetic, and near
level where memory is the limit.** Milliseconds, best of three; evaluation is on a domain four
times the polynomial's size, as a commitment's is:

| | tinygrad's kernels | Stwo, SIMD backend | |
| --- | ---: | ---: | --- |
| Interpolate one column of 2^22, one thread | 40.3 | 13.3 | 3.0 times slower |
| Evaluate one polynomial of 2^22, one thread | 175 | 60 | 2.9 |
| Interpolate 256 columns of 2^16, 16 threads | 13.6 | 4.9 | 2.8 |
| Evaluate 256 polynomials of 2^16, 16 threads | 55 | 34 | 1.6 |
| Interpolate 16 columns of 2^20, 16 threads | 27 | 15 | 1.8 |
| Evaluate 16 polynomials of 2^20, 16 threads | 89 | 71 | 1.2 |
| Interpolate 16 columns of 2^22, 16 threads | 100 | 80 | 1.2 |
| Evaluate 16 polynomials of 2^22, 16 threads | 377 | 327 | 1.2 |
| 256 columns of 2^16 at a point, 16 threads | 9.6 | 13.9 | 1.4 times faster |
| 64 columns of 2^20 at a point, 16 threads | 35.6 | 30.4 | 1.2 times slower |
| 32 columns of 2^22 at a point, 16 threads | 74 | 83 | 1.1 times faster |

All 46 rows are in `docs/measurements/tinygrad_backend.jsonl`.

- **On one thread it is the arithmetic that is compared**, and the kernels' is three times
  slower: 0.56 ns a butterfly in their best layers against the SIMD backend's 0.27 over all of
  them. gcc makes eight butterflies of two multiplies and the shuffles to put their halves back
  together; the SIMD backend's are written by hand.
- **On sixteen threads with many large columns it is memory**, which both now read and write
  about as often, and the kernels are 1.2 times slower. That is what a proof of a large model
  is, and why whole proofs are closer than the first row.
- **One column alone on all the threads is poor**: 5.3 ms against 1.0 for a polynomial of 2^18.
  The driver starts its threads for each pass. A proof asks for columns in batches, and for
  four single ones.

**Decision 4 was departed from, and the owner may want it back.** The decision was signed 64-bit
arithmetic, because the pinned tinygrad's simplifier is wrong about arithmetic that wraps. The
FFT's kernels are unsigned 32-bit with one product in 64 bits:

- **It is 1.9 times faster**: 0.57 ns a butterfly against 1.05. In signed 64-bit gcc builds each
  product from three multiplies, because it cannot see that the factors are 32-bit; from
  unsigned 32-bit factors it is one. And the sums and differences are eight to a vector, not
  four.
- **The fault is real and was met twice on the way.** A signed 32-bit form had
  `(low - P) + high < 0` rewritten as `low + high < P`, where the sum overflows. An unsigned
  form had `x + P - m >= P` cancelled to a comparison that is always true. Both gave wrong
  values, and both were seen at the first comparison with the proof library.
- **What is used gives the simplifier nothing to move**: no sum reaches 2^32, a comparison is of
  a sum with a constant or of two values, and a difference that would be negative is only ever
  the branch not taken. The C that comes out is the arithmetic as written.
- **It rests on the tests**, as the plan's arithmetic section said every kernel does. Going back
  is one function of the exporter, at about half the FFT's speed.

**Sixteen threads on one column were slower than one thread each on sixteen.** Two things found
by timing whole proofs, which the timings of single operations had not shown:

- **Neighbouring pieces went to different threads**, so all sixteen wrote the same pages of new
  memory at once. The argmax segment, whose large columns are 2^25 values, evaluated in 7.2
  seconds against the SIMD backend's 1.9. Each thread now takes a run of pieces that lie
  together, and as many columns are done at once as there are threads, with the threads left
  over shared inside each: 2.6 seconds.
- **New columns were filled with zeros first, on one thread.** Interpolation was four times
  slower than SIMD, and is now about twice. The columns are left unwritten, as the SIMD backend
  leaves its own, for the threads that fill them to touch first.

**Found on the way.**

- **The weights of an out-of-domain point are still the SIMD backend's.** They are made once for
  each size and point, 16 times in a middle segment's proof, and one for 2^22 rows took 0.2
  seconds. They are part of the out-of-domain time above, and are not a kernel yet.
- **The out-of-domain evaluation is not gathered into batches.** The proof library asks for it a
  column at a time, from a loop of its own that already runs on every thread. On the CPU a
  launch is a function call and nothing is lost. On a device it would be thousands of launches,
  and gathering them means a change above the backend: it belongs with a device's loader.
- **Columns of fewer than 2^5 values are left to the SIMD backend**, which does not use its own
  FFT for them either.
- **The four smallest layers are the slowest**: 0.7 to 1.7 ns a butterfly against 0.56 for the
  others, because gcc does not vectorize a loop whose pairs are one to eight values apart as
  well. They are four of a block's fourteen layers and over two fifths of its time.
- **Two tests that each gave the backend a pack could take one another's away.** The backend's
  kernels are the process's. Two of this step's tests each found it without any and each gave it
  the pack, and the second replaced the first's in the middle of its work, so the first read
  counts from a pack that was no longer computing. It showed as one failure in a run of the
  Python suite and in the first alteration run. The tests now give the pack once, and where the
  backend takes a pack only if it has none, it now looks and takes in one step.
- **A layer's kernel gives the same values when it is written over its own input.** That is
  what decision 8 wanted of tinygrad's `custom_kernel`, to save a buffer on a device. tinygrad's
  C tells the compiler that a kernel's buffers do not overlap, so it is not relied on here.
- **The inner product needed one reduction fewer than was written.** Thinking through what each
  alteration should break showed the second fold could not change a result. It is removed. So
  is a branch of the driver that could not be reached.

**The pack's format is now `tinystark-kernels/3`.** A kernel is called once to do the whole of
its work, so a record no longer says how many times it is launched. A layer's twiddles are
unsigned and doubled, as the SIMD backend's tree holds them, and layer 0 is given layer 1's and
makes its own. Packs of format 2 are refused with a message that says to write the kernels
again. Neither format was in a release.

**More `unsafe`.**

- The FFT's driver hands kernels pointers into columns and into its own buffers, and its threads
  write through one pointer to places that are each one thread's. Every size is checked before
  a kernel is launched, and the tests fill what is to be written with other values first.
- The backend makes columns of unwritten memory for the kernels to fill, as the SIMD backend
  does for its own FFT.
- A column of the extension field is read as four vectors of 16 words for each 16 rows. The
  size is checked when the prover is built, and the order of the coordinates by the tests.

**A hundred and twelve things made wrong, one at a time, in copies.** Forty in the programs as
tinygrad is given them, with the pack written again each time as a user's would be; 45 in the
FFT's driver; 10 in the inner product's; 2 in the reading of a pack; 15 in the backend. A
hundred and four were caught at once. **Eight were not**:

- **A kernel could be given one buffer to read and to write.** With the driver's two working
  buffers made one, every value came out the same: a layer happens to be right when it is
  written over its own input. It breaks the promise the C makes to the compiler that a kernel's
  buffers do not overlap, as a like thing did at step 3. The driver now checks it at every
  launch, and the alteration is caught.
- **Kernels given second could replace the first's**: the fault in the tests' own setup
  described above, which the alteration run met before it had altered anything. An alteration
  was added for it, and is caught.
- **One only made the work slower.** With one thread fewer started for a batch, every column is
  still done. It guards no result.
- **One stopped the tests by corrupting memory**, and not by failing one. With the check that
  there are as many places for coefficients as values removed, the driver wrote past a buffer
  in the very test of what it refuses. The check is all that stands between a wrong call and
  that.
- **Four had not been applied as written**, one of which did not compile. As written again, all
  four are caught.

The seven that needed it were run again after the changes; the hundred and twelve were not all
run a second time. One alteration wrote no pack at all: tinygrad itself refused a butterfly that
did not read its twiddle.

**The tests.** Rust, with the feature: 12 of the FFT and 2 of its driver's own reckoning of places,
4 of the inner product, 2 of the backend's operations, 6 of opening a pack, 13 of the hashing,
2 of how the backend comes by its kernels, and 7 of the backend in a proof, with the 467 and 5
from before. Python: 24 light ones of the
kernels and 2 slow, and 10 of the backends, of which 7 need a prover built with the feature.
Format, lint with and without the feature, and the verifier-only build are clean.

**Not done, and where it goes.**

- **The machine's cache of kernels.** `setup` with the backend now has tinygrad write all 212
  kernels, 12 seconds, and the prover compile them, 4.5 more, for every model. The plan has a
  cache for kernels that do not depend on the model, which is now all of them. It is the next
  thing a user would notice.
- **The weights, and the four smallest layers**, as above.
- **A pool of threads.** As at step 3: the drivers start threads for each call.
- **Continuous integration still does not build the feature**, so none of the Rust tests of the
  kernels run there. The light Python tests do: they hold the pack in the repository to what
  tinygrad writes, and run each program on tinygrad's own device.
- **Only x86-64 Linux with gcc was run.**

**What is left of the plan, for the decision.** FRI's quotients (step 5) were 0.2 to 0.6
seconds of these proofs; its folds were not timed apart. The constraints (step 6) were 1.1 to
3.2 seconds, the largest part still on the SIMD backend's code, and the one whose kernels depend
on a model. The lookup columns (step 7) are part of the 3 to 8.5 seconds a proof spends on its
interaction trace, in this crate's own code.

## Step 5, built: FRI's quotients and folds

On 2026-12-25, on the owner's word to finish the plan before a machine with a larger card is
rented. On the tinygrad backend FRI's quotients are now made, and its layers folded, by kernels
that tinygrad wrote. No change to what is proved, to a file a proof or a commitment is made of,
or to the verifier: the proofs are the same bytes.

**Whole proofs are where they were.** SmolLM2's three segments under the draft parameters, 16
threads, seconds, two runs of each backend in turn:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| **One proof, SIMD** | **17.7, 17.7** | **8.9, 9.0** | **21.5, 20.3** |
| **One proof, the tinygrad backend** | **17.5, 17.3** | **9.2, 9.7** | **18.4, 18.5** |
| FRI's quotients, SIMD and then the kernels | 0.6, 0.6 | 0.2, 0.2 | 0.6, 0.6 |
| FRI's commitment to its layers: the folds and their hashing | 1.0, 0.5 | 0.1, 0.1 | 1.9, 0.9 |

These four operations were never much of a proof. The quotients are 0.2 to 0.6 seconds of one,
and take the same by the kernels. The folds are inside the 0.1 to 1.9 seconds FRI takes to
commit to its layers, most of which is hashing: that is half what it was on the SIMD backend,
by step 3's hashing and by the fold of the circle. The step is for a device, where every
operation left on the CPU brings its columns back across.

**The proofs are the SIMD backend's, byte for byte.**

| What was compared | Result |
| --- | --- |
| The 11 test models, with every kind of table: the commitment, a proof, and a proof of a second input | The same |
| The proof of work under the draft parameters, six models | The same |
| SmolLM2's three segments under the draft parameters. Proofs of 3.0, 2.1 and 1.0 MB | The same as the SIMD backend's, and as the proofs on disk from before the tinygrad backend was begun |
| Every Rust test of the prover with every proof made on the backend, optimized and with debug checks | 526 pass |
| The light Python suite with every proof made on the backend | 1,789 pass |

**What there is now.**

| | |
| --- | --- |
| The programs | In `python/tinystark/kernels.py`: the extension field's product, `fold_line`, `fold_circle_into_line`, `accumulate_numerators` and `combine_quotients`, with the inverse of a value of the base field as 30 squarings and 7 products |
| The kernels | 230, the same for every model: step 4's 212, and 18 for FRI. Each of the new ones is for 2^4, 2^8 and 2^12 rows: a fold of a line, a fold of a circle, a quotient, and a sum of numerators for 16 columns, for 4 and for 1. 770 kB of C, written in 16 seconds and compiled by gcc in 6 |
| The driver | `prover/src/kernels/secure.rs`: a column of the extension field a block of rows at a time, with a run of blocks to each thread. It copies what a kernel wrote to the four columns of the result, and lifts numerators that are shorter than the quotient. It does no arithmetic |
| The backend | Twelve of `TinygradBackend`'s 26 operations are done with kernels: step 4's eight, and `accumulate_numerators`, `compute_quotients_and_combine`, `fold_line` and `fold_circle_into_line` |

**One right answer, so the order of the arithmetic is free.** Step 4's kernels had to give `P`
exactly where the SIMD backend holds a zero as `P`. Read again for these four operations, that
backend's results are always below `P`: each ends in a sum or a difference of products, a
product is never `P`, and a sum is `P` only of two that are. So a kernel need only be right
modulo `P` and write values below it. The arithmetic is done with sums in 64 bits:

- a product is folded once, to a value below 2^32;
- a term to take away is added as `2P` less it;
- a sum is folded and brought below `P` once, at the end.

The simplifier's fault was not met: the only comparisons are of a folded sum with `P`.

**The four operations.**

- **A fold** is the inverse butterfly on each coordinate of a pair, and then the challenge times
  the second half added to the first: 20 products for a pair. A circle's fold is given half as
  many twiddles and makes each pair's from them as the FFT's layer 0 does. A line folded more
  than once is folded once at a time, each time with the square of the challenge before, which
  the tests hold to the proof library's folding of two and three steps at once.
- **The numerators** of a sample point are its columns each times a value of the extension
  field, less another. The second is the same at every row, so the sum starts from all of them
  at once, and the kernel adds columns 16 at a time, then 4, then 1.
- **The quotient** is, for each sample point, the point's numerators over its denominator. The
  kernel makes the denominator from the row's point of the domain and inverts it at every row,
  by a power, where the SIMD backend inverts a column of them together. Then each coordinate is
  interpolated on the first coset and evaluated on the whole domain, by step 4's kernels.
- **What is still the proof library's own code**: the coefficients of each sample's line, which
  are a few values for each column; and the points of the first coset, which the SIMD backend's
  own iterator makes. On a device the second would be a kernel, or sent once.

**The kernels alone**, in `prover/tests/backend_fri.rs`, milliseconds, the kernels and then the
SIMD backend, best of three:

| | 16 threads | One thread |
| --- | ---: | ---: |
| A line of 2^22 folded once | 6.4, 5.7 | 22.4, 14.1 |
| A circle of 2^22 folded into its line | 6.3, 13.5 | 36.2, 13.8 |
| A circle of 2^16 folded into its line | 0.66, 0.16 | 0.53, 0.15 |
| Numerators of 64 columns of 2^20, a first coset of 2^18 | 3.6, 3.6 | 13.8, 17.4 |
| Numerators of 256 columns of 2^18 | 4.0, 4.1 | 13.6, 17.1 |
| A quotient on 2^22 from four sample points | 45.0, 41.6 | 332, 124 |
| A quotient on 2^18 | 5.7, 3.8 | 19.4, 5.1 |

- **On 16 threads the large ones are level with the SIMD backend's.** Its fold of a circle runs
  on one thread, so the kernels' is twice as fast there.
- **On one thread the quotient is 2.7 to 3.8 times slower**, for the inverse at every row and
  for step 4's FFT. The fold of a circle is 2.6 times slower: its kernel chooses each pair's
  twiddle by a comparison inside its loop, which the compiler does not make into vectors.
- **Small columns pay for their threads.** A fold into 2^15 rows starts two threads for a third
  of a millisecond of work.

**The pack's format is now `tinystark-kernels/4`**, for the new operations. A record is as
before. A sum of numerators is for a number of columns, which is how many buffers it takes. These
kernels take their buffers in an order tinygrad chooses, as the compression does, and the prover
hands them over by role.

**More `unsafe`.** A kernel of these is called through one of four function types, chosen by how
many buffers its manifest said it reads, which is checked when the pack is opened. The columns a
kernel fills are made without being written first, as step 4's are: the driver's tests give it
columns full of another value and find none left.

**A hundred and nineteen things made wrong, one at a time, in copies.** Fifty-eight in the
exporter's programs, with the pack written again by the altered exporter as a user's would be;
thirty-seven in the driver; twenty-four in the backend. All were caught, and none was left
standing:

- **115 by a test.** 101 first failed the test that holds the four operations to the SIMD
  backend's; 14 were of what a pack or a call is refused for, and failed the tests of those.
- **Four wrote no pack**: a program that no longer read one of its buffers, which the exporter
  refuses.
- **Before the run, the tests were made to reach more**, from thinking through what each
  alteration would need: values held as `P` side by side, so that a folded pair is both `P`;
  a quotient kernel whose output is of another size; and a sum of numerators for a number of
  columns the prover has no kernel for.
- **Cargo stops at the first test binary that fails**, so the count says which test failed
  first and not every test that would have.

**The tests.** Rust, with the feature: one in `tests/backend_fri.rs` that holds each of the four
operations to the SIMD backend's, word for word, over sizes from 2^2 to 2^17 with exact counts of
what the kernels did, and its timing; 4 of the driver in `tests/kernels_secure.rs`; 8 more
packs that are refused, and 4 that the backend refuses for what they lack; and one in the
crate that a proof's quotients and folds are the kernels'. Python: the four programs against
Python's own integers, 6 tests; the pack's 18 new kernels against the exporter; and each of the
four made wrong in a pack, with which no proof is accepted.

**Not done, and where it goes.**

- **The rest of `AccumulationOps` and `FriOps`.** `decompose` is never called when we prove.
  Adding two columns, the powers of a challenge and lifting a column into a sum are asked for
  some ten times in a proof and are not named by a step of this plan. They are still the SIMD
  backend's.
- **The points of the first coset** are the SIMD backend's, as above.
- **A thread pool.** Threads are started for each call, as in steps 3 and 4.
- **Setting a model up with the backend** now takes tinygrad 16 seconds and gcc 6. The cache of
  kernels on the machine is still not built.
- **Only x86-64 Linux with gcc was run.**

## Step 6, built: the constraints

On 2026-12-25. On the tinygrad backend a table's constraints are now evaluated by kernels that
tinygrad writes from the constraints' own symbols. No change to what is proved, to a file a
proof or a commitment is made of, or to the verifier: the proofs are the same bytes.

**Whole proofs, with every table's constraints on kernels.** SmolLM2's three segments under the
draft parameters, 16 threads, seconds, two runs of each backend in turn:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| **One proof, SIMD** | **18.3, 17.7** | **8.9, 8.9** | **20.4, 20.9** |
| **One proof, the tinygrad backend** | **16.7, 16.8** | **9.1, 9.2** | **18.6, 18.0** |
| The composition polynomial, SIMD and then the kernels | 3.9, 2.3 | 1.9, 1.2 | 2.7, 1.9 |

The composition polynomial is the constraints of every table and the interpolation of their
sum. The constraints' kernels take two thirds of the SIMD backend's time or less on this
machine: 101, 58 and 4 tables, 461, 307 and 203 million rows of constraints, none left to the
SIMD backend.

**The proofs are the SIMD backend's, byte for byte.**

| What was compared | Result |
| --- | --- |
| The 11 test models, with every kind of table: the commitment, a proof, and a proof of a second input, with all 112 tables' constraints on kernels | The same |
| SmolLM2's three segments under the draft parameters, with all 163 tables' constraints on kernels | The same as the SIMD backend's, and as the proofs on disk from before the tinygrad backend was begun |
| Every Rust test of the prover with every proof made on the backend, optimized and with debug checks | 536 pass |
| The light Python suite with every proof made on the backend | 1,812 pass |

**How a constraint becomes a kernel.**

1. **The prover records it.** The constraint framework evaluates a table's constraints by
   running the table's own code on a type that stands for a row. `prover/src/symbols.rs` runs
   the same code on a type that remembers what was done to it. Each constraint comes out as a
   list of operations on three kinds of leaf: a value of one of the table's columns, at the row
   or at a row before or after it; a constant; and a literal zero or one.
2. **The constants' values are left out.** What is left is the constraint's *structure*, named
   by a hash of its text. The lookup challenges, the matmul challenge, a table's claimed sum
   and a model's own shifts and scales are all constants, so a structure does not depend on a
   proof, and tables with different constants share one.
3. **`tinystark-prover symbols <model dir>` prints a model's structures**, in a file of the
   format `tinystark-constraints/1`.
4. **tinygrad writes a kernel for each**, from `constraint` in `python/tinystark/kernels.py`,
   which works through the list. `st.setup` with `backend="tinygrad"` asks the prover for the
   model's structures and writes them into the model's pack;
   `python -m tinystark kernels <dir> --constraints <file>` does the same by hand.
5. **When a proof is made**, the backend records each table again, now with the proof's
   challenges and sums, finds the kernel of each constraint's structure, and reads the
   constants' values off as the kernel's parameters.

**One kernel for a constraint, and not for a table.** The plan had one kernel for each table
kind and size. Two things changed, and the owner may want to know both:

- **A kernel is for any size.** It does 32 rows in a call, which is what the SIMD backend
  evaluates constraints on at a time, and the driver gathers those rows' values into one buffer
  for it. So nothing about a kernel depends on how tall a table is.
- **A kernel is for one constraint.** Written a table at a time, the 11 test models' 25 kinds
  of table were 2.6 MB of C that gcc took 78 seconds over: a table's constraints together are
  one very large function. A constraint at a time, their 457 constraints are 64 kernels, 1.1 MB
  and 12 seconds, because most constraints are of a few shapes that many tables share.
  SmolLM2's ten segments have 110 between them.

**What there is now.**

| | |
| --- | --- |
| The recorder | `prover/src/symbols.rs`: the row type, its arithmetic, and the lookup argument's own constraints, which are made by code that is private to the framework and is written again here |
| The program | `constraint` in `python/tinystark/kernels.py`: a structure's operations in the base field and the extension field, and then the constraint times the row's coefficient added to the accumulator |
| The kernels | A model's own. The repository's pack has the 64 of the prover's test models and 19 of a table of every operation, with step 5's 230: 313 kernels, 2.2 MB of C. SmolLM2's pack has 110 and is 3.4 MB |
| The driver | `prover/src/kernels/constraints.rs`: a table's rows 32 at a time, each constraint's values gathered from the table's columns, a neighbouring row found as the proof library finds it, and the accumulator's block carried from one kernel to the next. It does no arithmetic |
| The backend | Around the kernels, the framework's own code for its SIMD backend, which is private there: which columns a table reads and on which domain, the inverse of its vanishing polynomial on each coset, and the accumulator's column and powers |

**Found on the way.**

- **The framework keeps a table's claimed sum to itself.** A backend that evaluates the
  constraints by its own means has to be told it, so the prover now hands a backend each
  component with its sum beside it. For the SIMD backend that is the component as before.
- **A literal zero or one must not become a column.** Written as a constant tensor it made
  tinygrad cut a constraint into several kernels, one to fill each constant. The program keeps
  a literal as a number and works it out before tinygrad sees it.
- **The coefficient is a value, and not a parameter.** A constraint is multiplied by a power of
  the proof's random coefficient and by the inverse of the table's vanishing polynomial, which
  is one value on each coset of the table's domain. Given for each row, a block of 32 rows may
  span cosets, and a table of 16 rows is evaluated by kernels like any other.
- **One right answer again.** What the SIMD backend adds to its accumulator is a product, so
  it is below `P`, and a kernel need only be right modulo `P`.
- **A pack without a model's constraints still proves.** The backend takes a table's kernels
  only if the pack has one for every constraint of the table, of the structure recorded for
  the proof. Otherwise the table is left to the SIMD backend, and counted. This is the one
  place the backend goes on without its kernels: a pack is written for a model, and the
  hashing, the FFT and FRI are every model's.

**What setting a model up costs now.** tinygrad writes a constraint's kernel in some six tenths
of a second, and gcc compiles it in about as long. For SmolLM2's 110 that is 85 seconds of
writing and 63 of compiling for the whole pack, against step 5's 16 and 6, once for the model.
The cache of kernels on the machine, which would make it once for a structure, is still not
built.

**A fault of my own, found by the alteration run.** A negated value that was then added to
another came out wrong: the program made the negative as `P - x`, the sum was compared with
`P`, and the pinned tinygrad's simplifier moved `P` across the comparison, which is the fault
step 4 wrote down. No table of the test models or of SmolLM2 negates and then adds, so every
proof was right and every test passed. It was found because alterations of the program's
negation changed no kernel of the pack: nothing reached that code. A table that uses every
operation was written for the tests, and its first kernel disagreed with the proof library's
arithmetic. The program now never makes a negative: it keeps what it is the negative of, a sum
with it is a difference, and what is left is taken away in the 64-bit sums, where nothing is
compared.

**A hundred and four things made wrong, one at a time, in copies.** Forty in the recorder,
thirty-five in the program, eighteen in the driver, eleven in the backend and the prover.

- **The first run, of 94: 88 caught.** Forty failed the recorder's own test against the
  framework, with no kernel between; 32 the test of each kernel against the proof library's
  arithmetic; 9 a whole proof, which the verifier refused or which was not the SIMD backend's;
  3 a pack that should have been refused; and 4 wrote no pack.
- **Four of the program's changed no kernel.** They were of operations no test model's
  constraints have: a negation, a literal one of the extension field, and a literal taken from
  a value or a value from it. The table of every operation has them, and its 19 structures are
  now among the pack's.
- **Two of the backend's left every proof the same.** Every table of the test models is
  evaluated on two cosets of its own domain, where the order of the cosets' inverses cannot
  show, and none in the mode where a table's columns are first evaluated on a larger domain.
  A test now holds the backend to the SIMD backend's accumulation on four cosets, on the first
  coset of a domain two and four times as large, and in that mode.
- **Run again on the mended code**, with ten more alterations of how negatives are kept: 46, of
  which 44 were caught and two reached no kernel, where two negatives meet. The table was given
  that too, and both are caught.
- **Before all of it, the first alteration tried was not caught**: a negation recorded as
  nothing, which no table uses. That is what the recorder's test against the framework was
  written for.

**The tests.** Rust, with the feature: the recorder against the framework's own evaluation at a
point, for every table of the test models and for a table of every operation; every kernel of
the repository's pack against its structure worked through with the proof library's field
types, on tables of five shapes, with neighbouring rows and with zeros held as `P`; the
driver's refusals and its threads; the backend's accumulation against the SIMD backend's in
every mode; seven more packs that are refused; and in the crate, that every table of the test
models is evaluated by kernels and none left, that a structure is the same whatever the
challenges and sums, and that the repository's file of structures is what those constraints
are. Python: the program against Python's own integers for a structure with each operation;
the pack's 83 constraint kernels against the exporter; a constraint's kernel made wrong in a
pack, with which no proof is accepted; and a pack without a model's constraints, which gives
the same proof.

**Not done, and where it goes.**

- **Neighbouring rows are gathered by the driver**, a row at a time, by the proof library's own
  index. On a device that is a kernel of its own or an index sent with the table.
- **A table is recorded again at every proof**, to read its constants off. That is
  milliseconds for a model.
- **The cache of kernels on the machine**, as above.
- **Only x86-64 Linux with gcc was run.**

## Step 7, built: the lookup columns

On 2026-12-25. On the tinygrad backend a table's lookup columns, the running sums of fractions
that the lookup argument commits to, are now made by kernels that tinygrad wrote. This is the
last step of the plan that the CPU needs. No change to what is proved, to a file a proof or a
commitment is made of, or to the verifier: the proofs are the same bytes.

**Whole proofs, with every step's kernels.** SmolLM2's three segments under the draft
parameters, 16 threads, seconds, two runs of each backend in turn:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| **One proof, SIMD** | **17.8, 17.8** | **8.8, 8.8** | **20.3, 20.5** |
| **One proof, the tinygrad backend** | **17.1, 17.0** | **9.4, 8.9** | **19.1, 18.8** |
| The lookup columns and their commitment, SIMD and then the kernels | 5.0, 6.3 | 3.2, 3.9 | 6.4, 6.8 |

- **This step made the backend slower**, by 0.4 to 1.3 seconds of a proof. The SIMD backend
  inverts a column of denominators together, with three products for each and one inverse for
  the column. A kernel has no row before another, and inverts each row's by a power: 37
  products. That is the price of an operation a device can do every row of at once.
- **A whole proof is still within a twentieth of the SIMD backend's**, ahead on two of the
  three and behind on the third.

**The proofs are the SIMD backend's, byte for byte.**

| What was compared | Result |
| --- | --- |
| The 11 test models, with every kind of table: the commitment, a proof, and a proof of a second input | The same |
| SmolLM2's three segments under the draft parameters | The same as the SIMD backend's, and as the proofs on disk from before the tinygrad backend was begun |
| Every Rust test of the prover with every proof made on the backend, optimized and with debug checks | 541 pass |
| The light Python suite with every proof made on the backend | 1,821 pass |

**What a lookup column is, and the three kernels.** A table declares entries: a multiplicity
and up to six values each. An entry's fraction at a row is its multiplicity over its values
combined with the proof's lookup elements. The prover batches entries two to a column. A column
is, at each row, its entries' fractions plus the column before. The last column is then summed
over all rows, which is the table's claimed sum, and made its own running sum down the rows,
each row less the claimed sum over the number of rows.

- **`lookup_fractions`**: a column, from one entry or two and the column before. Two fractions
  are added over the product of their denominators, and the denominator is inverted in the
  extension field by going down to the base field twice, a conjugate over a norm each time.
- **`sum_rows`**: a column summed over its rows, a block carried into the next.
- **`prefix_sum`**: a block of 32 rows' running sum, from what the block before ended on. A
  row's sum is of every row before it in the block, so the block is small.

They are 11 kernels, the same for every model: a pack without a model's constraints has 241.

**The driver**, `prover/src/kernels/lookup.rs`, moves an entry's values to where a kernel reads
them: a column's block, a constant repeated, a zero for a value the entry does not have, and a
sign for a multiplicity that is negated. For the running sum it finds each row of the table's
own order in a column that is stored in bit-reversed order.

**A running sum on many threads.** A sum down the rows is one row after another, and the first
version did a column of 2^22 rows on one thread: the argmax segment's proof was 1.5 seconds
slower for it. Now a long column is cut into up to 16 stretches. Each is summed from nothing,
only to learn what it ends on; the ends are summed in turn by the same kernel, which is what
each stretch begins from; and each is summed again from there and written. Twice the work, on
all the threads.

**The prover asks the backend.** The lookup columns were made by this crate's own code with the
SIMD backend's types, which was the largest tie to that backend. That code is now what
`ProverBackend::lookup_columns` does unless a backend says otherwise, and the tinygrad backend
says otherwise. The entries' types became public for it.

**Seventy-one things made wrong, one at a time, in copies.** Thirty-five in the exporter's
programs, with the pack written again by the altered exporter; twenty-seven in the driver; nine
in the backend. All were caught at once: 60 first failed the test that holds the backend's
lookup columns to the SIMD backend's, 8 the tests of what a pack or a call is refused for, and
3 wrote no pack, a program that no longer read one of its buffers.

**The tests.** Rust, with the feature: the backend's lookup columns against the SIMD backend's,
word for word with the same claimed sum, for tables of 2^4 to 2^17 rows with one to seven
entries, constants among their values and each kind of multiplicity, with exact counts of what
the kernels did; 3 of the driver, the running sum on 1 to 64 threads among them; 4 more packs
that are refused and 3 that the backend refuses for what they lack; and in the crate, that a
proof's lookup columns are the kernels'. Python: the three programs against Python's own
integers, the inverse in the extension field among them; the pack's 11 new kernels against the
exporter; and each of the three made wrong in a pack, with which no proof is accepted.

**Not done, and where it goes.**

- **The entries are still gathered by the prover's own code**, from columns it builds as plain
  vectors, as the main trace is. Nothing of that is field arithmetic.
- **Inverting a column's denominators together** is what makes the SIMD backend faster here.
  It is a chain of products down the rows, which is the one shape a kernel does badly.
- **Only x86-64 Linux with gcc was run.**

## The plan's CPU steps, finished

On 2026-12-25 steps 1 to 7 are built. On the tinygrad backend a proof's heavy arithmetic is
done by kernels that tinygrad writes, and every proof is byte for byte the SIMD backend's.

| What a proof does | Whose code on the tinygrad backend |
| --- | --- |
| Merkle trees: leaves and layers | Kernels, since step 3 |
| Interpolating and evaluating columns | Kernels, since step 4 |
| Evaluating a column at a point outside its domain | Kernels, since step 4; the point's weights are the SIMD backend's |
| FRI's quotients and folds | Kernels, since step 5; the first coset's points are the SIMD backend's |
| A table's constraints | Kernels written for the model, since step 6 |
| The lookup columns | Kernels, since step 7 |
| The proof of work | The SIMD backend's search, as the plan had it: another search gives another proof |
| Adding columns, powers of a challenge, lifting a column into a sum | The SIMD backend's: named by no step |
| Bit reversal, twiddles, splitting and extending a polynomial | The SIMD backend's: moving values, and tables made once |

**What is left for a machine with a card** is the plan's steps 8 and 9, as
[the reading](#a-reading-on-this-machines-card) left them: a loader for the device's kernels,
and columns that live on the device. The reading's finding stands: with columns in host memory
a device gains little, so step 9 is where the gain is. Three things this stage found that a
device's kernels will need:

- **Kernels over whole columns.** The CPU's are for blocks that fit a core's cache, which is
  what makes a pack the same for every model. A device wants a launch for a column.
- **Gathers as kernels.** The drivers move values on the CPU: a neighbouring row for a
  constraint, a short column lifted to a longer one, a row's place in bit-reversed order.
- **The sums written in two stages**, as the reading found for the inner product.

## A reading on this machine's card

Taken on 2026-12-25, on the owner's word after step 4, before deciding on steps 5 to 7. It is
outside the approved steps and **adds nothing to the prover**: no CUDA loader was written. A
probe in Python, kept outside the repository, has tinygrad write `tinystark.kernels`' own
programs for CUDA in place of C, has NVRTC compile them, and loads and launches them through
the driver, as a loader in the prover would. Columns start and end in host memory.

**In one line.** The card does this arithmetic 4 to 30 times faster than this machine's 16
threads, and moving a column to the card and back takes about as long as the CPU takes to do
the work. With columns in host memory a device gains little here; the gain is in columns that
stay on the card, which this card is too small for.

### What was run

- **The card:** an RTX 3080 with 10 GB, driver 580.196.07, through tinygrad 0.14.0's CUDA
  device and NVRTC 12.4.
- **The same programs.** The FFT's layers, `scale` and the compression are the pack's programs
  unchanged, at a column's whole size: on the card a layer of 2^24 values is one launch, where
  the CPU's driver takes 2^14 at a time.
- **Two things were written for the card**, in the probe: a compression that reads its message
  from the layer of hashes below, for a tree's upper layers; and the inner product as two
  launches, a sum for each block of 2^12 rows and then the blocks' sums added, because tinygrad
  makes two kernels of the pack's program on the card for a column of 2^16 rows.
- **Held to the CPU's kernels.** At the pack's sizes the card's 29 FFT kernels of 2^14 values,
  its compression of 2^10 rows and its inner product of 2^12 rows give the pack's C kernels'
  results bit for bit, values of `P` among them; those are the kernels the prover's tests hold
  to the proof library. At larger sizes one column of each shape is held to the same arithmetic
  in numpy, and the hashes to Python's own BLAKE2s.
- **Not real twiddles.** Twiddles and weights are random values of the right form. A layer's
  time does not depend on them.

### Transfers

| | From ordinary memory | From memory the driver has pinned |
| --- | ---: | ---: |
| To the card | 9.3 GB a second | 12.1 |
| From the card | 9.0 | 12.4 |

Pinning memory a program already holds took 29 ms for a gigabyte, and then it copies at the
pinned rate. For scale: the CPU's kernels hash 64 columns of 2^20 values, 256 MB, into a tree
in 28 ms, which is 9 GB a second.

### Each operation

Milliseconds. The CPU columns are step 4's and step 3's, on 16 threads. "On the card" is with
the columns already there; "with transfers" is from ordinary host memory and back to it.

| | SIMD | The CPU's kernels | On the card | With transfers |
| --- | ---: | ---: | ---: | ---: |
| Interpolate 256 columns of 2^16 | 4.9 | 13.6 | 3.5 | 18.0 |
| Interpolate 16 of 2^20 | 14.9 | 27.4 | 4.3 | 18.5 |
| Interpolate 16 of 2^22 | 80.0 | 99.6 | 18.9 | 73.3 |
| Evaluate 256 of 2^16 on 2^18 | 33.6 | 55.1 | 13.4 | 48.3 |
| Evaluate 16 of 2^20 on 2^22 | 71.4 | 88.6 | 17.1 | 51.4 |
| Evaluate 16 of 2^22 on 2^24 | 327 | 377 | 76.1 | 213 |
| A tree over 64 columns of 2^18 | 11.7 | 6.7 | 0.3 | 9.0 |
| A tree over 300 of 2^16 | 9.0 | 6.0 | 0.5 | 9.0 |
| A tree over 16 of 2^20 | 30.5 | 13.6 | 0.4 | 14.4 |
| A tree over 64 of 2^20 | 54.9 | 28.0 | 1.0 | 35.9 |
| Inner product, 256 columns of 2^16 | 13.9 | 9.6 | 1.0 | 7.7 |
| Inner product, 64 of 2^20 | 30.4 | 35.6 | 1.2 | 27.9 |
| Inner product, 32 of 2^22 | 82.6 | 73.9 | 1.7 | 55.0 |

- **The FFT on the card is 1.4 to 4.3 times the SIMD backend's speed**, most on the largest
  columns: the proof of concept's 3.7 again. A layer of 2^24 values takes 0.2 ms, which is the
  card's memory being read and written once.
- **Hashing on the card is 13 to 32 times the CPU's kernels'**: 3 to 5 thousand million
  compressions a second, against 0.2 thousand million. The time of a tree is then the time to
  send its columns.
- **With transfers, nothing is far from the CPU.** The trees are no faster than the CPU's
  kernels, interpolation is slower for all but the largest columns, and evaluation is 0.7 to
  1.5 times the SIMD backend's speed. Pinned memory makes each about a fifth faster.
- **The CPU's trees** are the leaves and the first layer as measured, with the layers below
  taken as the first again; the card's stop at the layer of 2^10 hashes.
- **Many small columns want one launch.** A launch costs 6 to 8 microseconds from Python. A
  launch for each column and layer made 256 columns of 2^16 take 37 ms on the card; the same
  program over all 256 at once, with the twiddles repeated, takes the 3.5 above.

### A commitment in one trip

What the proof library does to commit to columns, with the values sent once: interpolate,
evaluate on four times the domain, hash into a tree; then the coefficients, the evaluations and
the tree come back. Milliseconds.

| Columns | Sent, returned | On the card | With transfers | From pinned memory |
| --- | ---: | ---: | ---: | ---: |
| 256 of 2^16 | 64 MB, 336 MB | 17.8 | 60.7 | 49.8 |
| 64 of 2^18 | 64 MB, 384 MB | 19.8 | 68.2 | 55.9 |
| 16 of 2^20 | 64 MB, 576 MB | 23.0 | 91.9 | 73.7 |
| 64 of 2^20 | 256 MB, 1.5 GB | 90.4 | 282 | 234 |
| 16 of 2^22 | 256 MB, 2.3 GB | 100 | 372 | 304 |

For 64 columns of 2^18, every part was measured on the CPU at the same sizes: 115 ms on the
SIMD backend, 112 by the CPU's kernels, 88 taking the faster of the two for each part. One trip
is **1.3 to 1.7 times that from ordinary memory, 1.6 to 2.1 from pinned, and 4.5 to 5.8 with
nothing sent or returned.** Seven tenths of the trip is the transfers.

### What it says of a whole proof

These are sums from the figures above, not measurements.

- **The three operations are 38 to 52% of a proof on this backend**: hashing, evaluating and
  interpolating were 4.8 of 9.3 seconds for the middle segment, 9.1 of 17.7 for the first and
  7.8 of 20.6 for the argmax.
- **A CUDA loader that does an operation at a time**, with host columns as the design has them,
  would leave a proof about where it is.
- **One trip for each commitment** would make those parts 1.6 to 2 times faster: a proof about
  1.2 to 1.35 times faster. It needs the backend to keep a column on the card between the proof
  library's calls.
- **If those three cost nothing at all**, a proof would be 1.6 to 2.1 times faster. More than
  that needs the rest of a proof on the card too, which is steps 5 to 7, and every operation
  left on the CPU brings its columns back across.
- **The out-of-domain evaluation** is not in those sums. Its inner products are 1.2 to 1.3
  times faster with transfers; its weights are still the SIMD backend's.

### What was found about tinygrad on the card

- **The arithmetic is right as written.** The unsigned 32-bit form of step 4 gives the CPU's
  results on the card; the simplifier's fault was not met.
- **Layer 0 needs no help.** On the CPU its eight values are written out by a choice the
  exporter makes; for the card tinygrad writes them as two vectors of four by itself.
- **The compression wants the pack's choice.** As tinygrad chooses for the card, each word of a
  hash is a thread that works out the whole compression: 3.4 thousand million a second. With a
  thread for each row and its eight words written out, as the pack's C has it, 5.2.
- **Kernels on the card are for one size each.** The CPU's pack is the same for every model
  because its driver works 2^14 values at a time. A layer over a whole column is a kernel for
  that column's size, so a pack for a device would depend on a model's sizes again, or be
  written with sizes left open, which was not tried.
- **Writing and compiling are quick**: the 46 kernels of the FFT for 2^22 took about 1.5
  seconds to write and 1 to 1.5 for NVRTC to compile; a compression kernel compiles in 0.2.

### What was not done

- **No proof ran on the card**, and nothing of the prover did. Columns of mixed sizes in one
  tree, which the proof library's trees have, were not hashed.
- **One card, one machine.** Nothing here says what a card with more memory does with columns
  that live on it, beyond the "on the card" columns above.
- **Two layers in a launch**, which would halve the FFT's passes over memory, was not tried.

## Decisions for the owner

Approved as recommended on 2026-12-24; decision 3 is the owner's own.

1. **Lift "do not implement cryptography" for this backend, within bounds.** *Recommended:* the
   kernels are the prover's alone, the verifier never loads one, the SIMD backend stays the
   default, and every kernel has a test that holds it to Stwo's result bit for bit. The rule
   stands everywhere else.
2. **Host columns first**, a device-resident backend only if the timings ask for it.
   *Recommended.* The other way is faster in the end and cannot be tested until most of it exists.
3. **The CPU first, and alone for now.** Decided by the owner on 2026-12-24. An accelerator
   waits for a larger one.
4. **Keep the tinygrad pin**, and work in signed 64-bit. *Recommended for now.* Moving the pin
   past October's fixes would allow unsigned 32-bit arithmetic, which matters most on WebGPU; it
   also means re-running everything the package's tests pin down, and is its own decision.
   *Departed from at steps 3 and 4, at the pin:* the hash and then the FFT are unsigned 32-bit,
   in forms that the simplifier's fault does not reach and that the tests hold to Stwo's bytes.
   See [step 4's report](#step-4-built-the-fft-and-the-out-of-domain-evaluation).
5. **No new Rust crates.** *Recommended.* The CUDA driver and the compiled C are opened at run
   time through the system's own loader, with the handful of calls declared by hand.
6. **The decision at step 4**: the owner's, on the timings, as above. No speed-up is asked of
   the CPU.
7. **Where it ships.** *Recommended:* behind a Cargo feature and a choice at `setup`, off by
   default and out of the wheel until it has earned its place.
8. **`tinygrad`'s alpha `custom_kernel`** for in-place FFT layers. *Recommended:* yes, behind the
   same tests; without it each layer needs a second buffer.

## Risks and things not known

- **The whole of it may be built before anyone knows it is faster.** On the CPU it will not be,
  and the gain on an accelerator is measured for one operation only. This is the cost of CPU
  first, and the note under [the CPU first](#the-cpu-first) says how an early reading could be
  had.
- **tinygrad's C may be much slower than hand-written SIMD.** Its CPU kernels rely on clang to
  vectorize, and the field's 64-bit products vectorize poorly under AVX2. Step 2 gives the first
  figure. *Found at step 2:* it is. The FFT's kernels run at the speed of Stwo's CPU
  backend, 3 to 10 times slower than its SIMD backend, more at the larger sizes. See
  [the report](#step-2-built-the-kernel-runtime-on-the-fft). *At step 4:* written again, they
  are 1.2 to 2.4 times slower than the SIMD backend's in a proof, and whole proofs are within a
  tenth of it. See [the report](#step-4-built-the-fft-and-the-out-of-domain-evaluation).
- **Hashing on a device may not be fast enough to matter.** *Found by
  [the reading on this machine's card](#a-reading-on-this-machines-card):* it is 13 to 32 times
  the CPU's kernels' speed there, and the time of a tree is the time to send its columns.
  *Found at step 3, on the CPU:* tinygrad's BLAKE2s, compiled by gcc, hashes about twice
  as fast as Stwo's SIMD backend on this machine, which has AVX2 and not the AVX-512 that
  backend is written for. See [the report](#step-3-built-merkle-hashing).
- **Transfers may eat the gain**, on an accelerator. The largest segment's trees are 15 GB to
  send, the largest of them 8. At a few gigabytes a second that is seconds, against 6.5 of
  hashing. *Found by [the reading](#a-reading-on-this-machines-card):* they do. Memory moves at
  9 to 12 GB a second, about the rate at which the CPU's kernels do the work, and with host
  columns no operation is far from the CPU's time.
- **The pass-through backend may not be as thin as it reads.** Stwo's types carry the backend as a
  parameter, and its constraint code has private helpers. Step 1 exists to find out before any
  kernel is written. *Found at step 1:* it needs `unsafe` views of borrowed values, held by
  compile-time checks and by the identical proofs. See
  [the report](#step-1-built-a-pass-through-backend).
- **Byte-identical has one known trap.** The SIMD backend can hold zero as `P` and hashes what it
  holds; Stwo's source flags it. A kernel that hashes canonical values would then differ. It has
  not been seen, and the Merkle tests would show it. *At step 3:* the kernels hash what is held,
  as the SIMD backend does, and a test has columns that hold `P`.
- **tinygrad may miscompile something else.** Its range analysis ignores overflow at the pin. The
  tests catch a wrong kernel; they cannot catch one that is wrong only at sizes not tested, so the
  sizes tested include the largest in use. *At step 4:* it did, twice, in forms of the FFT's
  arithmetic that were tried and dropped; both showed at the first comparison with Stwo. And a
  kernel is now for at most 2^14 values, so every size of kernel there is has its test.
- **Compile times** of large kernels on real device compilers are unknown. *Found by
  [the reading](#a-reading-on-this-machines-card), for CUDA:* a second or two for an FFT's
  kernels, 0.2 for a compression.
- **Stwo moves.** Its unreleased 2.4.0 is incompatible with 2.3.0, and a backend touches far more
  of its surface than the prover does today.
- **Portable devices are slower.** Others report twice the speed overall for a WebGPU prover, and
  WebGPU has no 64-bit integers.
- **Proving is not what a user waits for most.** For SmolLM2, a proof is two minutes; quantizing
  is 40 and a reply is 8 seconds a token. This plan does not touch those.

## What this plan is not

- A change to what is proved, to any constraint, to the commitment or to the verifier.
- A separately installable verifier, the roadmap's other item.
- Faster quantizing or faster replies.
- A claim about any device before its tests pass.

## Sources

- The proof of concept: `/home/todd/code/experiments/m31-circle-fft`.
- Stwo 2.3.0 and `stwo-constraint-framework` 2.3.0, as cargo fetched them.
- tinygrad 0.14.0 as installed, and its repository at the pinned commit
  `6f87158d77f66a36d5f8bbe915170b24e2acabe8`. The upstream fixes named above are commits
  `53f48f0bf` and `928d228da` of 2026-10-19 and those that follow them.
- [Accelerating ZK proving with WebGPU](https://blog.zksecurity.xyz/posts/webgpu/), zkSecurity.
- Nethermind's `stwo-gpu`, a CUDA backend for Stwo, and Ingonyama's announced one: not read for
  this plan, and not read at step 3 either, which is on the CPU and did not need them. Worth
  reading before a device's loader is written.
