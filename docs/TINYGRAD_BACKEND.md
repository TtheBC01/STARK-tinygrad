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
a cheap early reading can be had.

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
not depend on it and does not include it.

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
| 2 | **The kernel runtime**, on the proof of concept's FFT. The exporter, the pack and the CPU loader | The FFT runs from Rust with no Python, identical to Stwo's at 2^5 to 2^22 |
| 3 | **Merkle hashing**: leaves and layers, BLAKE2s | Roots identical for every tree of the test models and of SmolLM2's three segments. Timed |
| 4 | **The out-of-domain evaluation and the FFTs**, as batches | Whole proofs identical. Timed against SIMD: **the owner decides whether to go on** |
| 5 | **Quotients and FRI's folds** | Whole proofs identical. Timed |
| 6 | **The constraints**, generated from each table's symbols | Whole proofs identical for every table kind. Timed |
| 7 | **The lookup columns** | Whole proofs identical. Timed |

Waiting for a machine with a larger accelerator, and not part of what is approved now:

| # | Step | Done when |
| --- | --- | --- |
| 8 | **A CUDA loader**, then other devices one at a time | The same tests on each, and the timings |
| 9 | **Columns that live on the device**, if the timings say transfers are what is left | Its own plan |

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
verifier. Not committed yet.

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
  figure.
- **Hashing on a device may not be fast enough to matter.** Nothing has been measured.
- **Transfers may eat the gain**, on an accelerator. The largest segment's trees are 15 GB to
  send, the largest of them 8. At a few gigabytes a second that is seconds, against 6.5 of
  hashing.
- **The pass-through backend may not be as thin as it reads.** Stwo's types carry the backend as a
  parameter, and its constraint code has private helpers. Step 1 exists to find out before any
  kernel is written. *Found at step 1:* it needs `unsafe` views of borrowed values, held by
  compile-time checks and by the identical proofs. See
  [the report](#step-1-built-a-pass-through-backend).
- **Byte-identical has one known trap.** The SIMD backend can hold zero as `P` and hashes what it
  holds; Stwo's source flags it. A kernel that hashes canonical values would then differ. It has
  not been seen, and the Merkle tests would show it.
- **tinygrad may miscompile something else.** Its range analysis ignores overflow at the pin. The
  tests catch a wrong kernel; they cannot catch one that is wrong only at sizes not tested, so the
  sizes tested include the largest in use.
- **Compile times** of large kernels on real device compilers are unknown.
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
  this plan, and worth reading before step 3.
