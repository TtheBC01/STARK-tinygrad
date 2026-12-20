# Segmented proving: a plan for milestone 23

Written on 2026-12-17. The owner accepted it the same day, with the four choices as proposed (see
[the decisions](#decided)), and all six steps were built that day, in one pull request with a commit
for each. Where what was built departs from what is written below, [Built](#built) says so. The
measurements are from this machine on that day.

## The short version

A model too large for one proof is proved as a chain of **segments**. A segment is a run of consecutive
operations that reads one tensor and writes one tensor, so it is a model in the sense the prover
already has, with today's files, today's constraints and today's proof. The tensor that crosses from
one segment to the next, a **boundary**, is the public output of one proof and the public input of the
next.

A chain is then three things:

- a **chain commitment**: the segments' commitments, in order;
- a **chain proof**: the boundaries and the segments' proofs, in order;
- the statement as it is now: the model's input and output in `io.npz`.

The verifier checks each segment's proof against its commitment and the two tensors either side of it.
Every boundary is read once and used for both of its proofs, so "what left one segment entered the
next" holds because it is one array.

No constraint changes, and the arithmetizer keeps its name. What is new is a commitment that lists
commitments, a proof that holds proofs, and loops in the three entry points. That is a file format
change, which needs the owner's agreement before it is built.

## Why segments, in numbers

Measured with `prover/examples/measure.rs` under `unreviewed-draft-1`, 16 threads, random weights.

| Model | Committed cells | Prove | Peak memory | Proof | Verify |
| --- | --- | --- | --- | --- | --- |
| One block of DeiT-Tiny, with its patch layer and head (`vit:192:3:14:1:16`) | 66 M | 1.5 s | 2.0 GB | 1.16 MB | 35 ms |
| Two blocks (`vit:192:3:14:2:16`) | 114 M | 2.1 s | 3.0 GB | 1.24 MB | 36 ms |
| All twelve (`deit:192:3:14:12:16`, from `NOTES.md`) | 530 M | 8.2 s | 12.4 GB | 1.61 MB | 40 ms |

What limits one proof, in the order the limits are reached on this machine:

1. **Memory.** About 20 to 24 bytes for each committed cell. With 60 GB, one proof holds about 2.3
   billion cells, four times DeiT-Tiny.
2. **The lookup limit.** A proof must put fewer than 2^31 − 1 entries on the bus, which the verifier
   now enforces. DeiT-Tiny has 134 million, about one for every four cells, so the limit is near 8
   billion cells whatever the machine.
3. **Table height**, 2^26 rows, and 1,024 operations to a model.

What a block costs, from one and two blocks at two widths and three lengths:

| Width | Tokens | Cells per block | Prove time per block | Memory per block |
| --- | --- | --- | --- | --- |
| 192 | 49 | 9.5 M | 0.10 s | 0.22 GB |
| 192 | 196 | 48.5 M | 0.59 s | 0.93 GB |
| 192 | 400 | 107 M | 1.57 s | 1.97 GB |
| 384 | 49 | 22.4 M | 0.23 s | 0.53 GB |
| 384 | 196 | 97.0 M | 1.42 s | 1.81 GB |

A block's cost follows its activations, about 1,000 to 1,400 cells for each channel of each token, and
hardly its weights. Doubling the width quadruples the weights and doubles the cells.

**Measured at step 2**, for a block 1,024 wide with 16 heads, the width of ModernBERT-large and so of
Laya. The plan first gave estimates here, from the narrower blocks above; they were 1.6 times too high
at 128 tokens and about right at 512. The token counts are what a square grid of patches and a class
token give.

| Tokens | Cells per block | Prove per block | Memory per block | 28 blocks | Fits one proof? |
| --- | --- | --- | --- | --- | --- |
| 122 | 118 M | 1.3 s | 2.1 GB | 3.7 billion cells, about 80 GB | No: memory |
| 485 | 811 M | 16 s | 14.7 GB | 20 billion cells, about 5 billion lookups by estimate | No: memory, and the lookup limit |

So at Laya's size and 512 tokens, segments are needed for soundness as well as for memory. Proving
time is not the obstacle: 28 blocks took about two minutes at 122 tokens and thirteen at 485, as
chains (see [step 2's results](#step-2-results)).

**What segments cost.** A proof is about 1.2 MB however small its model, because its size follows its
columns and not its rows. Twelve proofs of one block each are about 14 MB where one proof of twelve is
1.6 MB. So segments should be as large as memory allows, and not one to a block. Verifying is about 40
ms a segment. A boundary costs a public tensor on each side, about a million cells at 1,024 by 128,
which is under 1% of a block.

## What others do

Read on 2026-12-17. Sources are at the end.

- **zk-inference-prover** (Stwo, Llama-3.1-8B) proves one transformer layer over one block of tokens at
  a time. Each proof commits an extra Merkle tree holding only its boundary values, tied by equality
  constraints to the columns the layer already binds, and a separate step compares the producer's root
  with the consumer's. Its source says why it does not link by a random evaluation: a challenge drawn
  inside one proof cannot be shared with another, and one drawn from public data lets the prover solve
  for a matching value. Its statement document lists every edge of the chain as bound, unbound or
  absent, and says that with the boundaries unbound "the segments could each be honest while the
  sequence they form is not".
- **FlashProve** splits a model into segments, but inside one proof with one transcript. Nothing is
  compared across proofs, so it is not a precedent for this.
- **ezkl** splits a model into circuits and offers three links: public values, a Poseidon hash, and an
  unblinded KZG commitment. It warns that the hash is costly for large tensors.
- **DSperse** proves slices separately and does not link them, and says so. **zkComposer** claims
  shared commitments to boundary activations; only its abstract was read.
- **Faults found in others' chains and transcripts**: values left out of the transcript before
  challenges are drawn (OtterSec's report on six provers; the Stwo-Cairo audit), and a pair check in
  zk-inference-prover that at one time held on neither of its two axes.

Two links are in real use for separate proofs: public boundaries, and a commitment root that the
verifier compares.

## The link: public boundaries

**Proposed: each boundary is public**, read by the verifier.

Why this one:

- **Nothing here is private.** The weights, the input and the output are public, so anyone can compute
  every boundary. Publishing them reveals nothing.
- **No constraint changes.** A segment's proof is a proof this verifier already checks. The
  arithmetizer, the proof format of a segment, and every negative test stay as they are.
- **The Fiat–Shamir rule holds by construction.** The audit's rule is that a boundary enters both
  segments' transcripts before any challenge. A public input and a public output already do.
- **It is small where it matters now.** A boundary at 1,024 by 512 is 0.5 MB, against 1.2 MB for the
  proof beside it.

What it costs: the verifier's work and the chain proof's size grow with the boundaries. For a decoder
with 8,000 tokens at width 4,096 a boundary is 32 MB, and 32 of them are a gigabyte.

**Not proposed now: a committed boundary**, as zk-inference-prover has. It keeps the chain proof small
whatever the boundary's size. It needs a new commitment tree and new constraints in every proof, so a
new arithmetizer and the full treatment for constraint changes, and both proofs must lay the column out
identically for the roots to match. The chain proof's format below leaves room for it: a link is a kind
with data, and `public` is the first kind.

**Ruled out: linking by a random evaluation**, for the reason zk-inference-prover gives.

## What a chain proves

"The committed chain, on the given input, produces the given output."

Each segment's proof says that its segment, on one tensor, gives another. The functions are
deterministic, so proofs for consecutive segments that share each boundary compose into the statement
for the whole. A segment's proof is not tied to its chain or its place in it, and does not need to be:
it is a true statement about that segment wherever it is used. What ties the chain together is the
verifier, which is why each of these is a check in the verifier with a test of its own:

| Edge | Bound by |
| --- | --- |
| Model input to the first segment | The input in `io.npz` is the first proof's public input |
| Segment k to segment k + 1 | One array in the chain proof is k's public output and k + 1's public input |
| Last segment to the model output | The output in `io.npz` is the last proof's public output |
| Which segments, and in what order | The chain commitment's list; proof k is checked against entry k |
| How many | One proof for each entry and one boundary between each two, no more and no fewer |
| Each segment's weights and wiring | Its preprocessed root, in its entry |
| That consecutive segments fit | Each entry's output length is the next entry's input length |
| One parameter set | Every entry has the chain's parameters |
| A boundary's range | Its elements are int8 by their type, as public values are now; a wide boundary's (milestone 25) are 16-bit values the verifier checks against the width the commitment gives |
| The chain commitment to the model | `check-commitment`, which recomputes it from the model's files |

Security is the weakest segment's, less log2 of the number of segments: about 5 bits for 28. Against
that, a segment has fewer cells than the whole would, and the capped rounds gain what that loses.
`tools/soundness_model.py` gets a chain mode that states both.

## Where a model may be cut

**Only where exactly one tensor crosses.** After operation k, the tensors written at or before k and
read after k must be one. In a transformer that is between blocks, and at a few places inside the stem
and the head: the stored DeiT-Tiny has 30 such places in 153 operations.

Further rules, all from what the prover requires of a model today:

- A segment has at least one operation with an activation table. One made only of copies and constants
  is refused, so the cutter never makes one.
- A segment's output is its last operation's output, and every other tensor in it is read inside it.
  Cutting at a single crossing gives exactly that.
- A constant read on both sides of a cut makes two tensors cross. Version one refuses the cut. A later
  version can repeat the constant in each segment that reads it.
- A boundary has one or three dimensions and at most 2^26 elements, as a model's input has.
- A segment has at most 1,024 operations. A chain has no limit of its own.

A model with long skip connections, such as a U-Net, has few single crossings or none. Joining the
crossing tensors with a `concat` before the cut and parting them with `take` after it would carry
several across with the operations there are. That is left out of version one.

**Who chooses the cuts.** The publisher, when the model is exported. The cuts are written into the
model's files, so anyone recomputing the commitment gets the same chain. Another cutting of the same
model is another commitment. Version one offers the places a model may be cut, cuts named by hand, and
a greedy choice under a budget of tensor elements for each segment, since elements are what cells
follow.

## Files

**These are format changes, agreed by the owner on 2026-12-17.** Everything a single-proof model has
stays as it is, and its commitments and proofs keep verifying.

**A segment** is a model directory and a run directory exactly as today:

```text
<model dir>/segments/000/   model.json  weights.npz  wiring.npz  commitment.json
<run dir>/segments/000/     witness.npz  io.npz  proof.bin
```

Tensors keep the names they have in the whole model, so a boundary has one name on both sides. Any one
segment can be set up, proved and verified by itself with the commands there are, which is how a
failing segment is looked at.

**The chain commitment**, `<model dir>/commitment.json`, schema version 2:

```text
schema_version, field, hash, quantization, parameters, config   as now, once for the chain
statement        "inference-chain"
segments         a list of segment commitments, each as a schema 1 commitment is now
```

A schema 1 file is read as it is today. Whether a chain of one is allowed, or must be written as schema
1, is a detail to settle; the proposal is that it must be schema 1, so that one model has one form.

**The chain proof**, `<run dir>/proof.bin`: its own magic and version, then the links and the segment
proofs in order. A link is its kind, `public`, and the boundary's int8 elements; since milestone 25 a
wide boundary's link is `wide`, its elements as 16-bit values, which makes the file version 2. A segment proof is the
bytes of a `proof.bin` of today. The rule that a proof is accepted only in the one encoding of its
contents applies to the whole file.

The boundaries are in the proof and not in `io.npz` because of who supplies what: the verifier brings
the statement, the publisher the commitment, and the prover everything else.

**`model.json`** of the whole model gains the list of cuts. The whole model's `weights.npz` and
`wiring.npz` are not written for a chain: for the largest models they would not fit the reader's limits
or memory, and the segments' files hold the same arrays.

## The three entry points

They stay three, with the same arguments.

```text
setup   <model dir> --params <name>           a chain when the directory has segments
prove   <model dir> <run dir>...
verify  <commitment.json> <io.npz> <proof.bin>
```

- **`setup`** sets up each segment in turn, releasing one before the next, writes each segment's
  commitment and then the chain's. It prints each segment's cells, so that a cutting can be judged
  before anything is proved.
- **`prove`** takes the segments in order. For each it prepares the segment once, proves that segment
  of every run, writes each `segments/NNN/proof.bin`, and releases it. Weights are still paid for once
  for all runs, and memory is one segment's. A segment whose proof is already there, for the same
  commitment and the same two tensors, is skipped, so a run that stopped can go on. At the end it
  writes each run's chain proof.
- **`verify`** reads the commitment's schema. For a chain it checks the commitment (every entry, the
  lengths between entries, one parameter set), reads the chain proof, and verifies the segments in
  order, stopping at the first refusal and naming the segment. `ACCEPTED` says how many segments.

## Python

```python
description = st.export(model, shape)             # as now
chain = st.segment(description, max_elements=…)   # or cuts=["t17", "t41"]; st.cuts(description) lists the places
commitment = st.setup(chain, model_dir)
y = st.run_chain(chain, x, run_dir)               # one segment in memory at a time
proof = st.prove(chain, model_dir, run_dir)
st.verify(commitment, public_input=x, public_output=y, proof=proof)
```

- **Cutting** is a pass over the operations for each tensor's last reader, then one `ModelDescription`
  for each run of operations. The description's constructor already takes any names and any slice.
- **Running** cannot enter a hand-written model function half way, so a chain is run from its
  description: `model_from_steps(steps_of(...))` builds each segment's model, `st.run` runs it on the
  boundary and gives its witness, the witness is written and dropped, and only the output goes on.
  Today the whole model's witness is held at once: 346 MB on disk for DeiT-Tiny, and by a rough
  estimate 2 to 3 GB for 28 blocks at 1,024 by 128.
- **`st.check_commitment`** runs setup on a copy and compares, as now. For a chain it says which
  segment differs.
- `st.setup`, `st.prove` and `st.verify` keep their signatures and take a chain where they take a
  description.

## Step 2 results

Measured on 2026-12-17; the figures are in [`NOTES.md`](NOTES.md#milestone-23-segmented-proving-steps-1-and-2)
and `docs/measurements/m23.jsonl`.

- **Both exit tests fit.** 28 blocks 1,024 wide (355 million weights) were proved as chains of 4, 7,
  14 and 28 segments at 122 tokens, peaking at 22.6, 13.8, 8.2 and 5.6 GB, and as 28 segments at 485
  tokens, peaking at 27.8 GB. Every segment's proof was accepted. At 122 tokens every chain's output
  was the whole model's; at 485 the whole model's witness is too large to compute for that check.
- **Memory does not creep.** A process keeps what the first segment used and reuses it; every later
  segment peaks about as high as the first, so proving each segment in a process of its own is not
  needed.
- **A segment costs about 1.2 to 1.3 MB of proof and 50 to 140 ms of verifying**, more with more
  tokens. Cutting DeiT-Tiny's shape in 2 to 12 costs 5% to 30% more cells in all, for each segment's
  own byte tables, its input table and tables no longer shared.
- **A budget for a segment.** About 1 to 1.4 GB of peak memory goes with each million tensor elements.
  A default budget of 10 million elements keeps a segment near 10 to 15 GB, which leaves room for the
  machine's other work. Step 5 sets it.
- **At 485 tokens one block to a segment** peaks at about 22 GB, inside the 40 GB limit. A block has
  a second place to cut, between its attention and its feed-forward layers, so a segment can be half a
  block where memory is shorter.

## Built

All six steps, on 2026-12-17. Departures from the plan above:

- **No `model.json` for the whole chain.** The plan gave the whole model's `model.json` a list of
  cuts. The segments' directories are the model and the cuts are where they meet, so there is nothing
  more to write, and a reader of `model.json` would have had a second kind to tell apart.
- **`st.prove_chain(model_dir, run_dir)`** proves a chain, in place of `st.prove(chain, ...)`:
  `st.prove` takes a witness, and a chain's witnesses are written segment by segment by
  `st.run_chain`, which also writes the chain's `io.npz`.
- **A stopped run goes on by verifying what is there.** `prove` skips a segment whose `proof.bin` is
  accepted for its `io.npz` against its commitment, which is what "the same commitment and the same two
  tensors" asks.
- **The exit test at 128 and 512 tokens was run by `measure.rs`**, in one process through the same
  library calls as the command line, with the chain commitment and chain proof assembled and verified
  as `verify` does. Writing the files of a model of 355 million weights from Python, and running it in
  tinygrad, was not done. DeiT-Tiny in four segments was run through the whole command line, and is a
  test.

## Steps

Each step ends with its tests passing and is reported before the next begins. Steps 1 and 2 change no
format and can be done before the owner decides on the files.

**1. Cut and run in Python, prove with the prover as it is.**
`st.cuts`, `st.segment`, `st.run_chain`, and the segment directories. Each segment is set up, proved
and verified with today's commands, and a test helper compares boundaries. Tests: the cuts of the
stored models are the single crossings and no others; a chain's output is the whole model's on random
graphs; each refusal above (two tensors crossing, a segment with no table, a constant across a cut).
Python only.

**2. Measure.** A `--segments` option for `measure.rs`, and a block stack at any width (see the note on
layer normalization below). DeiT-Tiny as 1, 2, 3, 4, 6 and 12 segments: time, peak memory, total proof
bytes, verify time. Then the 1,024-wide stack, one block and two, to replace the extrapolation above.
This decides the default budget for a segment and whether the exit test below is the right size.

**3. The chain commitment and the verifier.** Schema 2, its validation, the chain proof's format and
decoder, and `verify` for a chain. This is the step that needs the format decision. Negative tests,
one for each rule, each also checked by removing the rule:

- a boundary with one element changed; a boundary cut short or of another length;
- two segments' proofs exchanged; a proof left out; a proof or a boundary too many;
- a proof made for the same segment on another input;
- a commitment whose entries are reordered, or do not fit by length, or mix parameter sets, or is empty;
- one entry's root replaced by another model's;
- the chain proof with padded numbers, and with bytes after its end;
- a schema 1 commitment with a chain proof, and the reverse.

The altered-file runs of the audit are repeated on the two new files.

**4. `setup` and `prove` for a chain.** The loops, releasing each segment, resuming, and several runs.
Tests: memory while proving a chain stays near one segment's; a stopped run resumes and gives the
same proof; `--allow-commitment-mismatch` still means what it does; a chain proved by the loop equals
one assembled from segments proved one at a time.

**5. The Python API** over steps 3 and 4, and `check-commitment` for a chain.

**6. The exit test, measurements and documents.** `DESIGN.md` (formats, the edge table, the deferred
list, where "merging proofs by recursion" is still deferred), `MEASUREMENTS.md`, `NOTES.md`,
`DECISIONS.md`, the README, and a section of the audit for the chain's rules.

## Exit test

- **DeiT-Tiny in four segments** gives the output its single proof gives, with every chain proof
  accepted and every negative test of step 3 refused.
- **A stack of 28 blocks, 1,024 wide, 128 tokens, random weights** (about 350 million weights) is set
  up, proved and verified on this machine, with peak memory under 40 GB and not growing with the number
  of segments.
- **The same at 512 tokens**, if step 2's measurements say it fits. If one block does not fit in
  memory, that is reported and not worked around.
- A table of time, memory, proof size and verify time against the number of segments.

Random weights show that the size is provable. They show nothing about accuracy at that size, which
needs Laya's own weights and its missing operations, and is a later milestone.

## Risks and things not known

- **The extrapolation to width 1,024** was measured at step 2 and replaced: too high by 1.6 times at 128
  tokens, about right at 512.
- **Layer normalization at width 1,024 has less room.** Its division must stay below 2^30, and the
  bound grows with the number of channels. The measuring example's fixed gains and shift already fail
  it at width 384 for some draws of its random gains, at 512 for most, and at 1,024 for all. Smaller shifts with matching gains fit, by the
  bound's formula, at about the same effective gain. For random weights that is a change to the
  example, made at step 2. For a trained model 1,024 wide it means about a fifth of DeiT-Tiny's
  headroom, and whether the quantizer keeps its accuracy there is not known. It bears on the milestone
  after this one.
- **Process memory.** Releasing a segment frees its memory to the allocator, not always to the system.
  Step 2 found that later segments reuse it and peak no higher than the first, so one process is
  enough.
- **Proof size grows with the number of segments.** It is the price of fitting in memory. Recursion or
  a committed boundary would not reduce it; fewer, larger segments do.
- **Tables are no longer shared across segments.** Step 2 measured it with the rest: 5% to 30% more
  cells in all for DeiT-Tiny's shape cut in 2 to 12.
- **The loader reads all of a model's weights at once in Python.** At 350 million int8 weights that
  is fine. At billions it is not, and reading a segment at a time is then needed.

## Not in this milestone

- A committed boundary, and any proof that verifies another proof. The second is the setting of ePrint
  2025/118 and would need that question asked from the start.
- Cuts where several tensors cross.
- Proving segments on several machines, though nothing here prevents it: segments are independent once
  the boundaries are known.
- Laya's operations and weights, wider activations, and cheaper rescales, which are items 2, 6 and 9
  to 12 of [`REAL_MODELS.md`](REAL_MODELS.md).

## Decided

The owner accepted each of these as proposed on 2026-12-17:

1. **Public boundaries**, not a committed boundary.
2. **The two new formats**: schema 2 of `commitment.json` for a chain, and the chain proof.
3. **`verify` keeps three arguments** and tells a chain by the commitment's schema.
4. **The exit test's size**: 128 tokens required, and 512 if it fits.

## Sources

- [sg-ai-safety-hub/zk-inference-prover](https://github.com/sg-ai-safety-hub/zk-inference-prover):
  `docs/statement.md`, `prover/src/boundary.rs`, `prover/README.md`.
- [anthropics/FlashProve](https://github.com/anthropics/FlashProve): `docs/protocol.md`,
  `docs/architecture.md`, `guide/known-limits.md`.
- [zkonduit/ezkl](https://github.com/zkonduit/ezkl): `examples/notebooks/proof_splitting.ipynb`,
  `docs/advanced_security/public_commitments.md`.
- DSperse, [arXiv 2508.06972](https://arxiv.org/abs/2508.06972). zkComposer,
  [arXiv 2607.08095](https://arxiv.org/abs/2607.08095), abstract only.
- OtterSec, [Unfaithful claims: breaking 6 zkVMs](https://osec.io/blog/2026-03-03-zkvms-unfaithful-claims/).
  zkSecurity's [audit of Stwo-Cairo](https://reports.zksecurity.xyz/reports/starkware-stwo-cairo.md).
- These were read by a research pass and summarized; the passages quoted from zk-inference-prover were
  not checked a second time against its source.
