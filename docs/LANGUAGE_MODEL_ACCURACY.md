# Making the integer language model follow the real one: a plan

Written on 2026-12-23, at the owner's request, after steps 1 and 2 of
[`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md), and **approved by the owner the same day** with the
recommended answer to each of the [decisions](#decisions-for-the-owner). Figures marked as
estimates are estimates.

**[Step 1 is measured](#step-1-measured).** With the first position held as constants the integer
model picks the real model's top token at 79.9% of reply positions, where it was 74.2%.

**[Step 2 is measured](#step-2-measured), and the bar is met, with nothing to spare.** With weights
of up to 12 bits as well, the integer model picks the real model's top token at 85.0% to 85.7% of
reply positions, where the bar is 85%, and its perplexity is 13% to 14% above the real model's,
where the bar is 15%. The simulation had promised 99%. The weights are no longer what is lost; the
int8 tensors inside each block are.

**[Step 3 is built](#step-3-built).** The prover reads, proves and verifies a model with wide
weights. No constraint changed, and every commitment and proof of an existing model is byte for
byte what the released prover makes. One thing the plan did not spell out had to be decided: how a
commitment names the spec of such a model.

**[Step 4 is measured](#step-4-measured), and the plan is done.** A question and the new integer
model's reply prove as before: 131 seconds, 25.1 GB and a proof of 22.4 MB, where the old model
took 130 seconds, 24.6 GB and 21.1 MB. The [exit test](#exit-test) is met, the accuracy part of
it by a hair.

The plan below is as it was approved; where a report differs from it, the report says so.

## Step 4, measured

On 2026-12-23, with the prover of step 3. Nothing is committed and no CI has run.

**The same two questions as [step 2 of the other plan](LANGUAGE_MODELS.md#step-2-measured), with
the new integer model's own replies, proved under one commitment.**

| One text of 128 tokens, `unreviewed-draft-1` parameters | Before | Now |
| --- | ---: | ---: |
| The model | int8 weights, every position | 12-bit weights, the first position as constants |
| The integer model agrees with the real one at | 74.2% | 85.0% |
| Operations, and segments at `max_elements=10_000_000` | 968, 10 | 1,033, 10 |
| Committed cells | 6.34 billion | 6.53 billion, 2.9% more |
| Setting the chain up | 15 s | 16 s |
| **Proving** | **130 s and 128 s** | **131 s and 130 s** |
| **Peak memory of the prover** | **24.6 GB** | **25.1 GB** |
| **The proof** | **21.1 MB** | **22.4 MB** |
| Verifying | 1.5 s | 1.5 s |
| The model's files | 381 MB | 517 MB |
| The commitment | 267 kB | 285 kB |

Times are single runs on a Ryzen 7 3700X, 16 threads. The figures are in
`docs/measurements/language_models.jsonl`.

**Accuracy cost almost nothing to prove.** The plan estimated a few percent more cells for the
wider weights' longer shifts. It is 2.9%, with 65 more operations for the constants and one
position fewer in every tensor, and the time did not move.

**What was done**

- **The model** is the one step 2 measured, with a wide reader's input kept to 12 bits: 85.0%
  agreement, perplexity 13.3% above the real model's. It is of `tinystark-quant-v2`, and so is its
  commitment.
- **The tool**, `tools/prove_smollm2.py`, takes `--first 1`: the token every text begins with,
  which the model does not read. A text must begin with it, and the proof's public input is the
  rest.
- **The two texts**: "Name three fruits.", 101 tokens with the reply, and "How many days are there
  in a week?", 49 tokens. Both replies end inside the length, and the rest is filled with the end
  token. The integer model answers the first with a banana, an apple and an orange, and the second
  with "There are 7 days in a week."
- **The chain's output was the model's** for both, score for score.
- **Verified and refused.** Each proof was accepted with its own ids and scores, and refused with
  one score changed, with one token of the reply changed, and as a proof of the other text.

**Where the cost is**, as before:

| Segment | Proving | Peak memory, proved alone |
| --- | ---: | ---: |
| The embedding and the first four blocks or so | 23 s | 25.1 GB, from 24.6 |
| About three and a half blocks, each of seven more | 10 to 11 s | 13.5 GB, from 13.4 |
| The last two blocks and the final normalization | 6 s | not measured again |
| The output layer | 26 s | 22.9 GB, from 22.8 |

The output layer still sets what the model needs at the least, and still cannot be cut.

**The statement is as weak as it was.** It is the int8 score of every token at every position
after the first. The reply's token has the largest score at every reply position of both texts,
alone at 63 of 67 in the first and at 8 of 10 in the second, where at one position ten tokens
share it. The top choice of [the other plan](LANGUAGE_MODELS.md#the-new-operation) is still what
would make the statement "this reply is the model's".

**The replies**, read again in step 2 for this same model, are closer to the real model's than
any before: see [there](#step-2-measured).

**The exit test**

| | |
| --- | --- |
| Agreement at 85% or more, perplexity within 15% | 85.0%, and 13.3%: met, with nothing to spare |
| One text proves and verifies, and a changed score, a changed token and another text's proof are refused | met, for two texts |
| Every model in the repository has the commitment it had | met: [step 3](#step-3-built) |

**The documents** brought up to date with this step: [`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md),
[`QUANTIZER.md`](QUANTIZER.md), [`DESIGN.md`](DESIGN.md) and the notes. The README still says
decoders have not been tried: that page and a release are step 5 of the other plan.

### What the owner decides after this plan

- **One pull request** for everything since release 0.1.0a2: both plans' documents, the SmolLM2
  example and its tools, the quantizer's memory fix, spec v2 in Python and in the prover. It is
  the first CI of this work.
- **Then, for the language model**, in either order:
  - **locate the rest of the accuracy**: which int8 tensors inside a block cost the 12 to 14
    points that are left, a measurement in Python;
  - **the top choice**: step 3 of the other plan, the operation that makes a proof say which token
    the model picks. It should compare sums before they are rounded or cut.

## Step 3, built

On 2026-12-23. The prover takes a model of quantization spec v2. Nothing is committed and no CI
has run: the pull request is the owner's to ask for.

**What changed in the prover**

- **A layer's weights are held in 16 bits, with the width its model states.** A layer made of int8
  weights is one of 8 bits, as every layer was.
- **The reader** takes `weight_bits` on a `linear` or `conv2d` and an int16 array for it, and holds
  every weight to its width. It refuses what the Python package refuses: a width of 8 or of 17, a
  width on any other operation, a width in a model of v0 or v1, an int16 array with no width
  stated, an int8 array with one, a weight outside its width, and a model of v2 with no wide
  weight.
- **No constraint, table or column changed.** A weight is a field element in a preprocessed column,
  and the bound, which already worked in 64 bits, takes the weights as they are.

**What the plan did not spell out: the spec a commitment names**

A commitment says which spec its model is of, and the verifier required that name to be the one
its tables and public tensors are of: v0, or v1 where a tensor is wide. No table shows a weight's
width, so nothing in a commitment could say v2.

- **As built**, following what v1 did: a model with a wide weight has `tinystark-quant-v2` in its
  commitment, and a chain has it where a segment does. The verifier takes the name the tables give
  or `tinystark-quant-v2`, and no other.
- **The name a commitment gives is what goes into a proof's transcript**, where before it was the
  name worked out from the tables. For every model of v0 or v1 that is the same text, so nothing
  of theirs changes. A proof made under one name is refused under another, by a test.
- **What it does not do.** The verifier cannot see whether a commitment named v2 has a wide
  weight, as it cannot see that an int8 model's weights are int8: it never sees a weight.
  `check_commitment`, which is given the model's files, is what ties a commitment to a model, and
  it does so for these.

This is a change to what the verifier accepts and to what a proof is bound to. It is small, and it
is not cryptography of this project's own, but it was not in the plan, and no one outside has
reviewed it.

**The arithmetizer's name stays**, as [decision 5](#decisions-for-the-owner) proposed. The
evidence that nothing of an existing model changed:

| Checked against the prover of release 0.1.0a2 | Result |
| --- | --- |
| 32 random models of ten kinds of operation, 25 of v0 and 7 of v1 | the two provers write the same `commitment.json`, byte for byte |
| 16 of them, proved by each prover | each verifies the other's proof, and the proofs are byte for byte the same |
| The SmolLM2 chain of the other plan's step 2, 10 segments | its 11 commitments are byte for byte the same, and the released prover's proof verifies |

A lasting test, `tests/test_commitments_unchanged.py`, holds the commitments of three small models
to a file the released prover wrote.

**Tests**

- **The prover's own**: 9 new or extended. A layer of 9, 12 and 16-bit weights proves and verifies
  both ways a dense layer is proved, and a convolution with and without groups; a false output, a
  wrong accumulator and a proof made with other weights of the same width are not accepted; a
  chain with a segment of wide weights is of v2; a proof is bound to the name its commitment
  gives.
- **In Python, with the real prover**: 18 more in `tests/test_wide_weights.py`. A model of wide
  weights is proved and checked against the reader that shares no code with the package; a model
  the quantizer made is proved; a chain is proved; thirteen kinds of wrong file are refused, each
  by its message.
- **The full treatment**: formatting and the linter as CI runs them; the prover's suite in release
  and in debug, 438 passed and 5 of the command line; the check without default features.
- **Each new check removed in turn**: 16 in Python and 12 in the prover, and each removal made a
  test fail.
- **The whole Python suite**: 1,743 passed, 29 were skipped and 1 failed, in 29 minutes. The one
  that failed was a test written in step 2, which compared two errors on a model that took some of
  its weights from tinygrad's start-up values, so its margin depended on what ran before it. Its
  model is now seeded throughout. With that, its file and the five others this step touched or
  that ran before it pass, 191 tests. The whole suite was not run again.

**Older tests whose expectations changed**, none weakened:

- Two expected the name `tinystark-quant-v2` to be refused as unknown. They now expect that of
  `v3`, and of a v2 file with no wide weight.
- Six of the prover's tests change one weight of an int8 layer by `wrapping_add(1)`. Weights are
  now held in 16 bits, so each wraps as an int8 first: the same weights as before.

**Not done**: step 4. `tools/prove_smollm2.py` still gives the model a whole text, and no text has
been proved with the new model.

## Step 2, measured

On 2026-12-23. Quantization spec v2, weights of 9 to 16 bits, is written in the Python package,
with its tests. No prover code changed and no CI ran. The released prover refuses a model of v2;
the one in the repository proves it since step 3.

| On 2,901 reply positions of 50 held-out texts | Same top token | Perplexity |
| --- | ---: | ---: |
| The real model | | 1.75 |
| Step 1's integer model: first position as constants, int8 weights | 79.9% | 2.18, 24% more |
| **With weights of up to 12 bits** | **85.0% to 85.7%** | **1.99 to 2.00, 13% to 14% more** |
| The bar | at least 85% | at most 15% more |
| The same with `wide_reads=16`, which no prover takes yet | 87.3% | 1.95, 11% more |

The integer model's top token is among the real model's top five at 99.4% of positions. The
figures are in `docs/measurements/language_models.jsonl`.

**The bar is met by 0.0 to 0.7 of a point**, on one set of 50 texts. That is inside what another
set of texts could move it by. It should be read as "at the bar", not "past it".

**What was built**

- **The spec**, in `python/tinystark/quant.py`: a dense layer or a convolution has a weight width
  of 8 to 16 bits. Its weights are int8 or int16 arrays, each within the width. Nothing else in
  the arithmetic changed: the reference and the tinygrad functions already worked in int32 and
  int64, and the bound already took the weights as they are.
- **The quantizer**: `st.quantize(..., weight_bits=12)`. Each layer gets the widest weights its
  bound has room for. A layer that int8 holds exactly, like the one that negates a tensor for an
  RMS normalization, keeps int8. A layer the spec refuses at one width, for its bias, gets the
  next down.
- **The files**, as [the plan lists them](#formats): `weight_bits` on a `linear` or `conv2d` in
  `model.json`, an int16 array in `weights.npz`, and `tinystark-quant-v2` as the model's
  quantization. A model without wide weights is written as it was: no `weight_bits`, and v0 or v1
  as before. That its commitment is byte for byte what it was is for step 3 to confirm.
- **Refused**, each by a test: a weight outside its stated width; an int16 array where no width is
  stated, and an int8 array where one is; a width of 8, of 17, or not an integer; a width on any
  other operation; a width in a model of v0 or v1; a model of v2 with no wide weight; wide weights
  past a layer's bound.
- **Tests**: 31 new ones in `tests/test_wide_weights.py`. With them, the 649 tests around the spec,
  the quantizer and the files pass, and 4 are skipped. The whole suite and the prover's tests are
  for step 3. One older test expected the name `tinystark-quant-v2` to be refused as unknown; it
  now expects that of `v3`, and of a `v2` model that has no wide weight.

**The layer with no room, settled: it does not matter.** The feed-forward layer's output
convolution shares its bound with the product it reads. Three ways of sharing were measured:

| Its input is kept to at least | The product | That layer's weights | Weights alone, real arithmetic | The integer model |
| --- | --- | --- | ---: | ---: |
| 10 bits | 10 to 12 bits | 12 bits in all 30 | 99.2% | 85.7%, 14.1% more |
| 12 bits (kept as the default) | 12 bits | 10 to 12 bits | 99.0% | 85.0%, 13.3% more |
| 14 bits | 14 bits | 8 to 10 bits | 95.7% | 85.3%, 14.0% more |

The weights alone differ by 3.5 points between the first and the last, and the integer models do
not differ beyond what one measurement shows. Every other layer has 12-bit weights in all three.

**Where the loss is now**

- **Not in the weights.** With the integer model's own 12-bit weights and everything else in real
  numbers, the model agrees at 99.0%.
- **Not in the stream by itself.** Its error, as a share of its size, grows from 0.06 after the
  first block to 0.16 before the last, where with int8 weights it grew from 0.08 to 0.21. That
  error is everything before it, not the stream's own rounding.
- **In the int8 tensors inside a block.** From 99.0% to 85.0% is 14 points, where step 1 saw 5.4
  below the int8 weights' 85.3%: with coarse weights the two losses overlapped, and with fine
  weights what the tensors lose shows whole. In the quantizer's report the largest jumps in error
  are at the value convolution's output, the softmax's average, and the gate and up convolutions
  that the product reads.
- **`wide_reads=16` recovers 2 of those points.** It is the package's existing option that widens
  what reads a normalization: the queries, keys, values, the gate and up outputs and the softmax's
  average. It gives 87.3%. The prover does not take it: it is steps 2 and 3 of
  [`WIDER_ATTENTION.md`](WIDER_ATTENTION.md), not built.
- **What `wide_reads` does not widen** is what is left to suspect for the other 12 points: a layer
  normalization's output, a rotary's output, the attention's scores, all int8 by the spec, and the
  softmax's table of 8-bit weights. Which of them it is was not measured.

**The simulations were wrong twice, the same way.** Each rounded one thing and left the int8
tensors exact, and each promised what the integer model did not give: 99.8% for the stream, 99.0%
for the stream and the weights. A simulation for what is left has to round those tensors too.

**Ties, and what they are.** The largest int8 score is shared at 10% of reply positions, as
before. With 12-bit weights the output's shift is 10, so the scores could be 16 bits wide; the
top would still be shared at 3.7% of positions. About half the int8 ties are not coarseness: on
12 texts, at 41 of 90 tied positions two or more scores are cut at 127, the largest int8 holds,
because the scale of least error cuts the few largest scores. The top choice of
[`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md#the-new-operation) has to compare the sums before they
are cut as well as before they are rounded.

**The replies** follow the real model's for longer: they part after a median of 3 to 8 tokens
over the three models, where it was 2. Asked for the king of the jungle, the integer model now
says the jaguar, as the real one does. None is the real model's reply word for word.

**What it cost to measure.** Each of the four quantizations took 21 to 23 minutes and 7 to 13 GB,
with the quantizer's memory fixed in step 1.

### What the owner decides after step 2

The bar is met, so by the plan step 3 follows: wide weights in the prover. The measurement adds
two things to weigh.

- **Wide weights bought 5 to 6 points, not 19.** They are still needed: with int8 weights the
  model cannot pass 85.3% whatever else is exact. The prover change is the small one the plan
  describes, with no new constraint.
- **Most of what is left is elsewhere, and is not yet located.** Finding it is a measurement in
  Python, of a day at most. Fixing it is likely prover work of the kind `WIDER_ATTENTION.md` began.

The ways on:

- **Step 3 now**, as approved: the prover takes wide weights, one pull request, then step 4 proves
  a text.
- **Locate the rest first**: measure which int8 tensors cost the 12 to 14 points, in Python, and
  plan from that before any prover work.
- **Stop here.**

## Step 1, measured

On 2026-12-23. No spec, file format or prover code changed. One fault in the package's quantizer
was found and fixed on the way: [below](#the-quantizers-memory).

| On 2,901 reply positions of 50 held-out texts | Before | With the first position as constants |
| --- | ---: | ---: |
| The real model's perplexity | 1.75 | 1.75 |
| Int8 weights, all else exact: same top token | 84.3% | 85.3% |
| Int8 weights, all else exact: perplexity | 1.97, 12% more | 1.92, 10% more |
| **The integer model: same top token** | **74.2%** | **79.9%** |
| **The integer model: perplexity** | **2.54, 45% more** | **2.18, 24% more** |
| Its top token is among the real model's top five | 96.8% | 98.2% |
| The bar | 85%, 15% more | 85%, 15% more |

The figures are in `docs/measurements/language_models.jsonl`.

**What was done**

- **The example** is rewritten as [remedy 1](#remedy-1-the-first-position-as-a-constant) says. It
  reads a text without its first token and gives scores at every position but the first. Each
  block's constant is worked out from the weights when they are loaded, in float64.
- **It is still the model.** With the published weights it was held again to tinygrad's own
  `Transformer` on the 100 texts: the same top token at 9,321 of 9,323 positions, and scores within
  0.07, as before the change. `tests/test_smollm2.py` holds a small one to the numpy model at every
  position but the first, and checks that the comparison would see the constants of another first
  token, queries turned as from the wrong position, and a mask that hides the first position.
- **Quantized** on the same 48 texts with `max_bits=16`: 1,033 operations, where there were 968.
  The 65 more are a constant and a join in each block, and in five blocks a convolution that brings
  the normalization's output to the constant's scale, which is one bit coarser there. That costs
  those blocks' keys and values a bit, and step 2 looks at whether it shows. 24 minutes, since
  every shape was new, and 7.9 GB.
- **Measured** on the same 50 held-out texts and the same reply positions.

**What changed inside**

| | Before | Now |
| --- | --- | --- |
| The stream's scale, blocks 11 to 27 | 0: a step of 1 | 6 to 8: a step of 1/64 to 1/256 |
| The stream's error, as a share of its size | 0.54 from block 11 | 0.14 to 0.21, and 0.29 after the last block |
| The gated product's scale in block 11 | 2 | 9 |
| The output's error | 3.3 | 2.2 |

The error is against the real model's values, so it counts everything before a tensor, the int8
weights included.

**What is left is more than the simulation said.** Rounding the weights alone costs 14.7 points,
and the integer model is 5.4 points below that. Before the change it was 10.1 below. The
simulation rounded the stream alone and found 0.2 points, so about 5 points are lost in the tensors
it did not round: the int8 tensors between the stream's adds, and what they do to each other. The
plan put that at about 3. Step 2 measures it with the weights' loss out of the way. If the two
multiply, wide weights would bring the integer model to about 93%, an estimate.

**Ties** are as they were: the largest int8 score is shared at 10.2% of reply positions, at 3.6%
with 12 bits, and at 0.1% before rounding.

**The replies** to the same 20 questions read closer to the real model's, and repeat themselves
less. None is the real model's word for word, and they part after a median of 2 tokens.

| Question | The real model | The integer model before | The integer model now |
| --- | --- | --- | --- |
| How many days are there in a week? | "A week is approximately 31 days." | "In a week, there are 7 days." and the same again to the end | "In a week, there are 7 days." and it stops |
| What is the tallest mountain on Earth? | "…is Mount Everest, located in the Himalayas…" | "…is the Atlas Mountains, located in the Atlas Range, in the Atlas Range Range…" | "…is Mount Everest, located in the Himalayas…" |
| What is a prime number? | "…a positive integer greater than 1 that has no positive divisors other than 1 and itself." | "A prime number, also known as a prime number, is a positive integer that has exactly two distinct positive divisors…" | the real model's first sentence, word for word |
| Which animal is known as the king of the jungle? | "…is the jaguar." | "…is the Anaconda…" | "The rhinoceros is indeed the king of the jungle." |

### The quantizer's memory

Quantizing the new model ran out of 55 GB twice, as 50 texts had in step 1 of the other plan.
This time the cause was found, and it is the package's.

- **The cause.** To choose scales of least error, the quantizer stacked one row of errors for each
  tensor into one tensor: about 2,000 rows for this model. tinygrad makes one kernel of a stack,
  and what it takes to prepare a kernel that joins n tensors grows much faster than n. Tried by
  itself on CUDA: 250 rows took 8 seconds and 0.4 GB, and 500 took 103 seconds and 25 GB. In the
  quantizer, one of tinygrad's compiling processes grew to 48 GB over 25 minutes.
- **The fix.** `python/tinystark/quantizer.py` stacks rows 64 at a time. Two thousand rows then
  take 5 seconds and 0.3 GB by themselves. The scales chosen are the same: a test quantizes a model
  both ways, and another holds the grouped stack to the plain one.
- **Not known:** why 48 texts passed in step 1 of the other plan when the same kernel had to be
  prepared. It was not gone back to. Fifty texts were not tried again.

This is a change to the package, in Python only. It changes no result, no spec and no format, and
goes into step 3's pull request with the rest.

### For the next steps

- `tools/prove_smollm2.py` still gives the model a whole text. Step 4 brings it to the new input.
- Step 2 is the spec change this plan's approval covers: weights of up to 12 bits, in Python, and
  the measurement against the bar.

## The short version

The integer SmolLM2 picks the real model's top token at 74% of reply positions, where the bar is
85%. Step 1 found two causes. This plan has a remedy for each, and neither is the one step 1
guessed at.

1. **The first position becomes a constant.** The very large value that spoils the residual stream
   is at the first position of every text and nowhere else. A decoder's first position reads
   nothing but the first token, and every text of this model begins with the same token. So what
   the model computes there is the same for every text, and the integer model can hold it as
   constants in place of computing it. The large value then never enters a tensor.
   **This changes no spec, no file format and no prover code.** Simulated, it brings the stream's
   loss back from 91.1% agreement to 99.8%, where a 20-bit stream gave 99.4%.
2. **Weights of up to 12 bits**, still at one scale for each tensor. Most of this model's weights
   use two or three of their eight bits, because a few large ones set the scale. **This is a change
   to the quantization spec and to a file format, and to the prover's types, but to none of its
   constraints.** Simulated with remedy 1, it gives 99.0% agreement, where int8 weights give 84.4%.

**Not proposed:** a stream of 20 bits, which would need a new normalization gadget and helps less
than remedy 1; and a scale for each row of weights, which would change the constraints of every
rescale and helps less than remedy 2.

Four steps. The first is Python only and needs no approval beyond this plan's. One pull request in
all.

## What was measured for this plan

On 2026-12-23, on the 50 held-out texts and 2,901 reply positions of step 1. Nothing was built.

### Where the large values are

The real model, on 16 held-out texts. Each cell is the largest size at the first position, then at
any other position, then the size that 99.99% of the other positions' values stay under.

| After block | The stream | The gated product | The feed-forward layer's write |
| --- | --- | --- | --- |
| 0 | 40 / 40 / 38 | 4 / 8 / 6 | 40 / 40 / 38 |
| 2 | 790 / 719 / 66 | 56 / 65 / 2 | 522 / 605 / 18 |
| 8 | 629 / 658 / 82 | 17 / 10 / 4 | 126 / 60 / 22 |
| 11 | **26,000** / 106 / 88 | **3,160** / 8 / 3 | **25,900** / 19 / 14 |
| 20 | 25,900 / 194 / 172 | 0.4 / 26 / 7 | 0.8 / 59 / 31 |
| 28 | 10,100 / 709 / 606 | **2,590** / 61 / 40 | **15,500** / 147 / 119 |
| 29 | 4,430 / 812 / 504 | 512 / 125 / 51 | 5,640 / 905 / 665 |

- **Block 11's feed-forward layer writes the large value, at the first position alone.** Blocks 28
  and 29 take most of it away again. Between them the first position's stream holds about 26,000
  and no other position's passes 600.
- **It is not only the stream.** That layer's output and its gated product hold the same position's
  values. In the integer model each of those tensors has one scale, set by the first position.
  The integer model's stream is at scale 0 from block 11 to block 27: a step of 1, for values that
  are mostly below 100.
- **The other positions have a smaller one.** A few values reach 600 to 900, in blocks 2 to 9 and
  at the end, where 99.99% are below 90 and below 670. Sixteen bits hold these with a step of
  1/32.
- **What the first position gives the others is ordinary.** Its normalized values, its keys and
  its values are no larger than the other positions': after the normalization its largest is 1.3
  to 6.3 from block to block, where the others' is 1.3 to 12. So a constant for it sits in a
  tensor without changing its scale.

### The weights

Of the 134 million weights in the model's convolutions, as step 1 quantized them to int8:

| | Share of weights |
| --- | ---: |
| Zero | 7% |
| −1, 0 or 1 | 20% |
| Below 4 in size | 44% |
| Below 8 | 74% |
| Below 16 | 94% |
| 64 or more | 0.013% |

One weight in eight thousand sets the scale, and three quarters of the rest have three bits or
fewer.

### The simulations

The real model, with only its weights and its stream rounded, by `measure_smollm2.py simulate`.
These say what a remedy can give at most, not what an integer model with it would score. "Apart"
is the stream with the first position held at a scale of its own, which is what remedy 1 comes to.

| Weights | Stream | Same top token | Perplexity |
| --- | --- | ---: | ---: |
| exact | 16 bits (today) | 91.1% | 1.83 |
| exact | 20 bits | 99.4% | 1.75 |
| exact | **16 bits, apart** | **99.8%** | 1.76 |
| exact | 12 bits, apart | 95.1% | 1.78 |
| int8, one scale a tensor (today) | 16 bits, apart | 84.4% | 1.97 |
| int8, one scale a row | 16 bits, apart | 94.9% | 1.76 |
| int8, one scale for each 32 weights | 16 bits, apart | 96.5% | 1.76 |
| 10 bits, one scale a tensor | 16 bits, apart | 95.5% | 1.77 |
| **12 bits, one scale a tensor** | **16 bits, apart** | **99.0%** | 1.75 |
| 12 bits, but int8 for the feed-forward layer's output | 16 bits, apart | 88.6% | 1.90 |
| 12 bits, but 10 for the feed-forward layer's output | 16 bits, apart | 96.7% | 1.77 |
| 14 bits, but 10 for the feed-forward layer's output | 16 bits, apart | 96.4% | 1.77 |

The real model's perplexity is 1.75.

### What the prover assumes

Read in the code for this plan, in Python and in Rust.

- **A weight is a number in a column that the commitment fixes.** Nothing in the constraints looks
  a weight up, splits it into bytes or checks its range. That a weight is int8 is in the types, in
  the checks of the files, and in the quantizer.
- **The accumulator's bound already uses the weights as they are.** For an input of b bits it is
  2^(b−1) times the largest row's sum of sizes, plus the bias, and with the rescale's rounding it
  has to stay under 2^29. A wider weight is a larger number in the same bound.
- **A rescale's shift is one number for a table of rows**, and it is built into the constraint and
  into how the remainder is split into bytes. A shift for each output channel has no precedent in
  the prover.
- **The wide layer normalization reads a value by its two bytes.** A stream of 20 bits would need
  a third.

How much room each layer has, from the model as quantized, with int8 weights:

| Layer, in each block | Reads | Largest accumulator | Room for wider weights |
| --- | --- | ---: | --- |
| Query, key, value | the normalization, int8 | 2^20.7 | 7 bits more |
| Attention's output | the softmax's average, int8 | 2^20.9 | 7 bits more |
| Gate, up | the normalization, int8 | 2^20.9 | 7 bits more |
| **The feed-forward layer's output** | **the gated product, 14 to 16 bits** | **2^28.0** | **none, as it is** |
| The model's output layer | the normalization, int8 | 2^19.9 | 8 bits more |

The room is to 2^28, which the quantizer keeps to for a layer it widens. Six of the seven have
room for 12-bit weights and more. The seventh reads a wide tensor, and its
weights and its input share one bound: [below](#the-layer-with-no-room).

## Remedy 1: the first position as a constant

**No change to the spec, to a file format or to the prover.** It is a different way of writing the
model in `examples/smollm2.py`.

**Why it is the same model.** A token reads itself and the tokens before it. The first token reads
itself alone. So everything the model computes at the first position depends on the first token
and on nothing else. SmolLM2's chat template begins every text with `<|im_start|>`, id 1. With
that token fixed, the first position is the same for every text, and it is known when the model is
committed.

**What the other positions need from it.** Only its keys and values in each block's attention.
Those are computed from the stream's normalization at the first position: 576 numbers a block.

**As written**, with layers the package has:

```python
# x is the stream at positions 1 to T-1. self.first is this block's constant: the real model's
# normalized stream at position 0, after <|im_start|>, of shape (576, 1, 1).
h = self.attn_norm(x)
seen = real.concat([real.constant(self.first, h), h], axis="positions")   # T positions
q = real.rotary(real.conv2d(h, self.query), ...)       # the queries of positions 1 to T-1
k = real.rotary(real.conv2d(seen, self.key), ...)      # the keys of positions 0 to T-1
v = real.conv2d(seen, self.value)
scores = real.channel_dot(q, spread(k), groups=9)      # T-1 queries by T keys
average = real.softmax_average(scores, spread(v), mask=..., shape=(1, T - 1))
x = real.add(x, real.conv2d(average, self.out))
# The feed-forward layer, as now, on positions 1 to T-1 alone.
```

The 30 constants are computed once, by the real model reading the one token, when the weights are
loaded. The package already takes a channel dot of fewer queries than keys, a mask that is not
square, and a join of a constant with a computed tensor along the positions.

**What changes for whoever uses it**

- The model reads T−1 ids: the text without its first token. The example refuses a text that does
  not begin with `<|im_start|>`.
- The statement reads: *the committed model, reading these ids after `<|im_start|>`, gives these
  scores at positions 1 to T−1.* The first token is part of the commitment, as the weights are.
- The scores at the first position are no longer given. They are the model's guess at the second
  token, which is always part of the prompt.
- A text that begins with another token needs another commitment. Every chat model's template
  begins with one fixed token, so this is not special to SmolLM2.

**What it costs.** Thirty constants of 576 int8 values, and a join in each block. One position
fewer in every tensor.

**Why it should work.** The paper on massive activations found that their values hardly change
with the input and act as fixed biases. Here that is exact, not approximate, because the position
reads one fixed token.

**Not known**

- What the integer model then scores. The simulation rounds the stream alone. Step 1 measures it.
- Whether the smaller large values at other positions cost anything at 16 bits. The simulation,
  which has them, says not.

## Remedy 2: weights of up to 12 bits

**A change to the quantization spec and to a file format.**

**The change.** A weight tensor of a convolution or a dense layer has a width, from 8 to 16 bits.
It still has one scale. Int8 is what every weight tensor is unless the model says otherwise, so
every model made until now is unchanged, and so is its commitment.

**What does not change**

- **The constraints.** A weight is a number in a committed column, whatever its width.
- **The bound's formula and its limit.** A layer whose bound fails is refused, as now.
- **The bias**: int32, at the scale of the weights times the input's. Its numbers grow with the
  weights' scale and count in the same bound.
- **Embedding tables, constants, layer normalization's gains and the softmax's table.**
- **Tensors' widths**, and everything of v1.

**What the quantizer does.** `st.quantize(..., weight_bits=12)` gives each layer's weights the
widest width up to 12 that its bound allows. Left out, weights are int8.

### The layer with no room

The feed-forward layer's output convolution reads the gated product at 14 to 16 bits, and its
accumulator is already at 2^28. Each bit more of weight is a bit less of input. Three ways, to be
chosen by measurement in step 2:

- keep that layer's weights at 8 or 10 bits and the rest at 12;
- narrow the product it reads, as the quantizer already does to fit a bound;
- some of each.

**It is the layer whose weights matter most.** Simulated, with every other layer at 12 bits: its
weights at int8 give 88.6%, at 10 bits 96.7%, and at 12 bits 99.0%. So keeping it narrow is the
costly way, and the bar is still passed at 10 bits.

From its rows' sums, block by block, what its input may have:

| Its weights | Its input, the gated product |
| --- | --- |
| int8 (today) | 14 to 16 bits |
| 10 bits | 12 to 14 bits |
| 12 bits | 10 to 12 bits |

The product of two int8 values has 15 bits. For Laya, keeping 13 of them cost nothing. With remedy
1 the product no longer holds the first position's values, 3,160 in block 11 where no other
position's passes 8, so in the blocks that had them the same bits reach further down. What a
product of 10 to 12 bits costs here is not known, and the simulation does not round it.

### Formats

**For the owner: these are format changes**, and the spec's name changes with them.

- **`model.json`**: `quantization` is `tinystark-quant-v2` for a model with any weight wider than
  8 bits, and what it was for every other model. A convolution or dense layer may have
  `weight_bits`, from 9 to 16, and has int8 weights without it.
- **`weights.npz`**: a weight array with `weight_bits` is int16. A file with a weight outside its
  stated width is refused, by Python and by the prover.
- **`witness.npz`, `io.npz`, `proof.bin`**: unchanged.
- **`commitment.json`**: unchanged in form. A layer's shift is larger, by as many bits as its
  weights are wider.
- **The arithmetizer's name**: proposed to stay, since no constraint changes and every existing
  commitment stays what it is. The released prover refuses a file with `weight_bits`, since it
  refuses a field it does not know.

### In the prover

No new constraint, so no new table. The changes are in how a model is read and held:

- a weight is held in 16 bits in place of 8, in the model's types and in the functions that give a
  weight to a column;
- the reader of `weights.npz` takes int16 where `weight_bits` says so, and checks each weight
  against its width;
- the bound, which already works in 64 bits, takes the wider type.

**Tests, in the same change.** No constraint is new, but each new check gets its refusal:

- a weight outside its stated width, in Python and in Rust;
- an int16 array where no width is stated, and an int8 array where one is;
- a layer whose bound fails with wide weights;
- a proof of a run made with other weights of the same width;
- the commitment of every model in the repository, byte for byte what it was.

It gets the full treatment, with each new check removed in turn to see its test fail.

### What it costs

An estimate. A layer's shift grows by 4 bits with 12-bit weights. The remainder of a rescale is
held in bytes, one for each 8 bits of shift. Of this model's 211 convolutions, 163 have shifts of 5
to 8 today and would pass 8, so each of their rescale rows gains one byte and its lookup. In
ModernBERT's shape rescales were about half of a block's cells, and a byte is one column among many
in a row. So a few percent more cells; measured in step 4. The files of wide weights are twice the bytes.

## What was weighed and not proposed

| Way | Why not |
| --- | --- |
| A stream of 20 bits | The wide layer normalization reads a value by its two bytes and proves a root from their sums. A third limb is a new gadget, and the readers of every wide tensor would need new bounds. It gives 99.4% for the stream where remedy 1 gives 99.8% and changes nothing in the prover. It also leaves the feed-forward layer's write and product, which hold the same large value. |
| A scale for each row of weights | The shift of a rescale would differ by output channel. It is a constant of a table today, in the constraint and in how the remainder is split. It needs new columns, a new proof that the remainder is below a power of two that varies, and a bound for each row. It gives 94.9% where 12-bit weights give 99.0%. |
| A scale for each row, with no prover change | A convolution can be split into one for each shift and joined again. That is several convolutions in place of one, with the channels put in order of shift, for the same 94.9%. Not tried. |
| A scale for each 32 weights | What published 8-bit language models use. 96.5%. A row's sum would mix scales, so each group would need a sum and a shift of its own: a larger change than a row's. |
| Two int8 convolutions added, the second holding what the first rounds off | No spec change, and twice the convolutions and rescales of every block. |
| 16 bits for every weight | The bound has room in six layers of seven, but 12 bits already give 99.0%, and the last four bits would be another byte of remainder in every rescale. The spec allows up to 16; the quantizer is asked for 12. |
| The system prompt as constants too | Every text here begins with the same 24 tokens. Holding them all as constants would shorten every proof, but it ties a commitment to one system prompt. Not needed for accuracy. |
| Cutting the large value off | Step 1 measured it: the model then picks the real model's token at 0.2% of positions. |

## Steps

Each ends with its tests passing and a report. Steps 1 and 2 are Python only, with no CI.

**1. The first position as a constant.** No spec change.
- `examples/smollm2.py` written as [above](#remedy-1-the-first-position-as-a-constant), and its
  tests: held to the same numpy model at positions 1 to T−1, and to tinygrad's `Transformer` with
  the published weights.
- Quantized as in step 1 of the other plan, on the same 48 texts, with `max_bits=16`.
- Measured on the same 50 held-out texts: agreement, perplexity, and each tensor's scale and error
  beside what they were.
- This step alone is not expected to pass the bar: int8 weights hold it near 84%.

**2. Wide weights in Python, and the measurement.** The spec change, where it can still be
measured before the prover knows it.
- The spec's text, the reference arithmetic, the quantizer's `weight_bits`, the export and the
  file checks, with their tests.
- The integer model quantized with remedy 1 and wide weights, and **measured against the bar**.
- The layer with no room settled by measurement: its weights' width against its input's.
- **If the bar is missed, the plan stops here** with what the measurement shows is left.

**3. Wide weights in the prover.** The full treatment.
- The types, the reader and its checks, and the tests listed above.
- The prover's own tests and the whole Python suite.
- One pull request, for steps 1 to 3 together.

**4. One text proved, and the documents.**
- The text of step 2 of the other plan, proved with the new model: time, memory, proof size,
  beside 130 seconds, 24.6 GB and 21 MB.
- Twenty replies read again beside the real model's.
- `LANGUAGE_MODELS.md`, the notes and `QUANTIZER.md` brought up to date.

## Exit test

- The integer model's top token is the real model's at 85% or more of the 2,901 held-out reply
  positions, and its perplexity is within 15% of the real model's: the bar of the other plan.
- One text proves and verifies with it, and a changed score, a changed token and another text's
  proof are refused.
- Every model in the repository has the commitment it had.

## Cost

- **CI:** one pull request and its merge. Two runs.
- **This machine:** quantizing takes about 21 minutes each time, and steps 1 and 2 quantize two to
  four times. The prover's tests and the Python suite once each, in step 3.
- **No download.**

## Risks and things not known

- **The simulation is an upper limit.** It rounds weights and the stream and nothing else. Step 1
  of the other plan found about 3 points lost in the other tensors. Some of that was the first
  position's doing, in the feed-forward layer's write and product; how much is not known.
- **The layer with no room** may hold the score down, if neither narrowing its input nor keeping
  its weights narrow is free.
- **The bias.** With wider weights a bias is a larger integer. This model's convolutions have no
  biases; a model that has them may meet the bound sooner.
- **Other models may differ.** A model whose large values are at other positions than the first
  would not be helped by remedy 1. As the paper is remembered here, it finds them at the first
  token in the models it reads, and at the first delimiter as well in some. It was not read again
  for this plan.
- **Quantizing 50 texts ran out of memory** in step 1, and 48 did not. Not looked into here.

## Not in this plan

- The top choice, step 3 of the other plan. It comes after, and should be designed for the model
  this plan ends with.
- A warning from the quantizer that one position sets a tensor's scale.
- A stream wider than 16 bits, and a scale for each row or group of weights.
- The fixed system prompt as constants.

## Decisions for the owner

1. **Remedy 1**: the first token fixed in the commitment, and the first position held as
   constants. *Recommended.* It changes what a proof states by one fixed token.
2. **Remedy 2**: wider weights at one scale, not a scale for each row. *Recommended.*
3. **The spec and format changes** [listed above](#formats): `tinystark-quant-v2`, `weight_bits`
   in `model.json`, int16 weight arrays in `weights.npz`. *Needed for remedy 2.*
4. **The widths.** *Recommended:* the spec allows 8 to 16, and the quantizer is asked for 12.
5. **The arithmetizer's name stays**, since no constraint changes. *Recommended*, to be confirmed
   when step 3 shows that every existing commitment is unchanged.
6. **The bar**: 85% and 15%, as before. *Recommended.* The simulation suggests the result will be
   well above it; a higher bar could be set once step 2 has measured.

## Sources

- The measurements: `tools/measure_smollm2.py simulate`, the model step 1 quantized, and a probe
  of the real model's sizes written for this plan and not kept. Their figures are in
  `docs/measurements/language_models.jsonl`.
- Massive activations: Sun, Chen, Kolter and Liu, [arXiv 2402.17762](https://arxiv.org/abs/2402.17762).
- Wide tensors, and what was weighed there: [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md).
