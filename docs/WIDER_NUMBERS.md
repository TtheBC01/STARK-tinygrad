# Wider numbers: a plan

A plan for milestone 25, drafted on 2026-12-19 from a simulation,
[`tools/simulate_widths.py`](../tools/simulate_widths.py), whose results are below. The owner agreed
to it, and it was built in the six steps it lists: each has a report below, and where the build
differs from the plan the report says so. The exit test is
[Step 6](#step-6-the-exit-test).

## The short version

Milestone 24 can prove Laya's encoder, and step 2 of it found that the int8 model is a poor copy of
the real one: it picks the real model's option on 75%, 62% and 36% of yes-or-no, choice and score
questions. A proof of it would be about the wrong model.

A simulation on Laya's weights says what is wrong, and it is narrow:

- **Three kinds of tensor need 16 bits**: the residual stream, what the attention and the
  feed-forward layer write into it, and the gated product. With those at 16 bits and everything
  else at 8, the simulated model picks the real model's option on 93%, 96% and 89% of the
  questions, and on 97%, 96% and 89% with int8 weights as well. With everything at 16 bits it is
  96%, 98% and 96%.
- **Twelve bits is no better than eight.** The stream holds values up to 31,900 beside ordinary ones
  of about 10. It takes 15 bits to hold both.
- **Eight-bit weights are fine**, as are 8-bit attention scores, queries, keys and values.
- **More than 16 bits buys nothing**, and a scale for each channel does no better than 16 bits at
  one scale.

So the proposal is small in what it adds to the spec: **a tensor may be up to 16 bits wide, and a
scale may be below zero.** In the prover that is one new gadget, a layer normalization that reads a
16-bit tensor, and changes of bounds and table sizes elsewhere. The estimate of the cost is 6 to 8%
more cells for a block of ModernBERT.

The order proposed is the one milestone 24 used: the spec and the Python first, then the measurement
of the real integer model on Laya's weights, and the prover only if that passes.

## What step 2 found

From [`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-2-the-measurement). On 460 questions of
128 tokens, held out from calibration:

| Type | Real model right | Int8 picks the real model's option |
| --- | ---: | ---: |
| Yes or no (190) | 81% | 75% |
| Choice of 4 (130) | 90% | 62% |
| Score of 4 or 5 levels (140) | 59% | 36% |

The residual stream's error passed 60% by the ninth layer of 28. The causes it named: very large
values from the tenth layer on; a layer normalization whose bounds leave no room, at 1,024
channels, for a larger number on a large channel; and values past 127, which the spec cannot hold,
since a scale cannot be below zero.

## What was measured for this plan

**How.** `tools/simulate_widths.py` runs Laya in real numbers, as `examples/laya.py` has it, and
rounds chosen tensors to the grid an integer of a given width would hold, saturating at its ends.
Each tensor's scale is the power of two of least error on 32 calibration questions, as
`st.quantize` chooses. The model so rounded is compared with the same model unrounded, on the 460
questions of step 2.

**What it is not.** It is not the integer model. Layer normalization, the softmax and the rescales
are computed in floating point from the rounded values, and the weights are exact unless asked
otherwise. It measures what the widths cost and leaves out what the integer gadgets cost on top.
One check on it: with every tensor at 8 bits it gives 67%, 27% and 20%, where the real int8 model
of step 2 gave 71%, 31% and 23% without numbers for the channels. So the widths account for the
loss, and the gadgets added nothing that shows at that level.

Each tensor is of one class, by what writes and reads it:

| Class | What it is | Read by |
| --- | --- | --- |
| stream | The residual stream: the outputs of its adds | Adds, layer normalizations |
| branch | What a convolution writes into the stream: an attention's or a feed-forward layer's output | Adds |
| product | A gated feed-forward layer's product | The layer's output convolution |
| scores | Attention scores | The softmax |
| conv | Queries, keys, values, and the feed-forward layer's two halves | Rotary, the scores, the product |
| norm, rotary, softmax | The other outputs of those layers | Convolutions, the scores |

**Which classes need more than 8 bits.** The share of questions on which the rounded model picks
the unrounded model's option. With 130 to 190 questions of a type, one question is 0.5 to 0.8
points, and differences under about 4 points mean nothing.

| Widths | Yes or no | Choice | Score |
| --- | ---: | ---: | ---: |
| Everything 8 | 67% | 27% | 20% |
| Everything 12 | 33% | 27% | 21% |
| Everything 16 | 96% | 98% | 96% |
| 8, with the stream 16 | 55% | 78% | 39% |
| 8, with the stream and branches 16 | 85% | 78% | 43% |
| **8, with the stream, branches and product 16** | **93%** | **96%** | **89%** |
| The same, and scores 16 | 96% | 96% | 89% |
| 16, with the stream and branches 8 | 67% | 27% | 20% |
| 16, with the product 8 | 86% | 76% | 44% |
| 16, with the scores 8 | 97% | 99% | 95% |
| 16, with conv 8 | 95% | 95% | 85% |
| 16, with norm, rotary and softmax 8 | 97% | 95% | 97% |

With the stream, branches and product at 16 bits, how often the rounded model is right is 78%, 92%
and 59%, against the real model's 81%, 90% and 59%.

**Whether more would help.** With the stream, the branches and the product widened and the rest at 8:

| Widths | Yes or no | Choice | Score |
| --- | ---: | ---: | ---: |
| All three at 16 | 93% | 96% | 89% |
| The product at 24 | 96% | 98% | 89% |
| All three at 24 | 95% | 96% | 86% |
| All three at 16, and conv at 12 | 97% | 95% | 93% |
| All three at 24, and conv at 16 | 97% | 98% | 94% |
| A scale for each channel, 8 bits | 87% | 92% | 63% |
| A scale for each channel, 12 bits | 95% | 97% | 91% |
| A scale for each channel, 16 bits | 95% | 97% | 91% |
| Stream and branches 16, the product 8 with a scale for each channel | 94% | 95% | 90% |

**Weights.** With every weight matrix rounded to int8 at one power-of-two scale, as the spec has
it: 98%, 98% and 94% with every tensor at 16 bits, and 97%, 98% and 87% with the three classes at 16
and the rest at 8. The same within the noise as exact weights. A scale for each row, and 12-bit
weights, are no better.

**The proposal as it would be built**, with int8 weights, the stream and branches at 16 bits, and
the product as the integer model would hold it, the exact product of its two int8 inputs less some
of its lowest bits:

| The product | Yes or no | Choice | Score |
| --- | ---: | ---: | ---: |
| Exact, 15 bits | 98% | 95% | 87% |
| **Less 2 bits, 13 bits** | **97%** | **96%** | **89%** |
| Less 4 bits, 11 bits | 95% | 97% | 81% |

**Where the large values are.** In a few channels, at many positions, as the paper on massive
activations describes for language models:

- **The stream.** Its largest value is about 70 after two blocks, 1,400 after six, 2,900 after
  ten, 11,000 after sixteen and 31,900 from the twentieth on. Eight of its 1,024 channels carry
  them: one reaches 31,900, the next 11,000, and the median channel's largest value is about 70,
  with a root mean square of about 14. A third of the positions have them, at a few particular
  tokens, the separator among them.
- **The product.** In each block 2 to 6 of its 2,624 channels reach the hundreds or thousands,
  where the others stay below about 25 and are typically a few tenths.
- **The branches.** A feed-forward layer's output writes them: its row for the largest channel has
  weights of up to 3.6, where a typical row's largest is 0.3, and it reads the product's large
  channels.

## What the measurements say

1. **The stream, its branches and the product must hold about 15 bits.** Their values span from a
   fraction to tens of thousands in one tensor. Nothing else needs to change for agreement near
   90% or better.
2. **Sixteen bits at one scale is enough, and simpler than a scale for each channel.** A scale for
   each channel needs 12 bits to do as well, so it would need wide tensors too. It would also have
   to be folded into weights, as the numbers for a stream's channels are now, and that fails here:
   the row that writes the largest channel would be divided by about 500, and its weights, ten
   times a typical row's, would round to nothing.
3. **The stream has no room left at 16 bits.** Its largest value on the calibration questions is
   31,903, and a 16-bit integer at scale 0 holds 32,767. A scale below zero must be allowed.
4. **Weights stay int8.**
5. **What is left after widening is a few points**, mostly on the score questions, from the other
   8-bit tensors. It is not proposed to chase them now: see
   [Not in this milestone](#not-in-this-milestone).

## The proposal

Two changes to the quantization spec, which would become `stark-tinygrad-quant-v1`. Every model of
v0 is a model of v1 that computes what it did.

### 1. A tensor has a width, from 8 to 16 bits

A tensor of width b holds integers from −2^(b−1) to 2^(b−1) − 1. Int8 is b = 8, and is what every
tensor is unless the model says otherwise. A tensor's width is part of the model, beside its scale.

**What writes a wide tensor**: any operation that ends in a rescale. Its saturation is at the
tensor's bounds in place of −128 and 127:

```text
y = table[min(max(q, −2^(b−1)), 2^(b−1) − 1)]
```

The table has 2^b entries. For a wide tensor it will nearly always be the identity.

**What reads a wide tensor**:

| Reader | What changes |
| --- | --- |
| Convolution, dense layer | Its accumulator bound takes each input at up to 2^(b−1) in place of 128. A layer whose bound then fails is refused, as now. |
| Add | The same: its bound on the two shifted inputs. |
| Layer normalization | A gadget of its own: [below](#3-layer-normalization-of-a-wide-tensor). |
| Join, part | A copy: what it writes is as wide as what it reads. |
| Everything else | Reads int8 alone, as now: a product, a rotary, a channel dot, a softmax, a pooling. |

**As proved.** A rescale table already saturates and looks its result up in an activation table.
The bounds of the saturation become a parameter of the table, and the activation table has 2^b
rows in place of 256. That lookup is, as now, what says the value is in range. A table of 65,536
rows is small beside a block's: about half a million cells, in a block of 240 million. Nothing
changes in the matmul check: it proves a sum over the field, and a wider input is a larger number
in a bound that is computed from the actual weights.

**For Laya** the quantizer would make wide:

- the outputs of the stream's adds, at 16 bits;
- the outputs of the two convolutions that write into it in each block, at 16 bits;
- the gated product, at 13 bits. Its reader is the feed-forward layer's output convolution, of
  2,624 inputs. With Laya's int8 weights its accumulator stays below 2^27.2 for inputs of 13 bits,
  inside the bound of 30. At the product's full 15 bits it could reach 2^29.2, a bit past it. The
  product of two int8 values has 15 bits, so 13 keeps all but its lowest two, which the
  simulation finds costs nothing.

The first tensor of the stream, the embedding's normalization, stays int8: the first block's
queries, keys and values read it. An add takes an int8 tensor and a wide one as it takes two
scales.

### 2. A scale may be below zero

A tensor's scale f is its number of fractional bits, and v0 requires f ≥ 0, so no tensor holds a
value past 127. In v1 f is any integer in a stated range, and a tensor at scale −3 holds multiples
of 8. Laya needs it for attention scores, which reach the thousands in its head, and for a stream
whose largest value passes 32,767.

**As proved**, nothing: the prover sees shifts, which are differences of scales and stay at least
1. The files hold a scale as a signed number.

### 3. Layer normalization of a wide tensor

The one new gadget. For the n channels of one position, x of 16 bits:

```text
m   = sum_k x[k]
Q   = sum_k x[k]^2
v   = n * Q − m^2
s   = isqrt(v) + 1
t   = max(0, bits(s) − 12)                 the position's shift
s'  = floor(s / 2^t)
N'  = round((n * x[k] − m) / 2^t)
y[k] = table[saturate(round(g[k] * N' / (s' * 2^shift)))]
```

With t = 0 this is the layer normalization of the spec now, with every channel's scale 1. The
shift t is what is new: it brings the divisor and the numerators down together where the
variance is large, so that the division's two sides stay inside the field. It costs a relative
error of about 2^−11 in the quotient, where an int8 output is 2^−7 at best. Step 1 chose
12 bits, not the 16 first written here: with 16 the division's bound left gains of 7 or 8 bits;
with 12 it leaves 12.

**Why it needs a gadget.** With n = 1,024 and 16-bit values, Q reaches 2^40 and v 2^50, where
the field has 31 bits and the gadget of milestone 20 allows 30 and 36. That is also why step 2
found no room for larger numbers on a stream's channels.

**As proved**: worked out in step 1, in [the design below](#the-wide-layer-normalizations-constraints).
In short, a row reads x by its two bytes and keeps three running sums of their products; the
root table proves s from those sums in bytes, as an integer wider than the field, and gives t
and s'; a row proves N' from the position's t, then divides as now.

An int8 tensor keeps the gadget it has. The output is int8 in both.

### What does not change

Weights, biases and the softmax's 8-bit weights. Rotary, the channel dot, the product's inputs, the
softmax and the embedding, which read and write int8. A model's public output, which stays int8.
The quantization of every model in the repository.

## Step 2: the measurement

The integer model of step 1, on Laya's weights, with `st.quantize(..., percentile="least error",
max_bits=16)` on 32 calibration questions of each type, measured on the same 460 questions as
milestone 24 at 128 tokens (`tools/measure_laya.py --numbers "" --max-bits 16`; 24 minutes on one
GPU, five of them quantizing each type).

| Type | Questions | Int8 (milestone 24) | Simulated (this plan) | Wide, step 1 | Real right | Wide right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yes or no | 190 | 75% | 97% | **93.2%** (177) | 81.1% | 80.5% |
| Choice | 130 | 62% | 96% | **93.8%** (122) | 90.0% | 90.0% |
| Score | 140 | 36% | 89% | **83.6%** (117) | 58.6% | 57.1% |

The "Int8", "Simulated" and "Wide" columns are how often the integer model picks the real model's
option. "Right" is against the questions' answers.

- **Two types pass the 85% the owner set, and score falls short by two questions** of 140: 119
  would be 85%. One question is 0.7 points there, and with 140 questions the measurement's own
  spread is about 3.
- **It is about 3 to 5 points below the simulation on each type.** The simulation rounded each
  tensor and nothing else. The integer model also has the integer layer normalization, the
  softmax's table of weights, and the rescales' rounding.
- **What the quantizer made wide**:
  - each block's two adds and the two convolutions that write into them, at 16 bits (61 adds and
    60 convolutions in all);
  - the gated products at 13 to 15 bits, as each one's reader allows; 2 of them at 16.

  Twelve attention scores (channel dots) got scales below zero. Every other tensor is int8, and
  no tensor saturates on more than 0.15% of its values.
- **Where the error is**: the stream's error, relative to its size, grows from 9% at the first
  block to between 50% and 65% in the last blocks of the encoder. The head's adds, after the
  encoder's final normalization, are at 10% to 35%. Every kind of tensor has errors of 20% to 50% of its size by the end. No single
  kind stands out, as the int8 stream did in milestone 24.
- **Probabilities**: the mean largest difference from the real model's is 0.06 for choice, 0.08
  for yes or no and 0.15 for score.

**Closing the gap on score, tried after the owner asked.** No cheap lever closes it, and the gap is
smaller than the measurement can see.

- **More calibration questions do not help**: with 32, 64 and 128 the wide model picks the real
  model's option on 117, 116 and 114 of the 140 score questions.
- **The softmax's 8-bit weights cost nothing.** Simulated with the spec's weights (keys below about
  1/510 of the largest weighing 0), score is 87.1%; simulated without them, 85.7%
  (`tools/simulate_widths.py --int-softmax`).
- **The same simulated model gave 89.3% before and 85.7% now**, five questions apart, from nothing
  but another run on the GPU: the order of float32 sums. The score questions' options are close
  enough that rounding moves several of them. So 83.6% and 85% are a question or two apart, well
  inside what moves between runs.
- **What would close it with room**: the earlier simulations put score at 85% with every tensor at
  16 bits except the outputs of the convolutions that read a normalization (the queries, keys,
  values, and the feed-forward layer's two inputs), and at 93% with those at 12 bits beside the
  wide stream. Their readers are the rotary, the channel dot, the softmax, an activation and the
  product, which this plan keeps at int8. Widening them is the item "16 bits everywhere" of
  [What was weighed](#what-was-weighed-and-not-proposed): a change to the spec beyond this plan,
  and four more gadgets in the prover.

The owner accepted these results, score's 83.6% included, and asked for the prover steps.

## Step 3: as built

The prover reads `stark-tinygrad-quant-v1` and proves a model with wide tensors, but for a layer
normalization of one, which is step 4, and a chain whose boundary is wide, which is step 5. Both
were refused with a message that said so until those steps.

- **The width is a table parameter.** A rescale table and an add table saturate at the width
  they hold, so operations of different widths go to different tables. The saturate gadget is the
  one of milestone 3 with −2^(b−1) and 2^(b−1) − 1 in place of −128 and 127.
- **A wide output is looked up in the identity on its width**, a table of 2^b rows, which is its
  range check, as an int8 output's activation table is. A model has one for each width its wide
  outputs have: Laya's are 13, 14, 15 and 16 bits, the largest of 65,536 rows.
- **An add's saturation distance is checked to the width of its wider input**: one byte for two
  int8 tensors, as before, and two for wide ones. A sum is past a bound of 8 bits or more by less
  than that.
- **The tables a verifier cannot check against the model say their widths.** A scaled add table
  has the widths of the two tensors it reads, so that the verifier can bound its shifts: an input
  of b bits by at most 29 − b, which is 21 for int8. A commitment names the spec its tables are
  of, and the verifier refuses one that names the other; the transcript binds that name.
- **What is new in the files is left out where it is int8**, so a model of v0 has the commitment
  it had, but for the arithmetizer's name.
- **Setup refuses** a tensor wider than its reader was made for, a wide tensor given to an
  operation that reads int8 alone, a join of two widths, and a wide output of a whole model.
  Each operation in `model.json` takes its widths from the tensors it reads and writes, so a
  width changed there alone is another model, not a broken one.

## Step 4: as built

The layer normalization of a wide tensor is proved as the section below designs it, in the layer
norm and root tables, each with `wide: true`: a model's wide layer normalizations share tables of
their own, and an operation's two tables must be of one kind, which the verifier checks.

- **A position's values reach its elements in two tuples of the bus**, from the root table to the
  element rows: the offset sum and the three sums of the bytes' products, and the divisor with 2^t,
  2^max(0, t − 9) and ⌊2^(t−1)⌋. A tuple holds five values. Each element row holds 2^(15−t) too,
  and proves it from 2^t: their product is 2^15, which has one answer where 2^t is a power of two
  up to 2^15, as the root table sees to. 2^18 / B_t is 2^max(0, t − 9), and the bound's check is
  N' · 2^max(0, t − 9) + 2^18 below 2^19, the design's (N' + B_t) · (2^18 / B_t) multiplied out.
- **A carry of the root's equation is held with an offset of 2^14, in 15 bits**: what the design's
  bound of 2^14 in size takes. A column with 2,047 channels reaches about 2^21.4, and its carry
  about 2^13.4.
- **A padding row** of the layer norm table is a position of one zero divided by one, and of the
  root table the root of zero shifted by nothing: every equation holds there with real lookups.
- **The witness is as step 1 wrote it**: each position's sum, sum of squares and root. The prover
  works from the bytes of the elements, and does not use the sum of squares.
- **The tests** forge each value in turn with everything else following it, laid out as the field
  holds it, so that only the check meant to see the forgery can: a false byte, a false sum of any
  of the three, a false root, another shift than the position's at each edge, the second quotient
  2^(31−t) away at t = 14 in a position of 1,500 channels, and a false quotient where it saturates
  and where it does not. Then, for each equation, a forgery that breaks it alone, with the value it
  ties given as an adversary would: an element that is not its bytes, a running sum off inside a
  position, a row holding another divisor or shift than its position, a sum off with its root
  following, a remainder of 2^t or more, a bound that is not the numerator's, distances given as
  zero, a false root with its distances in range, selectors that are not bits (−2, 7, −7 and 2 on
  shifts 1 to 4 give every value a shift gives), a divisor or shifted divisor not from the root,
  and a shifted divisor below its least.
- **The searches for second answers**, at t = 14 with 1,500 channels: a numerator 512 · 2^17 more
  with a remainder 512 less has its bound by the shift one more than the honest one's modulo p,
  and with gains that are multiples of 16 a quotient whose division holds; the numerator's range
  refuses it. A remainder `s · 2^30` modulo p, whose scaled copy `s` is below 2^15, never comes with
  a numerator and a bound in range but the honest one's: the search finds none, so at that shift
  the remainder's own range check is not what refuses one. It stays, as the design has it.
- **Each condition removed in turn.** Of the 21 equations and 20 sets of range lookups, all but
  seven are each the only thing that refuses one of the tests' forgeries. The seven are range
  checks on values that other checks tie down as well: the element's shift remainder (the search
  above finds no forgery without it), the root's remainder (the same argument), and the four bytes
  of the three sums, of the offset sum and of the root. Without one of those five the limbs could
  be field elements that still recompose to the value the bus carries; whether some choice of them
  satisfies all eight columns of the equation in bytes with carries in range has not been searched,
  and no test refuses such a forgery. They stay, as the design has them.

## Step 5: as built

A chain may be cut at a wide tensor. Its segments are proved as they were; what is new is at the
boundary between two of them.

- **A segment may begin or end at a wide tensor.** Its commitment's `public_input` or
  `public_output` has `bits`, left out where it is 8, and a segment with a wide end is of v1. So a
  chain's commitment gives each boundary's width, and two segments fit only if the writer's width
  is the reader's.
- **A whole model's input and output stay int8**, or its input token ids, as the spec says. Setting
  up a single model refuses a wide end, and a chain's commitment refuses one at the chain's ends.
- **The verifier checks a wide public value against its width**, as it always checked an int8 input.
  For a segment's output this is also proved, by the lookup of what wrote it. For a segment's
  input it is not: a test proves the segment after a boundary of 12 bits on an input of 2,048, and
  the proof is accepted but for this check.
- **The transcript binds a wide public tensor with its width**: the word `wide`, the width, and
  each value in 16 bits. Int8 values are bound as before.
- **A chain's proof holds a wide boundary as a `Wide` link**, its elements as 16-bit values, which
  makes the file version 2. A chain whose boundaries are all int8 keeps version 1 and its bytes. The
  verifier refuses a boundary in the other form than its width's, even where its values would fit,
  and a value past its width.
- **`io.npz`** holds a wide public tensor as int16, read only inside its width, and `witness.npz` a
  wide input the same way. `st.segment` and `st.run_chain` already handled wide boundaries, from
  step 1.
- **The tests** prove chains with boundaries of 12 and 16 bits, in Rust and through the package's
  own functions, and refuse: a wide boundary given as int8, both where its values are cut and
  where they fit; an int8 boundary given as 16-bit values; a value past a boundary's width, at the
  chain and at each segment alone; a segment proved on an input past its width; a commitment whose
  widths do not fit, or whose chain ends are wide; a segment's commitment with another width for an
  end, which its values fit; a proof whose version is not its boundaries'; and an `io.npz` of the
  wrong type or past a width.
- **Each condition removed in turn.** Of 21, 20 are each caught by a test. The one that is not is
  the word `wide` in the transcript: the commitment fixes each end's width, so no statement can be
  read in the other form, and the word is there only to keep the two encodings apart. It stays.

## Step 6: the exit test

On 2026-12-19. Each item of [the exit test](#exit-test), in turn.

**A small model with every kind of wide tensor.** `tests/test_wide_chain.py` takes the small Laya
of `tests/test_laya.py`, with random weights: four blocks of 32 channels and the head, at 12 tokens.
It is quantized with `max_bits=16`, which makes its adds, the convolutions that write into them and
its gated products wide, and its layer normalizations read the wide stream. Cut at an int8 tensor and
at three wide ones into five segments, it is set up, run, proved and verified on the command line for
two inputs, and gives what `st.evaluate_batch` gives. Other ids, or another output, are refused. The
chain's proof is of version 2.

**Laya, with its own weights, on the 460 questions.** The integer model is the one step 2 measured:
nothing in the package's integer functions or its quantizer has changed since, only the
arithmetizer's name in the files. So step 2's 93.2%, 93.8% and 83.6% stand. For yes or no it was
measured again, from a new quantization (`tools/prove_laya.py --agreement`): 177 of 190, 93.2%, as
step 2 had it.

**One question through Laya's real weights, proved.** `tools/prove_laya.py` quantizes Laya's yes or
no model as step 2 did, on 32 calibration questions at least-error scales with `max_bits=16`: 149 of
its 480 tensors are wide, 123 at 16 bits, 11 at 15, 12 at 14 and 3 at 13. Setup took every segment as
the quantizer made it. The chain has eight segments: the first ends after the embedding's
normalization, at an int8 tensor, as `measure.rs` cuts ModernBERT's shape, and the other six cuts are
on the wide stream, near equal shares of the rest. The question is the first held-out one of its type,
taken as it came, at 128 tokens:

| | |
| --- | --- |
| The real model's option | the second of two, at 0.984 |
| The integer model's option | the second, at 0.971 |
| The proved output's option | the second, which is also the question's answer |
| Quantize, on one GPU | 382 s |
| Set up the chain | 19.5 s |
| Run it | 15.5 s |
| Prove | 130 s |
| Verify | 0.6 s, and another output is refused |
| The chain's proof | 17.4 MB, of version 2 |
| Peak memory of a prover process | 20.6 GB |

On a 16-thread desktop processor, with the `unreviewed-draft-1` parameters. This is the item milestone
24 could not do. It is one question: it shows the whole path works on the real model, not how often
the proof's option is the real model's, which is the agreement above.

**ModernBERT-large's shape, measured again.** `measure.rs` gained `modernbert:...:wide`, the same
shape with Laya's widths: the stream, its adds and the two convolutions that write into it at 16 bits,
the gated products at 13 and 14 bits in turn, and the layer normalizations of the stream wide. Random
weights, but those of the convolution that reads a product are at most 8 in size, so that it fits its
bound at that width, as Laya's trained ones do. With `unreviewed-draft-1`, on 16 threads, beside
milestone 24's int8 measurement of the same shape:

| Tokens | Widths | Segments | Cells | Prove | Prepare | Witness | Verify the chain | Proof | Peak, the largest segment |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | int8, milestone 24 | 8 | 5.6 billion | 112 s | 18 s | 45 s | 0.43 s | 12.0 MB | 17.2 GB |
| 128 | wide | 8 | 6.4 billion | 121 s | 17 s | 42 s | 0.45 s | 14.2 MB | 19.9 GB |
| 512 | int8, milestone 24 | 29 | 28.3 billion | 745 s | 83 s | 184 s | 4.3 s | 52.5 MB | 31.2 GB |
| 512 | wide | 29 | 30.9 billion | 810 s | 85 s | 174 s | 4.4 s | 70.0 MB | 35.3 GB |

At 128 tokens the chain's output is the whole model's; at 512 the comparison is not made, as in
milestone 24. The raw numbers are in [`measurements/m25.jsonl`](measurements/m25.jsonl).

So the shape stays under 40 GB at 512 tokens. Proving takes 8 to 9% longer. The proof grows by 18
and 33%: the boundaries, which are twice the bytes, and the segments' proofs, of more columns. **The cells grow by 15% at 128 tokens
and 9% at 512, where the plan estimated 6 to 8%.** At 512 the attention, which stays int8 and grows
with the square of the tokens, is more of the whole. On four blocks at 128 tokens proved as one, by kind of table: the layer normalizations add 7.3
points, close to the plan's 6; the rescales 5.7, where the plan expected about nothing: a rescale's
values are range-checked in byte limbs, and a wide output, or the larger accumulators of the
convolution that reads a product, take more of them; and the products 1.1.

## The wide layer normalization's constraints

Written in step 1, before any of it is built: the prover steps build it as it stands here, or
change this first. The searches for second answers in
[`tests/test_second_answers.py`](../tests/test_second_answers.py) (the tests named `wide`) try
each part against every other answer its equations allow. A part changed here must be changed
there by hand.

Every value below is an integer in a range that a lookup checks, and every equation is one whose
two sides are far below p = 2^31 − 1 for values in those ranges, so that it holds over the
integers. Where that takes more than one check, it says why.

**Offset.** The rows work with z = x + 2^15, from 0 to 2^16 − 1, in place of x. The variance and
the numerators do not change: n Σ z² − (Σ z)² = n Σ x² − (Σ x)², and n z\_k − Σ z = n x\_k − Σ x.
Nothing is signed, which keeps every limb a byte. x's own range is its writer's: the rescale that
wrote it saturated it to its width, and the lookup of its table holds it there.

**A row for each element**, as now, with:

- the two bytes of z: z = z\_lo + 256 · z\_hi, each looked up among the bytes;
- four running sums over the position: m\_z of z, S0 of z\_lo², S1 of z\_lo · z\_hi and S2 of
  z\_hi². With 2,047 channels each is below 2^27, so none wraps. Σ z² = S0 + 2^9 · S1 + 2^16 · S2,
  and is never computed: it can reach 2^43;
- the shifted numerator N' and its remainder r, below;
- the division as now, with N' · g\_k in place of (n a\_k x\_k − m) · g\_k, and the
  position's d = σ' · 2^s. It is the gadget of milestone 20, and its bound is the one
  `wide_layer_norm_bound` computes. Its search is `test_layer_norm_quotient`'s, whose divisors
  reach 2^21.9, past the 2^21 a wide one can have within that bound.

The element rows read the position's values from the root table by the bus, as they do now: m\_z,
d, and from t: 2^t, ⌊2^(t−1)⌋, 2^(15−t), B\_t and 2^18 / B\_t.

**The root, a row for each position.** The row has the position's m\_z, S0, S1 and S2 at their
last element, and ρ = ⌊√v⌋ with v = n (S0 + 2^9 S1 + 2^16 S2) − m\_z². v is up to 2^52, so the
row proves, in bytes,

```text
n · S0 + 2^9 · n · S1 + 2^16 · n · S2 = m_z² + ρ² + a,        0 ≤ a ≤ 2ρ
```

- S0, S1, S2, m\_z, ρ and a are each four bytes, looked up, and each recomposes to the value the
  rest of the row uses. The top byte of each is held to the bits it may have (three, for values
  below 2^27; two for ρ, below 2^26), so that four bytes cannot stand for the value plus p.
- 2ρ − a is four bytes as well, which is a ≤ 2ρ.
- The equation is eight columns of bytes, one for each power of 2^8, each with a carry in and a
  carry out: column k plus the carry in is 2^8 times the carry out, and the last carry out is 0.
  n is a constant of the operation. 2^9 · S1 is 2 · S1 a byte up, and 2^16 · S2 two bytes up.
- A column is below 2^21.4 in size with 2,047 channels (the test
  `test_wide_layer_norm_columns_stay_inside_the_field` adds it up), so a carry is below 2^14
  in size, about 2^13.4, and is checked as that: 15 bits with an offset of 2^14. Each column's equation then holds over the integers, and so does the
  sum of them.
- With the field alone, without the bytes, a search of 65,536 candidates for ρ finds hundreds that
  satisfy the equation modulo p. With them it finds the root alone.

**The position's shift.** σ = ρ + 1. Selectors h\_0 to h\_15, each 0 or 1 and adding up to 1, say
t = Σ i · h\_i. Then 2^t, ⌊2^(t−1)⌋, 2^(15−t), B\_t and 2^18 / B\_t are each a sum of constants times
the selectors. The row proves

```text
σ = σ' · 2^t + r_σ,    r_σ < 2^15,    r_σ · 2^(15−t) < 2^15,    σ' < 2^12,
σ' ≥ 2^11 where t > 0, and σ' ≥ 1 where t = 0
```

Together these are σ' = ⌊σ / 2^t⌋ with bits(σ) = 12 + t where t > 0, which is the spec's t. The
first check of r\_σ makes it a small integer, so that the second, which multiplies it, cannot
wrap: it says r\_σ < 2^t. Without the second, a remainder of 2^t or more lets another t in, and the
search finds it.

**The shifted numerator**, on each element row:

```text
n z_k − m_z + ⌊2^(t−1)⌋ = N' · 2^t + r,
r < 2^15,    r · 2^(15−t) < 2^15,
N' + 2^18 < 2^19,    (N' + B_t) · (2^18 / B_t) < 2^19,    with B_t = 2^min(18, 27−t)
```

- The checks of r are those of r\_σ: r < 2^t.
- N' must be checked to a range that depends on t. The equation is modulo p, and 2^t · 2^(31−t)
  is 1 there, so a second quotient 2^(31−t) from the right one satisfies it with another remainder.
  At t = 13 to 15 that is 2^18 to 2^16 away, inside any one range wide enough for small t. The
  first check makes N' an integer of up to 19 bits; the second, which cannot then wrap, says
  −B\_t ≤ N' < B\_t. Every second quotient is then out of range. The search finds them where the
  second check is left out.
- The right N' is in range: n z\_k − m\_z is a sum of n − 1 differences of 16 bits, below 2^27 −
  2^16, so N' is below 2^(27−t) in size; and it is below √(n − 1) times the divisor, which is
  below 2^12 · 2^t, so N' is below 2^17.5 + 1 for every t.

**What it costs**, beside the int8 gadget's: on each element row two bytes, three running sums,
N' and r with four lookups; on each position's row about 30 bytes and carries, 16 selectors and
the shift's checks. A position's row is one for every 1,024 elements, so the element rows are
what matter, and they gain about half again: the estimate of 6% of a block, in
[What it costs](#what-it-costs), stands.

**The tables it needs**: the bytes; the int8 range; 2^14 signed for the carries; 2^15 for the
remainders and their scaled copies; 2^19 for N' and its scaled copy; 2^12 for σ'. Which of these
are existing tables, and which are shared, is for the prover steps to settle. Step 4 settled it:
each is byte limbs in the one Range table of 256 rows, with the top limb scaled where it has fewer
than 8 bits, as every other range check of the prover is.

## What was weighed and not proposed

| Way | Why not |
| --- | --- |
| A scale for each channel of the stream, in place of width | Needs 12 bits to match 16 at one scale, so it needs wide tensors as well. Folded into weights it destroys the rows that write the largest channels. The layer normalization would need the same new gadget, since a channel's number times its value is as wide. |
| 24 bits | No better than 16 in the simulation, and a layer normalization of three bytes for each value. |
| 16 bits everywhere | Rotary, the channel dot and the softmax would each need new bounds and tables, for 3 to 7 points on one type of question. The widths are per tensor, so this can come later without another change to the spec. |
| A convolution that reads a wide tensor by its bytes, with accumulators in limbs | Not needed for Laya: the one convolution that reads a wide tensor fits its bound at 13 bits. It is item 3 of [`REAL_MODELS.md`](REAL_MODELS.md), and would be needed for wider inputs or weights. |
| Wider weights | Int8 weights cost nothing measurable. Twelve-bit weights would fit the bound, if they are ever wanted: Laya's accumulators would stay below 2^27.4. |
| Cutting the largest values off | They are how the model works: the paper on massive activations finds that setting four of them to zero collapses a language model. |

## Formats

**For the owner: these are format changes**, and the spec's name changes with them.

- **`model.json`**: `quantization` is `stark-tinygrad-quant-v1`. A tensor may have `bits`, from 9
  to 16, and is int8 without it. A tensor's `scale` may be negative.
- **`weights.npz`**: a layer normalization of a wide tensor has its `gain` and no `scale`. Nothing
  else changes.
- **`witness.npz` and `io.npz`**: a wide tensor is an int16 array. A model's public input and
  output are as now.
- **`commitment.json`**: a rescale table has `bits`, the width of what it writes; an activation
  table has `bits`; the table list gains the wide layer normalization's table. As built, that is
  the `layer_norm` and `root` tables with `wide: true`. A chain's commitment
  gives each boundary's width.
- **`proof.bin`**: unchanged for one model. A chain's proof holds a boundary of a wide tensor as
  16-bit values, which takes its format from version 1 to 2. As built, a chain proof whose
  boundaries are all int8 stays at version 1, so its bytes are as they were.
- **The arithmetizer's name** moves, once, as in every milestone that touched the constraints.

## What it costs

An estimate, from where a block of ModernBERT-large's cells are at 128 tokens (240 million):
rescales 55%, layer normalization 12%, the matmul checks 12%.

- **Wide outputs and adds**: about nothing. The same columns and lookups, with a larger table to
  look up in.
- **The layer normalization**: its two tables in each block gain about half again of their columns:
  the two bytes, two more running sums, and the shifted numerator with its remainder. About 6% of a
  block.
- **Boundaries**: twice the bytes for each, in a chain's proof: 0.25 MB a boundary at 128 tokens,
  where a segment's proof is 1.4 MB.

So 6 to 8% more cells, and about as much time and memory. Measured in [step 6](#step-6-the-exit-test): 15% more cells at 128 tokens and 9% at
512, 8 to 9% more time, and a peak of 35.3 GB at 512. ModernBERT-large's shape at 512 tokens
peaked at 31.2 GB in milestone 24, so it should stay under 40.

## Steps

Each ends with its tests passing and a report. Steps 1 and 2 are Python only.

**1. The spec and the Python.** Widths and scales below zero in `quant.py`: the int functions and
their numpy references, the bounds by an input's width, and the wide layer normalization with its
bounds worked out. `st.quantize` choosing which tensors are wide: a stream's adds, what writes into
it, and a gated product, each as wide as its reader's bound allows. Export, `evaluate.py`, the
independent reader. The design of the wide layer normalization's constraints, written down, with
its search for second answers.
Tests: each int function against its reference; a small Laya quantized with wide tensors; every
stored model quantized to exactly what it is now.

**2. The measurement, with Laya's weights.** `tools/measure_laya.py` as in milestone 24, on the
same 460 questions, with the integer model of step 1. This is the real thing where the simulation
was not: integer layer normalization, the softmax's table, the rescales.
Then a report, and the owner's decision whether to go on. The simulation says to expect about 90%
or better on each type. If the integer model falls well short, the report says where, tensor by
tensor, as step 2 of milestone 24 did.

**3. Wide tensors in the prover.** The width in the model and the commitment; rescale tables that
saturate at a width; activation tables of 2^b rows; bounds by width in convolutions, dense layers
and adds; int16 in the witness. Negative tests: a value past a wide tensor's bounds; a wide tensor
saturated at int8's bounds, and the reverse; a reader's bound that fails for a wide input, refused
at setup; a wide tensor given to an operation that reads int8 alone, refused at setup; a
commitment with another width.

**4. The wide layer normalization in the prover.** Negative tests: a false byte; a false sum, of
any of the three; a false root; another shift than the position's; a false quotient, at the
shift's edges and at saturation. The search for second answers, for each of its equations.

**5. Chains with wide boundaries.** The link, the chain's proof format, `st.segment` and
`st.run_chain`. Negative tests: a boundary given as int8 where it is wide; values past its width.

**6. The exit test, measurements and documents.**

Steps 3 to 5 change constraints, so each gets the full treatment, with every new condition removed
in turn.

## Exit test

- **A small model with every kind of wide tensor**, random weights, goes from `st.quantize` through
  `st.segment`, setup, proving and verification, and gives what `st.evaluate_batch` gives.
- **Laya, with its own weights**: on the 460 questions the integer model picks the real model's
  option at the rate step 2 reported and the owner accepted.
- **One question through Laya's real weights, proved** as a chain at 128 tokens, with the option
  the real model picks. This is the item milestone 24 could not do.
- **ModernBERT-large's shape, measured again** at 128 and 512 tokens with the widths Laya uses,
  with peak memory under 40 GB.

## Risks and things not known

- **The simulation is not the integer model.** Step 2 is there to find out before any constraint is
  written.
- **The wide layer normalization is the hard part.** Its outline above has not been written as
  constraints, and the shift for each position is new. Step 1 writes it down and searches it for
  second answers before step 4 builds it.
- **Calibration.** The largest value seen on 32 questions sets a 16-bit scale with almost no room.
  A text with a larger one would saturate. Massive activations are reported to be nearly constant,
  and a scale one step coarser costs little at 16 bits, but this was not measured.
- **One length.** Everything was measured at 128 tokens. Laya's window is 512.
- **The questions are made up**, from pools of sentences, and the real model itself gets 59% to 90%
  of them right. Agreement with the real model is what is measured, and it is the right measure for
  a proof, but it is not Laya's accuracy on real use.
- **Proofs of a model with wide tensors have more in the lookup bus**: a 65,536-row table for each
  different activation of a wide tensor. Small, and counted in the bus's limit as every table is.

## Not in this milestone

Four of these items have plans of their own, written on 2026-12-20: [padding](PADDING.md),
[Laya's second head](SECOND_HEAD.md), [wider attention](WIDER_ATTENTION.md) for the last few
points, and [Laya at 512 tokens](LONG_TEXTS.md). Padding is built, and two of Laya's questions are
proved at 512 tokens. The second head and wider
attention were stopped after their first steps: the act probability carries no signal, and the
wider tensors did not move the integer model's decisions.

- The last few points: 12 bits or more for queries, keys, values and the feed-forward layer's
  halves. The widths are there for it once rotary and the channel dot take wide inputs.
- Padding, and with it a second public value in a statement.
- Laya's second head, which says whether to act.
- Cheaper rescales, and scores computed only where a mask keeps them.
- Accumulators in limbs, wider weights, and a scale for each group of weights.
- Decoders.

## Decisions for the owner

1. **The spec.** Tensors of 9 to 16 bits and scales below zero, as `stark-tinygrad-quant-v1`. This
   is the change the working rules say to ask about.
2. **One scale for a tensor, at 16 bits**, and not a scale for each channel.
3. **The format changes** listed above.
4. **The order**: the Python and the measurement first, and the prover only after the owner has
   seen step 2's report.
5. **What step 2 must show to go on.** Proposed: the integer model picks the real model's option on
   at least 85% of each type of question. The simulation's 97%, 96% and 89% is about the most that
   can be expected with these widths.
6. **Laya stays the target**, at 128 tokens, with the questions of milestone 24.

## Sources

- The measurements: `tools/simulate_widths.py`, on Laya's weights at revision `ed6524f5`, with the
  questions and calibration questions of `tools/laya_questions.py`, seeds 24 and 25.
- Massive activations: Sun, Chen, Kolter and Liu, [arXiv 2402.17762](https://arxiv.org/abs/2402.17762).
- Quantizing transformers: Bondarenko and others,
  [arXiv 2109.12948](https://arxiv.org/abs/2109.12948); FQ-ViT,
  [arXiv 2111.13824](https://arxiv.org/abs/2111.13824); I-BERT,
  [arXiv 2101.01321](https://arxiv.org/abs/2101.01321).
- What other provers use: the notes on FlashProve in [`REAL_MODELS.md`](REAL_MODELS.md).
