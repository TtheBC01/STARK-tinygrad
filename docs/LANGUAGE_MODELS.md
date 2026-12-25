# Proving a small language model's reply: a plan

Written on 2026-12-22, and approved by the owner the same day with the recommended answer to each of
the [decisions](#decisions-for-the-owner). Figures marked as estimates are estimates.

**[Step 1 is measured](#step-1-measured), and misses the bar**: the integer model picks the real
model's top token at 74% of reply positions, where the bar is 85%. The owner chose to go on to
step 2 with that integer model. **[Step 2 is measured](#step-2-measured)**: the released wheel
proves one pass over a prompt and its reply, 128 tokens, in 2.2 minutes and 24.6 GB, as 10 proofs
of 21 MB in all.

**The accuracy has had a plan of its own since, and it is done**:
[`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md). The integer model now agrees with the
real one at 85.0% of reply positions, which is the bar, and proves at the same cost: 131 seconds,
25.1 GB and a proof of 22.4 MB. It holds the first position of every text as constants and has
weights of up to 12 bits, which the prover takes.

**[Step 3 is designed](#step-3-designed-the-argmax)**, and the design is approved: the
operation that makes a proof say which token the model picks. **Its first two parts are built**:
the [argmax in the Python package](#the-argmax-in-python-built) and
[in the prover](#the-argmax-in-the-prover-built).

**[Step 4 is done](#step-4-measured-a-reply-proved)**: the integer model wrote a reply to a
prompt, and a proof says the reply is the model's. It costs what proving the scores did: 126
seconds, 25.2 GB and a proof of 22.4 MB, verified in 0.7 seconds.

**[Step 5 is done](#step-5-the-documents)**, and with it the plan: the example runs the whole
path from a question to a checked proof, [`PROVING_A_REPLY.md`](PROVING_A_REPLY.md) takes an
outside user through it, and the README says what can be proved. A release is the owner's to
ask for.

The plan below is as it was approved; where a report differs from it, the report says so.

## Step 1, measured

On 2026-12-22 and 2026-12-23. **The bar is missed, so by the plan's own rule it stopped here** until
the owner said how to go on. On 2026-12-23 the owner chose step 2 with this integer model.

| On 2,901 reply positions of 50 held-out texts | Same top token as the real model | Perplexity |
| --- | ---: | ---: |
| The real model | | 1.75 |
| Its weights in int8, everything else in real numbers | 84.3% | 1.97, 12% more |
| **The integer model**, `max_bits=16` | **74.2%** | **2.54, 45% more** |
| The bar | at least 85% | at most 15% more |

The figures are in `docs/measurements/language_models.jsonl`.

**What was done**

- **The files** were downloaded at the revision the plan names. The weights' SHA-256,
  `5af571cb…ab8c`, is the one Hugging Face gives for the file.
- **The model** is [`examples/smollm2.py`](../examples/smollm2.py), with a reader for bfloat16
  weights that runs nothing in the file. RMS normalization and shared key and value heads are both
  written with layers the package has, so the quantization spec did not change.
- **It is the model.** With the published weights it was held to tinygrad's own `Transformer` on
  100 texts: the same top token at 9,421 of 9,423 positions, and scores within 0.07 of each other.
  The reference holds keys and values in float16, which accounts for a difference of that size.
  `tests/test_smollm2.py` holds a small one to the same model written out in numpy.
- **The texts** are 100 questions written for this, in `tools/smollm2_questions.txt`, each in the
  model's chat template with the reply tinygrad's `Transformer` gives when it always takes its top
  token. 63 replies end within 128 tokens and 37 are cut there. A text has 45 to 128 tokens.
- **Quantized** on the 48 texts of even number, with `percentile="least error"` and `max_bits=16`:
  968 operations, 21 minutes, 14.7 GB. The plan said 50; [50 ran out of memory](#where-an-outside-user-got-stuck).
- **Measured** on the 50 texts of odd number with `tools/measure_smollm2.py`, at the positions
  whose next token is the reply's. The real model's top token there is always the reply's, since
  the reply is what it wrote.

**Why it misses: two causes, about equal to the whole of it**

1. **The weights.** One power-of-two scale for a whole weight tensor costs 16 points with nothing
   else rounded.
2. **The residual stream.** At the first token of every text, the stream has one channel near
   26,000 after block 20, and two more near 2,000 and 900. At the other positions half its values
   are below 15, and the largest is near 800. Sixteen bits that hold 26,000 have a step of 1 for
   everything else. Rounding the stream
   alone that way costs 9 points. Cutting the large value off is not a way out: the model then picks
   the real model's token at 0.2% of positions.

The other tensors, in int8, cost about 3 points more, if the two causes multiply.

**What would recover it**, simulated in real numbers with `measure_smollm2.py simulate`: the real
model with only its weights or only its stream rounded. These say what a remedy can give at most,
not what an integer model with it would score.

| Weights | Stream | Same top token | Perplexity |
| --- | --- | ---: | ---: |
| int8, one scale a tensor (today) | exact | 84.3% | 1.97 |
| int8, one scale a row | exact | 95.1% | 1.76 |
| int8, one scale for each 32 weights | exact | 96.6% | 1.76 |
| 10 bits, one scale a tensor | exact | 95.4% | 1.78 |
| 12 bits, one scale a tensor | exact | 99.1% | 1.75 |
| exact | 16 bits (today) | 91.1% | 1.83 |
| exact | 20 bits | 99.4% | 1.75 |
| int8, one scale a row | 16 bits | 89.4% | 1.83 |
| int8, one scale a row | 20 bits | 94.7% | 1.76 |
| 12 bits, one scale a tensor | 20 bits | 99.0% | 1.75 |

Either remedy for the weights, with a stream of 20 bits, would pass the bar with room for what the
other tensors cost. Each is a change to the quantization spec and to the prover, and none is
designed.

**The top score is often tied in int8.** At the reply positions the largest of the 49,152 scores is
shared at 10.1% of them when the scores are int8, at 3.6% at 12 bits, and at 0.03% before the sums
are rounded. The output's shift is 6, so it could be 13 bits wide at most. The top choice of
[the new operation](#the-new-operation) should compare the sums.

**The integer model's own replies** to 20 held-out questions, always taking its top token, read as
English and are about as sensible as the real model's, which are often wrong. None is the real
model's reply word for word, and they part after a median of 2.5 tokens. The integer model repeats
itself more. Two examples:

| Question | The real model | The integer model |
| --- | --- | --- |
| How many days are there in a week? | "A week is approximately 31 days." | "In a week, there are 7 days." and then the same sentence again to the end |
| What is the tallest mountain on Earth? | "The tallest mountain on Earth is Mount Everest, located in the Himalayas…" | "The tallest mountain on Earth is the Atlas Mountains, located in the Atlas Range, in the Atlas Range Range…" |

### Where an outside user got stuck

In the order met. Items 1 to 10 are from step 1, 11 to 17 from step 2, and 18 and 19 from the
accuracy plan. What became of each is in [step 5's table](#what-became-of-each-sticking-point).

1. **tinygrad 0.14.0, as pip installs it, cannot import its own language model module.**
   `tinygrad.llm.model` imports `tinygrad.llm.kernels`, which the package leaves out. Here the one
   missing file was read from tinygrad's source at the pinned commit; an outside user has no
   reference to hold their model to without doing the same.
2. **tinygrad's `generate` fails on the CUDA backend** unless `JIT=2` is set. Its other NVIDIA
   backend works as it is.
3. **No reader for the weights.** The published file is bfloat16, and the example needed 20 lines
   for it.
4. **No RMS normalization.** It can be written as a layer normalization of twice the width, as the
   example does, in five operations where one would do. Nothing in the documents says so.
5. **No shared key and value heads.** Copies do it, in eight operations a block.
6. **Quantizing is slow to start.** The first run compiles a kernel for every shape and a test on
   four texts did not finish in 28 minutes. Later runs took 8 minutes for 12 texts and 21 for 48.
7. **With 50 texts, four at a time, quantizing ran out of 55 GB, twice.** With 48 it peaked at 14.7.
   The main process held 6.6 GB when it was stopped, in the step that chooses the scales. A last
   batch smaller than the others is the difference, but that it is the cause was not checked.
   **Fixed on 2026-12-23**: the quantizer stacked a row for each tensor in one kernel, which
   tinygrad cannot prepare for two thousand rows. See
   [the other plan's report](LANGUAGE_MODEL_ACCURACY.md#the-quantizers-memory).
8. **Nothing says the model was spoiled.** `st.quantize` reports an error for each tensor, and the
   stream's was large, but nothing warns that one position's values set the scale for all the
   others. The user finds out only by measuring, with a tool like the one written here.
9. **No way to see the integer model's sums**, or any tensor but its output, for a batch. The tool
   uses the package's inner functions for it.
10. **No helper to write a reply.** The tool's loop takes about 0.7 seconds a token for 20 prompts
    at once.
11. **The output layer cannot be cut, and it sets the memory.** It is one operation, 576 channels to
    49,152 at each of 128 positions, and proving it alone takes 22.8 GB. No way of cutting the
    chain lowers that. It grows with the text's length, so a longer text would not fit this machine
    as the model is written.
12. **`max_elements` does not know what a vocabulary costs.** The README's way of cutting counts
    tensor elements. The embedding reads a table of 49,152 rows, and the segment it put the
    embedding in, with three and a half blocks, took the most memory, 24.6 GB. Cut after the first
    attention layer, that stretch takes 14.4 and 11.1 GB as two segments.
13. **An embedding cannot be a segment by itself.** `st.segment` refuses it, and says why, but
    nothing says where to cut instead.
14. **The statement is 6.3 MB of scores.** Whoever verifies needs the int8 score of every token at
    every position, and has to find the largest themselves. Nothing in the package says "the reply
    is the model's choice".
15. **The largest score is tied where it matters.** In the second text proved, another token shares
    the largest int8 score with the reply's token at 10 of 89 positions, and 7 tokens share it at
    one. The proof cannot say which of them the model picks.
16. **A run's files are large.** 2.8 GB of values for one text, written before proving. The model's
    files are 381 MB.
17. **A proof is 21 MB**, about 2 MB a segment, where the README says about 1.2.

Met in the accuracy plan, and written up there:

18. **The first position spoils a decoder's integer model**, and the cure is in how the model is
    written, not in the package: hold what the first token computes as constants. Nothing in the
    documents says so yet.
19. **`weight_bits` is needed for a language model**, and nothing tells the user that int8 weights
    are what holds the model at 85%.

### What the owner decides next

Decided on 2026-12-23: **step 2 with this integer model**, reported [below](#step-2-measured). The
other ways on were to plan the accuracy remedies first, or to stop.

## Step 2, measured

On 2026-12-23, with `tinystark` 0.1.0a2 installed from the release's wheel into an empty Python
3.14 environment, with numpy and tinygrad 0.14.0 and nothing from the repository. No prover code
changed and no CI ran.

**The released package proves a pass of the integer SmolLM2 over a prompt and its reply.**

| One text of 128 tokens, `unreviewed-draft-1` parameters | |
| --- | ---: |
| Segments, cut the README's way with `max_elements=10_000_000` | 10 |
| Setting the chain up, once for the model | 15 s, at most 9.9 GB |
| Running the chain, which writes the values to prove | 12 s, 2.8 GB of files |
| **Proving** | **130 s and 128 s** |
| **Peak memory of the prover** | **24.6 GB** |
| **The proof** | **21.1 MB** |
| Verifying | 1.5 s |
| The commitment | 267 kB |

The plan's estimate was 1 to 4 minutes and under 25 GB. Times are single runs on a Ryzen 7 3700X,
16 threads. The figures are in `docs/measurements/language_models.jsonl`.

**What was done**

- **The model** was the integer model step 1 saved, read with `st.load_quantized`, which exports it
  again and checks every layer: 22 s. It was quantized in step 1 with the repository's package,
  whose files are the wheel's, byte for byte. Quantizing was not repeated with the wheel.
- **The script** is [`tools/prove_smollm2.py`](../tools/prove_smollm2.py). It imports `tinystark`
  and numpy and nothing from the repository.
- **Two texts** were proved under the one commitment, each a held-out question in the chat template
  with the integer model's own reply from step 1: "Name three fruits.", 122 tokens with the reply
  ending inside the length and the rest filled with the end token, and "How many days are there in
  a week?", 128 tokens with the reply cut at the length.
- **The chain's output was the model's** for both texts, score for score.
- **Verified and refused.** Each proof was accepted with its own token ids and scores. It was
  refused with one score changed, with one token of the reply changed, and as a proof of the other
  text.
- **RMS normalization and shared key and value heads** are written with what is released, so
  neither has to wait for step 3.

**Where the cost is**

| Segment | Proving | Peak memory, proved alone | Proof |
| --- | ---: | ---: | ---: |
| The embedding and the first three and a half blocks | 22 s | 24.6 GB | 2.9 MB |
| Three and a half blocks, each of seven more | 10 to 11 s | 13.4 GB | 2.0 to 2.1 MB |
| The last two blocks and the final normalization | 6 s | 9.1 GB | 2.1 MB |
| The output layer | 26 s | 22.8 GB | 1.0 MB |

The 30 blocks are about 90 of the 130 seconds, the embedding about 12 and the output layer 26. The
two layers that are as large as the vocabulary set the memory. The embedding's share can be cut away from the blocks beside it: in a second chain,
with a cut after the first attention layer, the embedding's segment took 14.4 GB and the rest of
that stretch 11.1. The output layer cannot be cut, so 22.8 GB is the least this model takes at 128
tokens with the release.

**What the proof says, and how little.** The statement is the committed model's int8 score for
each of 49,152 tokens at each of 128 positions. In both texts the reply's token has the largest
score at every reply position. It has it alone at 86 of 88 positions in the first text and at 79
of 89 in the second, where up to 7 tokens share the largest score. So a reader can check that the
reply is among the model's top choices, not that it is the choice. That is what
[the argmax](#the-new-operation) is for, and why it should compare the sums before rounding.

**What it means for step 3**

- The argmax would replace 6.3 MB of public scores with 128 ids.
- It adds to the output layer's segment, which is already the one that cannot be made smaller. Its
  design has to count that memory first.
- A proof says the reply is the integer model's. That model agrees with the real one at 74% of
  positions, so the accuracy remedies still stand before a demonstration is worth showing.

### What the owner decides after step 2

- **Plan the accuracy remedies**: finer weights and a wider stream, as a plan of their own, since
  both change the quantization spec and the prover. Chosen on 2026-12-23: the plan is
  [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md), and it proposes neither a wider
  stream nor a spec change for the stream. **Done the same day**: 85.0% agreement, at the cost of
  proving that step 2 measured.
- **Design the argmax**, step 3, with this integer model as it is.
- **Stop here.**

## Step 3, designed: the argmax

Written on 2026-12-24, at the owner's request, and **approved by the owner the same day** with the
recommended answer to each of the [decisions](#decisions-for-the-owner-on-the-design). Figures
marked as estimates are estimates. What the prover does today was read in its code for this.

**Named `argmax` since.** The design called the operation the top choice, and a model wrote it as
one call that took the output layer. The owner asked the same day that it be named and written as
tinygrad has it, and that the package keep to tinygrad's API from here on. So a model ends in
`real.argmax(real.conv2d(h, layer), axis=1)`, which is `layer(h).argmax(axis=1)` in tinygrad, and
gives what that gives: the same ids, of the same shape and type. What is proved did not change:
the two are still one operation, which compares the layer's exact sums.

### What it is

A model's last operation, in place of the output layer as it is now: **a layer that gives, at each
position, the id of the token with the largest score.** The model's public output is then one id
for each position, and a proof says:

> The committed model, reading these token ids, picks these ids at each position.

Whoever verifies compares the pick at each position of the reply with the token that follows it.
No table of scores is published or needed.

### What is compared

**The sums themselves**: the output layer's accumulators, `acc = b + sum w * x`, exact integers,
before any rescale. Nothing is rounded and nothing is cut.

- With int8 scores the largest is shared at 10% of reply positions, and half of those are scores
  cut at 127. Before rounding it is shared at 0.1%.
- The output layer then has no shift, no scale for its output, no saturation and no table. That
  part of today's layer goes away.

**The tie rule: the lowest id among the largest.** An honest run always meets it, and it is what
the tool that wrote the integer model's replies in steps 1 and 2 already does. It is also what
tinygrad's `Tensor.argmax` does at the pinned version, read in its source.

### The operation, in the spec

`argmax`: a dense layer applied at each position, of `C` outputs, with weights and a bias as a
convolution of one by one has them, and no shift. For position `p`, with `acc[o][p]` the
accumulator of output `o`:

```text
y[p] = the smallest o for which acc[o][p] >= acc[o'][p] for every o'
```

- **It reads** a tensor of (channels, 1, positions) or (channels, height, width), int8 or wide, as
  a convolution does. Its weights may be wide, as a convolution's.
- **It writes** ids: integers from 0 to `C − 1`, one for each position. They are held as int32,
  as the model's input ids are, since 49,151 does not fit a tensor of 16 bits.
- **It is the model's last operation**, and nothing reads what it writes but the verifier. In a
  chain it is the last operation of the last segment.
- **Its bound** is the accumulator bound every layer has: `A = 2^(b−1) * sum|w| + |b|` over the
  rows, below 2^29. SmolLM2's output layer has `A` of about 2^24 with 12-bit weights.

### As proved

**One table, a row for each score**, in place of the rescale table the output layer has today.
For SmolLM2 at 128 tokens that is 49,152 × 127 rows, in a table of 2^23, the height the rescale
table has now.

**The rows are in order of position, and within a position of token id.** That is what lets a row
see its neighbour: a position's 49,152 rows are one run.

| Columns | |
| --- | --- |
| Fixed by the model | the token id `o`; the bias; flags for a position's first and last row; the columns that fold the accumulators for the matmul check, as the rescale table has them |
| Given by the prover | `acc`; `m`, the position's largest; `s`, 1 on the row picked; `c`, how many rows are picked so far in the position; `k`, the picked id so far; the bytes of `d` |

**The conditions**, each on every row of a position:

1. `s` is 0 or 1.
2. `c` is `s` on the position's first row, and the row before's `c` plus `s` on the others. On the
   last row `c` is 1. So exactly one row is picked.
3. `m` is the row before's `m`, except on the first row. So a position has one `m`.
4. `s * (m − acc) = 0`. So `m` is the picked row's accumulator.
5. `d = m − acc − (1 − c)`, and `d` is its bytes, each looked up in the range table, which makes
   it at least 0. After the picked row `c` is 1, so `acc <= m`. Before it `c` is 0, so `acc < m`:
   **strictly less, which is the tie rule.** On the picked row `d` is 0.
6. `k` is `s * o` on the first row and the row before's `k` plus `s * o` on the others. On the last
   row it is the picked id, and that row puts `(output tensor, p, k)` on the bus, where the
   verifier's term for the public output meets it.

**Why a false pick cannot pass.** By 2 one row is picked. By 3 and 4 `m` is its accumulator. By 5
no accumulator is larger, and none before it is as large. By 6 the id given out is that row's. And
the accumulators are the weights' sums, by the matmul check, as now.

**Why no value wraps.** Both `m` and `acc` are below 2^29 in size, so `m − acc − 1` is above
−2^30. The bytes of `d` hold a number below 2^30 at most. A negative difference is a field element
of 2^30 or more, and has no such bytes.

**The matmul check needs its order of powers changed for this layer.** Today a layer's rows are
in order of output and then position, and the check weights an accumulator by a power of the
challenge that follows that order: the weights' side goes by `z^positions` and the values' side by
`z`. For rows in order of position and then output, the weights' side goes by `z` and the values'
side by `z^C`. It is the same check with the powers given out in another order: each accumulator
still has a power of its own, which is all the argument needs. The check table of an `argmax`
says which order it is in, and is shared only with others of that order.

**The verifier**, for a public output of ids, does what it does for an input of ids: it takes each
as a whole number, refuses one that is not from 0 to `C − 1`, and mixes the ids and `C` into the
transcript before any challenge.

### What it costs

An estimate, from the columns counted in the code. A row of the table is narrower than a row of
the rescale table it replaces: no remainder, no quotient, no saturation, no activation lookup.

| The output layer's table, 2^23 rows | Columns | Cells |
| --- | ---: | ---: |
| Rescale, today: 12-bit weights, shift 10 | 46 | 386 million |
| Argmax, `d` of 25 bits as SmolLM2 needs | about 38 | about 320 million |

So the output layer's segment, 424 million cells now, would have about 360 million: **some 15%
fewer, not more.** That segment sets the least memory the model can be proved in, 22.9 GB, so the
floor should come down a little. The proof and the time should change by little. The published
output shrinks from 6.2 MB of scores to 127 ids.

### Formats

**For the owner: these are format changes.**

- **`model.json`**: an operation type `argmax`, with `name`, `input`, `output`, and
  `weight_bits` where its weights are wide. No `shift` and no `table`. The tensor it writes has
  `choices`, the number `C`, and no `scale` or `bits`. Its shape is (height, width), what it read
  less the channels, as tinygrad's argmax along the channels has.
- **`weights.npz`**: `<operation>.weight` and `<operation>.bias`, as a convolution's.
- **`witness.npz`**: `<operation>.acc` as now, and the tensor it writes as int32 ids. No hints.
- **`io.npz`**: the model's output is int32 ids.
- **`commitment.json`**: `public_output` may have `vocab`, as `public_input` has. The table list
  gains an `argmax` table, with the width of `d`; a matmul check table may say its order.
- **A chain**: its last segment's output may be ids.
- **The arithmetizer's name moves**, to `tinystark-air/m27`, as in every change that touched the
  constraints. Commitments made before it are not accepted after it, and the file that
  `tests/test_commitments_unchanged.py` holds them to is written again.
- **The quantization spec's names do not change**: a new kind of operation has never changed them.

### In the package

- `st.argmax(x, params)` and its numpy reference, held equal on every backend. At the integer
  level it is one function with the layer's weights, since the sums it compares are not a tensor
  of the integer model.
- `real.argmax(x, axis=1)`, directly after `real.conv2d`, so that `st.quantize` takes a model that
  ends in one. Its report for that layer is how often the integer model's pick is the real
  model's on the samples.
- `examples/smollm2.py` ends in it.

### Tests

Every condition gets a negative test in the same change, and each is removed in turn to see a test
fail. A dishonest prover's claims that must be refused:

- a pick whose score is not the largest;
- a pick that shares the largest score with a lower id;
- two rows picked, and none;
- an `m` that is no row's accumulator, and one that changes inside a position;
- an id that is not the picked row's;
- bytes of `d` for a negative difference;
- an accumulator that is not the weights' sum, under the new order of powers;
- a public id outside the vocabulary, one id changed, and ids of another length.

And kept as they are: the old order of powers for every other layer, and a model with no
`argmax`, whose tables do not change.

### What was weighed and not proposed

| Way | Why not |
| --- | --- |
| Compare the int8 scores | Ties at 10% of positions, and half of them from the cut at 127. |
| Compare scores of 16 bits | Still tied at 3.7%: the cut again. |
| Keep the rows in today's order, and give each row its position's largest by a lookup | No change to the matmul check. But a row cannot then see whether the pick is before or after it, so it needs the picked id and a comparison with its own, two more bytes and lookups. About 43 columns a row where the way proposed has 38, which is nearly what the rescale table has today. |
| A second table that copies the accumulators into order of position | Also no change to the check, and about 15 cells a row more, on eight million rows. |
| Give the reply as input and prove each of its tokens is the pick | The same table and cost. The statement is no stronger, and the model's output is then nothing. |
| Pick at the reply's positions alone | Half the rows for a reply of half the length. Which positions are the reply's depends on the prompt, and a commitment fixes a model's shapes. Not now. |

### Risks and things not known

- **The change to the matmul check** is the part of this that touches what already works. It is a
  reordering of powers and no new argument, but it is the prover's most delicate table.
- **The rules that expect an activation.** The prover refuses a model in which no operation has an
  activation table, and the output layer alone is a segment of the chain today. Those rules have to
  let a segment end in an `argmax` with none.
- **The cost is counted, not measured.**
- **A table of 2^23 rows** is what the output layer has now. It is not made taller by this, and
  not shorter.
- **The agreement of picks with the real model** is what step 1 and the accuracy plan measured
  before rounding: 85.0% at reply positions. This does not change it.

### How it would be built

Each ends with its tests passing and a report.

1. **The spec in Python**: the operation, its reference, the files, `st.evaluate_batch`, and the
   example and quantizer taking it. The integer model's picks measured against the real model's.
   No prover.
2. **The prover**: the table, the order of powers, the public output of ids, the chain's last
   segment, and every negative test. The full treatment, and the new arithmetizer name.
3. **A reply proved end to end**: step 4 of this plan, as written.

One pull request for 1 and 2.

### The argmax in Python, built

On 2026-12-24, the first of the three parts above. No prover code changed, and the prover refuses
a model with an argmax until the second part. Nothing is committed.

**What was built**

- **The spec** (`quant.py`): `ArgmaxParams`, its bound, the numpy reference and the tinygrad
  function, held equal on every backend. The choice among equals is written out in both, and is
  not left to a library's argmax.
- **`st.argmax(x, params)`**, recorded like any layer. It is refused anywhere but last, and
  nothing may read its ids.
- **The files**, as the design lists them: the operation in `model.json`, `choices` on the tensor
  it writes, int32 ids in `witness.npz` and `io.npz`, and its accumulators as the one hint.
- **`st.evaluate_batch`, `st.run`, `st.segment` and `st.run_chain`** take a model that ends in one.
- **`real.argmax(x, axis=1)`** and the quantizer. It directly follows a `real.conv2d` of one by
  one and is folded into it, as an activation is. The quantizer's report for the layer is the
  share of places at which the integer model's choice is not the real model's.
- **`examples/smollm2.py` ends in it**: `real.argmax(self.scores(ids), axis=1)`. The model gives
  ids now, of (n, 1, tokens - 1), and `scores` gives what it chooses among, for comparing it with
  another model.

**Measured.** SmolLM2 ending in an argmax, quantized as in the accuracy plan with 12-bit
weights, on the same 50 held-out texts:

| | |
| --- | ---: |
| The integer model's pick is the real model's, at reply positions | 85.04% |
| The same figure for the model before, from its sums before rounding | 85.04% |
| Ids the package gives that the measuring tool's own sums do not, on one text | 0 of 127 |
| Positions with two sums equal at the top, of 2,901 | 0 |

The model was quantized and measured again after the operation was renamed, with the same
figures. The pick is what was measured before, to the last digit: the argmax changes what the model
says, not what it computes. On these texts no two sums were equal at the top, so the tie rule did
not come into play.

**Tests**

- `tests/test_argmax.py`, 40: the function against the reference, against the definition
  written out in Python's own integers, and against tinygrad's own `argmax` of the same sums;
  ties for the largest; the bound; everything refused; the files, read too by the reader that
  shares no code with the package; a chain; the quantizer.
- **Each new check removed in turn**: 27, and each removal made a test fail.
- **The whole Python suite**, before the operation was renamed: 1,797 passed and 29 were skipped,
  in 29 minutes, the tests marked slow among them. **After the rename**: the tests not marked slow, 1,717 passed and 26
  were skipped, in 7 minutes.

**One difference from the design.** The design said the quantizer's report for the layer would be
"how often the integer model's pick is the real model's". It is the share that differ, so that it
reads as every other layer's error does.

### The argmax in the prover, built

On 2026-12-24 and 25, the second of the three parts. The prover proves a model that ends in an
argmax, alone or as the last segment of a chain, and the arithmetizer's name is
`tinystark-air/m27`. Nothing is committed.

**What was built**

- **The argmax table**, as designed: a row for each output at each position, a position's outputs
  together. Five columns from the prover and the bytes of the distance, with the six conditions
  of the design as seven constraints, and the running sum that ties the accumulators to the
  weights.
- **The matmul check's other order of powers.** A check table says whether it is in the argmax's
  order, `by_position`, and its powers follow. Where the weights and values sit in the table did
  not change, and no other layer's powers did.
- **Ids as the public output.** The commitment's `public_output` has `vocab` where the model ends
  in an argmax. The verifier refuses an id outside it, and mixes the ids and that number into
  the transcript before any challenge.
- **The rules of a table list.** An argmax is the last operation, alone in its check table and
  alone in its argmax table; no other layer's check table is in its order; the output is ids
  exactly where there is one; and a list with an argmax needs no activation table.
- **A chain.** Its last segment may end in an argmax, or be one alone. No other segment may: a
  boundary is a tensor.
- **The files**: the prover reads the model, the witness and the public values as the Python
  package writes them.

**The table's cost, counted from the code.** For SmolLM2 the distance is 25 bits wide, as the
design took it to be, and the table has 2^23 rows for its 6,242,304 accumulators.

| The output layer's table | Columns |
| --- | ---: |
| Rescale, before | 46 |
| Argmax, estimated in the design | about 38 |
| Argmax, as built: 8 fixed by the model, 9 from the prover, 20 for the lookups and the sum | 37 |

Measured since, in [step 4](#step-4-measured-a-reply-proved).

**Existing models are untouched.** The prover's commitments of three reference models were
compared with those the release 0.1.0a2 made under `m26`: the same in every field but the
arithmetizer's name. The file `tests/test_commitments_unchanged.py` holds them to was then
written again under the new name, with a model that ends in an argmax added.

**Tests**

- **Rust**: 466 passed and 1 was ignored, in release and in debug, with the 5 of the command line;
  29 of them are new. Formatting, the lints with warnings as errors, and the build of the verifier
  alone are clean.
- **A negative test for every condition**, each a dishonest prover's columns that meet every
  other condition: a pick that is not the largest; a pick that shares the largest with a lower
  index; a selector that is not a bit; no row picked, and two; a count that does not follow the
  selectors; a largest that changes inside a position; a largest that is no row's accumulator;
  an index that is not the picked row's; limbs of a distance below zero; an accumulator that is
  not the weights' sum; a sum folded in the other order; a public id changed, outside the
  vocabulary, and of another length.
- **Each condition removed in turn**: 43, and each removal made a test of a false claim fail. 35
  in the prover's own tests: the seven constraints, the running sum, the three bus entries, the
  order of powers, the rules of a table list and of a commitment, the verifier's two checks of
  public ids, the model's bound and rules, and the chain's. 8 more are the prover's checks of
  the files, which the Python tests exercise.
- **What the first removal run found.** Six removals were not caught as they should be, and all
  six are settled: a new test for a running sum that is not the accumulators folded; three
  bus entries taken out of both the constraints and the trace, since out of one alone the proof
  library stops before any test can speak; and two rules of a table list taken out of the code,
  because the others imply them and nothing could tell them apart.
- **Not tested on its own**: the word `ids` that the transcript takes before an output of ids.
  It keeps one kind of output from reading as another, as the same word does for an input.
- **Python**: the whole suite, 1,818 passed and 29 were skipped, in 33 minutes, the slow tests
  among them. `tests/test_argmax.py` has 73: a proof of which output a model picks, every other id
  refused at every position, a run that claims another pick, 17 files the prover must refuse, a
  chain, and a model quantized from real numbers and proved. After the last changes the files
  around the argmax were run again, 108 tests.

**Differences from the design**

- **Seven constraints for the six conditions.** The second condition is two: the count follows
  the selectors, and is 1 on a position's last row.
- **The ids' shape** is (height, width), as tinygrad's argmax gives it, since the rename.
- **The prover refuses a witness whose id is none of the choices**, before it builds anything:
  there is no row to put the pick on. Every other false claim reaches the constraints.

### Decisions for the owner on the design

1. **Compare the exact sums**, not rounded scores. *Recommended.*
2. **The tie rule**: the lowest id among the largest. *Recommended.*
3. **Its form**: an operation of its own that is the output layer and the choice together, last in
   the model, writing ids. *Recommended.*
4. **Rows in order of position, with the matmul check's powers in that order for this layer.**
   *Recommended*: it is the cheaper way, by about an eighth, and the simpler table. The other is
   the lookup, which leaves the check as it is.
5. **The format changes** [listed above](#formats), and **the arithmetizer's name moving to
   `tinystark-air/m27`**. *Needed.*
6. **No new name for the quantization spec.** *Recommended.*

## Step 4, measured: a reply, proved

On 2026-12-24, with the prover and package of [step 3](#the-argmax-in-the-prover-built). No
prover change, and nothing downloaded. Not committed yet.

**What was proved.** Two prompts, and for each the reply the integer SmolLM2 writes to it, always
taking its argmax:

| Prompt | The integer model's reply | Tokens |
| --- | --- | ---: |
| Name three fruits. | Three fruits are: Banana: A large, sweet fruit with a high water content and a high sugar content. Apple: A small, sweet fruit with … Orange: A large, sweet fruit with … | 67 |
| How many days are there in a week? | There are 7 days in a week. | 10 |

Each reply ends with the model's own end token. A proof is of one pass of the model over the
prompt and the reply, under one commitment of 128 tokens, and says which token the model picks at
every position.

**What makes a reply the model's** is two things, and `tools/verify_reply.py` checks both from
three files, the commitment, a statement of 1.3 kB and the proof, in a process that has no model:

- the proof is accepted for the statement's ids and picks;
- each token of the reply is the pick at the position before it.

**Verified and refused**, each in a process of its own:

| The statement | The proof | Each reply token is the pick | The verdict |
| --- | --- | --- | --- |
| The first prompt and reply | accepted | yes, 67 | the reply is the model's |
| The second | accepted | yes, 10 | the reply is the model's |
| A reply token changed | refused | no | refused |
| A reply token changed, and the pick changed to match | refused | yes | refused |
| A prompt token changed | refused | yes | refused |
| The picks of the other reply | refused | no | refused |
| The proof of the other prompt | refused | yes | refused |
| The reply said to be a token longer | accepted | no | refused |

The commitment is the one `setup` computes from the model's files: `st.check_commitment` says so
in 16 seconds.

**The cost**, beside the same model proving its int8 scores
([the accuracy plan's step 4](LANGUAGE_MODEL_ACCURACY.md)):

| One text of 128 tokens, `unreviewed-draft-1` parameters | Scores | Picks |
| --- | ---: | ---: |
| Operations, and segments at `max_elements=10_000_000` | 1,033, 10 | 1,033, 10 |
| Setting the chain up | 16 s | 16 s |
| **Proving** | **131 s and 130 s** | **126 s and 126 s** |
| **Peak memory of the prover** | **25.1 GB** | **25.2 GB** |
| **The proof** | **22.4 MB** | **22.4 MB** |
| Verifying | 1.5 s | 0.7 s |
| The public output | 6.2 MB of scores | 127 ids |
| The commitment | 285 kB | 285 kB |
| The last segment, proved alone | 26 s, 22.9 GB | 29 s, 21.6 GB |

So the argmax costs nothing to speak of, and what the proof says is the thing wanted. The last
segment's memory came down by 6%, where the design counted 15% fewer cells: its matmul check
table is the larger part of it and did not change. That segment still sets the least memory the
model can be proved in. The peak is still the first segment's.

**Writing a reply is the slow part.** The integer model is run over the whole text once for each
new token, 8 seconds a pass: 9 minutes for the 67 tokens, the two prompts together. Nothing is
kept from one pass to the next.

**One thing found and fixed: how a chain is cut.** `max_elements` counted the argmax as the 127
ids it writes, and packed it into one segment with the 73 operations before it: 9 segments, and
a prover that peaked at 31.6 GB. An argmax now counts as the sums it compares, six million here,
which is what its table has a row for. It is a segment of its own again, and the peak is 25.2 GB.

**What was written**

- `tools/reply_smollm2.py`: the integer model writes its reply to each prompt.
- `tools/prove_smollm2.py` takes a model that ends in an argmax, and writes each run's statement.
- `tools/verify_reply.py`: the check above.
- A test, marked slow, 20 seconds: the small model quantized, a reply written, proved as a chain
  and checked by the tool; each false statement refused. Eight checks of the tools were removed
  in turn, and each removal made it fail.

**Not done: a longer commitment.** The plan allowed one "if the first fits easily". It does not:
25 GB of this machine's 60, and at 256 tokens the argmax's table doubles to 2^24 rows. The model
would also have to be quantized again at that length.

**Differences from the plan**: none in what was proved. The plan's "picks of another reply" is
the fourth row of the table, and two rows more were added.

## Step 5: the documents

On 2026-12-24. No prover change and no package change. Not committed yet.

**What was written**

- **`examples/smollm2.py` runs.** It was the model and a reader for the weights; it is now also
  the five steps from a question to a checked proof, in the order a reader meets them, and one
  command does them all. It keeps the quantized model, so that only the first run pays for it.
- **[`PROVING_A_REPLY.md`](PROVING_A_REPLY.md)**: the outside user's eleven steps, each with its
  command, its cost and where it goes wrong; what a proof says and what it does not; and what is
  still rough.
- **The README**: the argmax among the layers, wide weights, a section on a language model's
  reply, what was measured, and that the release has neither. "Decoders have not been tried" is
  gone. "Each segment adds about 1.2 MB of proof" is now 1 to 3 MB.

**Tried as written.** The README's command, with the model's files already downloaded and the
`tokenizers` package from uv's cache:

| `uv run --with "tokenizers<1" examples/smollm2.py FILES "What is the capital of France?" --draft` | |
| --- | ---: |
| The real model's 48 replies, and quantizing | 40 minutes |
| The integer model writes its reply, 94 tokens | 13 minutes |
| Committing to the model | 16 s |
| Writing the pass's values and proving, 10 proofs | 147 s |
| Verifying | 0.7 s |
| The proof | 22.5 MB |

The reply: "The capital of France is Paris. It is a city known for its historical landmarks,
culture, and cultural institutions. Paris is the largest city in France and is home to many
famous sites such as the Eiffel Tower, the Lou", cut where the commitment's 128 tokens end. The
proof was accepted, each token of the reply was the model's pick, and `tools/verify_reply.py`
said the same from the three files in a process of its own. A second run, with another
question, read the saved integer model and went straight to the reply: "There are 7 days in a
week.", written in 78 seconds, proved in 141 and accepted.

Not tried as written: step 1 on a machine with nothing installed, and step 2's download, which
was done for step 1 of the plan.

**Two things the trial changed.** The first stage takes 40 minutes, not the 25 the page first
said: the real model writes its 48 replies a token at a time, with no cache, which is 17 minutes
before quantizing starts. And `tokenizers` 1.0.0, which is what `--with tokenizers` installs, has
no `encode`: the commands ask for an earlier release.

**Tests**: one light, of how a reply is written a token at a time; one slow, 26 seconds, of the
example's own steps on the small model, ending in the checking tool. The README's examples and
links are tested as before.

### What became of each sticking point

| # | Where an outside user got stuck | Now |
| --- | --- | --- |
| 1 | tinygrad's own language model cannot be imported as pip installs it | Said: write the reference out, as the test does |
| 2 | tinygrad's `generate` fails on CUDA | Not needed: the example writes replies with the model itself |
| 3 | No reader for the weights | Said: the example's 20 lines, to copy |
| 4 | No RMS normalization | Said, with how the example writes it |
| 5 | No shared key and value heads | Said, with how the example writes it |
| 6 | Quantizing is slow to start | Said: about 25 minutes, once, and kept |
| 7 | Quantizing ran out of memory | Fixed in the accuracy plan |
| 8 | Nothing says the model was spoiled | Said: measure on texts not quantized with, and with what |
| 9 | No way to see the integer model's sums | Still so. Said |
| 10 | No helper to write a reply | In the example and in a tool, not in the package. Said that it is slow |
| 11 | The output layer cannot be cut, and sets the memory | Still so: it is the argmax now, 21.6 GB. Said |
| 12 | `max_elements` does not know what a vocabulary costs | Fixed for the argmax in step 4. Still so for the embedding, whose segment is the peak. Said |
| 13 | An embedding cannot be a segment by itself | Said, with where to cut |
| 14 | The statement is 6.3 MB of scores | Fixed: the argmax, 127 ids |
| 15 | The largest score is tied where it matters | Fixed: the exact sums are compared, and of equals the lower id is picked |
| 16 | A run's files are large | Still so: 2.6 GB. Said |
| 17 | A proof is 21 MB, where the README said 1.2 MB a segment | Said, and the README corrected |
| 18 | The first position spoils a decoder's integer model | Said, as the thing to do in any decoder |
| 19 | `weight_bits` is needed for a language model | Said, in the page and the README |
| 20 | `tokenizers` 1.0.0 has no `encode` | New in this step. The commands ask for an earlier release |
| 21 | The release has no argmax and no wide weights | New in this step. Said: the repository is needed until a later release |

Twelve are said plainly, five are fixed, and four are still so and said to be.

**Not done**: a release. `0.1.0a3` would put the argmax and wide weights in a wheel, and the page
could then begin with `pip install`. Running the release workflow needs the owner's go-ahead.

## The short version

The aim is to go through what someone outside the project would go through: install the released
`tinystark`, take an open language model from Hugging Face, and end with a proof that a reply was
that model's, which a third person checks without the weights.

The plan does that with **SmolLM2-135M-Instruct**, in five steps. The first two change no prover
code and cost no CI. They find out the two things nobody knows yet:

1. **Does the model survive quantization?** Language models lose more to int8 than classifiers do.
   Step 1 measures it before anything is built, and the plan stops there if it does not.
2. **Where does an outside user get stuck?** Every place where the package or its documents were
   not enough is written down as it is met, and that list decides what steps 3 to 5 build.

The package has most of a decoder already, from the work on Laya. What it lacks is small in number
and one piece is real prover work: the operation that says which token the model picks.

## The outside user's path

This is the procedure the plan walks through, in order. The right-hand column is what is known
today, before trying.

| # | What the user does | With `v0.1.0a2` today |
| --- | --- | --- |
| 1 | `pip install` the wheel from the release | Works; tried on 2026-12-22 |
| 2 | Downloads the model's weights and tokenizer from Hugging Face | Theirs to do; nothing in the package fetches a model |
| 3 | Reads the weights without running anything in the file | No reader in the package. `examples/laya.py` has one for float16 and float32; these weights are bfloat16. tinygrad's `safe_load` names bfloat16; not tried |
| 4 | Writes the model in tinygrad with `tinystark.real` | Embedding, rotary positions, masked attention and gated feed-forward layers are there. RMS normalization and grouped-query attention are not, as such: [see below](#what-the-package-has-and-what-it-lacks) |
| 5 | Checks their model against a reference | tinygrad has its own `tinygrad.llm.model.Transformer`, which reads these shapes. Giving it the same weights makes a reference with no other framework |
| 6 | Turns texts into token ids | Outside the package, and outside what a proof says. Any tokenizer |
| 7 | `st.quantize(model, samples, max_bits=16)` on some texts | Works for an encoder. Not tried on a decoder |
| 8 | `st.export`, `st.segment`, `st.setup`: a commitment for one length | Works for an encoder of this size |
| 9 | Generates a reply with the integer model, a token at a time | No helper. A loop over `quantized.evaluate`; slow but simple |
| 10 | Proves one pass over the prompt and the reply | The pass can be proved. **The statement cannot yet say "this token was the model's choice"** |
| 11 | Gives someone the commitment, the ids and the proof; they run `st.verify` | Works |

## The model

All of these are on Hugging Face, open to download without an account, as read on 2026-12-22.

| | SmolLM2-135M-Instruct | SmolLM2-360M-Instruct | Qwen2.5-0.5B-Instruct | GPT-2 |
| --- | --- | --- | --- | --- |
| Publisher | Hugging Face | Hugging Face | Alibaba | OpenAI |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | MIT |
| Weights, as its file counts them | 134.5 million | 361.8 million | 494.0 million | 137.0 million |
| Blocks × width | 30 × 576 | 32 × 960 | 24 × 896 | 12 × 768 |
| Heads (key and value heads) | 9 (3) | 15 (5) | 14 (2) | 12 |
| Vocabulary | 49,152 | 49,152 | 151,936 | 50,257 |
| Normalization, activation | RMS, SiLU | RMS, SiLU | RMS, SiLU | layer, GELU |
| Positions | rotary | rotary | rotary | learned |
| `model.safetensors` | 269 MB, bfloat16 | 724 MB, bfloat16 | 988 MB, bfloat16 | 548 MB, float32 |
| Answers questions | yes | yes | yes | no: it continues text |

**Recommended: SmolLM2-135M-Instruct**, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

- It is the smallest model here that is built the way today's open models are: Llama's
  architecture, with RMS normalization, rotary positions, a gated feed-forward layer and
  grouped-query attention. What is built for it carries to Llama 3.2, Qwen and the rest.
- It answers a question, which is what a demonstration of "this reply came from this model" wants.
- Its vocabulary is a third of Qwen's. The last layer of a language model is vocabulary × width at
  every position, so that matters to cost: 28 million weights here against 136 million.
- Outside its embedding it has 106 million weights. Laya's encoder, which proves on this machine,
  has 344 million.

GPT-2 would need the least new work, since it uses layer normalization and learned positions, which
are built. But it is a 2019 design that nothing current shares, and it only continues text.

The cost of choosing the smallest: it is a weak model. Its replies are often wrong, as its own model
card says. A proof says the reply is the model's, not that it is right.

## What the package has, and what it lacks

| A decoder needs | State |
| --- | --- |
| Token embedding, a model whose input is ids | Built (`st.embedding`) |
| Rotary positions | Built (`st.rotary`). Which channels pair up differs between implementations; to be matched to the reference in step 1 |
| Attention that looks only backwards | Built: a mask of `st.softmax_average`, here a triangle |
| Gated feed-forward layer, SiLU | Built: `st.product`, and SiLU as an activation table |
| 16-bit residual stream | Built (`max_bits=16`) |
| Chains of segments, 512 tokens | Built |
| A text shorter than the commitment's length | Simpler than for an encoder: no token can see a later one, so whatever fills the end changes nothing before it |
| **Grouped-query attention** | Probably expressible now: three query heads read one key and value head, which is a copy with `st.take` and `st.concat`. Not checked |
| **RMS normalization** | Not built as such. It may be expressible now: the layer normalization of a tensor joined to its own negation has a mean of zero, and is the RMS normalization of the tensor, at twice the width. Not checked. A constraint of its own would be layer normalization's with the mean left out |
| **The output layer**, 576 to 49,152 at every position | An ordinary dense layer. Its size is new: 6.3 million outputs at 128 tokens |
| **The model's choice of token** | **Not built.** This is the one new operation: [below](#the-new-operation) |
| A helper to generate a reply | Not built. Python only |
| A reader for bfloat16 weights | Not built. Python only |

### The new operation

A proof today states the model's output. For a language model the useful statement is which token
the model picks at each position. So the model's last layer would be a new one, here called the
**argmax**: at each position, the id of the largest of the 49,152 scores.

The model's public output is then one id for each position, and the statement is small:

> The committed model, reading these token ids, picks these ids at each position.

The reader, outside the proof, compares the pick at each position of the reply with the token that
follows it. This is how Laya's example leaves the markers to the reader: nothing in the model reads
at places the input chooses.

Three things about it are not settled, and step 3 settles them from step 1's measurements:

- **At what precision the scores are compared.** In int8, many of 49,152 scores will be equal at the
  top. The choices are 16-bit scores, or comparing the sums before they are rounded.
- **Ties.** A rule is needed that an honest run always meets: for example the lowest id among the
  largest.
- **The cost.** One comparison for each score at each position, each a range lookup: about 6.3
  million at 128 tokens, an estimate.

It is a prover change and a file format change: a new kind of layer in `model.json`, and a new
arithmetizer version. It gets the full treatment, and its own approval when it is designed.

**Designed since**: [the design](#step-3-designed-the-argmax) settles the three, and waits for
that approval.

## What a proof would say, and what it would not

**It would say:** the model with this commitment, given the prompt's and the reply's token ids,
picks each token of the reply at its position.

**It would not say:**
- that the committed model is SmolLM2. The commitment is to the integer model. Anyone with the
  quantized files can check the commitment against them, and how closely the integer model follows
  the original is measured, not proved;
- that the reply is right, or what the original model would have said. FlashProve's authors found
  the same of theirs: the integer model's top token differed from the floating-point model's at
  6.81% of positions;
- anything about how text became ids, or about the chat template around the question;
- anything about a reply made by sampling. The reply has to be made by the integer model itself,
  always taking its top choice;
- anything about security. No parameter set here is reviewed.

## Steps

Each ends with a report, as usual.

**1. The model in Python, and the measurement.** No prover change, no CI.
- Download the files [listed below](#what-would-be-downloaded).
- Write the model with `tinystark.real`, as `examples/smollm2.py`, with a reader for its weights
  that runs nothing in the file and refuses an array that is missing, left over or of another shape.
- Check it against tinygrad's own `Transformer` with the same weights: the same top token at every
  position of some texts, and scores equal to within float error.
- Quantize it with `max_bits=16`, at 128 tokens.
- **Measure**, on texts not used to quantize it:
  - how often the integer model's top token is the real model's;
  - the integer model's perplexity against the real model's;
  - which of the two breaks it, if it breaks: int8 weights, or the tensors' widths;
  - how often the top score is tied, at 8, 12 and 16 bits and before rounding.
- Read twenty of the integer model's own replies beside the real model's.
- Start the list of where an outside user gets stuck.

**If the bar is missed, the plan stops here** with the measurement written up. The likely cure, a
scale for each group of weights, is a change to the quantization spec and a plan of its own.

**2. Prove what the release can prove.** No prover change, no CI.
- In a clean environment with the released wheel and nothing from the repository, as an outside user
  would have it: set up the model as a chain and prove one pass over a prompt and a reply, with the
  scores at every position as the output.
- Measure time, memory, proof size and verifying time.
- This proof's statement is weak, and the report says so: it gives int8 scores, in which the top is
  often tied. Its use is the cost, and the list of where the user got stuck.
- If RMS normalization or grouped-query attention cannot be written with what is released, this step
  says which, and they join step 3.

**3. The argmax.** A prover change and a format change, with the full treatment.
- The design first, as a section of this document, with the owner's approval before any code: the
  precision, the tie rule, the constraint and its cost.
- Then the operation in Python and in the prover. Every condition gets a negative test in the same
  change, and each is removed in turn to see a test fail.
- A constraint for RMS normalization only if step 2 showed the doubled layer normalization costs too
  much.
- One pull request.

**4. A reply, proved end to end.**
- A helper that generates a reply with the integer model.
- A prompt and its reply proved under one commitment of 128 tokens. Verified in a fresh process from
  the commitment, the ids and the proof alone.
- Refused: a reply with one token changed, a prompt with one token changed, the picks of another
  reply, and the proof of another prompt.
- Measurements, and one longer commitment if the first fits easily.

**5. The documents, written from the list.**
- `examples/smollm2.py` as something a reader can follow from top to bottom.
- A page, "Proving a language model's reply", that takes an outside user through the eleven steps
  above, with each place they would have got stuck either fixed or said plainly.
- The README. A release, `0.1.0a3`, if the owner wants one; running it needs its own go-ahead.

## What would be downloaded

From `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct`, at the revision above, into
`~/.cache/tinystark/smollm2/`, outside the repository:

| File | Size |
| --- | ---: |
| `model.safetensors` | 269,060,552 bytes |
| `tokenizer.json` | 2,104,556 bytes |
| `tokenizer_config.json` | 3,764 bytes |
| `config.json` | 861 bytes |
| `special_tokens_map.json` | 655 bytes |
| `generation_config.json` | 132 bytes |

271 MB in all. The repository also holds `training_args.bin`, which is a pickle, and 1.7 GB of ONNX
files. None of those is fetched.

The files are untrusted data. The weights are read by a reader that runs nothing in them, the JSON
files are parsed as JSON, and Python that touches them runs with `-I`. Their SHA-256 hashes are
written down when they arrive.

**The tokenizer** is run with the `tokenizers` package in a scratch environment, as for Laya. It is
not a dependency of the package: a proof is about ids. The chat template is short enough to write
out by hand in the example, so nothing is needed to run it.

**No dataset is downloaded**, if the owner agrees: [decision 3](#decisions-for-the-owner).

## Cost

- **CI:** none for steps 1 and 2. One pull request and its merge for step 3, one for steps 4 and 5
  together, and one run for a release if there is one. Five or six runs in all.
- **This machine:** step 1 is minutes on the GPU. Step 2's proof, as an estimate from Laya's figures
  scaled by width: 1 to 4 minutes and under 25 GB at 128 tokens. The output layer is what the
  estimate knows least about.
- **Disk:** 271 MB of downloads, and a few GB of quantized model and proofs outside the repository.

## Exit test

- Someone with the released wheel, the files from Hugging Face and the page from step 5 can make a
  proof of a reply without reading this project's source.
- A third person verifies it from the commitment, the ids and the proof.
- A reply with any one token changed is refused.
- The integer model meets the bar the owner sets in [decision 4](#decisions-for-the-owner).

## Risks and things not known

- **Quantization may wreck it.** One power-of-two scale for each weight tensor is coarser than what
  published 8-bit language models use, which have a scale for every 32 weights. Step 1 is there to
  find out cheaply.
- **A layer may be refused.** The exporter refuses a layer whose sums could reach the field's size.
  Laya's layers, at width 1,024, passed. The output layer is new.
- **Ties.** If the top score is often tied even at 16 bits, the argmax has to compare sums before
  rounding, which is a larger design.
- **The doubled normalization.** If RMS normalization by way of layer normalization costs too much,
  or its bounds refuse a 16-bit stream at twice the width, it needs a constraint of its own, and
  step 2 cannot run until step 3.
- **The model is weak.** A demonstration with a wrong answer, correctly proved, is still what the
  proof is for, but it reads oddly. The 360M model is the next size up.
- **Generation is slow.** The integer model runs a whole pass for each new token. Estimated at
  seconds a token on the GPU; not measured.
- **Not checked:** whether tinygrad's `Transformer` takes weights given by name from a safetensors
  file, since it is written to read GGUF files; and whether `safe_load` gives bfloat16 arrays that
  numpy can read.

## Not in this plan

- Replies made by sampling, or a tolerance for a reply made by another engine.
- Texts longer than 512 tokens, and reusing work between one token and the next.
- Models past 500 million weights.
- A scale for each group of weights, 4-bit weights, and reading GGUF files.
- Hiding the weights.

## Decisions for the owner

1. **The model.** *Recommended: SmolLM2-135M-Instruct.* The 360M model answers better and would cost
   about three times as much to prove, an estimate from its size. Qwen's costs more again, mostly in its vocabulary.
2. **The download**: the six files above, 271 MB, from Hugging Face, kept in
   `~/.cache/tinystark/smollm2/`.
3. **The texts to quantize and measure with.** *Recommended: written here.* About 100 questions
   made for the purpose, half to quantize with and half held out, each with the real model's own
   reply. That needs no dataset, and it is what an outside user would do with prompts like their
   own. The other way is a public dataset, which would be a second download to approve.
4. **The bar for step 1.** *Recommended:* the integer model's top token is the real model's at 85%
   or more of held-out positions, and its perplexity is within 15% of the real model's. FlashProve
   reports 93% for a far larger model with 12-bit activations, so 85% for a small one with int8
   weights is a guess at what is reachable, and the owner may want it elsewhere.
5. **The length.** *Recommended: 128 tokens first*, enough for a short question and a reply of a
   sentence or two. The chat template takes about 30 of them, an estimate. 256 or 512 once it works.
6. **The tokenizer**: `tokenizers`, in a scratch environment and not as a dependency, as for Laya.

Not asked now, and asked when they come: the argmax's design and its format change at step 3,
any change to the quantization spec, and a release.
