# Text encoders: a plan for milestone 24

Written on 2026-12-17. The owner decided the plan's six questions the same day
([Decided](#decided)), chose Laya's decision model as the target, and asked for step 1. Figures marked as
estimates are estimates.

## The short version

Milestone 23 made a model of ModernBERT-large's size fit. This milestone adds the operations such a
model is made of that the package lacks: an embedding table read by token id, attention over a fixed
subset of the keys, rotary position encoding, and the product of two computed tensors that a gated
feed-forward layer needs. With them a ModernBERT encoder with its classification head is a model the
package can export, cut into segments and prove.

Two things shape the order of work:

1. **Whether int8 is enough is the largest unknown, and it can be answered before any constraint is
   written.** Published results say that eight-bit activations everywhere, with no fine-tuning, break
   BERT-class encoders, and that the residual stream is why. This project's per-channel numbers answer
   the same fault and held DeiT-Tiny to 2.5 points, at 12 blocks. ModernBERT-large has 28. So the plan
   builds the Python side first, measures a real model in int8, and reports before the prover is
   touched.
2. **Inputs have one length.** A mask that depends on the input, for padding, needs a second public
   value in every segment's statement. That is left for later, and a commitment here is for texts of
   exactly its number of tokens.

Three formats change: token ids as a model's input, new operations in `model.json`, and new tables in
a commitment. They need the owner's agreement.

## The target: Laya's decision model

The owner chose Laya, a "System 1" decision model: given a state and a question with options, it gives
a distribution over the options. Its weights are open (Apache 2.0, 421 million weights), and it is
among the smallest such models published.

It is ModernBERT-large, fine-tuned, with a head of its own. As its code was read on 2026-12-17:

1. **Input**: `[CLS] <type> question: ... [SEP] [MASK] option 0 [MASK] option 1 ... [SEP] state [SEP]`,
   up to 512 tokens, the question and options in the first 192.
2. **The encoder**: ModernBERT-large, below.
3. **The question's type** (choice, score, or yes-or-no) adds one of three learned vectors to every
   token.
4. **Two ordinary transformer layers**: layer normalization with an offset before attention and before
   the feed-forward layer, 16 heads with biases, a feed-forward layer of 4,096 with ReLU, no rotary.
5. **A scorer for each option**: at each option's `[MASK]`, layer normalization, dense 1,024 to 1,024,
   GELU, dense to 1. A softmax over the options, divided first by a temperature for the question's type
   and number of options, is the decision.
6. **A second head**, which reads the first token and four statistics of the decision, and says
   whether to act.

How it is proved here:

- **The scorer runs on every token**, and the proved output is a score for each. Which tokens are the
  options' markers is in the token ids, which are public. The reader takes those scores, divides by the
  temperature and takes the softmax: arithmetic on public numbers, outside the proof. This avoids a
  read at positions the input chooses, which no operation here does. The scorer costs a little more on
  every token than on a few.
- **The question's type is part of the model**: one commitment for each of the three, each adding its
  vector as a constant. No second input.
- **The two transformer layers** need nothing new: their offsets fold into the layers that read them.
- **The second head is left out.** It reads statistics of the softmax over the options, which is
  outside the proof.
- **Padding is not needed** for a text of exactly the commitment's length. A commitment is for one
  length, as decided.

## The model

ModernBERT-large, from its source in Hugging Face `transformers` and its published configuration, as a
research pass read them on 2026-12-17:

| | |
| --- | --- |
| Width, blocks, heads | 1,024, 28, 16 (64 channels to a head) |
| Feed-forward | 1,024 to 5,248, split in two halves of 2,624, `gelu(first) * second`, then 2,624 to 1,024 |
| Vocabulary | 50,368 tokens, so an embedding table of 51.6 million weights |
| Weights | 395 million; no bias in any layer but the classifier's last |
| Positions | None added. Rotary only: queries and keys are rotated by angles that depend on the position |
| Attention | Blocks 0, 3, 6, ... 27 attend to every token. The other 18 attend to tokens at most 64 away |
| Normalization | Layer normalization with a gain and no offset, before each half of a block. Block 0's first is absent |
| After the blocks | A last normalization; the mean of the tokens; dense 1,024 to 1,024, GELU, normalization; the classifier |

**Rotary**, exactly: within each head's 64 channels, channel i is paired with channel i + 32. At
position p, with θ_i = base^(−i/32):

```text
q'[i]      = q[i] cos(p θ_i) − q[i + 32] sin(p θ_i)
q'[i + 32] = q[i + 32] cos(p θ_i) + q[i] sin(p θ_i)
```

and the same for the keys. The base is 160,000 in the blocks that attend to everything and 10,000 in
the others. The values are not rotated.

**Laya** is this encoder, fine-tuned, with a head of its own on top (421 million weights in all,
Apache 2.0). The head is two ordinary transformer layers, a read of the tokens at positions the input
chooses, a scorer, and a softmax over a number of options that the request chooses. The encoder is what
this milestone covers. [What Laya needs beyond it](#what-laya-needs-beyond-this) is listed below.

## What exists and what is missing

| Part of the model | Today |
| --- | --- |
| Dense layers, as 1 × 1 convolutions | `st.conv2d` |
| Attention scores, softmax and the weighted average | `st.channel_dot`, `st.softmax_average`, over every key |
| Layer normalization | `st.layer_norm` |
| GELU | `st.activation`, a table |
| Residual adds, joins, parts, constants | `st.add`, `st.concat`, `st.take`, `st.constant` |
| The head's dense layers | `st.linear` |
| **Token ids to their embeddings** | Missing. A model's input is an int8 tensor |
| **Attention to tokens at most 64 away** | Missing. Every key takes part |
| **Rotary** | Missing. Nothing multiplies a tensor by numbers that differ along the positions |
| **`gelu(a) * b`** | Missing. Nothing multiplies two computed tensors element by element |
| The mean of the tokens | `st.avg_pool2d` is within 1/127 for a length that is not a power of two. Exact with the mask work below |
| **Padding** | Missing, and not in this milestone |

## The four operations

Each is described as the integer function it computes, then how it is proved, from what a reading of
the prover on 2026-12-17 found.

### 1. Product: `st.product(a, b, shift)`

```text
y[i] = saturate(rescale(a[i] * b[i], shift))
```

Two int8 tensors of one shape. The product is at most 2^14 in size.

**Proved** as the scaled add is: a table with a row for each element that reads `a` and `b` from the
bus and puts their product on the bus for a rescale table to take. The scaled add puts a sum of two
shifted values there, as an expression. A product in that place would put the lookup's own constraint
at degree 3, the most the library takes. So the product is a committed column with the constraint
`acc = a * b`, which costs one column and leaves that margin alone.

The smallest of the four. The existing rescale tables, their bounds and their sharing serve as they
are.

**The gated feed-forward layer** is then two convolutions from the same input, one with the GELU
table and one without, and their product. An activation cannot follow a `take`, so one convolution to
5,248 channels cut in two would not do; two convolutions of 2,624 give the same numbers, since each
output channel has its own weights.

### 2. Attention over a fixed subset: a mask on `st.softmax_average`

`softmax_average(scores, values, weights, mask=...)`. The mask is model data: for each query, the keys
that take part. The largest score, the weights, their total and the average are over those keys alone.
Every query keeps at least one key.

**Proved with no new constraint.** The softmax table already has a preprocessed flag on each cell,
`real`, which is off for the cells that pad a row out. A cell whose flag is off is not read, not looked
up, not counted and not summed. A masked key is such a cell. What changes is what fills the
preprocessed columns: the flags, the same flags in the table that proves the weighted average, and the
count of how often each score is read. A mask is part of the commitment's root, as weights are.

It is stored as a matrix of bytes, queries by keys, in `weights.npz`. A rule such as "at most 64 away"
would be smaller, and a matrix leaves nothing to interpret and covers a causal mask as well.

**What it does not save.** Every score is still computed and rescaled, masked or not. In the 18 blocks
that look 64 tokens each way, three quarters of the scores at 512 tokens are computed and thrown away.
Scores are about a tenth of a block's cells at that length, by an estimate, so this is left. A dot product over a band
of keys would be a new check, and is listed under [later](#not-in-this-milestone).

**The mean of the tokens** needs nothing more: it is this operation with equal scores, which gives the
exact rounded average for any number of tokens.

### 3. Rotary: `st.rotary(x, cos, sin, shift, half)`

```text
y[c, p] = saturate(rescale(cos[c, p] * x[c, p] + sin[c, p] * x[partner(c), p], shift))
```

`partner(c)` is `c + half` in the first half of each run of `2 * half` channels and `c − half` in the
second. `cos` and `sin` are model data, integers of up to 15 bits with the sign of the sine folded in,
one for each channel of each position. Nothing in the proof says they are cosines: they are part of
the model, as weights are.

Three ways to build it were weighed:

| Way | New constraints | Cost for each rotated tensor | Roundings |
| --- | --- | --- | --- |
| Two products with constant tensors, and an add | None beyond the product | About five tensors' worth | Three |
| A dense layer proved by rows, with its own wiring | None; a new check of the wiring | Two rows of 13 columns for each element, in a table of its own for each use | One |
| **A table like the scaled add's, with a weight on each side** | One table | One row for each element, tables shared | One |

**Proposed: the third.** A row reads `x` at its own index and at its partner's, both preprocessed, and
commits `acc = cos * a + sin * b`, which a rescale table takes. It is the scaled add with weights that
differ by row in place of two powers of two. The first way would add about three quarters to a block's
cost, by an estimate, and round three times. The second needs no table, and every use of it adds 13 columns to every
query of the proof.

Fifteen-bit constants make the rounding of the cosines themselves negligible. With int8 constants, 1.0
is exact only at a scale that leaves the angles a resolution of 1/64.

### 4. Embedding: `st.embedding(ids, table)`

```text
y[c, t] = table[ids[t], c]
```

`ids` are the model's input: integers from 0 to the vocabulary's size. `table` is int8, vocabulary by
channels. No arithmetic, no rescale, no table of activations.

**Proved as a lookup into the whole table.** One table has a row for each entry of the embedding
table, with its index and value preprocessed and a committed count of how often this input read it. A
second has a row for each output element: it reads the token's id, looks up
`(id * channels + c, value)` in the first, and puts the value on the bus as the output. This is how
the activation tables work, at 2^26 rows in place of 256. zk-inference-prover proves its embedding the
same way.

- **It fits, exactly.** 50,368 by 1,024 is 51.6 million entries, and a table may have 2^26, 67 million,
  rows.
- **It costs about what a block does.** An estimate: 400 to 500 million cells, about 10 GB and 6
  seconds, whatever the text's length. With segments it is a segment by itself.
- **The verifier checks each id against the vocabulary's size**, which the commitment states. Without
  that, an index could wrap round the field and name another row.
- **Only an embedding may read the ids.** Every other operation's bound assumes int8.
- It takes the last free kind of bus tuple. The next new kind after this milestone means renumbering
  them.

## Formats

**For the owner: these are format changes.** A model whose input is int8 keeps its files' layout. Its
commitment changes as after every milestone that touched the constraints: the arithmetizer's name
moves to `m24`, and a commitment made before does not verify.

- **`model.json`**: the operation types `product` (inputs, output, shift, table), `rotary` (input,
  output, shift, half, table) and `embedding` (input, output). A `softmax_average` may have a mask. A
  model's input tensor may be `ids`, with the vocabulary's size, in place of int8 values.
- **`weights.npz`**: `<operation>.cos` and `<operation>.sin`, int32; `<operation>.table`, int8,
  vocabulary by channels; `<operation>.mask`, uint8, queries by keys.
- **`io.npz` and `witness.npz`**: an input of ids is an int32 array. The reader takes int32 already.
- **`commitment.json`**: the public input may say it is ids and give the vocabulary's size; the table
  list gains `product`, `rotary` and the embedding's two tables. A chain's commitment follows its first
  segment's.
- **`proof.bin`**: unchanged, a chain's as well. Boundaries between segments stay int8.
- **The statement**: for a model of ids, "the committed model, on these token ids, produces this
  output". Turning text into ids is outside the proof, as resizing a photograph is.

## One length

*This was so when it was written. Since then [padding](PADDING.md) lets one commitment prove every
length up to its own, with the padding left out of the attention.*

A commitment made for 512 tokens proves texts of exactly 512 tokens. The rotary constants, the masks
and every tensor's shape are for that length.

What that means in use:

- A shorter text needs a commitment for its own length. Setup is deterministic, so anyone can make one
  from the model's files. At this size that took from ten seconds to a minute in milestone 23's
  measurements, by the length.
- Padding a text out with the padding token, and letting the model attend to the padding, proves a
  different function from the one the model was trained to compute. It is not proposed.

**Why padding is not here.** A padding mask is not model data. It depends on the input, so it has to be
a public value, and every block needs it. With segments, each segment's statement would need it: a
second public tensor, where a statement has one input and one output, and a chain's boundary one
tensor. That is a change to the statement, the commitment and the chain, larger than any of the four
operations. It is the first thing listed under [later](#not-in-this-milestone).

## Whether int8 is enough

What is published, as a research pass read it:

- **Eight-bit weights are harmless; eight-bit activations are not.** For BERT-base with no fine-tuning,
  Bondarenko and others report GLUE falling from 83.1 to 71.0, and MNLI from 84.9 to 50.3. With every
  activation at eight bits but the residual sum after the feed-forward layer, MNLI is 82.6.
- **The cause is a few channels far larger than the rest** in the residual stream, at the inputs of the
  normalizations. FQ-ViT found channels over 40 times the median in a vision transformer, and restored
  83.3% from 23.6% with a power of two for each channel. Sixteen bits on those tensors, or a scale for
  each group of channels, does the same for BERT with no fine-tuning.
- **Softmax at eight bits and a table for GELU are comparatively harmless.**
- **With fine-tuning for quantization, integer-only BERT loses nothing** (I-BERT). That is not on offer
  here: the point is to prove a published model.
- A published int8 conversion of a ModernBERT says the model "carries large per-channel activation
  outliers". No task accuracy for a static int8 ModernBERT-large was found.

What this project has: a number for each channel of the residual stream, up to 4 in DeiT-Tiny. There
the quantizer's loss went from 5.9 points to 2.5, about two of those points from the numbers and one
from searching for each scale. That is the published remedy in a small form. Whether numbers up
to 4, or up to 64, hold 28 blocks 1,024 wide is not known. Two more things are unknown at this width:
layer normalization's gains have about a fifth of the room they had in DeiT-Tiny, and nobody has
measured rotary or the gated product in integers.

So the plan measures before it builds. The measurement needs no prover: `st.quantize` and the int8
functions are Python. It needs the model's weights, which is a download the owner has to allow.

**If int8 is not enough**, the fix is wider numbers in the residual stream, item 6 of
[`REAL_MODELS.md`](REAL_MODELS.md): a change to the quantization spec, and a different milestone. The
four operations would still be needed, with other bounds.

## Step 1, built

On 2026-12-17: the four operations in the package's Python, Laya's decision model in
`examples/laya.py`, and its reference. What was found on the way is in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-1). Two things bear on the steps after it:

- **The embedding's gather is done in numpy.** tinygrad's indexing would sum over all 50,368 rows
  for every element. The prover's lookup is unaffected.
- **Export checks itself with the reference implementation**, which loops over every score. At 512
  tokens and 16 heads that is millions of Python steps for each of Laya's 30 attentions; at 128 it is
  a sixteenth. Step 2 measures at 128.

## Step 2, measured

On 2026-12-18, with Laya's weights: **int8 is not enough.** On held-out questions the int8 model
picks the real model's option 75% of the time for yes-or-no questions, 62% for choices of four and
36% for scores, and the residual stream's error passes 60% by the ninth layer of 28. Numbers for the
stream's channels above about 4 are refused by the layer normalization's bounds at 1,024 channels.
The details, and what would be needed, are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-2-the-measurement). As decided, int8 is kept
for now: steps 3 to 6 build the operations, and wider numbers are a later question.

## Step 3, built

On 2026-12-18: the product in the prover, a `product` table with the constraint `acc = a · b`, its
accumulators taken by a rescale table, and the arithmetizer name moved to `m24`. A gated model with
two products is set up, proved and verified on the command line. The details are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-3-the-product).

## Step 4, built

On 2026-12-18: the mask in the prover, with no new constraint. It turns off the flags the softmax and
dot check tables already have, and the reads of the scores it drops. A masked attention block is set
up, proved and verified on the command line. The details are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-4-the-mask).

## Step 5, built

On 2026-12-18: the rotary in the prover, a `rotary` table with the constraint
`acc = cos · a + sin · b`, its partner read at a preprocessed index and its integers preprocessed,
its sums taken by a rescale table. A convolution and a rotary with real angles are set up, proved
and verified on the command line. The details are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-5-the-rotary).

## Step 6, built

On 2026-12-18: the embedding and token ids in the prover. An entries table for each embedding, keyed
`channel × vocab + id`; a shared embedding table that reads each id and looks its row up; the
vocabulary's size in the commitment, and the verifier's check of each id. A model of six ids is set
up, proved and verified on the command line. The details are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-6-embeddings-and-token-ids).

## Step 7, the exit test

On 2026-12-18. Small encoders with every new operation go through `st.segment`, setup, proving and
verification as chains, and give what `st.evaluate_batch` gives. ModernBERT-large's shape, with random
weights, proves as a chain at 128 tokens in 112 seconds with a peak of 17.2 GB, and at 512 tokens in
745 seconds with a peak of 31.2 GB. Both are under the 40 GB the exit test asks for. That needed each
embedding's entries split into tables of at most 2^22 rows, which the owner agreed. The third item,
Laya's real weights proved, waited for int8 to be enough; it was done with wider numbers, in
[milestone 25's exit test](WIDER_NUMBERS.md#step-6-the-exit-test). The details are in
[`NOTES.md`](NOTES.md#milestone-24-text-encoders-step-7-the-exit-test).

## Steps

Each ends with its tests passing and a report. Steps 1 and 2 are Python only.

**1. The four operations in Python, and Laya written with them.**
The int8 functions and their numpy references in `quant.py`; the real-number functions in `real.py`;
the quantizer's rules for each; `evaluate.py`; export to `model.json` and back; an input of ids from
`st.export` to `st.evaluate_batch`. Laya's decision model in `examples/`, written with `real`, reading
its published weight names.
Tests: each int8 function against its reference on random tensors; the reader that shares no code with
the package, for the four; a small Laya with random weights against outputs computed once by the
reference implementations and stored, which checks the pairing of the rotary, the window, the gated
layer and the head. That needs `transformers` and PyTorch once, in a scratch environment, and no
weights. Nothing can be set up or proved yet.

**2. The measurement, with Laya's weights.**
Laya's weights and tokenizer, quantized with `st.quantize` on a few hundred decision questions of the
kinds its card lists, each padded or cut to one length. Measured against the real-number model: how
often the int8 model picks the same option, how often each is right where an answer is known, and how
close the hidden states are, block by block, so that where it goes wrong can be seen. With numbers for
each channel of the stream up to 1, 4, 16 and 64.
Then a report. Int8 is kept whatever it shows, for now.

**3. Product, in the prover.** The table, its place in the table list, the gated layer. Negative
tests: a product that is not the product; an operand from another element; a bound exceeded, refused
at setup.

**4. The mask, in the prover.** Flags, read counts and the witness. Negative tests: a witness that
takes its largest score from a masked key; one that gives a masked key a weight; one that totals over
every key; a mask that leaves a query with nothing, refused at setup; another mask, another root.

**5. Rotary, in the prover.** The table and its constants. Negative tests: the partner's value from
another channel; other constants than the committed ones; a sum that is not the sum.

**6. Embedding and ids, in the prover.** The two tables, the typed input, the verifier's check of each
id, the statement. Negative tests: an output that is not the id's row; a row of another token; an id
outside the vocabulary; ids changed after proving; counts of reads that are not the reads; an operation
other than an embedding reading the ids, refused at setup; ids given to a model of int8 and the
reverse. The random `io.npz` files of the audit, with an int32 array.

**7. The exit test, measurements and documents.** A `modernbert` model in `measure.rs`. The search
for second answers, for the product and the rotary. Each new condition removed in turn. `DESIGN.md`,
`NOTES.md`, `DECISIONS.md`, the README, and a section of the audit.

Steps 3 to 6 each change constraints, so each gets the full treatment. They are independent of each
other but for the table list's order, and could be reordered.

## Exit test

- **A small encoder with every new operation**, random weights, goes from `st.export` through
  `st.segment`, setup, proving and verification on the command line, and gives what `st.evaluate_batch`
  gives.
- **ModernBERT-large's shape, random weights**: the embedding table of 50,368 tokens, 28 blocks with
  rotary, the window in 18 of them, the gated feed-forward layer, the mean and the head. Proved as a
  chain at 128 tokens and at 512, with peak memory under 40 GB.
- **If step 2 was allowed and passed**: one text through the real weights, in int8, proved, with the
  class the real-number model gives.

**An estimate of the cost.** A block here has about half as many tensor elements again as the block
measured at milestone 23: the feed-forward layer is wider and has a product, and two tensors are
rotated. That puts a block near 180 million cells at 128 tokens and 1.2 billion at 512, and a segment
of one block at 512 tokens near 33 GB at its peak. If that is over, a block is cut in two at the place
between its attention and its feed-forward layer.

## Risks and things not known

- **Int8 may not hold.** Step 2 is there to find out early.
- **Layer normalization at width 1,024** has a fifth of the room. The quantizer gives a gain as many
  bits as the bound leaves, so the gains get coarser. Step 2 measures the effect with everything else.
- **The embedding table is the tallest table by far**, and the prover sizes several things by the
  tallest. Its real cost is an estimate until step 6.
- **A mask makes the scores a waste in most blocks.** It is cheap to prove and not cheap to run.
- **The step-2 measure is of filling in masked words**, which is what the published weights were
  trained for. A fine-tuned classifier could be more forgiving or less.
- **The reference outputs in step 1 come from one version of `transformers`.** The fixture records
  which.

## What Laya needs beyond this

[The target](#the-target-layas-decision-model) says how each part is covered. What is left out:

- **Padding**: a text must be exactly the commitment's length. Built since, by the plan in [`PADDING.md`](PADDING.md).
- **The second head**, which says whether to act. Planned in [`SECOND_HEAD.md`](SECOND_HEAD.md), and
  stopped after its first step: its act probability was 1 on every question measured, and Laya's
  README says to use its confidence instead, which `examples/laya.py` computes from the decision.

Its publisher's package now uses another engine by default, and calls this model the classic encoder.
The owner chose it as the smallest open decision model.

## Not in this milestone

- Padding, and with it a second public value in a statement.
- Laya's own head.
- Scores computed only where the mask keeps them.
- Wider numbers, cheaper rescales, and several entries to a row of the embedding table.
- Decoders: causal masks need nothing more than the mask here, but the next-token check and the
  output layer are their own work.

## Decided

The owner decided these on 2026-12-17:

1. **The order**: Python and the measurement first.
2. **The weights for step 2**: Laya's, 843 MB, Apache 2.0, with its tokenizer. The target is Laya's
   decision model, not ModernBERT-large alone.
3. **The format changes** listed above.
4. **One length for each commitment**, with padding later.
5. **Rotary as a table of its own.**
6. **Int8 for now.** Step 2 measures and reports; it is not a gate for wider numbers, which stay a
   later question.

## Sources

- ModernBERT: `modeling_modernbert.py`, `configuration_modernbert.py` and `masking_utils.py` in
  [huggingface/transformers](https://github.com/huggingface/transformers); the configuration of
  [answerdotai/ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large); the paper,
  [arXiv 2412.13663](https://arxiv.org/abs/2412.13663).
- Laya: [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) and its code.
- Quantization: Bondarenko and others, [arXiv 2109.12948](https://arxiv.org/abs/2109.12948); I-BERT,
  [arXiv 2101.01321](https://arxiv.org/abs/2101.01321); Q8BERT,
  [arXiv 1910.06188](https://arxiv.org/abs/1910.06188); FQ-ViT,
  [arXiv 2111.13824](https://arxiv.org/abs/2111.13824).
- [sg-ai-safety-hub/zk-inference-prover](https://github.com/sg-ai-safety-hub/zk-inference-prover), for
  how it proves an embedding, rotary and a causal mask.
- These were read by a research pass and summarized. The formulas for the rotary and the window were
  quoted from the source; the figures from the papers were not checked a second time.
