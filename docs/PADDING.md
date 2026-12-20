# Padding: a plan

Written on 2026-12-20, from a reading of the prover and of Laya's code that day. The owner started
it the same day and chose that the ids say a text's length (decision 2). Step 1 is
[built](#step-1-built); where it differs from the plan below, its report says so.
Figures marked as estimates are estimates. It is one of four plans for what Laya still lacks: this
one, [the second head](SECOND_HEAD.md), [wider attention](WIDER_ATTENTION.md) and
[long texts](LONG_TEXTS.md).

## The short version

A commitment proves texts of exactly its number of tokens, N. Real questions have many lengths, so
today each length needs its own commitment.

Laya itself handles shorter texts the usual way. Its code pads a batch with the padding token, and
every attention leaves the padded keys out (`attention_mask` in the encoder, `src_key_padding_mask` in
the head). Nothing else in a ModernBERT block mixes positions: layer normalization, the convolutions,
the adds, the product and the rotary each work on one position at a time. So **the outputs at the
first n positions are exactly those of the same model run on the n tokens alone.** A proof can do the
same.

The proposal:

- **The statement gains the text's length n**, a public number from 1 to N. The verifier turns it
  into one bit for each position: 1 for a position before n, 0 after it.
- **Every attention leaves out the keys at or after n**, as Laya does. A padded query also keeps its
  own key, so that no query is left with no key at all. Its output is never read by a real position.
- **In the prover**, the softmax's flag for each cell, which says whether the cell takes part, is
  today preprocessed. It becomes a committed column. The column is tied to the mask in the
  commitment and to the key's bit, which the cell reads from the bus. The verifier supplies the bits
  itself, as it supplies the public input now.

One commitment then proves every length up to N, at the cost of N. A few commitments, such as 64,
128, 256 and 512, keep the waste under half.

## Step 1, built

On 2026-12-20: padding in the spec and the Python package, and a measurement on Laya. The prover is
untouched, and refuses a padded model.

**As decided.** The owner chose that the ids say a text's length. The length is the position of the
first padding token, every id from there on must be it, and the text holds none. So a model keeps
one input, and `io.npz` does not change: the plan's `length` is gone. The verifier of step 3 will
count the length from the ids and check the padding. Two more differences from the plan:
- **The padding token is on the embedding** (`pad` in its entry of `model.json`), not on the input
  tensor, since the embedding is the one reader of the ids.
- **Each softmax also says `padded`.** A model must have both or neither.

**What was built**:
- **`quant.py`**: the rule in `SoftmaxParams.keep`, `text_length`, and the length in every softmax
  function and its references.
- **Tracing** finds the length from the embedding's padding token.
- **`ModelDescription`** refuses a padded model in which anything but attention mixes positions,
  and an unpadded softmax in a padded model.
- **`evaluate_batch`** works the lengths out in numpy, beside the embedding, and gives them to the
  compiled function.
- **In real numbers**: `real.text_lengths`, and `real.softmax_average(..., lengths=)`.
- **`st.quantize`** measures each tensor's size and error at the texts' positions alone. Values at
  padded positions are never read on the way to a text's, so they do not choose a scale.
- **The independent reader**, `examples/laya.py` with `Config.pad`, and
  `tools/laya_questions.py --natural`.
- `st.segment` refuses a padded model until step 4.

**Tests** (`tests/test_padding.py`):
- The rule.
- The references against each other.
- Laya padded, in real numbers and in integers, against the same model run on the text alone. In
  integers it is equal exactly, for several lengths.
- The ways of evaluating, against each other and the independent reader.
- Writing and reading.
- Calibration that ignores padded positions. With it removed, the test fails.
- What a padded model may not be.
- The prover's refusal.

**On the way**: a mask for every tensor in the compiled search for the least error stalled tinygrad's
NV backend: a kernel that read hundreds of buffers. With one mask for each shape it runs.

**The measurement.** Laya's weights, padded at 128 tokens, quantized as in milestone 25:
- least error, `max_bits=16`, on 32 calibration questions of each type;
- measured on the same 460 held-out questions;
- each question at its own length, with no filler (`tools/laya_questions.py --natural`, seeds 24 and
  25 as before);
- the real model in PyTorch scoring each question alone, at its length, with no padding
  (`tools/measure_laya.py --padded`; 18 minutes on one GPU).

The questions are 65 to 128 tokens long. Of the 460, 428 are shorter than 128 and padded.

| Type | Questions | Lengths, median | Padded picks the real model's option | Of those padded | Milestone 25, filled to 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yes or no | 190 | 101 | **93.2%** (177) | 93.2% of 190 | 93.2% (177) |
| Choice | 130 | 122 | **96.2%** (125) | 97.1% of 102 | 93.8% (122) |
| Score | 140 | 116 | **86.4%** (121) | 86.0% of 136 | 83.6% (117) |

- **Every type is at or above the rate accepted in milestone 25**, which was decision 4's bar. Score
  is above 85% for the first time. The questions are not the same texts as milestone 25's, since
  they have no filler, so the two columns differ by more than the padding. The difference is inside
  the measurement's spread of about 3 points.
- **The padded real model is the real model.** Against PyTorch on the text alone, the scores at the
  options' markers are within 4e-4 and the chosen option is the same on all 460. So the padding
  changes nothing that the real model computes.
- **The real model is right** on 78.9%, 92.3% and 58.6% of the yes-or-no, choice and score questions,
  and the padded integer model on 80.5%, 92.3% and 53.6%.
- **The quantizer made as many wide tensors, of each width, as in milestone 25**: 149, of 13 to 16
  bits. No value of the stream saturates.
- **What it does not show**: texts much shorter than the commitment. The shortest here is half of it.
  A commitment of 512 tokens holding a question of 100 is the case [long texts](LONG_TEXTS.md) will
  measure.

## What the prover does now

From a reading of `air.rs`, `prove.rs`, `model.rs` and `verify.rs` on 2026-12-20:

- **A softmax's cells.** One attention is three tables: the softmax table, a dot check table for the
  weighted sums, and a division table. In the softmax table:
  - each cell has a preprocessed flag `real`, and the committed score, weight and selector;
  - `real` turns the cell on: it is the multiplicity of the cell's three lookups (the score read, the
    exponential, the weight it puts on the bus), and it is a factor in the cell's terms of the
    largest score, the count and the total.
- **A mask today.** A fixed mask, such as the window of 64 tokens, turns `real` off. It also clears
  the dot check's flag for the same weight. Both are preprocessed, so a mask is part of the
  commitment's root.
- **The degree bound is tight.** The library allows degree 3.
  - The term of the largest score, `selector · real · (max − score)`, is already at 3.
  - So is every LogUp pair whose multiplicity is a column.
  - So a flag may be **one** column, preprocessed or committed, but never a product of two.
- **Public values.**
  - The verifier adds the public input's and output's terms to the LogUp sum itself
    (`public_logup_sum`), and binds them to the transcript before any challenge.
  - No constraint reads a public number. Public data enters only through the bus.
- **Bus ids.** Ids 3 to 15 of the fixed kinds are free. The numbered kinds are full.

## The proposal

### The spec

A model may be **padded**. Its input is token ids, with `length` n, from 1 to N. In each
`softmax_average` of a padded model, query q takes key k when

```text
mask[q, k]  and  (k < n  or  k == q)
```

where `mask` is the attention's fixed mask, or all ones without one. For a real query, q < n, this
is its keys before n. For a padded query it is those and itself.

Only self-attention may be padded: its queries and keys are the same N positions. **Setup refuses a
padded model in which anything else mixes positions.** That covers a pooling, a convolution wider
than one position, and a join or part along positions other than taking a leading position, such as
token 0. Laya has none of these. ModernBERT's mean of the tokens, which `measure.rs` has and Laya does
not, would need its own rule, and is left out.

The ids at or after n may be anything in the vocabulary, since nothing real reads them. Decision 2 is
whether the verifier also requires them to be the padding token.

### In the prover

**A length table**, one for each segment that has an attention, of N rows. A row has:
- its position p, preprocessed;
- the number of softmax cells in the segment that read p's bit, preprocessed;
- the bit `L`, committed.

It reads `(LENGTH, p, L)`, which the verifier supplies for every p with `L` set to `[p < n]`. It puts
`(LIVE, p, L)` on the bus as many times as cells read it. `LENGTH` and `LIVE` take two of the free
fixed ids.

**In the softmax table**, each cell gains three committed columns:

| Column | Constraint | Degree |
| --- | --- | --- |
| `l`, its key's bit | read as `(LIVE, k, l)` with multiplicity `real` | a lookup, as now |
| `on`, the flag that replaces `real` | `on = real · l + self · (1 − l)` | 2 |
| `w`, the weight it emits | `w = on · weight` | 2 |

`self` is a new preprocessed flag, set where the key is the query's own position and `real` is set.
Then:

- `on` takes `real`'s place in the largest score's term, `selector · on · (max − score)`, still
  degree 3. It also replaces `real` in the count and as the exponential lookup's multiplicity.
- The weight goes on the bus as `w`, with multiplicity `real`, and the total sums `w`.
- A key that is left out then puts a weight of 0 on the bus. So **the dot check table does not
  change**: it reads every weight the fixed mask keeps, and the zero ones add nothing.
- The score is still read with multiplicity `real`. So no table that writes scores changes, and
  their read counts stay preprocessed.

**A model that is not padded** has no length table and keeps its softmax table as it is now. The
table's spec says which form it has.

**The verifier**:
- checks 1 ≤ n ≤ N;
- binds n to the transcript with the public input;
- adds the length table's N terms to the LogUp sum.

For a chain, every segment is given the chain's n.

### What was weighed and not proposed

| Way | Why not |
| --- | --- |
| A commitment for each length | No change at all, and setup is deterministic. But it means 512 commitments to publish and trust, at 10 seconds to a minute of setup each. A verifier given a text of 57 tokens needs the commitment for 57. |
| Adding a large negative number to padded keys' scores | What most code does in floating point. In the spec a score saturates at −128, and its weight is 0 only if the largest live score is far enough above it. When live scores are low too, padded keys would take weight. Not exact. |
| The verifier recomputes the preprocessed columns for n | That is setup, at every verification. |
| A padded query keeps its whole window, in place of its own key alone | Needs a bit for the query as well as one for the key, and `on` would then be a product of two bits and `real`: degree 3 in a constraint that feeds a degree-3 term. |
| A query with no key gives 0 | Changes the division gadget, which needs a total of at least 1. |

## In Python

- **`quant.py`**: `softmax_average` and its reference take `length`.
- **`real.py`**: the padding mask.
- **`evaluate.py` and the independent reader**: the same.
- **`st.quantize`**: takes each sample's length. It calibrates on the real positions only, since
  values at padded positions are never read and should not set a scale.
- **`st.export`**: marks the model padded.
- **`st.run_chain` and `st.verify`**: take `length`.
- **`examples/laya.py`**: the padding mask in its attentions and its head.
- **`tools/laya_questions.py`**: gains questions of their own lengths, without filler.

## Formats

**For the owner: these are format changes.**

- **`model.json`**: the input of ids may have `padded: true` and `pad`, the padding token's id.
- **`io.npz`**: a padded model's run has `length`, an int32 scalar, beside the ids.
- **`commitment.json`**: `public_input` has `padded`; the table list gains the `length` table; a
  softmax table has `padded: true` where it is the padded form.
- **The statement**: the committed model, on the first n of these token ids, gives this output at its
  first n positions. The output at later positions is in `io.npz` and stated as well, but means
  nothing.
- **`proof.bin`**: unchanged, a chain's as well. The length is in the public input, not in the proof.
- **The arithmetizer's name** moves once.

## What it costs

- **An estimate for the softmax tables**: each cell gains three columns and one lookup, beside its
  score, weight and selector and three lookups. So about half again of those tables. In milestone 24
  the scores and the softmax were about a tenth of a block's cells at 512 tokens, also an estimate. So
  about 5% more cells at 512 and less at 128. Step 3 measures it.
- **The length tables**: N rows each, nothing beside a block's.
- **A short text costs N.** A question of 60 tokens in a 512-token commitment costs what a 512-token
  one does, about 14 minutes. Decision 3 is about how many lengths to commit to.

## Steps

**1. The spec and the Python, and a measurement.**
- `length` through `quant.py`, `real.py`, `evaluate.py`, the reader, `st.quantize` and export;
  `examples/laya.py` padded; questions of their own lengths.
- Tests: each function against its reference; a padded model's first n outputs equal to the same
  model run on n tokens, exactly, in integers, for several n; calibration that ignores padded
  positions.
- Measured on Laya, at 128 tokens: how often the integer model, padded, picks the real model's
  option on questions of their own lengths. The real model scores each question alone, with no
  padding. This is how a commitment would be used.

Then a report.

**2. The design of the constraints, written down.** `DESIGN.md` gains the padded softmax: the length
table, the three columns, the degrees, and the search for second answers for each new equation.

**3. Padding in the prover.** Negative tests:
- a key after n given a weight;
- a key before n given none;
- a padded query's own key left out;
- `l` that is not the verifier's bit;
- another n given to the verifier;
- n of 0 and n past N;
- segments of one chain given different n;
- a padded model with a pooling over positions, refused at setup;
- an unpadded commitment given a length.

**4. Chains.** `st.segment`, `st.run_chain` and the chain's verifier with `length`.

**5. The exit test, measurements and documents.**

Steps 3 and 4 change constraints, so each gets the full treatment, with every new condition removed
in turn.

## Exit test

- **A small padded encoder**, random weights, with a window and a head, goes from `st.quantize`
  through `st.segment`, setup, proving and verification at several lengths with one commitment. At
  each it gives what `st.evaluate_batch` gives, and at the first n positions what the same model
  gives on n tokens.
- **Laya, padded, at 128 tokens**: on questions of their own lengths, the integer model picks the
  real model's option at the rate the owner sets (decision 4).
- **Two questions of different lengths through Laya's real weights**, proved with one commitment, each
  with the real model's option.
- **ModernBERT-large's shape, padded**, measured at 128 and 512 tokens, with a peak under 40 GB.

## Risks and things not known

- **The degree bound.** The design above keeps every term at 3 or under. A detail of the real tables
  could break that, and step 2 is there to find it before anything is built.
- **Calibration.** Short texts have fewer large values, and the massive activations sit at particular
  tokens such as the separator. A model calibrated on 128-token questions is not known to hold on
  20-token ones. Step 1 measures it.
- **Laya's head pads the same way**: `src_key_padding_mask` on both of its layers. Its first token is
  always real.
- **The scores at padded positions are output and mean nothing.** A reader who takes a score after n
  gets a number the proof states, of no meaning. `decide` takes only the markers, which are before n.

## Order with the other plans

- First of the four, as recommended: it is what makes Laya usable on real questions.
- [Long texts](LONG_TEXTS.md) is most useful after it.
- [The second head](SECOND_HEAD.md) and [wider attention](WIDER_ATTENTION.md) are independent of it.

## Decisions for the owner

1. **The rule**: keys at or after n are left out, and a padded query also keeps its own key.
2. **The padded ids**: anything in the vocabulary, or required by the verifier to be the padding
   token. The second makes the ids alone say the length, at the cost of one more check.
3. **Which lengths to commit to for Laya**: proposed 64, 128, 256 and 512, each set up once.
4. **The bar for step 1's measurement**: proposed the rates accepted in milestone 25, 93%, 94% and 84%,
   within the measurement's spread of about 3 points.
5. **The format changes** listed above.

## Sources

- Laya's `rl_common.py` (`DecisionModel.forward`, `collate_items`), at revision `ed6524f5`.
- ModernBERT's attention mask, as Hugging Face `transformers` has it, read for milestone 24.
- The prover: the softmax table and its mask in `air.rs` and `prove.rs`, `Model::read_counts` in
  `model.rs`, and `public_logup_sum` and the statement in `verify.rs`.
