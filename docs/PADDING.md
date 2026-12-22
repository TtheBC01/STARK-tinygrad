# Padding: a plan

Written on 2026-12-20, from a reading of the prover and of Laya's code that day. The owner started
it the same day and chose that the ids say a text's length (decision 2). Step 1 is
[built](#step-1-built), step 2 [wrote the constraints down](#the-padded-softmaxs-constraints), and
step 3 [built them](#step-3-built), step 4 [made chains of padded models](#step-4-built), and
step 5 is [the exit test](#step-5-the-exit-test). Where they differ from the plan below, their
reports say so.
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

## Step 2, the constraints written down

On 2026-12-20, before any of it is built: step 3 builds [the constraints below](#the-padded-softmaxs-constraints)
as they stand, or changes them here first. They differ from the proposal in one way: no column
`w` for the weight a cell emits. Its own weight is held to 0 where the cell is off, which needs one
column fewer and leaves the dot check and the total as they are.

The search for second answers is `tests/test_second_answers.py`, the tests named `padded`. It
writes the equations of one run of a padded softmax over the field again and tries every largest
score from −128 to 383. A weight that the table does not fix may be any of five field values. It
does this on 400 runs, with the following chosen at random:
- up to 7 keys and a window;
- the text's length;
- the query, before the text's end or past it.

- **With every check, the one answer is the spec's**: `softmax_hints_ref`'s largest score and
  weights.
- **Without the weight's check**, a key that is off takes any weight, and second answers get in on
  145 of the 400 runs.
- **With `real` in place of `on` as the exponential lookup's multiplicity**, no second answer gets
  in. But 89 honest runs have no answer at all, since a key past the text would then have to be
  within 255 of the largest score and weigh 0. So `on` there is for completeness.
- **Without a query's own key**, a query past the text has no key on 47 runs, and takes other keys
  than the spec's on 33. That is the rule of the spec, and what keeps a query from having no key.

## Step 3, built

On 2026-12-20: the prover proves a padded model, with the constraints
[below](#the-padded-softmaxs-constraints) as written in step 2. They are built as written. Beside
them:

- **Setup's checks**, in `Model::new`:
  - a padded model's embeddings have the padding token, and every softmax is padded over the
    text's positions, with a mask that keeps each query's own key;
  - a model with no padding token has no padded softmax;
  - nothing else mixes positions: no dense layer or pooling, only 1 × 1 convolutions of a stride
    of 1, and a channel dot's scores are read by softmaxes alone.
  - **One difference from the Python**: the prover accepts a join or part that keeps every element
    at a copy of its position, as a join of whole tensors along the positions does. The Python
    refuses every join or part along the positions, so it is the stricter of the two.
- **The commitment**: `public_input` has `pad`. The length table comes second in the table list.
  The commitment is refused unless it has the length table exactly where it has a padded softmax
  table, and a padding token with them.
- **The verifier**:
  - refuses ids that are not a text then the padding token, before anything else;
  - mixes the padding token into the transcript with the ids;
  - adds each position's bit to the lookup sum.
- **The arithmetizer's name** moved to `m26`, and the stored models with it.

**Tests**, in `prove.rs`, on attention over a padded text of six tokens, with a window and
without:

- **An honest proof verifies at every length from 1 to 6.** Its output at the text's positions is
  exactly that of the same model, unpadded, run on the text alone.
- **These are refused or rejected:**
  - a key past the text given a weight;
  - a key of the text given none;
  - a query past the text without its own key;
  - cells that take part against their keys' bits, with `on` set as the prover likes;
  - a largest score taken from a key past the text;
  - a proof of another length, with the length table's bits its own, or the verifier's;
  - one bit of the length table changed;
  - ids that are not a padded text, at the verifier and at the prover;
  - commitments edited: no padding token, another one, no length table, a softmax table not
    padded, a length table too short;
  - a commitment of a whole text checked with another padding token.
- **Setup refuses**:
  - an unpadded softmax in a padded model, and a padded one without a padding token;
  - a convolution three positions wide, a pooling, a dense layer;
  - a part that moves positions;
  - scores read by no softmax;
  - a padded mask without the query's own key.
- **In Python** (`tests/test_padding.py`), the small Laya, padded, is set up, run, proved and
  verified at lengths of 5, 12 and 1. The verifier refuses:
  - another output;
  - the ids of a longer text, and of a shorter one;
  - a token after the padding.

**Every new condition removed in turn: 20 of 20 caught.** Three were not caught at first, and each
got a sharper test:
- **`on`'s equation.** The attacks had let the trace builder set `on` honestly. A test now sets it
  as a cheating prover would.
- **`on` in the choice of the largest score.** No test had taken the largest from a key past the
  text. One now does.
- **The commitment's rules on the length table.** A commitment that breaks them is rejected
  anyway, by the lookup sum or the constraints. A test now holds `validate` to them directly.

**Found on the way**: the check of a table list took a layer normalization's tables to be one
place later than they are once a length table is second. The Python test of the small Laya, which
has layer normalizations, found it; the Rust tests' model has none.

**Checks**: `cargo fmt` and `cargo clippy -D warnings` are clean, and the build without default
features too. The full Rust suite passes: 425 tests, one ignored as before. The full Python suite
passes: 1,616 tests, 29 skipped as before.

**Not yet** at step 3: a chain of a padded model, which is step 4, and what padding costs, which
step 5 measures.

## Step 4, built

On 2026-12-20: a padded model is cut into a chain, set up, run, proved and verified.

**How a segment gets the length.** A segment after the first has no ids, so it cannot count the
length itself.
- **Which segments are given it**: those with a padded softmax. They are parts of the padded text:
  - their `model.json` says so on its input;
  - their `io.npz` holds `length`;
  - their commitment holds `tokens`, the text's number of positions.
- **A segment with no padded softmax** is an ordinary model, and is given nothing.
- **The statement** of a part of the text is the segment on its input and a text of that length,
  producing its output. The length is bound to the transcript with the input.
- **The verifier refuses**:
  - a length outside 1 to `tokens`;
  - a length given to a segment that does not take one;
  - a segment that takes one and is given none.
- **The chain's verifier** finds the length from the chain's ids and the first segment's padding
  token, refusing ids that are not a padded text, and gives it to each part of the text.
- **The chain's commitment is refused** where a part's `tokens` is not the number of the chain's ids,
  or the first segment has no padding token.
- **`proof.bin` does not change**: the length is not in it.

**In Python**:
- `st.segment` marks those segments;
- `st.run_chain` finds the length from the ids and gives it to them;
- `st.run` and `st.evaluate_ref` take `length`, for a part of a text alone;
- the witness writes it to `io.npz`.

**Tests.**
- **In `chain.rs`**: a padded chain of three segments, the embedding, the attention and a
  convolution after it.
  - At lengths 1, 3 and 6 it verifies, and gives the whole model's output.
  - The attention proved for a text of 4, on the ids of a text of 2, is rejected in the chain.
  - Alone, the attention verifies for its own length, and not for another, none, 0 or 7.
  - The first segment given a length is rejected.
  - Ids that are not a padded text are refused by the chain.
  - Chain commitments with another number of positions, or no padding token, or a length given to
    a segment with no padded softmax, are refused.
- **In `prove.rs`**: a part of a text is given a length inside its positions.
  - Every bit 1, as for the whole text, claimed as a text of 7 or of 0, is refused.
  - A part that reads ids, or has no padded softmax, is not one.
- **In Python**: the small Laya, padded, cut into four segments, is proved and verified as a chain
  at lengths 7 and 1.
  - The segments given the length are exactly those with a padded softmax, and their `io.npz` holds
    it.
  - The verifier refuses a longer text, a token after the padding, and another output.
  - A part of a text is written and read back. It is refused when run, or evaluated, without a
    length.

**Each condition removed in turn: 7 of 8 caught.** The one not caught is the length in the
transcript. No test can see it: two lengths inside the text's positions give different bits, so
the lookup sum already refuses a proof of one length checked as another. It is kept so that the
statement is bound, as the padding token is.

**On the way**: the script that removes conditions in turn did not restore `chain.rs` at first,
so three of its removals stayed in and spoiled the runs after them. It was found and rerun; the
results above are of the rerun.

**Checks**: `cargo fmt` and `cargo clippy -D warnings` are clean, and so is the build without
default features. The full Rust suite passes: 430 tests, one ignored as before. The full Python
suite passes: 1,617 tests, 29 skipped as before.

## Step 5, the exit test

On 2026-12-20. The four items:

1. **A small padded encoder**, random weights, with a window and a head, goes from `st.quantize`
   through `st.segment`, setup, proving and verification at several lengths with one commitment,
   and gives what `st.evaluate_batch` gives:
   - as one model, at lengths 5, 12 and 1;
   - as a chain of four segments, at 7 and 1.

   At the text's positions it gives exactly what the same model gives on the text alone, at every
   length (`tests/test_padding.py`, and in Rust `prove.rs` and `chain.rs`).
2. **Laya, padded, at 128 tokens**: on questions of their own lengths it picks the real model's
   option on 93.2%, 96.2% and 86.4% of yes-or-no, choice and score questions. Those are
   [step 1's](#step-1-built) figures; the model is the one step 1 measured.
3. **Two questions of different lengths through Laya's real weights**, proved under one commitment.

   - **The model**: Laya padded at 128 tokens, quantized as in step 1 (the same 149 wide tensors),
     cut into 8 segments; 7 of them are parts of the text, given its length.
   - **The questions**: the first held-out yes-or-no question, of 95 tokens, and the type's
     shortest, of 87 (`tools/prove_laya.py --padded --question 0,shortest`). Neither was chosen
     because it works.

   | Question | Tokens | Answer | Real model's option, its probability | Proved option | Prove | Proof |
   | --- | ---: | ---: | --- | ---: | ---: | ---: |
   | First | 95 | 1 | 1, 0.991 | **1** | 127 s | 17.5 MB |
   | Shortest | 87 | 0 | 0, 0.985 | **0** | 127 s | 17.5 MB |

   - **Both proofs verify against one `commitment.json`**, and another output is refused for each.
     Setup took 20 s, and setting up again from the same files gives the same commitment, byte for
     byte.
   - **The prover's peak** was 21.0 GB.
   - **A first try was stopped** by the kernel's out-of-memory killer while proving the second
     question. My scratch files, on a filesystem held in memory, took 22 GB beside the prover's 21.
     With old ones removed, both proved.

4. **ModernBERT-large's shape, padded**, with Laya's widths and a text of three quarters of the
   tokens, measured as milestone 25 measured it unpadded (`measure.rs` with
   `modernbert:...:wide:padded`; `docs/measurements/padding.jsonl`). Its head is a dense layer at
   every token in place of the mean, which would mix the positions.

| | 128 tokens, 8 proofs | | 512 tokens, 29 proofs | |
| --- | ---: | ---: | ---: | ---: |
| | unpadded | **padded** | unpadded | **padded** |
| Cells | 6.42 billion | **6.45 billion** | 30.87 billion | **31.48 billion** |
| Prove | 121 s | **126 s** | 810 s | **820 s** |
| Peak memory | 19.9 GB | **19.9 GB** | 35.3 GB | **36.2 GB** |
| Chain proof | 14.2 MB | **14.4 MB** | 70.0 MB | **70.6 MB** |
| Verify the chain | 0.45 s | **0.46 s** | 4.37 s | **4.40 s** |

At 128 tokens the chain's output is the whole model's. At 512 the comparison is not made, as in
milestone 25.

**What it costs**: 0.5% more cells at 128 tokens and 2.0% at 512, against step 2's estimates of
0.75% and 3%. The peak at 512 is 0.9 GB more, at 36.2 GB of the 40 allowed. By kind, on four blocks
at 128 tokens:
- the softmax tables grow by 38%, against an estimate of 45%;
- the length table is 1,024 cells;
- the rest moves only with the head.

**A short text still costs the commitment's length**: decision 3 proposed commitments at 64, 128,
256 and 512 tokens. Laya at 512 tokens has since been [measured and proved](LONG_TEXTS.md): a question of
95 tokens took as long there as one of 512.

## The padded softmax's constraints

**The verifier's bits.** The verifier finds n from the ids, and checks them natively:
- the first id is not the padding token;
- every id from the first padding token on is the padding token.

For each position p below N it supplies the tuple `(LENGTH, p, L_p)` with L\_p = 1 where p < n
and 0 where not, and adds its term to the LogUp sum as it adds the public input's. It binds n to
the transcript with the public input, before any challenge. In a chain, every segment with a padded
softmax is given the chain's n, which the first segment's ids give.

**The length table**, one for each proof with a padded softmax, of a row for each of the N
positions:

| Column | Kind | What it is |
| --- | --- | --- |
| `position` | preprocessed | p |
| `is_real` | preprocessed | 1 on the N rows, 0 on the rows that pad the table out |
| `reads` | preprocessed | how many real cells of the proof's padded softmax tables have key p |
| `L` | committed | the position's bit |

It reads `(LENGTH, p, L)` with multiplicity `is_real`, and puts `(LIVE, p, L)` on the bus with
multiplicity `−reads`. It has no constraint: the verifier's term balances the read for its own bit
and no other value.

**A padded softmax table** holds padded operations alone, and says so in the commitment. Beside a
softmax table's columns it has:

| Column | Kind | What it is |
| --- | --- | --- |
| `key` | preprocessed, one for each row | the key of the row's first cell. A row holds consecutive keys of one run, so cell t's is `key + t` |
| `own_t` | preprocessed, one for each cell | 1 where the cell's key is its query's own position. Only where `real_t` is 1 |
| `l_t` | committed, one for each cell | the cell's key's bit |
| `on_t` | committed, one for each cell | whether the cell takes part |

For each cell:

```text
on_t = real_t · l_t + own_t · (1 − l_t)                  degree 2
(real_t − on_t) · weight_t = 0                         degree 2
read (LIVE, key + t, l_t)            with multiplicity real_t      new
look (exponential, m − s_t, weight_t) up with multiplicity on_t    was real_t
```

and over the run, as now but with `on_t` for `real_t` where a cell is chosen:

```text
count = keep · count_prev + Σ_t selector_t · on_t                  degree 2
Σ_t selector_t · on_t · (m − s_t) = 0                              degree 3, as now
total = keep · total_prev + Σ_t real_t · weight_t                   as now
```

- **For a real cell, `l_t` is its key's bit.** The read balances only against the length table's
  `(LIVE, p, L_p)`, and those are the verifier's bits. So `on_t` is the spec's: 1 for a key before
  n, and for the query's own key, and 0 for the others. A cell that is not real has `own_t` = 0, so
  `on_t` = 0 whatever `l_t` is.
- **A cell that is off weighs 0**, by the second equation, since `real_t − on_t` is then 1. So the
  total adds the weights of the cells that are on, and the dot check table, which reads every real
  cell's weight, adds nothing for the others. It does not change.
- **The largest score is of a cell that is on**, and every cell that is on is within the table's
  256 distances of it, as `real` did before. Nothing ties it to the scores of cells that are off.
- **Every query has a cell that is on**: its own key. So the count can reach 1 and the total is at
  least W[0], as now.
- **The scores are read with `real_t`**, as now. So the tables that write them, and their read
  counts, do not change.
- **Every constraint is of degree 3 or less**, and every lookup's multiplicity is one column.
  That is what the library's bound of 3 needs: see [what the prover does now](#what-the-prover-does-now).

**Setup refuses**:
- a padded table with an operation that is not padded, and the reverse;
- a padded softmax whose queries and keys are not the same N positions, or whose mask leaves out a
  query's own key;
- a padded model in which anything but attention mixes positions, as the Python does.

It counts each position's `reads` from the masks.

**Bus ids.** `LENGTH` and `LIVE` take fixed ids 3 and 4, of the thirteen free below the numbered
kinds. No kind is renumbered.

**What it costs.** Each cell gains two committed columns and a lookup: half a LogUp pair, two
columns of the interaction trace. A cell has nine columns now (three committed and six of
interaction), so the softmax tables grow by about 45%. In milestone 25's measurement at 128 tokens
they are 1.7% of a proof's cells, so this is 0.75% more. At 512 tokens the scores are four times as
large a share, by an estimate, so about 3%.

**Weighed and not chosen: one lookup for a row**, of the row's first key and its number of live
keys c, with the cells' bits held to `c` by constraints: bits, in order, adding up to c. It saves
about half of the cost above, at the price of more constraints. It can be done later if the softmax
tables matter at 512 tokens.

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
