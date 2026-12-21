# Wider attention and feed-forward inputs: a plan

Written on 2026-12-20, from milestone 25's simulation and a reading of the prover that day. The
owner started it on 2026-12-21, and chose to add the four readers to v1 (decision 1) and step 1's
bar (decision 2). Step 1 is [built and measured](#step-1-built-and-measured), and **misses the
bar**: the score questions did not move. The owner **stopped the plan there** the same day, and
kept step 1's Python behind `wide_reads`; see [the outcome](#the-outcome). Figures marked as estimates are estimates. It is one of
four plans for what Laya still lacks: [padding](PADDING.md), [the second head](SECOND_HEAD.md),
this one and [long texts](LONG_TEXTS.md).

## Step 1, built and measured

**What was built**, all in the Python package:
- **The spec** (`quant.py`):
  - a product reads two tensors of any widths, with the bound `2^(a−1) · 2^(b−1)`;
  - a rotary reads a wide tensor, with its bound from that width, and still writes int8;
  - a softmax's values may be wide, and its average then has their width. A row has at most
    8,192 / 2^(b−8) keys, so 512 at 12 bits, which keeps the weighted sums below 2^28 as for int8;
  - a dense layer or a convolution that writes a wide tensor may have an activation table of 2^b
    entries of b bits, applied after its saturation.
- **The recorder, the evaluator, export and its reference** carry these widths. In `model.json` a
  wide output of a dense layer or a convolution may have a `table` of 2^b integers. Nothing else in
  the files changes. The independent reader in the tests applies such tables.
- **`st.quantize(..., wide_reads=12)`**, with `max_bits`, widens what a convolution or dense layer
  writes where everything that reads it is a rotary, a product or a softmax's values, with its
  activation. Without it, nothing changes: every model quantizes to what it did.
- **`tools/measure_laya.py --wide-reads`.**

**Tests**, in `tests/test_wide_reads.py` (38):
- each function against its reference at 9, 12 and 13 bits;
- the bounds of each, and what they refuse;
- tables of the wrong width or size, and an activation of a wide tensor after anything but a dense
  layer or a convolution;
- each reader given a width it was not made for;
- a model with every new kind of wide read, whose files the independent reader evaluates to what
  `st.run` and `st.evaluate_batch` give;
- four ways its files can be wrong;
- the small Laya quantized with wide reads;
- the prover refusing such a model, until steps 2 and 3.

**The measurement.** Laya's weights, padded at 128 tokens, as in padding step 5, with
`wide_reads=12`, on the same 460 questions. In each block that widens the queries, keys and values,
the feed-forward layer's two halves with the GELU's table of 4,096 entries, and the averages: 172
tensors at 12 bits.

| Type | Questions | Picks the real model's option | Padding step 5 | The bar |
| --- | ---: | ---: | ---: | ---: |
| Yes or no | 190 | 91.1% (173) | 93.2% (177) | at least 93.2% |
| Choice | 130 | 95.4% (124) | 96.2% (125) | at least 96.2% |
| Score | 140 | **86.4%** (121) | 86.4% (121) | at least 88% |

**It misses the bar.** Score picks the same number of options; choice loses one question and yes or no four,
which is inside the measurement's spread of about 3 points.

**The numbers did get closer**, a little:

| Type | Output error, before and after | Probability difference, mean | Score correlation at the markers |
| --- | --- | --- | --- |
| Yes or no | 0.542 → 0.537 | 0.072 → 0.073 | 0.862 → 0.848 |
| Choice | 0.380 → 0.314 | 0.046 → 0.038 | 0.986 → 0.988 |
| Score | 0.230 → 0.205 | 0.144 → 0.133 | 0.943 → 0.954 |

**Why so little.** Each of the five convolutions reads a layer normalization's output, which is
int8. In the first block of score questions the normalization's error is 0.068 and the query's 0.061
at int8; at 12 bits the query's is 0.059. Most of a convolution's error comes from what it reads, so
widening what it writes removes little. Milestone 25's simulation gave 93% for score with these
tensors at 12 bits, but its own tables put that gain inside their noise. The integer model has
landed 3 to 5 points below the simulation before, and here the whole gain is gone.

**On the way**: the time to quantize each type barely changed, 320 to 372 seconds, though each GELU
table is 16 times as tall.

The figures are in `docs/measurements/wider_attention.jsonl`.

**What it means for the plan.** Steps 2 to 5, the prover's part, were for a gain that is not there.
What the owner may choose:
- **stop here and take the spec additions out**, keeping this report and the measurement, so that
  v1 says nothing the prover does not prove;
- **stop here and keep them**, behind `wide_reads`, refused by the prover;
- **look further first**: a layer normalization that writes a wide tensor is what this points at.
  That is another change to the spec and the prover, and wants a measurement of its own.

## The outcome

The owner chose to stop here and keep the spec additions, on 2026-12-21.
- **They stay in v1, behind `st.quantize(..., wide_reads=...)`**, which nothing uses by default.
  Every model quantizes as it did, and Laya's is milestone 25's, padded.
- **The prover refuses a model that uses them**, and a test holds it to that
  (`test_the_prover_does_not_yet_take_wide_reads`). Steps 2 to 5 are not done.
- **What would come next**, if accuracy on score questions is wanted again: a layer normalization
  that writes a wide tensor, measured first in the integer model, since the simulation was wrong
  here.

## The short version

With milestone 25's widths, the integer Laya picks the real model's option on these shares of
questions:

| Type | Agreement |
| --- | ---: |
| Yes or no | 93.2% |
| Choice | 93.8% |
| Score | 83.6% |

Score is two questions short of the 85% the owner set, and was accepted.

Milestone 25's simulation named what is left. It is the five convolutions that read a layer
normalization in each block:
- the queries, keys and values;
- the feed-forward layer's two halves.

Rounded at 12 bits in place of 8, beside the wide stream, the simulation gave 97%, 95% and 93%,
where it gave 93%, 96% and 89% without. The integer model came out 3 to 5 points below the
simulation each time, so score would be near 88 to 90%. That is an estimate.

Their readers are the ones milestone 25 kept at int8: the rotary, the softmax's values, the GELU
table and the product. A reading of the prover finds that **none of them range-checks its own
input**. Each reads from the bus, and the writer's table checks the range. So letting them read 12
bits is mostly a matter of bounds and table sizes, as milestone 25's step 3 was for convolutions and
adds. No new gadget is needed. The attention scores need nothing, since the rotary still writes int8.

The proposal:
1. Widen those five tensors to 12 bits, or as wide as each reader's bound allows.
2. Widen the GELU table and the weighted average's output with them.

As with milestone 25, the Python and a measurement on Laya's weights come first, and the prover only
if the measurement passes.

## Which readers, and their bounds

From `model.rs`. A rescale holds at most 30 bits (`MAX_RESCALE_BITS`), so an accumulator must stay
below about 2^29.

| Reader | Reads | At int8 | At 12 bits | At 16 bits |
| --- | --- | --- | --- | --- |
| Rotary | queries, keys | about 2^21.5 | about 2^25.5 | about 2^29.5, refused |
| GELU, in the convolution's rescale | the first half | a table of 256 rows | 4,096 rows | 65,536 rows |
| Product | GELU of the first half, the second half | 2^14 | 2^22 | 2^30, refused |
| Weighted average | values | up to 8,192 keys | about 1,028 keys | about 64 keys |
| Channel dot | the rotated queries and keys | unchanged: the rotary writes int8 | | |

So 12 bits fits everywhere at Laya's 512 tokens, and 16 bits does not. The quantizer's rule from
milestone 25 then applies as it is: each tensor as wide as its readers' bounds allow, up to a limit.

**What else follows**:
- **A GELU table of 2^12 rows**, mapping a 12-bit input to a 12-bit output. Today a wide output's
  table is always the identity, and the quantizer builds tables only on the 256 int8 points.
- **The weighted average's output, as wide as its values.** It does not rescale: its scale is its
  values' scale. So a 12-bit value gives a 12-bit average, which the out projection reads as a
  convolution reads any wide input. It is range-checked by an identity table of 2^12 rows, as other
  wide tensors are.
- **The product's output** is already 13 to 15 bits, as its reader allows. With 12-bit inputs its
  shift grows, and its output stays as wide as it is now.

## The proposal

**The spec.** Under `stark-tinygrad-quant-v1`, a rotary, a product, a weighted average's values and
an activation table may read a tensor of 9 to 16 bits. The bounds are computed from the input's
width, as for convolutions now, and a model whose bound fails is refused. An activation may follow
a rescale to a wide tensor, with a table of 2^b entries. A weighted average's output is as wide as
its values. v1 has not been released, so this could stay v1 (decision 1).

**In the prover**, the same kind of work as milestone 25's step 3:
- `Op::input_bits` for the four readers;
- their bounds by width;
- wide activation tables that are not the identity;
- the weighted average's output width and its range check.

Negative tests:
- each reader given a value past its declared width;
- a bound that fails for a wide input, refused at setup;
- a wide GELU table with an entry changed;
- a weighted average whose output is narrower than its values;
- a commitment with another width.

**In Python**: the int functions and their references take widths; `_reader_bits` gains the four
readers; the quantizer builds tables on 2^b points; `tools/measure_laya.py` and
`tools/simulate_widths.py` as before.

## What it costs

**An estimate.** In milestone 25's step 6, making the stream's outputs and the product wide added 5.7
points of cells in rescales, on 4,700 channels of each block, and the wide layer normalization added
7.3. Here the widened tensors are 8,300 channels of each block: three of 1,024 and two of 2,624. So
about 10% more cells, and some more for the wider accumulators of their readers.

At 512 tokens that is about 1.5 minutes more on milestone 25's 13.5, and a few GB more at the peak,
which is at 35.3 GB of 40. **That is the main risk**: the largest segment may need cutting finer at 512
tokens. It is measured in step 5.

## Steps

**1. The spec and the Python, and a measurement.**
- The four readers' widths in `quant.py`, their references, `evaluate.py`, export and the
  independent reader.
- `st.quantize` choosing those widths.
- Tests: each function against its reference at 12 bits; a small Laya quantized with the new widths;
  every stored model quantized to exactly what it is now.
- Measured on the 460 questions at 128 tokens, as in milestone 25:
  `tools/measure_laya.py --max-bits 16` with the new rule.

Then a report, and the owner's decision whether to go on.

**2. The readers in the prover**: the rotary, the product and the weighted average, with their
negative tests.

**3. Wide activation tables in the prover**, with their negative tests.

**4. Chains**: nothing new is expected, since boundaries can already be wide. A test that a chain cut
at a 12-bit tensor proves.

**5. The exit test, measurements and documents.** ModernBERT-large's shape with the new widths at 128
and 512 tokens, in `measure.rs`.

Steps 2 and 3 change constraints, so each gets the full treatment, with every new condition removed
in turn.

## Exit test

- **A small model with every new kind of wide read**, random weights, goes from `st.quantize`
  through `st.segment`, setup, proving and verification, and gives what `st.evaluate_batch` gives.
- **Laya, on the 460 questions**, at the rate the owner sets (decision 2).
- **One question through Laya's real weights, proved**, with the real model's option.
- **ModernBERT-large's shape at 512 tokens** with the new widths, with a peak under 40 GB.

## Risks and things not known

- **The simulation is not the integer model.** It overstated milestone 25 by 3 to 5 points, and
  could again. Step 1 is there to find out first.
- **Memory at 512 tokens**, above.
- **The channel dot's bound is close.** If the rotary were ever widened as well, the scores of 64
  channels of 12 bits reach 2^28, at the edge of the rescale. That is not proposed.
- **The measurement's spread** is about 3 points on 140 score questions. A gain of 4 to 6 points is
  just above it.

## Order with the other plans

Independent of [padding](PADDING.md) and [the second head](SECOND_HEAD.md). If
[long texts](LONG_TEXTS.md) comes first, its measurement at 512 is made again after this, since
these widths cost more there.

## Decisions for the owner

1. **The spec**: the four readers taking wide inputs, added to v1, which has not been released, or as
   a v2. This is a change to the spec beyond milestone 25's plan, which the working rules say to ask
   about.
2. **The bar for step 1.** Proposed: score at least 88%, and the other two types not below
   milestone 25's.
3. **Whether to do this at all.** It is about 10% more cells for a few points on score questions.
   Those questions are the ones where the real model itself is right only 59% of the time.

## Sources

- [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md): the simulation's tables, step 2's measurement, and step
  6's cells by kind.
- The prover's bounds: `rescale_bound` and the readers' bounds in `model.rs`; the softmax's division
  and `MAX_SOFTMAX_KEYS`; `Op::input_bits` and `Model::reading`.
- `tools/simulate_widths.py`, whose class `conv` is these five tensors.
