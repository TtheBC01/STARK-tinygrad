# Laya at 512 tokens: a plan

Written on 2026-12-20, agreed on 2026-12-21 and finished on 2026-12-22. Two questions through Laya's
real weights are [proved at 512 tokens](#step-3-measured), under 30 GB. The accuracy bar is met but
for one case: [score questions made long with filler](#step-1-measured). See
[the outcome](#the-outcome). Where the reports differ from the plan below, the reports say so.
Figures marked as estimates are estimates. It is one of four plans for what Laya still lacks: [padding](PADDING.md), [the second head](SECOND_HEAD.md),
[wider attention](WIDER_ATTENTION.md) and this one.

## Step 1, measured

**The owner's decisions**, on 2026-12-21:
- the lengths are 256 and 512;
- the bar is the rates accepted at 128 tokens less the measurement's spread: at least 90% for yes or
  no, 91% for choice and 81% for score;
- the questions are made with filler, both filled to the full length and of their own lengths padded
  into a 512-token commitment;
- padding came first.

**The questions.** Three new sets of 460, with seeds not used before, and 32 calibration questions
of each type made the same way:
- of their own lengths, 65 to 137 tokens, padded into 512 (`--natural --tokens 512`, seeds 24 and
  25). 26 of them are longer than 128 tokens;
- filled to 256 tokens (seeds 26 and 27);
- filled to 512 tokens (seeds 28 and 29).

At 256 and 512 `laya_questions.py` ran out of filler, since a state's pool of neutral sentences
holds about 100 tokens. It now uses the same vetted sentences again in another order once the pool
is used up. At 128 tokens it makes exactly the questions it made before.

The real model's scores were computed with PyTorch, as in milestone 24. On every question of at most
128 tokens they equal the 128-token run's.

**The measurement**: `tools/measure_laya.py --max-bits 16 --batch 1`, at the questions' length, on
the GPU.

| Questions | Yes or no | Choice | Score |
| --- | ---: | ---: | ---: |
| At 128 tokens, padding step 5 | 93.2% (177) | 96.2% (125) | 86.4% (121) |
| Own lengths, padded into 512 | 93.2% (177) | 93.8% (122) | 86.4% (121) |
| Filled to 256 | 95.3% (181) | 96.2% (125) | **74.3%** (104) |
| Filled to 512 | 93.2% (177) | 93.8% (122) | **70.0%** (98) |
| The bar | at least 90% | at least 91% | at least 81% |

These are how often the integer model picks the real model's option, of 190, 130 and 140 questions.

**Questions of their own lengths in a 512-token commitment pass on every type.** That is how a
commitment would be used. Yes or no and score pick exactly as many options as at 128, and choice
three fewer.

**Filled questions pass for yes or no and choice, and miss for score**, by 7 and 11 points.

**Why score misses.** The integer model is not further from the real one on filled questions:
- the mean difference in the probabilities is 0.144 and 0.146, against 0.143 for questions of their
  own lengths;
- the correlation of the scores at the options is 0.946 and 0.943, against 0.944;
- the output error is lower, 0.22 and 0.19 against 0.23.

**What changes is the real model.** On mostly-filler texts it is less sure of a score:
- the gap between its two likeliest of the five options has a median of 0.33 at 256 and 0.29 at 512,
  against 0.55 for questions of their own lengths;
- 22% and 19% of the questions are within 0.1, against 7%.

So the same errors flip more picks. Yes or no and choice stay decided: their median gaps are 0.93 to
0.99 on every set. The real model itself gets 51% to 59% of score questions right on every set, so
these are close calls for it already.

**Saturation, tensor by tensor**, is as at 128:
- no value of the residual stream saturates on any set;
- the most saturated tensor holds 0.10% to 0.21% saturated values, where at 128 it was 0.11% to
  0.21%;
- 199 to 236 of the 479 tensors saturate somewhere, where at 128 it was 199 to 221.

**The stream's largest value** did not grow. None of the stream's 61 tensors was given a coarser
scale than at 128 tokens. The largest is still at scale 0, so still below 32,767. On filled 512-token
questions of two types, two of them got a scale one step finer.

The scales of other tensors moved by one step either way on filled questions, 44 to 75 of 479.
That is what different calibration questions do. On questions of their own lengths only 0 to 3
tensors moved.

**The cost at 512**:
- **quantizing one type** took 1,088 to 1,136 seconds at 512 tokens, against 320 to 365 at 128. At
  256 it took 955 to 976. One run took 1,712 s, the first of the filled 512-token runs;
- **the GPU's peak** was 9.8 GB of its 10 GB, with a batch of 1;
- **the host's peak** was 15.4 GB at 512 (26.2 GB in the one slow run) and 11.5 GB at 256;
- **all nine runs** took about 3 hours 50 minutes of GPU time.

**What had to change to fit**, all in the Python package, with no change to the spec, the formats or
the prover:
- **Export's recording** kept every layer's 32-bit accumulators and outputs on the GPU. It keeps them
  on the host now (`trace.Held`).
- **Export's self-check** held every layer's reference values at once, on its way past 36 GB, and
  looped over every attention score. Now:
  - it compares each layer as it goes (`export.each_ref`), and holds 14 to 15 GB;
  - the channel dot has a form without loops, `quant.channel_dot_sums`, which a new test holds equal
    to the reference on small shapes;
  - the softmax's values are computed with the spec's own `softmax_hints`;
  - a convolution's products are computed in float64, which is exact below 2^53. The spec's
    accumulator bound keeps them below 2^29.

  The spec's reference functions are unchanged, and the self-check is not removed. A 2-block model at
  512 tokens went from 138 to 38 seconds. This is step 2's faster form, done early because step 1
  needed it.
- **The quantizer's report** held every value of both models. It now steps through the real model and
  the integer one side by side, and lets each value go after its last reader (`real.each_op`,
  `evaluate.each_step`).
- **One type per process.** Run in one process, the second type ran out of GPU memory at its first
  check, from memory the first type left behind. The measurement runs each type in its own process.
  That needed no change to the package.

The remedies the plan named, fewer calibration questions at a time and the CPU backend, were not
needed. The CPU backend would not have worked here anyway: tinygrad's needs clang, which this machine
does not have.

The figures are in `docs/measurements/long_texts.jsonl`.

**What it means for the plan.** Step 1's exit test is met for questions of their own lengths in a
512-token commitment, and for filled yes or no and choice questions. It is missed for filled score
questions, because filler makes the real model unsure. What the owner may choose:
- **go on to step 2**, the export and setup at 512, then step 3's proof of one question. The bar
  for filled score questions stays missed, and the report says why;
- **measure score questions on real long texts** first, which needs a dataset and a download;
- **stop here**, keeping the package changes and this report.

## Step 2, measured

On 2026-12-22: Laya's yes or no model at 512 tokens, padded, with step 1's calibration questions of
their own lengths and `max_bits=16`, cut into 31 segments with the `unreviewed-draft-1` parameters.
Nothing was proved. `tools/prove_laya.py --setup-only` stops where this step does.

| | At 512 tokens |
| --- | ---: |
| Export, in all | 72 to 87 s |
| of it, recording the model on the GPU | 14 to 24 s |
| Set up the chain: write its files and commit to it | 98 to 99 s |
| Peak memory of the prover, setting up | 13.1 GB |
| The chain's files | about 1.7 GB |

**The self-check takes about a minute at most**, so nothing more is needed. That is export's time
less the recording's; it was not timed by itself. The faster form this step allowed for was
built in step 1, and a test holds it equal to the reference.

**Setup is deterministic**: run twice on the same files, it wrote the same commitments. At 128 tokens
and 8 segments it took 19.5 s.

**The cuts had to be chosen better.** `prove_laya.py` cut at the places nearest to equal shares. Near
the end of the model that drifted by half a block, so segment 29 had 18.7 million tensor elements,
where a block has 14.5. By milestone 25's memory for each cell, it would have peaked at about 41 GB when
proved, over the limit of 40. That is an estimate. The tool now chooses the cuts that make the
largest segment smallest. There are still 31 segments: the embedding, the 28 blocks, the first head
layer with what is before it, and the second with the scorer. The largest has 14.5 million elements.
The choice was compared with a search of every way to cut, on 300 small cases.

In milestone 25 a segment of one block peaked at 28 to 33 GB. The 35.3 GB was its last segment, of
19 operations. So step 3 is expected to peak near 33 GB. That is not measured: Laya's segments are
also padded, which the shape's were not.

**A note on memory figures.** On Linux a process starts with the memory peak of the one that started
it. So the peak `prove_laya.py` reports for the prover is never below Python's own, and is only an
upper bound where the two are equal. The tool's docstring says so now, and the 13.1 GB here is above
Python's 9.2.

## Step 3, measured

On 2026-12-22: two yes or no questions proved through Laya's real weights, under step 2's 512-token
commitment, with the `unreviewed-draft-1` parameters and 31 segments. Each is the first held-out
question of its set, chosen before either was proved.

| | 95 tokens, padded to 512 | Filled to 512 tokens |
| --- | ---: | ---: |
| The real model's option | the second of two, at 0.991 | the second, at 0.994 |
| The integer model's option | the second, at 0.991 | the second, at 0.991 |
| The proved output's option | the second, which is the answer | the second, which is the answer |
| Run the chain | 38.9 s | 39.5 s |
| Prove, with preparing and the witness | 940 s | 917 s |
| Verify | 5.6 s | 5.1 s |
| The chain's proof | 66.1 MB | 65.8 MB |
| Peak memory of a prover process | 29.5 GB | 29.3 GB |

On a 16-thread desktop processor. Loading the saved model took 73 to 75 s more and setup 99 to 100 s,
which are needed once for a commitment.

**The peak is under the limit of 40 GB**, so no block had to be cut in two. It is also under the 33 GB
expected. That estimate came from `measure.rs`, whose memory already in use grew from segment to
segment, from 1 GB to between 14 and 18 in milestone 25. Memory sampled each second shows no such growth here.

**A short text costs what a full one does**, as the padding plan said. The 95-token question took 23 s
more than the 512-token one. With one run of each, that is no more than a sign of the spread.

**One commitment covers both.** The tool sets the chain up again before each question. The commitment
file was the same, byte for byte, before the first proof, after it and after the second.

**What is refused.** In a new process both proofs were accepted again. These were refused:
- each question's proof offered for the other question, with that question's output;
- the short question's proof, for the full question with the short one's output;
- the short question with one token more, and with one fewer;
- the full question with one token id changed;
- each question with one output value changed.

This is two questions. It shows that the whole path works at 512 tokens on the real model, not how
often the proved option is the real model's. Step 1 measured that.

**The exit test.** The proof it asks for is done. The rates are met for questions of their own lengths
on every type, and for filled yes or no and choice questions. They are missed for filled score
questions, as step 1 reports.

## The outcome

**Laya's yes or no model can be proved at its full 512 tokens**, and one commitment made for 512
covers shorter questions by padding. Nothing in the spec, the file formats or the prover changed.

Against the plan's estimates, for one question:

| | Estimated | Measured |
| --- | ---: | ---: |
| Prove | 14.5 minutes | 15.3 and 15.7 minutes |
| The chain's proof | 75 MB | 65.8 and 66.1 MB |
| Peak memory | 35 GB | 29.3 and 29.5 GB |

**What is left**, none of it planned:
- **Score questions filled to 256 and 512 tokens** agree with the real model on 74% and 70%, under
  the bar of 81%. The owner went on past this after step 1's report.
- **Real long texts**, such as conversations and tickets, were not measured. The long questions here
  are mostly filler. Real ones need a dataset.
- **Choice and score questions were measured but not proved** at 512. Their models differ from the
  yes or no one in weights and scales.
- **A short text costs what a full one does.** A commitment for each of a few lengths, as the
  padding plan proposed, would make short questions cheaper: at 128 tokens one takes 2.1 minutes.

## The short version

Laya reads texts of up to 512 tokens: its configuration has `max_len` 512, with the question and
options in the first 192. Everything about the real Laya so far was measured and proved at 128 tokens.
At 512 only ModernBERT-large's shape with random weights was proved: 13.5 minutes and a peak of
35.3 GB in milestone 25.

Three things are not known at 512:

1. **Accuracy.** Whether the integer model still picks the real model's option on longer texts. The
   16-bit scales were chosen on 32 questions of 128 tokens. Longer texts may hold larger values, and
   the stream's largest value already fills 16 bits.
2. **The Python side's cost.** Quantizing holds every tensor of a batch on one 10 GB GPU, and batches
   of 2 fit at 128 tokens. At 512 a single question holds about twice as much, and the attention
   scores 16 times as much. The export also checks itself with the spec's reference, which loops over
   every score: 16 times the work it does at 128.
3. **The prover's memory with Laya's head.** Laya adds two layers that attend to every token, and a
   scorer, to the shape that peaked at 35.3 GB. The limit is 40.

No change to the spec, the formats or the prover is expected. This plan is mostly measurement, then
one proof. If something does not fit, the remedies are known ones: smaller segments, a block cut in
two, or a faster reference.

**Without [padding](PADDING.md)**, a 512-token commitment proves only texts of exactly 512 tokens. So
this plan is most useful with padding, where 512 is the longest of a few lengths.

## Estimates

- **Proving one question at 512**, by scaling milestone 25's measurement by Laya's 30 layers against
  the shape's 28: about 14.5 minutes, a chain of about 31 segments, and a proof of about 75 MB.
  Laya's own proof at 128 took 130 s, where the shape took 121 s, which is the same ratio.
- **Peak memory**: set by the largest segment, which is one block at 512 tokens. A head layer is
  about the size of a block, so about 35 GB, as before.
- **Measuring the 460 questions at 512**: the 24 minutes of milestone 25's measurement at 128, times
  4 to 8, so 2 to 3 hours of GPU time if a question fits at all.

## Steps

**1. The measurement at 256 and 512 tokens.** Python only, on the GPU.
- Questions from `tools/laya_questions.py --tokens 512` and `--tokens 256`, with new seeds.
- The real model's scores from `tools/laya_reference.py --laya`, in the scratch environment with
  PyTorch, as in milestone 24.
- `tools/measure_laya.py --tokens 512 --max-bits 16`, with 32 calibration questions of each type at
  the same length.

Reported for each type and length:
- how often the integer model picks the real model's option;
- how many values saturate, tensor by tensor;
- the stream's largest value against 128 tokens.

Also: the time and GPU memory of a quantization at 512, and what was done if a batch of 1 does not
fit. The remedies, in order:
1. calibrating on fewer questions at a time, if the quantizer can be told to;
2. the CPU backend, which is slow but has 60 GB.

Then a report, and the owner's decision whether to go on.

**2. Export and setup at 512.** Measure the export's self-check and the setup of a chain at 512
tokens. If the self-check takes hours, it gets a faster form that loops over rows of scores, kept
equal to the slow one by a test on small shapes. The self-check is not removed.

**3. One question through Laya's real weights at 512, proved.** `tools/prove_laya.py` with
`--tokens 512`, about 31 segments, the `unreviewed-draft-1` parameters. Measured: prove, verify,
proof size and peak memory. If the peak is over 40 GB, a block is cut in two at the place between
its attention and its feed-forward layer, as milestone 24's plan foresaw.

**4. Documents.** The README, `NOTES.md`, `DECISIONS.md`, and `docs/measurements/`.

Nothing here changes the prover. If step 3 finds that it must change, that is reported first.

## Exit test

- **On held-out questions at 512 tokens**, the integer model picks the real model's option at the
  rate the owner sets for each type (decision 2).
- **One question of 512 tokens through Laya's real weights, proved and verified**, with the real
  model's option and a peak under 40 GB.

## Risks and things not known

- **The questions are made long with filler.** `laya_questions.py` adds neutral sentences until a
  question has its length, so a question of 512 tokens is mostly filler. That tests attention over a
  long text, but not over long texts like Laya's real ones, such as conversations and tickets. A set
  of real long texts would need a dataset, which the working rules say to ask about first.
- **Calibration.** At 128 tokens the stream's largest value on the calibration questions was 31,903,
  where 16 bits hold 32,767. If longer texts hold larger ones, the quantizer chooses a scale one step
  coarser, which costs a little resolution everywhere. Not measured.
- **The GPU.** If a question of 512 tokens does not fit in 10 GB, the measurement moves to the CPU
  and takes much longer. How much longer is not known.
- **Memory at the prover** is an estimate until step 3. Milestone 25's 35.3 GB leaves 4.7 GB of room.

## Order with the other plans

- **[Padding](PADDING.md) first** is recommended. With it, the measurement of step 1 can also be made
  of short texts in a 512-token commitment. That is how a commitment would be used.
- **After [wider attention](WIDER_ATTENTION.md)**, if that is done, the measurement is made again,
  since wider tensors cost more at 512.
- **[The second head](SECOND_HEAD.md)** changes nothing here.

## Decisions for the owner

1. **The lengths**: 512 alone, or 256 and 512. 256 is cheap to add to step 1, and gives a point
   between.
2. **The bar.** Proposed: the rates accepted at 128 tokens, 93%, 94% and 84%, within the
   measurement's spread of about 3 points.
3. **The questions**: filler, as at 128, or a dataset of real long texts, which would need a download.
4. **The order**: after padding, as recommended, or before it.

## Sources

- Laya's `rl_agent_config.json` and `build_sequence` in `rl_common.py`, at revision `ed6524f5`.
- Milestone 25's measurements, in [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md#step-6-the-exit-test) and
  `docs/measurements/m25.jsonl`.
