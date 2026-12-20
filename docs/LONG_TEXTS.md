# Laya at 512 tokens: a plan

Written on 2026-12-20. Not yet agreed. Figures marked as estimates are estimates. It is one of four
plans for what Laya still lacks: [padding](PADDING.md), [the second head](SECOND_HEAD.md),
[wider attention](WIDER_ATTENTION.md) and this one.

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
