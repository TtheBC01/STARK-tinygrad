# Laya's second head: a plan

Written on 2026-12-20, from Laya's code and weights at revision `ed6524f5`. Not yet agreed. Figures
marked as estimates are estimates. It is one of four plans for what Laya still lacks:
[padding](PADDING.md), this one, [wider attention](WIDER_ATTENTION.md) and
[long texts](LONG_TEXTS.md).

## The short version

Laya has two heads. The first scores the options, and a proof states those scores today. The second
says whether to act on the decision: Laya's own code returns it as `act_probability`. It was left out
of milestones 24 and 25.

The second head reads two things: the first token's hidden state, and four statistics of the
decision. The statistics depend only on the options' scores, which a proof already states as public
numbers. So the head can be split at its first layer:

- **In the proof**: the part of the first layer that reads the hidden state. That is a dense layer
  from 1,024 to 256 channels, with its bias.
- **Outside the proof**: everything else. That is the four statistics with their weights, the GELU,
  the last layer and the softmax. It is arithmetic on public numbers, as the decision's own softmax
  is now.

This needs no new operation and no change to a constraint. The model's output grows from one number
for each token to 257. An estimate of the cost is about 2% of one of the encoder's 28 blocks, so well under 1% of the
model.

## What the head is

From `DecisionModel` in Laya's `rl_common.py`:

```text
act_head = Linear(1028, 256), GELU, Linear(256, 2)
input    = join(h[0], feats)
feats    = [p1, p1 − p2, H / log k, k / 255]
```

- `h[0]` is the first token's hidden state after Laya's two head layers. The scorer reads that same
  tensor, at every token.
- `p` is the softmax of the raw scores at the options' markers, **without** the temperature that the
  decision divides by. `p1` and `p2` are its two largest values.
- `H` is its entropy, and `k` is the number of options, taken as at least 2 for the logarithm.
- Laya's API returns `softmax(act_logits)[0]` as `act_probability`.

The arrays are `act_head.0.weight` (256 × 1,028), `act_head.0.bias`, `act_head.2.weight` (2 × 256) and
`act_head.2.bias`. Step 1 checks against Laya's code which of the two outputs means "act". Its
configuration names one action cost, `escalate`.

## The proposal

Write the first layer's weights as two blocks, `W = [W_h | W_f]`: 256 × 1,024 for the hidden state and
256 × 4 for the statistics. Then:

```text
u   = W_h · h[0] + b            in the proof
z   = u + W_f · feats           outside, from public numbers
act = softmax(W2 · gelu(z) + b2)
```

**In the model**, the new part is a 1 × 1 convolution from 1,024 to 256 channels, with a bias. It
reads the head's output at every token and is joined to the scores along the channels. The output
becomes (257, 1, tokens). The reader then takes:

- channel 0 at the options' markers, for the decision, as now;
- channels 1 to 256 at token 0, for `u`.

**Why at every token.** A model has one public output, and a join along the channels needs tensors
with the same positions. Taking token 0 first would give a (256, 1, 1) tensor, which cannot be joined
to the scores' (1, 1, tokens). The convolution at every token costs 1,024 × 256 multiplies a token.
That is a quarter of the scorer's dense layer, and an estimate of about 2% of one encoder block.
A second public output would avoid the waste, but it changes the statement and every file that holds
an output. It is not proposed.

**One scale for the output.** The quantizer gives a join the coarser of its inputs' scales. If `u`
needs a coarser scale than the scores, the scores lose resolution, and the reverse. Step 1 measures
it. If it costs, the remedy is a 16-bit public output. A chain's boundary may already be 16 bits, but
a model's public output is int8 under the spec, so that would be a change to ask about.

**What the statement then says.** The committed model, on these token ids, gives these scores and
these 256 numbers. The act probability is a stated function of them, as the decision is. The function
uses 1,538 of Laya's numbers (`W_f`, `W2` and `b2`) and the commitment does not hold them, as it does
not hold the temperatures now. See decision 3.

**What was weighed and not proposed: the whole head in the proof.** The statistics read the scores at
positions the input chooses, then need a softmax over them, the largest two values and a logarithm.
That is a selection by position, a sort and a new table. None of these exists, and it would prove
numbers the verifier can already compute itself from public ones.

## Formats

- **None in the prover's files.** The output is a larger tensor of the kind there is now.
- **`examples/laya.py`**: the new layer, the joined output, and `act`, a function beside `decide`.
  `load_weights` takes `act_head.*` in place of leaving it.
- **`tests/data/laya_reference.npz`** is made again with the second head. That needs PyTorch and
  `transformers` once, in a scratch environment, as in milestone 24. It downloads nothing.

## Steps

**1. Python and the measurement.**
- In `examples/laya.py`: the layer, the join, `act`, and the weights.
- In `tools/laya_reference.py`: the second head, and the fixture made again.
- `tools/measure_laya.py` measures the act probability beside the decision.

Tests: the small Laya against the reference, scores and act probability both.

Measured on the 460 questions at 128 tokens, with the integer model of milestone 25:
- how far the integer model's act probability is from the real one's;
- how often both fall on the same side of 0.5;
- whether the decision's agreement moved.

Then a report.

**2. The exit test and documents.** `tools/prove_laya.py` proves one question with the act output.
The README, `DECISIONS.md` and `NOTES.md` are updated.

Nothing here touches the prover. The tests are the ones above plus the existing chain tests.

## Exit test

- **The small Laya** gives the reference's act probability, within the tolerance the scores have.
- **On the 460 questions** the integer model's act probability is on the same side of 0.5 as the
  real one's at the rate the owner sets (decision 4).
- **One question through Laya's real weights, proved**, with the real model's option and an act
  probability within the measured difference.

## Risks and things not known

- **The statistics are sensitive.** `p1 − p2` and the entropy move when two options are close, and
  the integer model's scores differ from the real ones by a few hundredths. The act probability may
  move more than the decision does. Step 1 measures this before anything else is done.
- **The 0.5 bar may be the wrong measure.** How Laya's callers use `act_probability` is not known
  here. Its configuration gives costs, `escalate` 0.5 and a wrong act 3.0, which suggest a threshold
  other than 0.5. Step 1 reports the differences themselves as well.
- **The questions are made up**, as in milestones 24 and 25.

## Order with the other plans

Independent of the other three. With [padding](PADDING.md), token 0 is always a real token, so
nothing changes. After [wider attention](WIDER_ATTENTION.md) the measurement is made again.

## Decisions for the owner

1. **The split**: the part of the first layer that reads the hidden state goes in the proof, and the
   rest is arithmetic outside it, like the decision's softmax.
2. **The output**: 257 channels at every token, joined, in place of a second public output.
3. **Where the outside numbers live.** The 1,538 weights and the temperatures could stay in Laya's own
   files, as the temperatures do now. Or they could go into the commitment, so that a verifier has one
   source. That would be a format change.
4. **The bar.** Proposed: the act probability is on the same side of 0.5 as the real one's on at least
   90% of the questions. Step 1 also reports the mean difference.

## Sources

- Laya's `rl_common.py` (`DecisionModel.forward`) and `rl_agent_api.py` (`system_one`), and its
  `rl_agent_config.json`, at revision `ed6524f5`, as downloaded for milestone 24.
- The shapes of `act_head.*` in Laya's `model.safetensors`.
