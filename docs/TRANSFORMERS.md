# Transformers: milestones 18 to 22

**Status: proposed and approved on December 15, 2026, with all four recommendations.** All five milestones are built. The text below is the proposal as it was approved; [what differs as built](#what-differs-as-built) is at the end.

## The goal

Take a pre-trained vision transformer that other people use, quantize it to int8, and prove its inferences from Python, as is done today for a convolutional network.

The model proposed is DeiT-Tiny: 5.7 million weights, 12 blocks, 224 × 224 images, 1,000 ImageNet classes, Apache-2.0 licence. Language models are not a goal of these milestones.

## What was tried first

A throwaway prototype, outside the repository, on December 15, 2026. "Integers" means every step was done in integer arithmetic, as a proof would need. "Simulated" means the real-valued model with its tensors rounded to the int8 scales, which is quicker to try and less reliable.

**Two small transformers trained for this**, on CIFAR-10: 6 blocks, 128 channels, 64 tokens, 0.88 million weights, each trained once. Accuracy is on the 10,000 test images.

| Normalization | Real | Integers |
| --- | --- | --- |
| Layer normalization | 87.70% | 87.58% |
| Batch normalization | 88.97% | 88.55% |

**DeiT-Tiny, pre-trained**, on Imagenette's 3,925 validation images, which are from ten of ImageNet's classes. The model chooses among all 1,000 classes.

| Version | Right | Same answer as the real model |
| --- | --- | --- |
| Real | 75.97% | |
| Integers, the method that worked on the small models | 35.34% | 39.06% |
| Integers, with the normalization's gains kept in it | 71.44% | 82.90% |
| Simulated, the same | 72.43% | 84.61% |
| Simulated, and a scale for each channel of the residual stream | 74.65% | 91.57% |

What it settled:

- **A small model trained here is not evidence about pre-trained ones.** The same conversion cost the first 0.1 points and the second 41.
- **8 bits are enough for DeiT-Tiny, if the normalization is designed for it.** A few channels of its normalized values are far larger than the rest. With one scale for all of them, most channels keep too few bits. Layer normalization has a learned gain for each channel that evens them out. The usual trick of folding that gain into the next layer's weights throws this away.
- **Softmax must subtract the largest score in each row.** A version without that step would be simpler to prove. It brought the small model from 87.6% to 58.5%, and DeiT-Tiny to 16.6%.
- **Exponentials need few bits.** With 12 bits or 8, DeiT-Tiny is right equally often. On the small models even 6 bits cost nothing.
- **Batch normalization works in a small transformer**, and needs nothing new from the prover. It does not help with pre-trained models, which nearly all use layer normalization.

## What is missing

Most of a vision transformer is already covered. A layer applied to every token is a 1 × 1 convolution, GELU is an activation table, and the residual adds and the patch layer exist.

### 1. A product of two computed tensors

Attention scores are products of queries and keys, and both depend on the input. Today one side of every product is fixed weights.

```latex
acc_{ij} = \sum_k q_{ki} \, k_{kj}
```

- **The check is the one there is now**, with weights r^i on one side and z^j on the other. Both sides are read over the bus, where today one is preprocessed. Both are committed before the challenge is drawn, so it needs no fourth tree and no second round.
- **Attention heads are groups**, handled as a convolution's are.
- **The accumulator bound has no weights to use**, so it is the worst case, 2^14 for each term. DeiT-Tiny sums 64 terms, which is 2^20 and fits easily.

### 2. Dividing by a computed number

Softmax and layer normalization both divide by something that depends on the input. A rescale only divides by a fixed power of two. With a numerator n and a divisor d above zero, rounded to nearest, halves up:

```latex
2n + d = q \cdot 2d + r, \qquad 0 \le r < 2d
```

The prover supplies q and r. Range checks on r and on 2d − 1 − r prove the bound, and q is saturated as now. As for a rescale, both sides must stay below the field size. The exporter checks that from fixed bounds.

### 3. Softmax, as a weighted average

Softmax and the product after it are one operation. For each row of scores s:

1. The prover supplies the largest score M.
2. Each weight is looked up: e\_j = E\[M − s\_j\], in a table of 256 exponentials scaled to 255.
3. The output is the average of the values v, weighted by e: Σ e\_j v\_j divided by Σ e\_j.

- **M is at least every score**, because the table has entries only for differences from 0 to 255.
- **M is one of the scores.** One selector bit is set in each row, and the score it selects must equal M, as in max pooling. Without this a prover could choose a larger M and get different weights.
- **The divisor is never zero**, because the largest score's weight is 255.
- **The probabilities are never rounded to int8**, so nothing is lost there.

### 4. Layer normalization

For each token, over its D channels, with m = Σ x and V = D · Σ x² − m²:

```latex
y_k = \mathrm{saturate}\left(\mathrm{round}\left(\frac{(D \, x_k - m) \cdot g_k}{s \cdot 2^{e}}\right)\right), \qquad (s-1)^2 \le V < s^2
```

- **s is the square root of V, rounded up.** The prover supplies it, and two range checks prove the inequalities. It is at least 1, so a constant token is not a special case.
- **g\_k is an integer for each channel**, from the model's own gains. It is a preprocessed column, so it costs nothing in the witness. This is the step that rescued DeiT-Tiny.
- **The learned offset** goes into the bias of the next layer.
- **There is a size limit.** V can reach D² · 2^14 and must stay below the field size, which holds up to 362 channels. DeiT-Tiny has 192. DeiT-Small has 384 and would need V split into limbs.

### 5. Small pieces DeiT-Tiny needs

A constant tensor (its position embedding and class token), joining two tensors, and taking part of one. Constants are preprocessed columns. The other two are wiring.

## What it would cost

Today's prover was run on models of the same shapes with random weights, with existing layers standing in for the new ones: about as many reads, lookups and rescales, but not the same constraints. These are **estimates and could be well off**. They use the draft parameters on the development machine, and the time includes preparing the model.

| Shape | Prove | Peak memory | Proof | Verify |
| --- | --- | --- | --- | --- |
| The small transformer | 1.1 s | 1.5 GB | 1.7 MB | 37 ms |
| DeiT-Tiny | 13.5 s | 15.3 GB | 1.6 MB | 59 ms |
| DeiT-Tiny without attention or normalization | 8.1 s | 8.3 GB | 1.1 MB | 52 ms |

- **Memory is the limit to watch.** DeiT-Tiny would be about three times the largest model measured so far.
- **The security level falls as models grow.** By the arithmetic in [`MEASUREMENTS.md`](MEASUREMENTS.md), about 122 bits less the log of the committed cells, DeiT-Tiny would be near 93. That figure is as unreviewed as the rest of that arithmetic.
- **Milestone 7 said to look again at sum-check when transformers are taken on.** At 13.5 seconds the estimate gives no reason to change. Milestone 20 measures the real thing.

## Building it

| # | Work | Exit test |
| --- | --- | --- |
| 18 | The product of two computed tensors, in the spec, prover and package | A network with attention scores is proved from Python, and a false product is rejected |
| 19 | The division and softmax | The small batch-normalized transformer, trained, is proved; a false maximum, weight or quotient is rejected |
| 20 | Layer normalization | The small layer-normalized transformer, trained, is proved; a false root, sum or quotient is rejected. Cost is measured at DeiT-Tiny's shape |
| 21 | The quantizer takes attention and normalization; constants, joining and taking part of a tensor | `st.quantize` reproduces both small transformers with no conversion code of their own |
| 22 | DeiT-Tiny | Pre-trained weights are quantized and proved on real images, losing at most 5 points against the real model on Imagenette |

Each milestone stops for the owner, as before, and each new constraint gets its negative test in the same change. Milestones 18 to 20 each change the spec, the model files and the arithmetizer's name. Until 21, conversion code for the small transformers lives in their example scripts.

## Decisions for the owner

1. **DeiT-Tiny as the goal, with the small transformers as steps.** *Recommended.* The small ones prove in about a second, which suits tests. Stopping at them would leave the interesting claim untested.
2. **The spec gains three operations as described above:** the product, softmax as a weighted average, and layer normalization with a gain for each channel. *Recommended.*
3. **A scale for each channel of the residual stream: decide at milestone 20.** *Recommended.* It looks worth 2 points on DeiT-Tiny, but only simulated. It also makes V too large for the field, so it needs limbs, which would lift the 362-channel limit as well. An integer prototype should come before normalization's format is fixed.
4. **The soundness audit after milestone 20, not before.** *Recommended.* These milestones add the most new constraints since the project began, and a review before them would have to be repeated.

## Not covered

- **Language models.** They need a token embedding and causal masking, and another project found that fixed int8 scales ruin accuracy on an 8-billion-parameter model.
- **All of ImageNet.** Imagenette is ten classes of it. The result on the other 990 is not known.
- **The simulated rows in integers**, and any pre-trained model but DeiT-Tiny.
- **The new constraints.** They are sketches: none has been written or tested.

## What differs as built

**Milestone 18.**

- **The product is an operation named for what it does**: `st.channel_dot`, the dot product over the channels of every position of one tensor with every position of another. Attention scores are what it is for, but nothing in it is special to attention.
- **The two tensors may have different numbers of positions**, and may be the same tensor. The proposal did not say.
- **Both running columns are always there.** A layer's check leaves them out where a column of weights fits one row. With both sides read from tensors that would need a constraint of too high a degree.
- The estimate for DeiT-Tiny above is not updated by what was measured of the product alone. Milestone 20 measures the whole.

**Milestone 19.**

- **The average is not scaled up before it is rounded.** The prototype could give the output a finer scale than the values', which needs a saturation. Measured first, on the prototype's exact integers: DeiT-Tiny gets 71.6% without it and 71.4% with it, and nothing is lost. So the quotient is always an int8 and there is nothing to saturate.
- **The table of exponentials has 8 bits**, as proposed, and the weights are unsigned.
- **The weighted sums needed nothing new.** They are milestone 18's check, with the softmax table's weights as one of the two tensors.
- **Dividing by a computed number is the softmax's own table for now.** Milestone 20 needs it with another dividend.
- **Rescaling the scores costs more than everything softmax adds.** At DeiT-Tiny's shape it is 62% of one attention block's committed cells, against 34% for the product, the weights and the division together. Doing the rescale and the weight lookup in one table was looked at on paper: it would save about a tenth, for an operation that is neither of the two, and was left.

**Milestone 20.**

- **Decision 3 was taken by the owner, with the size limit lifted as well.** The prototype first showed a simpler form than the proposal's. A channel's scale is the same throughout the residual stream, so the adds do not change, and it is a small whole number and not a power of two. In exact integers on Imagenette's 3,925 validation images:

| DeiT-Tiny | Right | Same answer as the real model |
| --- | --- | --- |
| Real | 75.97% | |
| One scale for the stream | 71.62% | 83.34% |
| Whole numbers up to 2 | 72.69% | 85.45% |
| Up to 3 | 73.89% | 89.61% |
| Up to 4 | 74.32% | 89.91% |
| Up to 5 | 74.14% | 90.45% |
| Up to 8 | 73.91% | 88.20% |
| Up to 63 | 73.96% | 89.58% |

  Up to 4, three of the 192 channels have a number other than 1. The limit was chosen on 1,000 other images, where 4 and 6 did best.
- **The gains are signed and the root is rounded down, with one added.** That is the proposal's root rounded up, but for perfect squares.
- **The limit of 362 channels is gone.** The variance may have 36 bits, which allows 2,047 channels with every scale 1. It took one more equation, modulo 256, and not V split into limbs.
- **The cost at DeiT-Tiny's shape is measured**, with every operation the real one, random weights and the draft parameters: 8.1 s, 12.2 GB, a 1.55 MB proof and 42 ms to verify. The estimate above was 13.5 s and 15.3 GB. What is still missing from the shape is the class token and the position embedding.

**Milestone 21.**

- **Joining and taking are two operations of the spec and one table of the prover.** The proposal called them wiring. They are: a row copies one element, and which one is preprocessed. The table costs under a hundredth of DeiT-Tiny's committed cells.
- **A constant needed no witness at all.** Its values are preprocessed and nothing else is in its table.
- **Batch normalization may now come after any layer.** The small transformer has it before the layers it could be folded into, where the quantizer had taken it only after one. Where it goes is now decided once the whole model is recorded, and the offset of a layer normalization goes the same way.
- **The small transformers were trained again**, because their weights in real numbers had not been kept. The quantizer gives them the same accuracy as the conversion written by hand, at every percentile tried to within 0.03 points.
- **The whole numbers for each channel are not chosen by the quantizer yet.** The small transformers do not need them. DeiT-Tiny lost 4.4 points without them in the prototype, which is within milestone 22's limit of 5, and 1.7 with them.
- **DeiT-Tiny's shape is complete**, with random weights: with its class token and position embedding it proves in 8.2 s and 12.4 GB, with a 1.61 MB proof that verifies in 40 ms.

**Milestone 22, and the goal.**

- **DeiT-Tiny, with the weights its authors published, is quantized by `st.quantize` and proved on photographs.** It is right on 73.48% of Imagenette's validation photographs, against 75.97% in real numbers: 2.5 points lost, where the limit was 5.
- **Nothing in the prover changed.** The constraints, the formats and the spec are milestone 21's.
- **A photograph takes 9.4 s to prove and 13.1 GB**, with a 1.94 MB proof that verifies in 64 ms. With random weights the same shape took 8.2 s and 1.61 MB. The real one has more different shifts, and so more tables.
- **The percentile was the wrong question.** Every percentile below the largest value did worse, down to 40% at the 99.5th. Choosing each tensor's scale by its own rounding error took 1 point off the loss, and whole numbers for the channels 2 more.
- **The prototype did 0.8 points better**, 74.32%, with the same two ideas and a few choices of its own. Which of them makes the difference was not looked for.
