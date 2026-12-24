# Quantizer: the design of milestone 16

**Status: built.** The owner approved the design on December 15, 2026, with its three recommendations. [What differs as built](#what-differs-as-built) is at the end, and after it [what milestone 21 added for transformers](#transformers-since-milestone-21); the rest is the design as approved.

## The goal

Give the package a trained real-valued model and some sample inputs, and get back an int8 model that can be exported, run and proved.

Today every new model needs conversion code of its own. `examples/train_resnet20_cifar10.py` folds its normalizations, measures its tensors, picks its scales and works out its adds' shifts, and `examples/resnet20_cifar10.py` writes the same network out a second time in int8 and a third time to measure its accuracy. Each copy can disagree with the others.

## What it looks like

The network is written once, with layer functions that take tinygrad's own `nn` layers:

```python
import tinystark as st
from tinystark import real

def model(x):                              # real numbers, a batch at a time
    h = real.relu(real.batch_norm(real.conv2d(x, net.conv), net.bn))
    h = real.avg_pool2d(h, 8)
    return real.linear(real.flatten(h), net.fc)

# Train with `model` as with any tinygrad function. Then:
quantized = st.quantize(model, samples)

description = st.export(quantized.model, input_shape=(3, 32, 32))
commitment = st.setup(description, "work/model")
y, witness = st.run(quantized.model, Tensor(quantized.to_input(image)), description)
```

Everything from `st.export` on is as it is now.

| Part of the result | What it is |
| --- | --- |
| `quantized.model` | The int8 model, as a function made of the existing `st` layer functions |
| `quantized.to_input(x)`, `.to_real(y)` | Real inputs to int8, and int8 outputs back to real numbers |
| `quantized.evaluate(batch)` | The int8 outputs for a whole batch, for measuring accuracy |
| `quantized.report` | For each tensor: its scale, how many sample values saturate, and its error against the real model |
| `quantized.save(dir)`, `st.load_quantized(dir)` | The model on disk |

## How it works

1. **Record.** Run `model` once on a few samples and note the layers and what each one reads. This is how `st.export` already works, and nothing looks inside tinygrad. Each layer's weights are copied, and a batch normalization is folded into the layer before it.
2. **Check the record.** Run the folded record on the samples and require the original model's outputs, to within float32 rounding. A mistake in recording or folding stops here.
3. **Measure.** Run the samples in batches and note how large each tensor gets.
4. **Choose scales and round**, with the rules in `ptq.py` as they are: one power-of-two scale for each tensor, and shifts for each add from its three scales.
5. **Build the int8 model** by replaying the record with the `st` layer functions. Their checks apply, so a layer outside the spec's bounds is refused.

## What it accepts

| Function | Takes |
| --- | --- |
| `real.conv2d`, `real.linear` | An `nn.Conv2d` or `nn.Linear`, with or without a bias |
| `real.batch_norm` | An `nn.BatchNorm`, directly after a convolution or dense layer. Since milestone 21, after anything |
| `real.relu`, `real.activation` | ReLU, or any tinygrad function of one value, such as `Tensor.relu6`, which becomes a table. Only ReLU was in the trial |
| `real.add` | Two tensors of one shape |
| `real.max_pool2d`, `real.avg_pool2d`, `real.flatten` | As the `st` functions of those names |

It refuses, and says which layer and why:

- a tensor that went through any other tinygrad operation, as `st.export` does;
- dilation, padding that differs between two sides, and normalization that does not directly follow a layer;
- an activation on a tensor something else also reads, which the spec has no place for;
- a normalization that keeps no running statistics;
- samples that are not finite, and quantizing with tinygrad's training mode on, where normalization would use the batch's statistics.

## What was tried first

A throwaway prototype, outside the repository, was run on three trained networks on December 15, 2026. Accuracy is on the 10,000 test images.

| Network | Real | int8 | Against the hand-written conversion |
| --- | --- | --- | --- |
| LeNet-5, MNIST | 98.89% | 98.88% | The same weights, biases and shifts |
| ResNet-20, CIFAR-10 | 90.47% | 90.26% | The same in all 31 operations, at both percentiles compared |
| A small MobileNetV2, CIFAR-10 | 89.62% | 89.58% | There is none |

int8 is with the plain method this document proposes, at the 99.9th percentile, except LeNet-5's, which is at the maximum, as its script has it. One image was proved and verified for each network, with the test parameters, on the variant of the method that scored best in the trial.

What it settled:

- **Depthwise convolutions do not need a richer scheme, on this evidence.** They were expected to be the weak point of one scale for each tensor. The MobileNet has eleven, and lost at most 0.25 points at any of the five ways of measuring size that were tried, from the 99.5th percentile to the maximum. It is one small network, trained once, with ReLU in place of MobileNetV2's ReLU6.
- **Three refinements are left out.** They are balancing the weights of neighbouring layers, correcting each bias for the average rounding error, and ignoring negative values ahead of a ReLU. At the 99.9th percentile none of them, nor the first two together, moved test accuracy by more than a quarter of a point on any network, and not always upwards. Correcting biases did help ResNet-20 by 0.3 points where size was the maximum, which choosing a percentile does better. They can be added later without changing the interface.
- **Samples must be measured in batches.** Holding every activation of the MobileNet for 1,000 images took more than 3.9 GB and ran out of memory, on a GPU that was also training another network. Keeping only the largest values of each tensor gives the exact percentile in little memory.

## Choosing the percentile

How large a tensor "gets" is a high percentile of its magnitudes. Which value was best differed between the three networks, by little except that the maximum cost ResNet-20 0.6 points. So:

- the default is 99.9, and any other can be given;
- or the caller gives several, with a `score` function that takes a quantized model and returns a number, and the best is kept. This is what the ResNet script does, with accuracy on images kept out of training.

Choosing without labels, by how close the outputs come to the real model's, was tried and is not proposed. It did well on ResNet-20. On the MobileNet it picked the percentile that did worst of the five on both the held-out and the test images, about a third of a point below the best.

## What does not change

- **No constraint, no Rust, no change to the quantization spec, and no new dependency.** The statement proved is the same.
- **A proof says nothing about the quantizer.** It is about the int8 model. How well that follows the real one is measured, not proved, and the documentation will say so wherever the quantizer appears.

## Decisions for the owner

1. **One new file on disk.** `quantized.save(dir)` would write the three model files `st.setup` already writes, and beside them `quantized.json` with the scales, which those files do not record. The prover never reads it and the commitment does not cover it. *Recommended.* Without it, a saved model loses what its inputs and outputs mean in real numbers.
2. **A separate module for the real-valued functions**, `tinystark.real`. *Recommended* over letting `st.conv2d` take both kinds of layer, because the int8 functions now refuse anything that is not int8, and that is worth keeping.
3. **A trained MobileNet as a third example**, with its weights in the repository (about 0.3 MB), trained on the CIFAR-10 already on this machine. *Recommended*: it would be the first trained depthwise network proved.

## Building it

| Step | Work |
| --- | --- |
| 1 | `real.py`: the functions and the recorder, with a test for each refusal |
| 2 | `quantize.py`: the five steps above, the report, saving and loading |
| 3 | Batch evaluation of any exported model, held to the spec's reference |
| 4 | Both training scripts rewritten to use it. Their present conversion code moves to the tests, as the answer to check against |
| 5 | The MobileNet example, the README and the notes |

**Exit test.** From the same trained weights, the quantizer gives exactly the hand-written conversions of LeNet-5 and ResNet-20. A trained MobileNet is quantized with no conversion code of its own, loses at most one point of accuracy on CIFAR-10's test set, and its inferences are proved from Python.

## What differs as built

- **The wiring is not saved.** The design had `save` write all three files `st.setup` writes. The MobileNet's `wiring.npz` is 31 MB, beside 0.3 MB of weights, and it follows from the rest. `save` leaves it out, and `st.load_quantized` derives it by exporting the model again, which also checks it against tinygrad. What `st.setup` writes has not changed.
- **`quantized.json` also holds the report**, so that a saved model says how it was made.
- **The input's scale has an option**, `input_scale`. The samples may not reach the ends of the input's range, and where the range is known it is better stated. Left out, it is the largest that holds every sample.
- **The functions of `real` refuse a layer when the model is first called**, not only when it is quantized, so that a network that cannot be quantized is found out before it is trained.
- **An activation is tried on parts of the int8 range, in another order and shape**, and refused if an element's result depends on its neighbours.
- **`st.evaluate_batch`** evaluates any exported model, not only one the quantizer made.
- **The stored MobileNet uses the maximum, not the 99.9th percentile.** The script tries four, as the ResNet's does, and the maximum did best on the images kept out of training, by 0.02 points. It is 89.47% right in int8 against 89.62%.

## Not in this milestone

- Reading a model written in plain tinygrad, or an ONNX file. The first would depend on tinygrad's internals, which change.
- A scale for each channel, and training that knows about the quantization. [Milestone 22](#pre-trained-transformers-since-milestone-22) added whole numbers for the channels of a residual stream.
- Anything for transformers. [Milestone 21](#transformers-since-milestone-21) added it.

## Transformers, since milestone 21

A model may now also use these. Tokens are the places of a (n, channels, height, width) batch.

| Function | Takes | In the int8 model |
| --- | --- | --- |
| `real.layer_norm` | An `nn.LayerNorm` or `nn.LayerNorm2d` over the channels | `st.layer_norm` with the learned gains. The learned offsets are folded into the layers that read it |
| `real.channel_dot` | Two batches of as many channels, and a number of groups | `st.channel_dot`: attention scores, one group for each head |
| `real.softmax_average` | Scores, values, and a temperature | `st.softmax_average`, with the table of exponentials the temperature and the scores' scale call for |
| `real.constant` | A `Tensor` that may be trained, and a batch to be as long as | `st.constant` |
| `real.concat`, `real.take` | As the `st` functions of those names | The same |
| `real.batch_norm` | An `nn.BatchNorm`, now after any layer | Nothing, where it can be folded |

**Where a normalization goes.** A batch normalization is a gain and an offset for each channel, and so is what is left of a layer normalization once its gains are in the int8 operation. Where these go is decided once the whole model is recorded:

1. Into the convolution or dense layer whose output it reads, if nothing else reads that. This is all there was before.
2. Otherwise into every convolution and dense layer that reads it. A layer that pads can take a gain but not an offset, because what it pads with is zero after the offset is added.
3. An average pooling that does not pad is in the way of neither. The normalization moves past it, to what reads the average.
4. Where none of these will do, it becomes a layer of its own, a 1 x 1 convolution with a group for each channel.

The check of the record covers all of it: the folded layers must give the model's own outputs.

**Scales.** An average weighted by a softmax has the scale of its values. Scores have the largest scale that holds them, but at least one bit less than the product's, because the spec's shift is at least 1. A layer normalization's output has a scale of its own, whatever its input's.

**A join needs one scale.** It is the coarsest among the tensors joined. A constant that only the join reads is rounded again at that scale. Anything else at a finer one gets a layer before the join that rescales it, again a 1 x 1 convolution with a group for each channel. Such a layer is in the int8 model and not in the report, because the real model has nothing to compare it with.

## Pre-trained transformers, since milestone 22

Two options, both off unless asked for. DeiT-Tiny needs them, and the models trained for this project do not.

**`percentile="least error"`** gives each tensor the scale at which rounding and cutting its values on the samples costs the least squared error. It is tried against the scale that holds every value and the five finer ones. A percentile asks the same of every tensor, and in DeiT-Tiny that is wrong for most: its few largest values matter in some tensors and not in others. It can be one of several ways tried, as percentiles can.

**`channel_numbers=4`** finds the model's residual streams and holds each of their channels divided by a whole number of up to 4, the larger the channel the larger the number. A stream is every tensor tied to another by an add, or by a join or a part of positions. It qualifies if:

- everything that writes to it is a convolution or a constant with no activation, so that its weights or values can be divided;
- everything that reads it is a layer normalization, which takes the numbers, or a layer with weights, which can be multiplied;
- a layer normalization does read it, and neither the model's input nor its output is in it.

The model is the same one afterwards, which is checked on the samples before anything is rounded. How large a channel is, is the root mean square of its values in whichever tensor of the stream that is largest.

| DeiT-Tiny, on Imagenette's 3,925 validation photographs | Right | Same answer as the real model |
| --- | --- | --- |
| In real numbers | 75.97% | |
| The largest value of each tensor | 70.09% | 81.2% |
| Least error | 71.13% | 81.7% |
| Least error, and numbers of up to 4 | 73.02% | 87.6% |
| The same from the script, with other calibration photographs | 73.48% | 87.8% |

## Wide tensors, since milestone 25

**`max_bits=16`** is the other way to hold a residual stream, of quantization spec v1: in wider integers, so that its few very large values and its many small ones both fit. It cannot be given with `channel_numbers`. It makes wide, up to that many bits:

- every add's output;
- what a convolution or dense layer writes into an add;
- a gated product;

where none has an activation, and each only as wide as every layer that reads it allows. An add or a layer normalization reads 16 bits. A convolution or dense layer reads a wide tensor while its accumulator, from its int8 weights alone, stays below 2^28. Anything else reads int8. A join and what it joins have one width. The weights, every other tensor, and the model's input and output stay int8. Scales may then be below zero, for tensors whose values pass 127 or 32,767.

The model is then of spec v1. The prover proves it since milestone 25's step 3, but for a layer normalization of a wide tensor and a chain cut at a wide tensor, which come in steps 4 and 5: see [`WIDER_NUMBERS.md`](WIDER_NUMBERS.md). Without `max_bits` the quantizer makes what it made, and the model is written as v0.

## Wide weights

**`weight_bits=12`** is of quantization spec v2: the weights of each convolution and dense layer are integers of up to that many bits, still at one scale for the layer. Without it they are int8, and the quantizer makes what it made.

It is for a model whose weights have a few large values and many small ones. Int8 at one scale then leaves most weights two or three bits: in SmolLM2-135M, 74% of them are below 8 in size. See [`LANGUAGE_MODEL_ACCURACY.md`](LANGUAGE_MODEL_ACCURACY.md).

- **Each layer gets the widest weights its bound has room for**, up to what is asked. The bound is the spec's, on the accumulator: a wider weight is a larger number in the same sum. A layer the spec then refuses for its bias is given the next width down.
- **A layer that int8 holds exactly keeps int8**: one that multiplies by a power of two would gain nothing but a longer shift.
- **A layer that reads a wide tensor shares its bound between its weights and its input.** With `max_bits` above 8, what it reads may be made narrower for the weights' sake, down to 12 bits, and the weights are as wide as that leaves room for.
- **Nothing else changes**: biases, embedding tables, constants, a layer normalization's gains, tensors' widths otherwise, and the model's input and output.

A layer's width is `weight_bits` in the report and in `model.json`, where it is left out for int8, and its weights are an int16 array in `weights.npz`. The model is then of spec v2, and so is its commitment. The prover proves it as it proves an int8 layer: a weight is a number in a committed column, whatever its width.

## A model that ends in a choice

**`real.argmax(x, axis=1)`** is a model's last step where its output is a choice among many: for a language model, the token it picks at each position. It is tinygrad's `x.argmax(axis=1)`, and gives what that gives: ids, int32 of (n, height, width). It directly follows a `real.conv2d` of one by one, whose outputs are the scores, and is folded into that layer as an activation is:

```python
ids = real.argmax(real.conv2d(h, self.output), axis=1)
```

In the integer model the scores are the layer's exact sums: nothing is rescaled, rounded or cut, and of two equal sums the lower index is chosen. So the layer has weights and a bias as a convolution has, quantized the same way and as wide as `weight_bits` allows, and no scale for what it writes.

- **The report** for that layer gives, as its error, the share of places on the samples at which the integer model's choice is not the real model's.
- **`quantized.evaluate`** gives ids. `quantized.to_real` refuses them: they stand for themselves.
- **Nothing follows it**, and nothing reads its ids.

See [`LANGUAGE_MODELS.md`](LANGUAGE_MODELS.md#step-3-designed-the-argmax). The prover proves such a model: its public output is the ids, and the scores are in no statement.
