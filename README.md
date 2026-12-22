# tinystark

*Called stark-tinygrad until December 22, 2026.*

[![CI](https://github.com/TtheBC01/tinystark/actions/workflows/ci.yml/badge.svg)](https://github.com/TtheBC01/tinystark/actions/workflows/ci.yml)

Proofs that a quantized [tinygrad](https://github.com/tinygrad/tinygrad) model was run correctly. A proof states:

> The public model identified by this model commitment, on this input, produces this output.

Anyone can check that from the commitment, the input, the output and the proof, without the weights and without running the model.

You write the model with this package's int8 layer functions. They run on tinygrad, on whatever backend it has, and the values it computes are what the proof is about. A Rust prover turns them into a STARK proof with StarkWare's [Stwo](https://github.com/starkware-libs/stwo).

> [!WARNING]
> **This is a research prototype and makes no security claim.** Nobody has independently reviewed the constraints or the proof parameters. The default parameters, `insecure-test`, are for tests: proofs made with them can be forged. `unreviewed-draft-1` is a first draft of real parameters, and is named for what it is. Do not rely on a proof from this code.

## Example

```python
import numpy as np
from tinygrad import Tensor
import tinystark as st

rng = np.random.default_rng(0)

def dense(n_out, n_in, shift):
    weight = rng.integers(-128, 128, size=(n_out, n_in)).astype(np.int8)
    return st.LinearParams(weight, np.zeros(n_out, dtype=np.int32), shift)

hidden, last = dense(32, 64, 10), dense(10, 32, 9)

def model(x):
    h = st.activation(st.linear(x, hidden), st.relu_table())
    return st.linear(h, last)

# Once per model.
description = st.export(model, input_shape=(64,))
commitment = st.setup(description, "work/model", parameters="insecure-test")

# Once per input.
x = Tensor(rng.integers(-128, 128, size=64).astype(np.int8))
y, witness = st.run(model, x, description)
proof = st.prove(description, witness, "work/model", "work/run")

# Anywhere, with only the commitment, the input, the output and the proof.
assert st.verify(commitment, public_input=x.numpy(), public_output=y.numpy(), proof=proof)

# Any other output is not accepted.
wrong = y.numpy().copy()
wrong[0] ^= 1
assert not st.verify(commitment, public_input=x.numpy(), public_output=wrong, proof=proof)
```

`st.verify` warns here that the proof could be forged, because the `insecure-test` parameters are for tests.

A proof is about a commitment, and a commitment is a hash of a model. Anyone with the model's files can check that the two belong together, with `st.check_commitment(commitment, "work/model")` or:

```bash
python -m tinystark check-commitment commitment.json work/model
```

### From a trained model

`st.quantize` turns a trained model in real numbers into an int8 one like the model above. Write the network once, with the functions of `tinystark.real` around tinygrad's own `nn` layers, and train it as usual:

```python
import numpy as np
from tinygrad import Tensor, nn
import tinystark as st
from tinystark import real

conv, norm, last = nn.Conv2d(3, 8, 3, bias=False), nn.BatchNorm(8), nn.Linear(8, 10)

def network(x):  # real numbers, a batch at a time: (n, 3, 16, 16)
    h = real.relu(real.batch_norm(real.conv2d(x, conv), norm))
    return real.linear(real.flatten(real.avg_pool2d(h, 14)), last)

# ... train it here ...

samples = np.random.default_rng(0).normal(size=(64, 3, 16, 16)).astype(np.float32)
quantized = st.quantize(network, samples)
print(quantized.report)

description = st.export(quantized.model, input_shape=(3, 16, 16))
x = Tensor(quantized.to_input(samples[0]))
y, witness = st.run(quantized.model, x, description)
```

`samples` are inputs like those the model will see; they decide the scales, and need no labels. `quantized.evaluate` gives the int8 outputs of a whole batch, to measure accuracy with. A proof is about the int8 model. How closely that follows the original is measured, not proved.

`st.quantize(..., max_bits=16)` makes some tensors wider than int8, up to 16 bits: a residual stream, what writes into it, and a gated product, each as wide as what reads it allows. Weights stay int8. A trained text encoder needs this; a model quantized without it is as it was. *Not in the 0.1.0a1 release.*

### A model too large for one proof

A model can be proved as a chain of segments, each a proof of its own, linked by the tensor that crosses from one to the next. Memory is then one segment's. A model is cut where one tensor alone crosses, as between a transformer's blocks:

```python
# The example's model, cut after its first layer. Or cut by size:
# st.segment(description, max_elements=10_000_000).
chain = st.segment(description, cuts=st.cuts(description))
commitment = st.setup(chain, "work/chain", parameters="unreviewed-draft-1")
y = st.run_chain(chain, x, "work/chain-run")  # one segment's values at a time
proof = st.prove_chain("work/chain", "work/chain-run")
assert st.verify(commitment, public_input=x.numpy(), public_output=y.numpy(), proof=proof)
```

The command line's `setup`, `prove` and `verify` take a chain's directories as they take a model's. Each segment adds about 1.2 MB of proof. A model of 28 blocks 1,024 wide, 355 million weights, proves in this way in 2 to 13 minutes, depending on its length, on a desktop processor. See [`docs/SEGMENTED_PROVING.md`](docs/SEGMENTED_PROVING.md).

## Installing

On Linux, x86-64, with Python 3.12 to 3.14:

```bash
pip install https://github.com/TtheBC01/STARK-tinygrad/releases/download/v0.1.0a1/stark_tinygrad-0.1.0a1-py3-none-manylinux_2_34_x86_64.whl
```

That release is from before the project was renamed: it installs as `stark_tinygrad`, so write `import stark_tinygrad as st` with it. It also lacks what this page marks as not in it. To use what is described here, work in the repository, as the next section says.

The wheel includes the prover, ready to run. You also need:

- A processor with AVX2, which is most since 2015, and glibc 2.34 or later: Ubuntu 22.04, Debian 12 or newer.
- A backend for tinygrad: a GPU it supports, or `clang` for its CPU backend.

It is not on PyPI. Other platforms have not been tried.

## Working in the repository

You need [Git LFS](https://git-lfs.com) before you clone: the stored models' weights are kept in it, and without it the `.npz` files under `examples/models/` are small text placeholders that fail to load. In a clone made without it, install it and run `git lfs pull`.

You also need [uv](https://docs.astral.sh/uv/), which installs Python 3.14 and the pinned packages, and [rustup](https://rustup.rs), which installs the pinned nightly toolchain on first use. Build the prover, then run an example:

```bash
cargo build --release --manifest-path prover/Cargo.toml
```

```bash
uv run examples/lenet5.py
```

The example scripts find the package by themselves. For your own script, put `python/` on the path:

```bash
PYTHONPATH=python uv run my_script.py
```

The prover is built for the processor it is built on. [`.cargo/config.toml`](.cargo/config.toml) says how to build one to copy elsewhere, and the releases are built that way.

## What it can prove

Feed-forward int8 models with public weights, some of whose tensors may be up to 16 bits wide, built from:

| Layer | Function |
| --- | --- |
| Dense | `st.linear` |
| Convolution, with stride, padding and groups | `st.conv2d` |
| Add, of tensors at one scale or two | `st.add` |
| Max and average pooling | `st.max_pool2d`, `st.avg_pool2d` |
| Attention scores: dot products of two computed tensors | `st.channel_dot` * |
| Softmax, and the average of values it weights | `st.softmax_average` * |
| Layer normalization | `st.layer_norm` * |
| Any activation of one value, as a table of 256 entries | `st.activation` |
| Joining tensors, and taking part of one | `st.concat`, `st.take` * |
| A tensor that is the same for every input | `st.constant` * |
| The product of two tensors, as a gated feed-forward layer has it | `st.product` * |
| Rotary position encoding | `st.rotary` * |
| Attention to the keys a mask keeps, such as a window | `st.softmax_average(..., mask=)` * |
| The rows of a table that token ids name: a model's input may be ids | `st.embedding` * |

\* Not in the 0.1.0a1 release.

`st.quantize` takes all of these, written with the functions of `tinystark.real`. A transformer needs nothing more: [the script that trains one](examples/train_transformer_cifar10.py) is a model and a call to `st.quantize`.

Not supported: private weights or inputs (the proofs are not zero-knowledge), floating point, batches, and tinygrad operations of your own between layers.

Text encoders can be proved, as chains: a text is token ids, and a proof says what the committed model gives for those ids. The shape of ModernBERT-large, 28 blocks and 395 million weights with random values, proves at 128 tokens in 2 minutes and 17 GB as 8 proofs, and at 512 tokens in 12.4 minutes and 31 GB as 29, on a 16-thread desktop processor. A trained encoder does not keep its accuracy in int8, and needs some tensors at 16 bits: with them [Laya's decision model](docs/WIDER_NUMBERS.md) picks the real-number model's option on 84 to 94% of questions, where int8 alone gave 36 to 75%. One question through Laya's real weights, 8 proofs at 128 tokens, proves in 2.2 minutes and 21 GB, with the option the real model picks. With those widths ModernBERT-large's shape proves at 512 tokens in 13.5 minutes and 35 GB. A shorter text may be padded: with a padding token on the embedding, one commitment proves every length up to its own, at the cost of its own length, and at the text's positions gives exactly what the model gives for the text alone ([padding](docs/PADDING.md)). Two of Laya's questions, of 95 and 87 tokens, prove under one commitment of 128, each in 2.1 minutes and 21 GB, with the real model's option. [At 512 tokens](docs/LONG_TEXTS.md), the longest text Laya reads, two of its yes-or-no questions, of 95 and 512 tokens, prove under one commitment, each as 31 proofs in under 16 minutes and 30 GB, again with the real model's option. Questions of their own lengths, padded to 512, agree with the real model on 86 to 94%; made longer with filler to all 512 tokens, yes-or-no and choice questions keep to 93 and 94%, but score questions fall to 70%. *Padding is not in the 0.1.0a1 release.* Decoders have not been tried.

Six models are in the repository, with the scripts that made them. Five were trained for this project. DeiT-Tiny was not: it is a [vision transformer](https://github.com/facebookresearch/deit) of 5.7 million weights that Facebook AI published, and reads photographs of 224 × 224 pixels.

| Model | Accuracy in int8 (before quantization) | Prove | Verify | Proof |
| --- | --- | --- | --- | --- |
| [LeNet-5 on MNIST](examples/lenet5_mnist.py) | 98.88% (98.89%) | 0.13 s | 17 ms | 650 kB |
| [ResNet-20 on CIFAR-10](examples/resnet20_cifar10.py) | 90.26% (90.47%) | 0.39 s | 25 ms | 1.06 MB |
| [A small MobileNet on CIFAR-10](examples/mobilenet_cifar10.py) | 89.47% (89.62%) | 1.27 s | 40 ms | 1.91 MB |
| [A small transformer on CIFAR-10](examples/transformer_cifar10.py), batch normalization | 87.81% (88.72%) | 0.60 s | 33 ms | 1.57 MB |
| The same with layer normalization | 87.54% (87.63%) | 0.65 s | 35 ms | 1.67 MB |
| [DeiT-Tiny](examples/deit_tiny.py), pre-trained, on Imagenette | 73.48% (75.97%) | 9.4 s | 64 ms | 1.94 MB |

Times are for one image out of sixteen proved in one call, with the `unreviewed-draft-1` parameters, on a 16-thread desktop processor. They are single runs. DeiT-Tiny chooses among ImageNet's 1,000 classes, is measured on photographs of ten of them, and takes 13 GB of memory to prove. To prove what it says of a photograph of your own:

```bash
uv run --with pillow examples/deit_tiny.py photo.jpg
```

The scripts read their dataset from tinygrad's download cache, and fetch it only if you pass `--download`.

## Tests

```bash
uv run pytest
```

This builds the prover, runs its Rust tests, and runs every Python test on each tinygrad backend that works on the machine. Tests that need MNIST, CIFAR-10 or Imagenette are skipped where the dataset is not cached.

Much of the suite is negative tests: each plays a dishonest prover and checks that a false claim is not accepted.

## Where things are

| Path | Contents |
| --- | --- |
| [`python/tinystark/`](python/tinystark) | The package: layers, quantization, export, and the calls to the prover |
| [`prover/`](prover) | The Rust prover and verifier |
| [`examples/`](examples) | Models proved end to end, and the trained weights |
| [`docs/DESIGN.md`](docs/DESIGN.md) | The design: what is proved, the constraints, the file formats, open questions |
| [`docs/QUANTIZER.md`](docs/QUANTIZER.md) | How a trained model becomes an int8 one |
| [`docs/PACKAGING.md`](docs/PACKAGING.md) | How the package is built and released |
| [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md) | Cost against model size, and the security arithmetic |
| [`docs/NOTES.md`](docs/NOTES.md) | What each milestone built, checked and did not cover |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Decisions, dated |

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option. DeiT-Tiny's weights are [Facebook's, under Apache 2.0](examples/models/deit_tiny/NOTICE.md). The Rust libraries compiled into the prover have [licenses of their own](LICENSES-THIRD-PARTY).
