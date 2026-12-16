"""Trains a small transformer on CIFAR-10 with tinygrad, quantizes it to the
int8 spec, and writes the model `examples/transformer_cifar10.py` proves.

    uv run python examples/train_transformer_cifar10.py [--layer-norm] [--download] [--write]

With `--layer-norm` the network has layer normalization, and without it batch
normalization. All else is the same.

1. Train the real-valued network on CIFAR-10's
   training set less its last 5,000 images, which are kept aside. Random
   crops, flips and blanked squares.
2. Quantize it with `st.quantize`. The network is written with
   `stark_tinygrad.real`, so the script has no conversion code of its own:
   the quantizer folds each batch normalization into the layers beside it,
   runs the network on 1,000 training images, and lets how large each tensor
   gets choose the scales.
3. Measure the int8 model on the 5,000 images kept aside and on the test
   set, with the integer arithmetic the proofs are about.

How large "gets" is in step 2 is a choice, as for the ResNet-20: each of a
few percentiles is tried and the one that does best on the images kept aside
is taken. The test set is not looked at to choose.

Without `--write` it only reports. With it, the model goes to
`examples/models/transformer_cifar10/`, or with layer normalization to
`examples/models/transformer_ln_cifar10/`, and what was measured to the
`.json` beside it.

The data is read from tinygrad's download cache. If it is not there, nothing
is fetched unless `--download` is given. Training is not bit-for-bit
repeatable across machines and backends, so a second run gives a slightly
different model.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, TinyJit, nn
from tinygrad.helpers import TRAINING, Context

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resnet20_cifar10 as resnet  # noqa: E402
import train_resnet20_cifar10 as resnet_trainer  # noqa: E402
import transformer_cifar10 as transformer  # noqa: E402

import stark_tinygrad as st  # noqa: E402
from stark_tinygrad import real  # noqa: E402

CHANNELS, HEADS, HIDDEN = transformer.CHANNELS, transformer.HEADS, transformer.HIDDEN
GRID = transformer.GRID
HEAD_CHANNELS = CHANNELS // HEADS
STEM_CHANNELS = 64

SEED = 0
EPOCHS = 50
WARM_EPOCHS = 5
BATCH = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
#: What a layer normalization adds to the variance, as real ones do. The int8
#: model leaves it out: it has a root rounded up in its place.
NORM_EPSILON = 1e-6
BATCH_NORM, LAYER_NORM = "batch normalization", "layer normalization"
LABEL_SMOOTHING = 0.1
#: A residual branch is left out of a training image with this probability in
#: the last block, and less often in those before it.
DROP_PATH = 0.1
#: The side of the square blanked in each training image.
BLANK = 8
HELD_OUT = 5000
CALIBRATION = 1000
#: As in `train_resnet20_cifar10`: the percentile of a tensor's magnitudes
#: that is taken as the largest.
PERCENTILES = (100.0, 99.99, 99.9, 99.5)


# --------------------------------------------------------------------------
# The network in real numbers
# --------------------------------------------------------------------------


def drop_path(x: Tensor, probability: float) -> Tensor:
    if not TRAINING or probability == 0:
        return x
    kept = Tensor.rand(x.shape[0], 1, 1, 1) >= probability
    return x * kept / (1 - probability)


def make_norm(kind: str, channels: int):
    if kind == LAYER_NORM:
        return nn.LayerNorm(channels, eps=NORM_EPSILON)
    return nn.BatchNorm(channels)


def normalize(x: Tensor, norm) -> Tensor:
    return (real.layer_norm if isinstance(norm, nn.LayerNorm) else real.batch_norm)(x, norm)


class Block:
    def __init__(self, normalization: str) -> None:
        def linear(c_in, c_out):
            return nn.Conv2d(c_in, c_out, 1)

        self.position = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1, groups=CHANNELS)
        self.norm1, self.norm2 = (make_norm(normalization, CHANNELS) for _ in range(2))
        self.query, self.key, self.value = (linear(CHANNELS, CHANNELS) for _ in range(3))
        self.out = linear(CHANNELS, CHANNELS)
        self.up, self.down = linear(CHANNELS, HIDDEN), linear(HIDDEN, CHANNELS)

    def __call__(self, x: Tensor, drop: float) -> Tensor:
        x = real.add(x, real.conv2d(x, self.position))
        h = normalize(x, self.norm1)
        q, k, v = (real.conv2d(h, layer) for layer in (self.query, self.key, self.value))
        scores = real.channel_dot(q, k, groups=HEADS)
        h = real.softmax_average(scores, v, temperature=math.sqrt(HEAD_CHANNELS))
        x = real.add(x, drop_path(real.conv2d(h, self.out), drop))
        h = real.conv2d(normalize(x, self.norm2), self.up)
        h = real.conv2d(real.activation(h, Tensor.gelu), self.down)
        return real.add(x, drop_path(h, drop))


class FloatTransformer:
    """The real-valued network: the layers of `transformer_cifar10`. The stem
    has batch normalization either way, as convolutions usually do."""

    def __init__(self, normalization: str = BATCH_NORM) -> None:
        self.conv1 = nn.Conv2d(3, STEM_CHANNELS, 3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(STEM_CHANNELS, CHANNELS, 3, stride=2, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm(STEM_CHANNELS), nn.BatchNorm(CHANNELS)
        self.blocks = [Block(normalization) for _ in range(transformer.DEPTH)]
        self.norm = make_norm(normalization, CHANNELS)
        self.fc = nn.Linear(CHANNELS, len(resnet.CLASSES))

    def __call__(self, x: Tensor) -> Tensor:
        x = real.relu(real.batch_norm(real.conv2d(x, self.conv1), self.bn1))
        x = real.batch_norm(real.conv2d(x, self.conv2), self.bn2)
        for k, block in enumerate(self.blocks):
            x = block(x, DROP_PATH * k / max(len(self.blocks) - 1, 1))
        h = real.avg_pool2d(normalize(x, self.norm), GRID)
        return real.linear(real.flatten(h), self.fc)


def augment(rng: np.random.Generator, images: np.ndarray) -> np.ndarray:
    """A random crop and flip, as for the ResNet-20, and a square of each
    image blanked."""
    out = resnet_trainer.augment(rng, images)
    down, right = rng.integers(0, 32, len(images)), rng.integers(0, 32, len(images))
    half = BLANK // 2
    for image, y, x in zip(out, down, right):
        image[:, max(0, y - half) : y + half, max(0, x - half) : x + half] = 120
    return out


def learning_rate(step: int, steps_an_epoch: int, total: int) -> float:
    """Up in a straight line over the first epochs, then down along a
    cosine."""
    warm = steps_an_epoch * min(WARM_EPOCHS, EPOCHS / 4)
    if step < warm:
        return LEARNING_RATE * (step + 1) / warm
    return LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * (step - warm) / (total - warm)))


def train(images: np.ndarray, labels: np.ndarray, normalization: str) -> FloatTransformer:
    Tensor.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = FloatTransformer(normalization)
    parameters = nn.state.get_parameters(net)
    optimizer = nn.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    labels = labels.astype(np.int32)

    @TinyJit
    def step(x: Tensor, y: Tensor, rate: Tensor) -> Tensor:
        optimizer.lr.assign(rate)
        optimizer.zero_grad()
        loss = net(x).sparse_categorical_crossentropy(y, label_smoothing=LABEL_SMOOTHING)
        loss.backward()
        optimizer.step()
        return loss.realize()

    steps_an_epoch = len(images) // BATCH
    total, done = EPOCHS * steps_an_epoch, 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(images))
        with Context(TRAINING=1):
            for k in range(steps_an_epoch):
                batch = order[k * BATCH : (k + 1) * BATCH]
                rate = Tensor([learning_rate(done, steps_an_epoch, total)], dtype="float32")
                x = Tensor(resnet_trainer.real_input(augment(rng, images[batch])))
                loss = step(x, Tensor(labels[batch]), rate)
                done += 1
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1:>3}: loss {loss.item():.4f}", flush=True)
    return net


# --------------------------------------------------------------------------
# The whole of it
# --------------------------------------------------------------------------


def main(
    *, normalization: str = BATCH_NORM, download: bool = False, write: bool = False
) -> dict | None:
    data = resnet.load_cifar10(download=download)
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        return None
    accuracy = resnet_trainer.accuracy
    train_images, train_labels = data["train_images"], data["train_labels"]
    held_images, held_labels = train_images[-HELD_OUT:], train_labels[-HELD_OUT:]
    test_images, test_labels = data["test_images"], data["test_labels"]

    print(
        f"training on {Device.DEFAULT} with {normalization}, {EPOCHS} epochs of batches of {BATCH}",
        flush=True,
    )
    net = train(train_images[:-HELD_OUT], train_labels[:-HELD_OUT], normalization)

    # Choose how to measure a tensor's size on the images kept aside.
    held_input = resnet.preprocess(held_images)

    def held_out_accuracy(candidate: st.Quantized) -> float:
        return accuracy(candidate.evaluate(held_input), held_labels)

    quantized = st.quantize(
        net,
        resnet_trainer.real_input(train_images[:CALIBRATION]),
        percentile=PERCENTILES,
        score=held_out_accuracy,
        input_scale=resnet.INPUT_SCALE,
    )
    tried, percentile = quantized.report.scores, quantized.report.percentile
    for p, held in tried.items():
        print(f"  percentile {p}: int8 accuracy {held:.4f} on the images kept aside", flush=True)

    float_test = resnet_trainer.float_scores(net, test_images)
    int8_test = quantized.evaluate(resnet.preprocess(test_images))
    facts = {
        "model": f"a vision transformer: 6 blocks, 128 channels, 4 heads, 64 tokens, {normalization}",
        "dataset": "CIFAR-10",
        "dataset_sha256": hashlib.sha256(resnet.cifar10_cache_path().read_bytes()).hexdigest(),
        "training": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": BATCH,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "drop_path": DROP_PATH,
            "augmentation": f"random crop from a padding of 4, flip, and a square of {BLANK} blanked",
            "normalization": normalization,
            "batch_normalization": "folded into the layers beside it before quantization",
            "images": len(train_images) - HELD_OUT,
            "backend": Device.DEFAULT,
        },
        "quantization": {
            "method": "one power-of-two scale a tensor, from how large it gets; round to nearest",
            "calibration_images": CALIBRATION,
            "percentile": percentile,
            "held_out_accuracy_by_percentile": {str(p): held for p, held in tried.items()},
        },
        "float_held_out_accuracy": accuracy(
            resnet_trainer.float_scores(net, held_images), held_labels
        ),
        "int8_held_out_accuracy": tried[percentile],
        "float_test_accuracy": accuracy(float_test, test_labels),
        "int8_test_accuracy": accuracy(int8_test, test_labels),
        "int8_test_correct": int((int8_test.argmax(axis=1) == test_labels).sum()),
        "test_images": len(test_images),
        "test_images_the_two_models_agree_on": int(
            (int8_test.argmax(axis=1) == float_test.argmax(axis=1)).sum()
        ),
        "weights_and_biases": weight_count(quantized),
    }
    for key in (
        "float_held_out_accuracy",
        "int8_held_out_accuracy",
        "float_test_accuracy",
        "int8_test_accuracy",
    ):
        print(f"  {key}: {facts[key]:.4f}")
    print(quantized.report)
    if write:
        model_path, facts_path = {
            BATCH_NORM: (transformer.MODEL_PATH, transformer.FACTS_PATH),
            LAYER_NORM: (transformer.LAYER_NORM_MODEL_PATH, transformer.LAYER_NORM_FACTS_PATH),
        }[normalization]
        quantized.save(model_path)
        facts_path.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {model_path} and {facts_path.name}")
    return facts


def weight_count(quantized: st.Quantized) -> int:
    """The weights, biases and gains of the model's layers. Its mean over the
    tokens has weights too, but they are constants and not trained."""
    ops = {op.output: op for op in quantized.description.ops}
    count = 0
    for tensor in quantized.report.tensors:
        params = ops[tensor.tensor].params
        if tensor.weight_scale is not None:
            count += params.weight.size + params.bias.size
        elif tensor.kind == "layer_norm":
            count += params.gain.size
    return count


if __name__ == "__main__":
    result = main(
        normalization=LAYER_NORM if "--layer-norm" in sys.argv[1:] else BATCH_NORM,
        download="--download" in sys.argv[1:],
        write="--write" in sys.argv[1:],
    )
    sys.exit(0 if result is not None else 2)
