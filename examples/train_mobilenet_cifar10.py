"""Trains a small MobileNet on CIFAR-10 with tinygrad, quantizes it to the
int8 spec, and writes the model `examples/mobilenet_cifar10.py` proves.

    uv run python examples/train_mobilenet_cifar10.py [--download] [--write]

It is `examples/train_resnet20_cifar10.py` with another network: the data,
the augmentation and the learning rate's course are that script's. What is
not here is any code to convert the network. It is written once, in real
numbers, with the functions of `stark_tinygrad.real`, and `st.quantize`
does the rest.

Most of its convolutions are depthwise or 1 x 1. Folding a normalization
into a depthwise convolution can leave its channels' weights very different
in size, and the quantization spec has one scale for all of them, so this
is the network to try that on.

The percentile that says how large a tensor gets is chosen on 5,000 images
kept out of training. The test set is not looked at to choose.

Without `--write` it only reports. With it, the quantized model goes to
`examples/models/mobilenet_cifar10/` and what was measured to the `.json`
beside it.

Training is not bit-for-bit repeatable across machines and backends, so a
second run gives a slightly different model. The stored model is the one
that was measured; the tests check its recorded accuracy by evaluating it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mobilenet_cifar10 as mobilenet  # noqa: E402
import resnet20_cifar10 as resnet  # noqa: E402
import train_resnet20_cifar10 as trainer  # noqa: E402

import stark_tinygrad as st  # noqa: E402  (resnet20_cifar10 has put it on the path)
from stark_tinygrad import real  # noqa: E402

SEED = 0
EPOCHS = 30
WEIGHT_DECAY = 1e-4
HELD_OUT = 5000
CALIBRATION = 1000
PERCENTILES = trainer.PERCENTILES

STEM = 32
#: Each block: how many times wider it gets inside, its output channels, and
#: its stride.
BLOCKS = (
    (1, 16, 1),
    (4, 24, 1),
    (4, 24, 1),
    (4, 32, 2),
    (4, 32, 1),
    (4, 32, 1),
    (4, 64, 2),
    (4, 64, 1),
    (4, 64, 1),
    (4, 96, 1),
    (4, 96, 1),
)
HEAD = 256


class ConvBn:
    """A convolution with no bias, then batch normalization."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, groups: int = 1) -> None:
        self.conv = nn.Conv2d(
            c_in, c_out, kernel, stride=stride, padding=kernel // 2, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm(c_out)

    def __call__(self, x: Tensor) -> Tensor:
        return real.batch_norm(real.conv2d(x, self.conv), self.bn)


class InvertedResidual:
    def __init__(self, c_in: int, c_out: int, widen: int, stride: int) -> None:
        inner = c_in * widen
        self.up = ConvBn(c_in, inner, 1)
        self.depthwise = ConvBn(inner, inner, 3, stride, groups=inner)
        self.down = ConvBn(inner, c_out, 1)
        self.residual = stride == 1 and c_in == c_out

    def __call__(self, x: Tensor) -> Tensor:
        h = real.relu(self.up(x))
        h = real.relu(self.depthwise(h))
        h = self.down(h)
        return real.add(h, x) if self.residual else h


class MobileNet:
    def __init__(self) -> None:
        self.stem = ConvBn(3, STEM, 3)
        self.blocks, channels = [], STEM
        for widen, c_out, stride in BLOCKS:
            self.blocks.append(InvertedResidual(channels, c_out, widen, stride))
            channels = c_out
        self.head = ConvBn(channels, HEAD, 1)
        self.fc = nn.Linear(HEAD, len(resnet.CLASSES))

    def __call__(self, x: Tensor) -> Tensor:
        h = real.relu(self.stem(x))
        for block in self.blocks:
            h = block(h)
        h = real.relu(self.head(h))
        h = real.avg_pool2d(h, (int(h.shape[2]), int(h.shape[3])))
        return real.linear(real.flatten(h), self.fc)


def train(images: np.ndarray, labels: np.ndarray) -> MobileNet:
    Tensor.manual_seed(SEED)
    net = MobileNet()
    trainer.fit(net, images, labels, epochs=EPOCHS, weight_decay=WEIGHT_DECAY)
    return net


def main(*, download: bool = False, write: bool = False) -> dict | None:
    data = resnet.load_cifar10(download=download)
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        return None
    train_images, train_labels = data["train_images"], data["train_labels"]
    held_images, held_labels = train_images[-HELD_OUT:], train_labels[-HELD_OUT:]
    test_images, test_labels = data["test_images"], data["test_labels"]

    print(f"training on {Device.DEFAULT}, {EPOCHS} epochs of batches of {trainer.BATCH}", flush=True)
    net = train(train_images[:-HELD_OUT], train_labels[:-HELD_OUT])

    # Choose how to measure a tensor's size on the images kept aside.
    held_input = resnet.preprocess(held_images)

    def held_out_accuracy(candidate: st.Quantized) -> float:
        return trainer.accuracy(candidate.evaluate(held_input), held_labels)

    quantized = st.quantize(
        net,
        trainer.real_input(train_images[:CALIBRATION]),
        percentile=PERCENTILES,
        score=held_out_accuracy,
        input_scale=resnet.INPUT_SCALE,
    )
    tried, percentile = quantized.report.scores, quantized.report.percentile
    for p, held in tried.items():
        print(f"  percentile {p}: int8 accuracy {held:.4f} on the images kept aside", flush=True)

    float_test = trainer.float_scores(net, test_images)
    int8_test = quantized.evaluate(resnet.preprocess(test_images))
    # The average pooling's weights are constants, not the model's.
    weights = sum(
        op.params.weight.size + op.params.bias.size
        for op, t in zip(quantized.description.ops, quantized.report.tensors)
        if t.weight_scale is not None
    )
    facts = {
        "model": "MobileNetV2's inverted residual blocks at CIFAR-10's size, eleven of them, with ReLU",
        "dataset": "CIFAR-10",
        "dataset_sha256": hashlib.sha256(resnet.cifar10_cache_path().read_bytes()).hexdigest(),
        "training": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": trainer.BATCH,
            "optimizer": "SGD with Nesterov momentum 0.9",
            "peak_learning_rate": trainer.PEAK_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": trainer.LABEL_SMOOTHING,
            "augmentation": "random crop from a padding of 4, and flip",
            "batch_normalization": "after every convolution, folded into it before quantization",
            "images": len(train_images) - HELD_OUT,
            "backend": Device.DEFAULT,
        },
        "quantization": {
            "method": "one power-of-two scale a tensor, from how large it gets; round to nearest",
            "calibration_images": CALIBRATION,
            "percentile": percentile,
            "held_out_accuracy_by_percentile": {str(p): held for p, held in tried.items()},
        },
        "float_held_out_accuracy": trainer.accuracy(trainer.float_scores(net, held_images), held_labels),
        "int8_held_out_accuracy": tried[percentile],
        "float_test_accuracy": trainer.accuracy(float_test, test_labels),
        "int8_test_accuracy": trainer.accuracy(int8_test, test_labels),
        "int8_test_correct": int((int8_test.argmax(axis=1) == test_labels).sum()),
        "test_images": len(test_images),
        "test_images_the_two_models_agree_on": int(
            (int8_test.argmax(axis=1) == float_test.argmax(axis=1)).sum()
        ),
        "weights_and_biases": int(weights),
    }
    for key in ("float_held_out_accuracy", "int8_held_out_accuracy"):
        print(f"  {key}: {facts[key]:.4f}")
    print(f"  float_test_accuracy: {facts['float_test_accuracy']:.4f}")
    print(f"  int8_test_accuracy:  {facts['int8_test_accuracy']:.4f}")
    print(quantized.report)
    if write:
        quantized.save(mobilenet.MODEL_PATH)
        mobilenet.FACTS_PATH.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {mobilenet.MODEL_PATH} and {mobilenet.FACTS_PATH.name}")
    return facts


if __name__ == "__main__":
    result = main(download="--download" in sys.argv[1:], write="--write" in sys.argv[1:])
    sys.exit(0 if result is not None else 2)
