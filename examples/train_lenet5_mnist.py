"""Trains LeNet-5 on MNIST with tinygrad, quantizes it to the int8 spec, and
writes the model `examples/lenet5_mnist.py` proves.

    uv run python examples/train_lenet5_mnist.py [--download] [--write]

1. Train the real-valued network on MNIST's training set, less its last
   5,000 images, which are kept aside.
2. Run it on 2,000 training images and note the largest magnitude each
   layer's output takes. Those choose the scales.
3. Round the weights to int8 at power-of-two scales, as the quantization
   spec has them (`stark_tinygrad.ptq`).
4. Measure the int8 model on the 5,000 images kept aside and on the test
   set, with the integer arithmetic the proofs are about.

Without `--write` it only reports. With it, the quantized weights go to
`examples/models/lenet5_mnist.npz` and what was measured to the `.json`
beside it.

The data is read from tinygrad's download cache. If it is not there, nothing
is fetched unless `--download` is given.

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
from tinygrad import Device, Tensor, TinyJit, nn
from tinygrad.helpers import Context

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenet5_mnist as lenet  # noqa: E402

import stark_tinygrad as st  # noqa: E402  (lenet5_mnist has put it on the path)
from stark_tinygrad import ptq  # noqa: E402

SEED = 0
STEPS = 3000
BATCH = 256
LEARNING_RATE = 2e-3
HELD_OUT = 5000
CALIBRATION = 2000


class FloatLeNet:
    """The real-valued network: the layers of `lenet5_mnist.make_model`."""

    def __init__(self) -> None:
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(400, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def activations(self, x: Tensor) -> list[Tensor]:
        """Each layer's output before its ReLU, in the order of
        `lenet5_mnist.LAYERS`."""
        a1 = self.conv1(x)
        a2 = self.conv2(a1.relu().max_pool2d())
        a3 = self.fc1(a2.relu().max_pool2d().flatten(1))
        a4 = self.fc2(a3.relu())
        return [a1, a2, a3, a4, self.fc3(a4.relu())]

    def __call__(self, x: Tensor) -> Tensor:
        return self.activations(x)[-1]


def real_input(pixels: np.ndarray) -> np.ndarray:
    """What the real network reads: exactly the values the int8 input
    stands for, so the input is not a source of quantization error."""
    return ptq.dequantize(lenet.preprocess(pixels), lenet.INPUT_SCALE).astype(np.float32)


def train(images: np.ndarray, labels: np.ndarray) -> FloatLeNet:
    Tensor.manual_seed(SEED)
    net = FloatLeNet()
    optimizer = nn.optim.Adam(nn.state.get_parameters(net), lr=LEARNING_RATE)
    x, y = Tensor(real_input(images)), Tensor(labels.astype(np.int32))

    @TinyJit
    def step() -> Tensor:
        batch = Tensor.randint(BATCH, high=len(images))
        optimizer.zero_grad()
        loss = net(x[batch]).sparse_categorical_crossentropy(y[batch]).backward()
        optimizer.step()
        return loss.realize()

    with Context(TRAINING=1):
        for k in range(STEPS):
            loss = step()
            if k % 500 == 0 or k == STEPS - 1:
                print(f"  step {k:>5}: loss {loss.item():.4f}")
    return net


def float_scores(net: FloatLeNet, images: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [net(Tensor(real_input(images[k : k + 2000]))).numpy() for k in range(0, len(images), 2000)]
    )


def quantize(net: FloatLeNet, calibration: np.ndarray) -> tuple[dict, dict]:
    """The int8 model, and the scales chosen for it."""
    outputs = [a.numpy() for a in net.activations(Tensor(real_input(calibration)))]
    layers, scales = {}, {"input": lenet.INPUT_SCALE}
    f_x = lenet.INPUT_SCALE
    for name, output in zip(lenet.LAYERS, outputs):
        layer = getattr(net, name)
        q = ptq.quantize_layer(
            layer.weight.numpy(), layer.bias.numpy(), f_x, float(np.abs(output).max())
        )
        if name == "conv1":
            layers[name] = st.ConvParams(q.weight, q.bias, q.shift, padding=2)
        elif name == "conv2":
            layers[name] = st.ConvParams(q.weight, q.bias, q.shift)
        else:
            layers[name] = st.LinearParams(q.weight, q.bias, q.shift)
        scales[name] = {"weight": q.f_w, "output": q.f_y, "shift": q.shift}
        # ReLU and max pooling leave the scale as it is.
        f_x = q.f_y
    return layers, scales


def accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float((scores.argmax(axis=1) == labels).mean())


def main(*, download: bool = False, write: bool = False) -> dict | None:
    data = lenet.load_mnist(download=download)
    if data is None:
        print("MNIST is not in tinygrad's download cache. Run again with --download to fetch it.")
        return None
    train_images, train_labels = data["train_images"], data["train_labels"]
    held_images, held_labels = train_images[-HELD_OUT:], train_labels[-HELD_OUT:]
    test_images, test_labels = data["test_images"], data["test_labels"]

    print(f"training on {Device.DEFAULT}, {STEPS} steps of {BATCH} images")
    net = train(train_images[:-HELD_OUT], train_labels[:-HELD_OUT])
    layers, scales = quantize(net, train_images[:CALIBRATION])

    float_test = float_scores(net, test_images)
    int8_test = lenet.forward_batch(layers, lenet.preprocess(test_images))
    facts = {
        "model": "LeNet-5 with max pooling and ReLU, on 1 x 28 x 28 images with padding 2",
        "dataset": "MNIST",
        "dataset_sha256": {
            key: hashlib.sha256(lenet.mnist_cache_path(file).read_bytes()).hexdigest()
            for key, file in lenet.MNIST_FILES.items()
        },
        "training": {
            "seed": SEED,
            "steps": STEPS,
            "batch": BATCH,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "images": len(train_images) - HELD_OUT,
            "backend": Device.DEFAULT,
        },
        "quantization": {
            "method": "one power-of-two scale a tensor, from the largest magnitude; round to nearest",
            "calibration_images": CALIBRATION,
            "scales": scales,
        },
        "float_held_out_accuracy": accuracy(float_scores(net, held_images), held_labels),
        "int8_held_out_accuracy": accuracy(
            lenet.forward_batch(layers, lenet.preprocess(held_images)), held_labels
        ),
        "float_test_accuracy": accuracy(float_test, test_labels),
        "int8_test_accuracy": accuracy(int8_test, test_labels),
        "int8_test_correct": int((int8_test.argmax(axis=1) == test_labels).sum()),
        "test_images": len(test_images),
        "test_digits_the_two_models_agree_on": int(
            (int8_test.argmax(axis=1) == float_test.argmax(axis=1)).sum()
        ),
        "weights_and_biases": int(sum(p.weight.size + p.bias.size for p in layers.values())),
    }
    for key in ("float_held_out_accuracy", "int8_held_out_accuracy"):
        print(f"  {key}: {facts[key]:.4f}")
    print(f"  float_test_accuracy: {facts['float_test_accuracy']:.4f}")
    print(f"  int8_test_accuracy:  {facts['int8_test_accuracy']:.4f}")
    print(f"  scales: {json.dumps(scales)}")
    if write:
        lenet.save_layers(lenet.MODEL_PATH, layers)
        lenet.FACTS_PATH.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {lenet.MODEL_PATH} and {lenet.FACTS_PATH.name}")
    return facts


if __name__ == "__main__":
    result = main(download="--download" in sys.argv[1:], write="--write" in sys.argv[1:])
    sys.exit(0 if result is not None else 2)
