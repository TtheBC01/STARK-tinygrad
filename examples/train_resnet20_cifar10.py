"""Trains ResNet-20 on CIFAR-10 with tinygrad, quantizes it to the int8 spec,
and writes the model `examples/resnet20_cifar10.py` proves.

    uv run python examples/train_resnet20_cifar10.py [--download] [--write]

1. Train the real-valued network, with batch normalization after every
   convolution, on CIFAR-10's training set less its last 5,000 images, which
   are kept aside. Random crops and flips, as is usual.
2. Quantize it (`st.quantize`): fold each batch normalization into the
   convolution before it, run the network on 1,000 training images, let how
   large each tensor gets choose the scales, and round the weights to int8
   at power-of-two scales, as the quantization spec has them. A residual
   add's two inputs come out at different scales, and the add gets the
   shifts that bring them together.
3. Measure the int8 model on the 5,000 images kept aside and on the test
   set, with the integer arithmetic the proofs are about.

How large "gets" is in step 2 is a choice: the largest magnitude seen, or a
high percentile, which lets a few outliers saturate and gives everything
else another bit. Each is tried and the one that does best on the images
kept aside is taken. The test set is not looked at to choose.

Without `--write` it only reports. With it, the quantized weights go to
`examples/models/resnet20_cifar10.npz` and what was measured to the `.json`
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
import resnet20_cifar10 as resnet  # noqa: E402

import stark_tinygrad as st  # noqa: E402  (resnet20_cifar10 has put it on the path)
from stark_tinygrad import ptq, real  # noqa: E402

SEED = 0
EPOCHS = 40
BATCH = 256
PEAK_LEARNING_RATE = 0.1
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
HELD_OUT = 5000
CALIBRATION = 1000
#: The ways of measuring how large a tensor gets that are tried: the
#: percentile of the magnitudes taken as the largest. 100 is the maximum.
PERCENTILES = (100.0, 99.999, 99.99, 99.9)


class ConvBn:
    """A convolution with no bias, then batch normalization."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1) -> None:
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm(c_out)

    def __call__(self, x: Tensor) -> Tensor:
        return real.batch_norm(real.conv2d(x, self.conv), self.bn)


class FloatResNet:
    """The real-valued network: the layers of `resnet20_cifar10.make_model`,
    with batch normalization, written with the functions `st.quantize` can
    follow."""

    def __init__(self) -> None:
        self.stem = ConvBn(3, resnet.WIDTHS[0], 3)
        self.blocks = []
        for c_in, c_out, stride in resnet.block_plan():
            block = {"first": ConvBn(c_in, c_out, 3, stride), "second": ConvBn(c_out, c_out, 3)}
            if stride != 1 or c_in != c_out:
                block["shortcut"] = ConvBn(c_in, c_out, 1, stride)
            self.blocks.append(block)
        self.fc = nn.Linear(resnet.WIDTHS[-1], len(resnet.CLASSES))

    def __call__(self, x: Tensor) -> Tensor:
        h = real.relu(self.stem(x))
        for block in self.blocks:
            r = block["second"](real.relu(block["first"](h)))
            shortcut = block["shortcut"](h) if "shortcut" in block else h
            h = real.relu(real.add(r, shortcut))
        # Global average pooling: the kernel is the whole feature map.
        h = real.avg_pool2d(h, (int(h.shape[2]), int(h.shape[3])))
        return real.linear(real.flatten(h), self.fc)


def real_input(pixels: np.ndarray) -> np.ndarray:
    """What the real network reads: exactly the values the int8 input
    stands for, so the input is not a source of quantization error."""
    return ptq.dequantize(resnet.preprocess(pixels), resnet.INPUT_SCALE).astype(np.float32)


def augment(rng: np.random.Generator, images: np.ndarray) -> np.ndarray:
    """A random crop of each image from itself padded by 4, and a flip of
    half of them."""
    count = len(images)
    padded = np.pad(images, ((0, 0), (0, 0), (4, 4), (4, 4)))
    down, right = rng.integers(0, 9, count), rng.integers(0, 9, count)
    flip = rng.random(count) < 0.5
    out = np.empty_like(images)
    for k in range(count):
        image = padded[k, :, down[k] : down[k] + 32, right[k] : right[k] + 32]
        out[k] = image[:, :, ::-1] if flip[k] else image
    return out


def learning_rate(step: int, steps_an_epoch: int, total: int) -> float:
    """Up in a straight line over the first two epochs, then down along a
    cosine."""
    warm = steps_an_epoch * min(2, EPOCHS / 4)
    if step < warm:
        return PEAK_LEARNING_RATE * (step + 1) / warm
    return PEAK_LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * (step - warm) / (total - warm)))


def fit(net, images: np.ndarray, labels: np.ndarray, *, epochs: int, weight_decay: float) -> None:
    """Trains ``net`` on images of bytes, in place."""
    rng = np.random.default_rng(SEED)
    optimizer = nn.optim.SGD(
        nn.state.get_parameters(net),
        lr=PEAK_LEARNING_RATE,
        momentum=0.9,
        nesterov=True,
        weight_decay=weight_decay,
    )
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
    total, done = epochs * steps_an_epoch, 0
    for epoch in range(epochs):
        order = rng.permutation(len(images))
        with Context(TRAINING=1):
            for k in range(steps_an_epoch):
                batch = order[k * BATCH : (k + 1) * BATCH]
                rate = Tensor([learning_rate(done, steps_an_epoch, total)], dtype="float32")
                loss = step(Tensor(real_input(augment(rng, images[batch]))), Tensor(labels[batch]), rate)
                done += 1
        if epoch % 5 == 4 or epoch == epochs - 1:
            print(f"  epoch {epoch + 1:>3}: loss {loss.item():.4f}", flush=True)


def train(images: np.ndarray, labels: np.ndarray) -> FloatResNet:
    Tensor.manual_seed(SEED)
    net = FloatResNet()
    fit(net, images, labels, epochs=EPOCHS, weight_decay=WEIGHT_DECAY)
    return net


def float_scores(net: FloatResNet, images: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [net(Tensor(real_input(images[k : k + 1000]))).numpy() for k in range(0, len(images), 1000)]
    )


def named_layers(quantized: st.Quantized) -> tuple[dict, dict]:
    """The quantized layers by the names `resnet20_cifar10` gives them, and
    the scales chosen for them."""
    names = ["stem"]
    for k, (c_in, c_out, stride) in enumerate(resnet.block_plan()):
        names += [f"block{k}.first", f"block{k}.second"]
        if stride != 1 or c_in != c_out:
            names.append(f"block{k}.shortcut")
        names.append(f"block{k}.add")
    names += ["pool", "fc"]
    layers, scales = {}, {"input": quantized.input_scale}
    rows = zip(names, quantized.description.ops, quantized.report.tensors, strict=True)
    for name, op, t in rows:
        if name == "pool":  # its weights are constants, not the model's
            continue
        if t.kind == "add":
            layers[name] = op.layer.params
            scales[name] = {
                "inputs": [quantized.scales[i] for i in op.inputs],
                "output": t.scale,
                "input_shifts": list(op.layer.input_shifts),
                "shift": t.shift,
            }
        else:
            layers[name] = op.params
            scales[name] = {"weight": t.weight_scale, "output": t.scale, "shift": t.shift}
    return layers, scales


def accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float((scores.argmax(axis=1) == labels).mean())


def main(*, download: bool = False, write: bool = False) -> dict | None:
    data = resnet.load_cifar10(download=download)
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        return None
    train_images, train_labels = data["train_images"], data["train_labels"]
    held_images, held_labels = train_images[-HELD_OUT:], train_labels[-HELD_OUT:]
    test_images, test_labels = data["test_images"], data["test_labels"]

    print(f"training on {Device.DEFAULT}, {EPOCHS} epochs of batches of {BATCH}", flush=True)
    net = train(train_images[:-HELD_OUT], train_labels[:-HELD_OUT])

    # Choose how to measure a tensor's size on the images kept aside.
    held_input = resnet.preprocess(held_images)

    def held_out_accuracy(candidate: st.Quantized) -> float:
        return accuracy(candidate.evaluate(held_input), held_labels)

    quantized = st.quantize(
        net,
        real_input(train_images[:CALIBRATION]),
        percentile=PERCENTILES,
        score=held_out_accuracy,
        input_scale=resnet.INPUT_SCALE,
    )
    tried, percentile = quantized.report.scores, quantized.report.percentile
    for p, held in tried.items():
        print(f"  percentile {p}: int8 accuracy {held:.4f} on the images kept aside", flush=True)
    layers, scales = named_layers(quantized)

    float_test = float_scores(net, test_images)
    int8_test = quantized.evaluate(resnet.preprocess(test_images))
    weights = sum(layers[name].weight.size + layers[name].bias.size for name in resnet.layer_names())
    facts = {
        "model": "ResNet-20, with a 1 x 1 convolution on the shortcut where a stage changes shape",
        "dataset": "CIFAR-10",
        "dataset_sha256": hashlib.sha256(resnet.cifar10_cache_path().read_bytes()).hexdigest(),
        "training": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": BATCH,
            "optimizer": "SGD with Nesterov momentum 0.9",
            "peak_learning_rate": PEAK_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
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
            "scales": scales,
        },
        "float_held_out_accuracy": accuracy(float_scores(net, held_images), held_labels),
        "int8_held_out_accuracy": tried[percentile],
        "float_test_accuracy": accuracy(float_test, test_labels),
        "int8_test_accuracy": accuracy(int8_test, test_labels),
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
    print(f"  adds: {[scales[f'block{k}.add'] for k in range(resnet.BLOCKS)]}")
    if write:
        resnet.save_layers(resnet.MODEL_PATH, layers)
        resnet.FACTS_PATH.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {resnet.MODEL_PATH} and {resnet.FACTS_PATH.name}")
    return facts


if __name__ == "__main__":
    result = main(download="--download" in sys.argv[1:], write="--write" in sys.argv[1:])
    sys.exit(0 if result is not None else 2)
