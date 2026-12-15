"""Trains ResNet-20 on CIFAR-10 with tinygrad, quantizes it to the int8 spec,
and writes the model `examples/resnet20_cifar10.py` proves.

    uv run python examples/train_resnet20_cifar10.py [--download] [--write]

1. Train the real-valued network, with batch normalization after every
   convolution, on CIFAR-10's training set less its last 5,000 images, which
   are kept aside. Random crops and flips, as is usual.
2. Fold each batch normalization into the convolution before it: the
   network that is quantized has convolutions with biases and nothing else.
3. Run it on 1,000 training images and note how large each tensor gets.
   Those magnitudes choose the scales. A residual add's two inputs come out
   at different scales, and the add gets the shifts that bring them
   together (`stark_tinygrad.ptq.add_shifts`).
4. Round the weights to int8 at power-of-two scales, as the quantization
   spec has them (`stark_tinygrad.ptq`).
5. Measure the int8 model on the 5,000 images kept aside and on the test
   set, with the integer arithmetic the proofs are about.

How large "gets" is in step 3 is a choice: the largest magnitude seen, or a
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
from stark_tinygrad import ptq  # noqa: E402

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
        self.stride = stride

    def __call__(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))

    def folded(self) -> tuple[np.ndarray, np.ndarray]:
        """The weight and bias of the one convolution that computes this,
        with the batch normalization's running statistics."""
        bn = self.bn
        scale = bn.weight.numpy().astype(np.float64) / np.sqrt(
            bn.running_var.numpy().astype(np.float64) + bn.eps
        )
        weight = self.conv.weight.numpy().astype(np.float64) * scale[:, None, None, None]
        bias = bn.bias.numpy().astype(np.float64) - bn.running_mean.numpy() * scale
        return weight, bias


class FloatResNet:
    """The real-valued network: the layers of `resnet20_cifar10.make_model`,
    with batch normalization."""

    def __init__(self) -> None:
        self.stem = ConvBn(3, resnet.WIDTHS[0], 3)
        self.blocks = []
        for c_in, c_out, stride in resnet.block_plan():
            block = {"first": ConvBn(c_in, c_out, 3, stride), "second": ConvBn(c_out, c_out, 3)}
            if stride != 1 or c_in != c_out:
                block["shortcut"] = ConvBn(c_in, c_out, 1, stride)
            self.blocks.append(block)
        self.fc = nn.Linear(resnet.WIDTHS[-1], len(resnet.CLASSES))

    def activations(self, x: Tensor) -> dict[str, Tensor]:
        """Every tensor the quantized model has, before any ReLU, by the
        name of the layer that makes it."""
        out = {"stem": self.stem(x)}
        h = out["stem"].relu()
        for k, block in enumerate(self.blocks):
            first = block["first"](h)
            second = block["second"](first.relu())
            if "shortcut" in block:
                h = block["shortcut"](h)
                out[f"block{k}.shortcut"] = h
            total = second + h
            out[f"block{k}.first"], out[f"block{k}.second"] = first, second
            out[f"block{k}.add"] = total
            h = total.relu()
        out["fc"] = self.fc(h.mean(axis=(2, 3)))
        return out

    def __call__(self, x: Tensor) -> Tensor:
        return self.activations(x)["fc"]

    def layer(self, name: str):
        if name in ("stem", "fc"):
            return getattr(self, name)
        block, part = name.split(".")
        return self.blocks[int(block.removeprefix("block"))][part]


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


def train(images: np.ndarray, labels: np.ndarray) -> FloatResNet:
    Tensor.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = FloatResNet()
    optimizer = nn.optim.SGD(
        nn.state.get_parameters(net),
        lr=PEAK_LEARNING_RATE,
        momentum=0.9,
        nesterov=True,
        weight_decay=WEIGHT_DECAY,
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
    total, done = EPOCHS * steps_an_epoch, 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(images))
        with Context(TRAINING=1):
            for k in range(steps_an_epoch):
                batch = order[k * BATCH : (k + 1) * BATCH]
                rate = Tensor([learning_rate(done, steps_an_epoch, total)], dtype="float32")
                loss = step(Tensor(real_input(augment(rng, images[batch]))), Tensor(labels[batch]), rate)
                done += 1
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1:>3}: loss {loss.item():.4f}", flush=True)
    return net


def float_scores(net: FloatResNet, images: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [net(Tensor(real_input(images[k : k + 1000]))).numpy() for k in range(0, len(images), 1000)]
    )


def magnitudes(net: FloatResNet, calibration: np.ndarray, percentile: float) -> dict[str, float]:
    """How large each tensor gets on the calibration images: the given
    percentile of its magnitudes, the largest of all for 100."""
    activations = net.activations(Tensor(real_input(calibration)))
    return {
        name: float(np.percentile(np.abs(tensor.numpy()), percentile))
        for name, tensor in activations.items()
    }


def quantize(net: FloatResNet, sizes: dict[str, float]) -> tuple[dict, dict]:
    """The int8 model, and the scales chosen for it, from how large each
    tensor gets."""
    layers, scales = {}, {"input": resnet.INPUT_SCALE}

    def conv(name: str, f_x: int) -> int:
        part = net.layer(name)
        q = ptq.quantize_layer(*part.folded(), f_x, sizes[name])
        kernel = q.weight.shape[2]
        layers[name] = st.ConvParams(q.weight, q.bias, q.shift, stride=part.stride, padding=kernel // 2)
        scales[name] = {"weight": q.f_w, "output": q.f_y, "shift": q.shift}
        return q.f_y

    f = conv("stem", resnet.INPUT_SCALE)
    for k, block in enumerate(net.blocks):
        f_second = conv(f"block{k}.second", conv(f"block{k}.first", f))
        # The shortcut is the block's input, or a convolution of it.
        f_shortcut = conv(f"block{k}.shortcut", f) if "shortcut" in block else f
        # The sum's own scale, and the shifts that bring the two inputs,
        # each at its own scale, to it.
        f = ptq.scale_for(sizes[f"block{k}.add"])
        input_shifts, shift = ptq.add_shifts(f_second, f_shortcut, f)
        layers[f"block{k}.add"] = st.AddParams(input_shifts, shift)
        scales[f"block{k}.add"] = {
            "inputs": [f_second, f_shortcut],
            "output": f,
            "input_shifts": list(input_shifts),
            "shift": shift,
        }
    # The average pooling leaves the scale as it is.
    q = ptq.quantize_layer(net.fc.weight.numpy(), net.fc.bias.numpy(), f, sizes["fc"])
    layers["fc"] = st.LinearParams(q.weight, q.bias, q.shift)
    scales["fc"] = {"weight": q.f_w, "output": q.f_y, "shift": q.shift}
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
    tried = {}
    for percentile in PERCENTILES:
        layers, scales = quantize(net, magnitudes(net, train_images[:CALIBRATION], percentile))
        held = accuracy(resnet.forward_batch(layers, held_input), held_labels)
        tried[percentile] = (held, layers, scales)
        print(f"  percentile {percentile}: int8 accuracy {held:.4f} on the images kept aside", flush=True)
    percentile = max(tried, key=lambda p: tried[p][0])
    held_accuracy, layers, scales = tried[percentile]

    float_test = float_scores(net, test_images)
    int8_test = resnet.forward_batch(layers, resnet.preprocess(test_images))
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
            "held_out_accuracy_by_percentile": {str(p): tried[p][0] for p in PERCENTILES},
            "scales": scales,
        },
        "float_held_out_accuracy": accuracy(float_scores(net, held_images), held_labels),
        "int8_held_out_accuracy": held_accuracy,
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
