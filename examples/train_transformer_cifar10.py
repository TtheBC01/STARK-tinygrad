"""Trains a small transformer on CIFAR-10 with tinygrad, quantizes it to the
int8 spec, and writes the model `examples/transformer_cifar10.py` proves.

    uv run python examples/train_transformer_cifar10.py [--layer-norm] [--download] [--write]

With `--layer-norm` the network has layer normalization, and without it batch
normalization. All else is the same.

1. Train the real-valued network on CIFAR-10's
   training set less its last 5,000 images, which are kept aside. Random
   crops, flips and blanked squares.
2. Quantize it. `st.quantize` does not take attention yet, so the conversion
   is here, with the package's own rules for scales and rounding
   (`stark_tinygrad.ptq`): fold each batch normalization into the layers
   beside it, run the network on 1,000 training images, let how large
   each tensor gets choose the scales, and round the weights.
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
from stark_tinygrad import ptq  # noqa: E402
from stark_tinygrad.evaluate import Step, model_from_steps  # noqa: E402

CHANNELS, HEADS, HIDDEN = transformer.CHANNELS, transformer.HEADS, transformer.HIDDEN
GRID, TOKENS = transformer.GRID, transformer.GRID**2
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


class LayerNorm:
    """Over the channels of each place of a (n, channels, h, w) batch."""

    def __init__(self, channels: int) -> None:
        self.weight, self.bias = Tensor.ones(channels).contiguous(), Tensor.zeros(channels).contiguous()

    def __call__(self, x: Tensor, see=lambda value: value) -> Tensor:
        """``see`` is handed the result before the offset is added, which is
        what the int8 model holds."""
        centred = x - x.mean(axis=1, keepdim=True)
        variance = (centred * centred).mean(axis=1, keepdim=True)
        scaled = centred / (variance + NORM_EPSILON).sqrt() * self.weight.reshape(-1, 1, 1)
        return see(scaled) + self.bias.reshape(-1, 1, 1)


def make_norm(kind: str, channels: int):
    return {BATCH_NORM: nn.BatchNorm, LAYER_NORM: LayerNorm}[kind](channels)


def normalize(norm, x: Tensor, see, name: str) -> Tensor:
    """A batch normalization has no tensor of its own in the int8 model."""
    if isinstance(norm, LayerNorm):
        return norm(x, lambda value: see(name, value))
    return norm(x)


class Block:
    def __init__(self, normalization: str) -> None:
        def linear(c_in, c_out):
            return nn.Conv2d(c_in, c_out, 1)

        self.position = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1, groups=CHANNELS)
        self.norm1, self.norm2 = (make_norm(normalization, CHANNELS) for _ in range(2))
        self.query, self.key, self.value = (linear(CHANNELS, CHANNELS) for _ in range(3))
        self.out = linear(CHANNELS, CHANNELS)
        self.up, self.down = linear(CHANNELS, HIDDEN), linear(HIDDEN, CHANNELS)

    def __call__(self, x: Tensor, drop: float, see) -> Tensor:
        x = see("with_position", x + see("position", self.position(x)))
        h = normalize(self.norm1, x, see, "norm1")
        q, k, v = (
            see(name, layer(h)).reshape(-1, HEADS, HEAD_CHANNELS, TOKENS)
            for name, layer in (("query", self.query), ("key", self.key), ("value", self.value))
        )
        scores = see("scores", q.transpose(2, 3) @ k)
        probabilities = (scores / math.sqrt(HEAD_CHANNELS)).softmax(-1)
        average = (v @ probabilities.transpose(2, 3)).reshape(-1, CHANNELS, GRID, GRID)
        x = see("with_attention", x + drop_path(see("out", self.out(average)), drop))
        h = normalize(self.norm2, x, see, "norm2")
        h = see("gelu", see("up", self.up(h)).gelu())
        return see("with_mlp", x + drop_path(see("down", self.down(h)), drop))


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

    def __call__(self, x: Tensor, see=lambda name, value: value) -> Tensor:
        """``see`` is handed every tensor that has a scale of its own in the
        int8 model, by name, and returns it."""
        x = see("conv1", self.bn1(self.conv1(x)).relu())
        x = see("conv2", self.bn2(self.conv2(x)))
        for k, block in enumerate(self.blocks):
            drop = DROP_PATH * k / max(len(self.blocks) - 1, 1)
            x = block(x, drop, lambda name, value, k=k: see(f"block{k}.{name}", value))
        if isinstance(self.norm, LayerNorm):
            # The offset is folded into the dense layer.
            h = self.norm(x, lambda value: see("norm", value))
            see("mean", (h - self.norm.bias.reshape(-1, 1, 1)).mean(axis=(2, 3)))
        else:
            # All of it is, so the mean is over what goes into it.
            h = self.norm(x)
            see("mean", x.mean(axis=(2, 3)))
        return see("fc", self.fc(h.mean(axis=(2, 3))))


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
# Quantizing
# --------------------------------------------------------------------------


def sizes_of(net: FloatTransformer, images: np.ndarray) -> dict[float, dict[str, float]]:
    """For each percentile, how large each tensor gets on the images."""
    seen: dict[str, list[np.ndarray]] = {}

    def see(name: str, value: Tensor) -> Tensor:
        seen.setdefault(name, []).append(np.abs(value.numpy()).reshape(-1))
        return value

    for start in range(0, len(images), 100):
        net(Tensor(resnet_trainer.real_input(images[start : start + 100])), see)
    largest = {name: np.percentile(np.concatenate(v), PERCENTILES) for name, v in seen.items()}
    return {p: {name: float(v[k]) for name, v in largest.items()} for k, p in enumerate(PERCENTILES)}


def gain_and_offset(bn: nn.BatchNorm) -> tuple[np.ndarray, np.ndarray]:
    """A trained batch normalization as ``gain * x + offset``, a pair for
    each channel."""
    mean, variance, scale, shift = (
        t.numpy().astype(np.float64) for t in (bn.running_mean, bn.running_var, bn.weight, bn.bias)
    )
    gain = scale / np.sqrt(variance + bn.eps)
    return gain, shift - mean * gain


def weights_of(layer) -> tuple[np.ndarray, np.ndarray]:
    weight = layer.weight.numpy().astype(np.float64)
    bias = np.zeros(len(weight)) if layer.bias is None else layer.bias.numpy().astype(np.float64)
    return weight, bias


def normalized_after(layer, bn: nn.BatchNorm) -> tuple[np.ndarray, np.ndarray]:
    """A convolution and the normalization after it, as one convolution."""
    (weight, bias), (gain, offset) = weights_of(layer), gain_and_offset(bn)
    return weight * gain[:, None, None, None], bias * gain + offset


def normalized_before(layer, norm) -> tuple[np.ndarray, np.ndarray]:
    """A normalization and the linear layer that reads it, as one layer. Of a
    layer normalization only the offset can go in."""
    weight, bias = weights_of(layer)
    if isinstance(norm, LayerNorm):
        gain, offset = np.ones(weight.shape[1]), norm.bias.numpy().astype(np.float64)
    else:
        gain, offset = gain_and_offset(norm)
    matrix = weight.reshape(len(weight), -1)
    return (matrix * gain).reshape(weight.shape), bias + matrix @ offset


class Conversion:
    """The int8 model, built a layer at a time. A tensor is its number: 0 is
    the input and ``k + 1`` the output of layer ``k``."""

    def __init__(self, sizes: dict[str, float]) -> None:
        self.sizes = sizes
        self.steps: list[Step] = []
        self.names: list[str] = []
        #: The scale of every tensor, by its number.
        self.scales = [resnet.INPUT_SCALE]

    def _append(self, name: str, layer, inputs: tuple[int, ...], scale: int) -> int:
        self.steps.append((layer, inputs))
        self.names.append(name)
        self.scales.append(int(scale))
        return len(self.steps)

    def scale(self, name: str) -> int:
        return ptq.scale_for(self.sizes[name])

    def conv(self, name: str, weights, x: int, *, activation=None, **options) -> int:
        """``activation`` is a function of one real number and the name its
        output's size was measured under."""
        q = ptq.quantize_layer(*weights, self.scales[x], self.sizes[name])
        params = st.ConvParams(q.weight, q.bias, q.shift, **options)
        if activation is None:
            return self._append(name, st.ConvLayer(params), (x,), q.f_y)
        fn, after = activation
        scale = self.scale(after)
        table = st.table_from_function(fn, q.f_y, scale)
        return self._append(name, st.ConvLayer(params, table), (x,), scale)

    def norm(self, name: str, norm, x: int) -> int:
        """Nothing for a batch normalization, which is folded away."""
        if not isinstance(norm, LayerNorm):
            return x
        scale = self.scale(name)
        params = ptq.quantize_layer_norm(norm.weight.numpy(), scale)
        return self._append(name, st.LayerNormLayer(params), (x,), scale)

    def add(self, name: str, a: int, b: int) -> int:
        scale = self.scale(name)
        shifts, shift = ptq.add_shifts(self.scales[a], self.scales[b], scale)
        return self._append(name, st.AddLayer(input_shifts=shifts, shift=shift), (a, b), scale)

    def attention(self, name: str, q: int, k: int, v: int) -> int:
        """The scores, and the average of the values by their softmax."""
        products = self.scales[q] + self.scales[k]
        # A rescale shifts by at least one bit.
        scale = min(self.scale(f"{name}.scores"), products - 1)
        dot = st.DotParams(CHANNELS, products - scale, HEADS)
        scores = self._append(f"{name}.scores", st.DotLayer(dot), (q, k), scale)
        weights = st.softmax_weights(scale, math.sqrt(HEAD_CHANNELS))
        softmax = st.SoftmaxLayer(st.SoftmaxParams(weights, (GRID, GRID)))
        # An average of the values has the values' scale.
        return self._append(f"{name}.average", softmax, (scores, v), self.scales[v])

    def mean(self, name: str, x: int) -> int:
        """The mean over the tokens. It is smaller than they are, so it is
        kept at a finer scale: a convolution with a weight of 1 for each
        token, and a shift that much less than the mean's."""
        bits = (TOKENS).bit_length() - 1
        finer = min(max(self.scale(name) - self.scales[x], 0), bits - 1)
        params = st.ConvParams(
            np.ones((CHANNELS, 1, GRID, GRID), dtype=np.int8),
            np.zeros(CHANNELS, dtype=np.int32),
            bits - finer,
            groups=CHANNELS,
        )
        return self._append(name, st.ConvLayer(params), (x,), self.scales[x] + finer)

    def dense(self, name: str, weights, x: int) -> int:
        q = ptq.quantize_layer(*weights, self.scales[x], self.sizes[name])
        layer = st.DenseLayer(st.LinearParams(q.weight, q.bias, q.shift))
        return self._append(name, layer, (x,), q.f_y)


def relu(v: float) -> float:
    return max(v, 0.0)


def gelu(v: float) -> float:
    """tinygrad's: the approximation with a hyperbolic tangent."""
    return 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)))


def convert(net: FloatTransformer, sizes: dict[str, float]) -> Conversion:
    c = Conversion(sizes)
    strided = dict(stride=2, padding=1)
    x = c.conv("conv1", normalized_after(net.conv1, net.bn1), 0, activation=(relu, "conv1"), **strided)
    x = c.conv("conv2", normalized_after(net.conv2, net.bn2), x, **strided)
    for k, block in enumerate(net.blocks):
        at = f"block{k}"
        p = c.conv(f"{at}.position", weights_of(block.position), x, padding=1, groups=CHANNELS)
        x = c.add(f"{at}.with_position", x, p)
        h = c.norm(f"{at}.norm1", block.norm1, x)
        q, k_, v = (
            c.conv(f"{at}.{name}", normalized_before(layer, block.norm1), h)
            for name, layer in (("query", block.query), ("key", block.key), ("value", block.value))
        )
        o = c.conv(f"{at}.out", weights_of(block.out), c.attention(at, q, k_, v))
        x = c.add(f"{at}.with_attention", x, o)
        up = normalized_before(block.up, block.norm2)
        h = c.norm(f"{at}.norm2", block.norm2, x)
        h = c.conv(f"{at}.up", up, h, activation=(gelu, f"{at}.gelu"))
        x = c.add(f"{at}.with_mlp", x, c.conv(f"{at}.down", weights_of(block.down), h))
    c.dense("fc", normalized_before(net.fc, net.norm), c.mean("mean", c.norm("norm", net.norm, x)))
    return c


# --------------------------------------------------------------------------
# The whole of it
# --------------------------------------------------------------------------


def float_scores(net: FloatTransformer, images: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            net(Tensor(resnet_trainer.real_input(images[k : k + 500]))).numpy()
            for k in range(0, len(images), 500)
        ]
    )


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
    tried, converted = {}, {}
    for p, sizes in sizes_of(net, train_images[:CALIBRATION]).items():
        c = convert(net, sizes)
        description = st.export(model_from_steps(c.steps), resnet.INPUT_SHAPE)
        scores = st.evaluate_batch(description, resnet.preprocess(held_images))
        tried[p], converted[p] = accuracy(scores, held_labels), (c, description)
        print(f"  percentile {p}: int8 accuracy {tried[p]:.4f} on the images kept aside", flush=True)
    percentile = max(tried, key=tried.get)
    c, description = converted[percentile]

    float_test = float_scores(net, test_images)
    int8_test = st.evaluate_batch(description, resnet.preprocess(test_images))
    weights = sum(t.size for t in weight_arrays(description))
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
            "scales": {"input": c.scales[0], **dict(zip(c.names, c.scales[1:], strict=True))},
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
    for key in (
        "float_held_out_accuracy",
        "int8_held_out_accuracy",
        "float_test_accuracy",
        "int8_test_accuracy",
    ):
        print(f"  {key}: {facts[key]:.4f}")
    if write:
        model_path, facts_path = {
            BATCH_NORM: (transformer.MODEL_PATH, transformer.FACTS_PATH),
            LAYER_NORM: (transformer.LAYER_NORM_MODEL_PATH, transformer.LAYER_NORM_FACTS_PATH),
        }[normalization]
        description.write_layers(model_path)
        facts_path.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {model_path} and {facts_path.name}")
    return facts


def weight_arrays(description: st.ModelDescription) -> list[np.ndarray]:
    """The weights, biases and gains of the model's layers, less the ones of
    its mean over the tokens, which are constants."""
    layers = [op.params for op in description.ops if op.kind in ("conv2d", "linear")]
    trained = [p for p in layers if not (p.weight == 1).all()]
    gains = [op.params.gain for op in description.ops if op.kind == "layer_norm"]
    return [array for p in trained for array in (p.weight, p.bias)] + gains


if __name__ == "__main__":
    result = main(
        normalization=LAYER_NORM if "--layer-norm" in sys.argv[1:] else BATCH_NORM,
        download="--download" in sys.argv[1:],
        write="--write" in sys.argv[1:],
    )
    sys.exit(0 if result is not None else 2)
