"""The small transformers' conversion as it was first written by hand.

Until milestone 21 `st.quantize` did not take attention or normalization,
and `examples/train_transformer_cifar10.py` had conversion code of its own,
which made the models stored at milestones 19 and 20. The quantizer took its
place.

The code is kept here, unchanged but for how it is called, as the answer that
the general code is checked against. It shares the rules of `ptq` with the
quantizer, and nothing else. The real-valued network is written out again in
plain tinygrad, so that what is measured here does not come from
`stark_tinygrad.real` either.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor, nn

import stark_tinygrad as st
from stark_tinygrad import ptq
from stark_tinygrad.evaluate import Step

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import resnet20_cifar10 as resnet  # noqa: E402
import transformer_cifar10 as transformer  # noqa: E402

CHANNELS, HEADS, GRID = transformer.CHANNELS, transformer.HEADS, transformer.GRID
TOKENS, HEAD_CHANNELS = GRID**2, CHANNELS // HEADS


def batch_norms(net) -> list[nn.BatchNorm]:
    """Every batch normalization of a network."""
    norms = [net.bn1, net.bn2, net.norm]
    for block in net.blocks:
        norms += [block.norm1, block.norm2]
    return [norm for norm in norms if isinstance(norm, nn.BatchNorm)]


# --------------------------------------------------------------------------
# The network, and how large its tensors get
# --------------------------------------------------------------------------


def normalized(norm, x: Tensor) -> tuple[Tensor, Tensor | None]:
    """The result, and for a layer normalization what it is before its offset
    is added, which is what the int8 model holds."""
    if isinstance(norm, nn.BatchNorm):
        return norm(x), None
    centred = x - x.mean(axis=1, keepdim=True)
    variance = (centred * centred).mean(axis=1, keepdim=True)
    scaled = centred / (variance + norm.eps).sqrt() * norm.weight.reshape(-1, 1, 1)
    return scaled + norm.bias.reshape(-1, 1, 1), scaled


def tensors_of(net, x: Tensor) -> dict[str, Tensor]:
    """Every tensor that has a scale of its own in the int8 model, by name."""
    out = {}

    def see(name: str, value: Tensor | None) -> Tensor | None:
        if value is not None:
            out[name] = value
        return value

    # The script measured this after its ReLU. The quantizer measures every
    # layer before its activation, which docs/QUANTIZER.md settled.
    x = see("conv1", net.bn1(net.conv1(x))).relu()
    x = see("conv2", net.bn2(net.conv2(x)))
    for k, block in enumerate(net.blocks):
        at = f"block{k}"
        x = see(f"{at}.with_position", x + see(f"{at}.position", block.position(x)))
        h, held = normalized(block.norm1, x)
        see(f"{at}.norm1", held)
        q, k_, v = (
            see(f"{at}.{name}", getattr(block, name)(h)).reshape(-1, HEADS, HEAD_CHANNELS, TOKENS)
            for name in ("query", "key", "value")
        )
        scores = see(f"{at}.scores", q.transpose(2, 3) @ k_)
        probabilities = (scores / math.sqrt(HEAD_CHANNELS)).softmax(-1)
        average = (v @ probabilities.transpose(2, 3)).reshape(-1, CHANNELS, GRID, GRID)
        x = see(f"{at}.with_attention", x + see(f"{at}.out", block.out(average)))
        h, held = normalized(block.norm2, x)
        see(f"{at}.norm2", held)
        h = see(f"{at}.gelu", see(f"{at}.up", block.up(h)).gelu())
        x = see(f"{at}.with_mlp", x + see(f"{at}.down", block.down(h)))
    h, held = normalized(net.norm, x)
    see("norm", held)
    # Of a batch normalization all is folded past the mean, so the mean is
    # over what goes into it. Of a layer normalization the offset is.
    see("mean", (x if held is None else held).mean(axis=(2, 3)))
    see("fc", net.fc(h.mean(axis=(2, 3))))
    return out


def sizes_of(net, samples: np.ndarray, percentile: float) -> dict[str, float]:
    """How large each tensor gets on the samples."""
    return {
        name: float(np.percentile(np.abs(value.numpy()), percentile))
        for name, value in tensors_of(net, Tensor(samples)).items()
    }


# --------------------------------------------------------------------------
# The conversion
# --------------------------------------------------------------------------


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
    if isinstance(norm, nn.LayerNorm):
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
        if not isinstance(norm, nn.LayerNorm):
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
        """The mean over the tokens, at their scale: a convolution with a
        weight of 1 for each token.

        The script kept it at a finer scale where it was small enough, which
        the quantizer does not do. On the two trained networks that gives the
        same model at the percentile each chooses, and at the others moves
        accuracy by at most 0.03 points: see docs/NOTES.md, milestone 21."""
        bits = (TOKENS).bit_length() - 1
        params = st.ConvParams(
            np.ones((CHANNELS, 1, GRID, GRID), dtype=np.int8),
            np.zeros(CHANNELS, dtype=np.int32),
            bits,
            stride=GRID,
            groups=CHANNELS,
        )
        return self._append(name, st.ConvLayer(params), (x,), self.scales[x])

    def dense(self, name: str, weights, x: int) -> int:
        q = ptq.quantize_layer(*weights, self.scales[x], self.sizes[name])
        layer = st.DenseLayer(st.LinearParams(q.weight, q.bias, q.shift))
        return self._append(name, layer, (x,), q.f_y)


def relu(v: float) -> float:
    return max(v, 0.0)


def gelu(v: float) -> float:
    """tinygrad's: the approximation with a hyperbolic tangent."""
    return 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)))


def convert(net, sizes: dict[str, float]) -> Conversion:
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


def check_same(got, want, name: str) -> None:
    """Whether two int8 layers of one kind are the same, but for their
    activation tables."""
    if isinstance(want, st.AddLayer):
        assert got.params == want.params, name
    elif isinstance(want, st.LayerNormLayer):
        assert got.norm == want.norm, name
    elif isinstance(want, st.DotLayer):
        assert got.dot == want.dot, name
    elif isinstance(want, st.SoftmaxLayer):
        assert got.softmax == want.softmax, name
    else:
        a, b = (x.linear if isinstance(x, st.DenseLayer) else x.conv for x in (got, want))
        assert np.array_equal(a.weight, b.weight) and np.array_equal(a.bias, b.bias), name
        assert a.shift == b.shift, name
        if isinstance(want, st.ConvLayer):
            assert (a.stride, a.padding, a.groups) == (b.stride, b.padding, b.groups), name
