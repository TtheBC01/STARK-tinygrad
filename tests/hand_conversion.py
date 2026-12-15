"""The two trained models' conversions as they were first written by hand.

Until milestone 16 the LeNet-5 and the ResNet-20 each had conversion code of
its own: functions to fold the normalizations, to measure the
tensors, to choose the scales, and to evaluate the int8 network a batch at a
time. The quantizer and `st.evaluate_batch` took their place.

The code is kept here, taken out of its classes and renamed but otherwise
unchanged, as the answer that the general code is checked against. It shares the rules of `ptq` with the
quantizer, and nothing else. The batch evaluations share nothing with
`st.evaluate_batch`: they are numpy, and it is tinygrad.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import ptq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import lenet5_mnist as lenet  # noqa: E402
import resnet20_cifar10 as resnet  # noqa: E402


# --------------------------------------------------------------------------
# LeNet-5
# --------------------------------------------------------------------------


def lenet_real_input(pixels: np.ndarray) -> np.ndarray:
    return ptq.dequantize(lenet.preprocess(pixels), lenet.INPUT_SCALE).astype(np.float32)


def lenet_activations(net, x: Tensor) -> list[Tensor]:
    """Each layer's output before its ReLU, in the order of
    `lenet5_mnist.LAYERS`."""
    a1 = net.conv1(x)
    a2 = net.conv2(a1.relu().max_pool2d())
    a3 = net.fc1(a2.relu().max_pool2d().flatten(1))
    a4 = net.fc2(a3.relu())
    return [a1, a2, a3, a4, net.fc3(a4.relu())]


def lenet_quantize(net, calibration: np.ndarray) -> tuple[dict, dict]:
    """The int8 model, and the scales chosen for it."""
    outputs = [a.numpy() for a in lenet_activations(net, Tensor(lenet_real_input(calibration)))]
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


def lenet_forward_batch(layers: dict, x: np.ndarray) -> np.ndarray:
    """The model's ten scores for a batch of inputs, in numpy integers.

    This is for measuring accuracy over thousands of images, where running
    the model one image at a time would take minutes. It is a separate
    implementation of the same integer arithmetic, a batch at a time, and a
    test holds it against the model itself, image by image.

    ``x`` is int8 of shape (n, 1, 28, 28); the result is int8 of shape
    (n, 10).
    """
    if x.dtype != np.int8 or x.shape[1:] != lenet.INPUT_SHAPE:
        raise ValueError("a batch is int8 of shape (n, 1, 28, 28)")

    def rescale(acc, shift):
        # On signed integers >> is an arithmetic shift, which floors.
        return np.clip((acc + (1 << (shift - 1))) >> shift, -128, 127)

    def conv(h, params):
        pad = params.padding[0]
        h = np.pad(h, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(h, params.kernel, axis=(2, 3))
        # Every window against every output channel's kernel: sum over the
        # windows' channel and their two kernel axes.
        acc = np.tensordot(windows, params.weight.astype(np.int64), axes=([1, 4, 5], [1, 2, 3]))
        acc = acc.transpose(0, 3, 1, 2) + params.bias.astype(np.int64)[None, :, None, None]
        return rescale(acc, params.shift)

    def pool(h):
        n, c, height, width = h.shape
        return h.reshape(n, c, height // 2, 2, width // 2, 2).max(axis=(3, 5))

    def dense(h, params):
        acc = h @ params.weight.astype(np.int64).T + params.bias.astype(np.int64)
        return rescale(acc, params.shift)

    out = []
    for start in range(0, len(x), 1000):
        h = x[start : start + 1000].astype(np.int64)
        h = pool(np.maximum(conv(h, layers["conv1"]), 0))
        h = pool(np.maximum(conv(h, layers["conv2"]), 0))
        h = np.maximum(dense(h.reshape(len(h), -1), layers["fc1"]), 0)
        h = np.maximum(dense(h, layers["fc2"]), 0)
        out.append(dense(h, layers["fc3"]))
    return np.concatenate(out).astype(np.int8)


# --------------------------------------------------------------------------
# ResNet-20
# --------------------------------------------------------------------------


def resnet_real_input(pixels: np.ndarray) -> np.ndarray:
    return ptq.dequantize(resnet.preprocess(pixels), resnet.INPUT_SCALE).astype(np.float32)


def conv_bn(part, x: Tensor) -> Tensor:
    return part.bn(part.conv(x))


def resnet_activations(net, x: Tensor) -> dict[str, Tensor]:
    """Every tensor the quantized model has, before any ReLU, by the
    name of the layer that makes it."""
    out = {"stem": conv_bn(net.stem, x)}
    h = out["stem"].relu()
    for k, block in enumerate(net.blocks):
        first = conv_bn(block["first"], h)
        second = conv_bn(block["second"], first.relu())
        if "shortcut" in block:
            h = conv_bn(block["shortcut"], h)
            out[f"block{k}.shortcut"] = h
        total = second + h
        out[f"block{k}.first"], out[f"block{k}.second"] = first, second
        out[f"block{k}.add"] = total
        h = total.relu()
    out["fc"] = net.fc(h.mean(axis=(2, 3)))
    return out


def resnet_layer(net, name: str):
    if name in ("stem", "fc"):
        return getattr(net, name)
    block, part = name.split(".")
    return net.blocks[int(block.removeprefix("block"))][part]


def folded(part) -> tuple[np.ndarray, np.ndarray]:
    """The weight and bias of the one convolution that computes this,
    with the batch normalization's running statistics."""
    bn = part.bn
    scale = bn.weight.numpy().astype(np.float64) / np.sqrt(
        bn.running_var.numpy().astype(np.float64) + bn.eps
    )
    weight = part.conv.weight.numpy().astype(np.float64) * scale[:, None, None, None]
    bias = bn.bias.numpy().astype(np.float64) - bn.running_mean.numpy() * scale
    return weight, bias


def resnet_magnitudes(net, calibration: np.ndarray, percentile: float) -> dict[str, float]:
    """How large each tensor gets on the calibration images: the given
    percentile of its magnitudes, the largest of all for 100."""
    activations = resnet_activations(net, Tensor(resnet_real_input(calibration)))
    return {
        name: float(np.percentile(np.abs(tensor.numpy()), percentile))
        for name, tensor in activations.items()
    }


def resnet_quantize(net, sizes: dict[str, float]) -> tuple[dict, dict]:
    """The int8 model, and the scales chosen for it, from how large each
    tensor gets."""
    layers, scales = {}, {"input": resnet.INPUT_SCALE}

    def conv(name: str, f_x: int) -> int:
        part = resnet_layer(net, name)
        q = ptq.quantize_layer(*folded(part), f_x, sizes[name])
        kernel = q.weight.shape[2]
        layers[name] = st.ConvParams(q.weight, q.bias, q.shift, stride=part.conv.stride, padding=kernel // 2)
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


def resnet_forward_batch(layers: dict, x: np.ndarray) -> np.ndarray:
    """The model's ten scores for a batch of inputs.

    This is for measuring accuracy over thousands of images, where running
    the model one image at a time would take hours. It is a separate
    implementation of the same integer arithmetic, a batch at a time, and a
    test holds it against the spec's reference, image by image.

    Everything is computed in float64, where numpy can use a fast matrix
    multiply, on several threads. That is exact: every value here is an
    integer far below 2**53, so no product, sum, halving or floor is
    rounded.

    ``x`` is int8 of shape (n, 3, 32, 32); the result is int8 of shape
    (n, 10).
    """
    if x.dtype != np.int8 or x.shape[1:] != resnet.INPUT_SHAPE:
        raise ValueError("a batch is int8 of shape (n, 3, 32, 32)")

    def rescale(acc, shift):
        # Dividing by a power of two and flooring are exact in float64.
        return np.clip(np.floor((acc + float(1 << (shift - 1))) * 2.0**-shift), -128.0, 127.0)

    weights = {
        name: (layers[name].weight.astype(np.float64), layers[name].bias.astype(np.float64))
        for name in resnet.layer_names()
    }

    def conv(h, name):
        params, (weight, bias) = layers[name], weights[name]
        (pad, _), (stride, _) = params.padding, params.stride
        h = np.pad(h, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(h, params.kernel, axis=(2, 3))
        windows = windows[:, :, ::stride, ::stride]
        # Every window against every output channel's kernel.
        acc = np.tensordot(windows, weight, axes=([1, 4, 5], [1, 2, 3])).transpose(0, 3, 1, 2)
        return rescale(acc + bias[None, :, None, None], params.shift)

    def add(a, b, params):
        s_a, s_b = params.input_shifts
        total = a * float(1 << s_a) + b * float(1 << s_b)
        return rescale(total, params.shift) if params.scaled else np.clip(total, -128.0, 127.0)

    def scores(chunk):
        h = np.maximum(conv(chunk.astype(np.float64), "stem"), 0.0)
        for k in range(resnet.BLOCKS):
            r = np.maximum(conv(h, f"block{k}.first"), 0.0)
            r = conv(r, f"block{k}.second")
            if f"block{k}.shortcut" in layers:
                h = conv(h, f"block{k}.shortcut")
            h = np.maximum(add(r, h, layers[f"block{k}.add"]), 0.0)
        # The average over 64 elements, exactly: a shift of 6.
        h = rescale(h.sum(axis=(2, 3)), 6)
        weight, bias = weights["fc"]
        return rescale(h @ weight.T + bias, layers["fc"].shift).astype(np.int8)

    from concurrent.futures import ThreadPoolExecutor

    chunks = [x[start : start + 100] for start in range(0, len(x), 100)]
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(scores, chunks)))
