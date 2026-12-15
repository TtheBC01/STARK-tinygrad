"""The layer functions in real numbers, for a model that is to be quantized.

A model is written once, as a function of a batch, with these functions and
tinygrad's own ``nn`` layers:

    from stark_tinygrad import real

    def model(x):                                   # (n, 3, 32, 32)
        h = real.relu(real.batch_norm(real.conv2d(x, net.conv), net.bn))
        h = real.avg_pool2d(h, 32)
        return real.linear(real.flatten(h), net.fc)

Called normally, the functions just compute, with tinygrad, so the model can
be trained like any other. `st.quantize` calls it once under a
:class:`RealRecorder`, which also notes each layer and what it read. Nothing
looks inside tinygrad.

They accept what the int8 functions can follow and refuse the rest, when the
model is first called and not only when it is quantized: a network that
cannot be proved is better found out before it is trained.

Nothing here is part of what a proof certifies.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from tinygrad import Tensor, dtypes, nn

from .quant import MaxPoolParams, QuantError, _pair

LINEAR, CONV2D, ADD, MAX_POOL2D, AVG_POOL2D = "linear", "conv2d", "add", "max_pool2d", "avg_pool2d"


@dataclass
class RealOp:
    """One layer as it was recorded, with any batch normalization folded in."""

    kind: str
    #: The tensors the layer read: 0 is the model's input and ``k + 1`` is
    #: the output of layer ``k``.
    inputs: tuple[int, ...]
    #: A dense layer's (n_out, n_in) or a convolution's
    #: (c_out, c_in / groups, kh, kw), in float64. None for the others.
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None
    #: A convolution's and a pooling's geometry.
    kernel: tuple[int, int] | None = None
    stride: tuple[int, int] = (1, 1)
    padding: tuple[int, int] = (0, 0)
    groups: int = 1
    #: The channels of an average pooling's input.
    channels: int = 0
    #: The activation that followed, or None.
    activation: Callable[[Tensor], Tensor] | None = None
    normalized: bool = False


def _relu(x: Tensor) -> Tensor:
    return x.relu()


class RealRecorder:
    """Records the layers a real-valued model applies to one batch."""

    def __init__(self, x: Tensor) -> None:
        self.ops: list[RealOp] = []
        # Which tensor a Tensor object is, by identity, as in
        # `trace.Recorder`. The objects are kept alive so that an identity
        # cannot be reused.
        self._known: dict[int, int] = {id(x): 0}
        self._alive: list[Tensor] = [x]
        self._read: set[int] = set()
        #: The object a layer itself produced, which is the only one an
        #: activation or a normalization of it may read.
        self._direct: dict[int, int] = {}

    def index(self, x: Tensor, what: str) -> int:
        index = self._known.get(id(x))
        if index is None:
            raise QuantError(
                f"{what} must read the model's input or a tensor produced by a "
                "stark_tinygrad.real layer, unchanged. A tensor that went through any other "
                "operation is not one the int8 model could follow."
            )
        return index

    def append(self, op: RealOp, out: Tensor) -> None:
        self.ops.append(op)
        self._read.update(op.inputs)
        self._register(out, len(self.ops))
        self._direct[id(out)] = len(self.ops)

    def alias(self, x: Tensor, out: Tensor, what: str) -> None:
        self._register(out, self.index(x, what))

    def follow(self, x: Tensor, what: str) -> RealOp:
        """The layer ``x`` came straight from, for something that is folded
        into that layer. Nothing else may have read ``x``."""
        index = self.index(x, what)
        if self._direct.get(id(x)) != index or index in self._read:
            raise QuantError(
                f"{what} must directly follow the layer whose output it reads, before "
                "anything else reads that output"
            )
        return self.ops[index - 1]

    def replace(self, x: Tensor, out: Tensor) -> None:
        """From here on the layer's output is ``out``, and ``x`` is not a
        tensor of the model."""
        index = self._known[id(x)]
        for key in [k for k, t in self._known.items() if t == index]:
            del self._known[key]
        del self._direct[id(x)]
        self._register(out, index)
        self._direct[id(out)] = index

    def finish(self, result: Tensor) -> None:
        if not self.ops:
            raise QuantError("the model applied no stark_tinygrad.real layer")
        last = len(self.ops)
        if not isinstance(result, Tensor) or self._known.get(id(result)) != last:
            raise QuantError("the model must return the tensor its last layer produced, unchanged")
        unread = [t for t in range(last) if t not in self._read]
        if unread:
            raise QuantError(
                f"the model computes {len(unread)} tensor(s) that nothing reads; every layer's "
                "output must be used, or be the model's output"
            )

    def _register(self, x: Tensor, index: int) -> None:
        self._known[id(x)] = index
        self._alive.append(x)


_active: contextvars.ContextVar[RealRecorder | None] = contextvars.ContextVar(
    "stark_tinygrad_real_recorder", default=None
)


def record_real(model: Callable[[Tensor], Tensor], x: Tensor) -> tuple[list[RealOp], Tensor]:
    """Runs ``model`` on the batch ``x`` and returns its layers and its
    output."""
    if _active.get() is not None:
        raise QuantError("a model is already being recorded")
    recorder = RealRecorder(x)
    token = _active.set(recorder)
    try:
        result = model(x)
    finally:
        _active.reset(token)
    recorder.finish(result)
    return recorder.ops, result


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _batch(x: Tensor, dims: int, what: str) -> Tensor:
    if not isinstance(x, Tensor) or not dtypes.is_float(x.dtype):
        raise QuantError(f"{what} reads a Tensor of real numbers")
    if len(x.shape) != dims:
        shape = "(n, channels, height, width)" if dims == 4 else "(n, features)"
        raise QuantError(f"{what} reads a batch of shape {shape}, got {tuple(x.shape)}")
    return x


def _layer(layer, kind: type, name: str, what: str) -> None:
    # A subclass that computes something else, as nn.ConvTranspose2d does, is
    # not the layer the int8 model would have in its place.
    if not isinstance(layer, kind) or type(layer).__call__ is not kind.__call__:
        raise QuantError(f"{what} takes an {name}, got {type(layer).__name__}")


def _conv_padding(padding) -> tuple[int, int]:
    """The (height, width) padding of an ``nn.Conv2d``. tinygrad also takes
    one number for each side, (left, right, top, bottom); the int8 functions
    pad both sides alike."""
    if not isinstance(padding, (tuple, list)) or len(padding) == 2:
        return _pair(padding, "a convolution's padding", 0)
    if len(padding) == 4:
        left, right, top, bottom = padding
        if left == right and top == bottom:
            return _pair((top, left), "a convolution's padding", 0)
        raise QuantError(
            f"a convolution must pad both sides alike, got {tuple(padding)} for "
            "(left, right, top, bottom)"
        )
    raise QuantError(f"padding must be one, two or four integers, got {padding!r}")


def _numpy(t: Tensor) -> np.ndarray:
    return t.numpy().astype(np.float64)


# --------------------------------------------------------------------------
# The functions
# --------------------------------------------------------------------------


def conv2d(x: Tensor, layer: nn.Conv2d) -> Tensor:
    """A convolution of a (n, channels, height, width) batch by an
    ``nn.Conv2d``, with or without a bias. No dilation."""
    what = "a convolution"
    _layer(layer, nn.Conv2d, "nn.Conv2d", what)
    _batch(x, 4, what)
    if len(layer.weight.shape) != 4:
        raise QuantError("a convolution's kernel has two dimensions")
    if _pair(layer.dilation, "a convolution's dilation", 1) != (1, 1):
        raise QuantError("a convolution with dilation has no int8 counterpart")
    padding, stride = _conv_padding(layer.padding), _pair(layer.stride, "a convolution's stride", 1)
    out = layer(x)
    recorder = _active.get()
    if recorder is not None:
        weight = _numpy(layer.weight)
        bias = np.zeros(weight.shape[0]) if layer.bias is None else _numpy(layer.bias)
        op = RealOp(
            kind=CONV2D,
            inputs=(recorder.index(x, what),),
            weight=weight,
            bias=bias,
            kernel=weight.shape[2:],
            stride=stride,
            padding=padding,
            groups=int(layer.groups),
        )
        recorder.append(op, out)
    return out


def linear(x: Tensor, layer: nn.Linear) -> Tensor:
    """A dense layer, an ``nn.Linear``, on a (n, features) batch."""
    what = "a linear layer"
    _layer(layer, nn.Linear, "nn.Linear", what)
    _batch(x, 2, what)
    out = layer(x)
    recorder = _active.get()
    if recorder is not None:
        weight = _numpy(layer.weight)
        bias = np.zeros(weight.shape[0]) if layer.bias is None else _numpy(layer.bias)
        index = recorder.index(x, what)
        recorder.append(RealOp(kind=LINEAR, inputs=(index,), weight=weight, bias=bias), out)
    return out


def batch_norm(x: Tensor, layer: nn.BatchNorm) -> Tensor:
    """Batch normalization, directly after a convolution or a dense layer.

    In training this is tinygrad's. In the quantized model it is gone: with
    the statistics it has gathered it scales and shifts each channel, and is
    folded into the weights and bias of the layer before it.
    """
    what = "a batch normalization"
    _layer(layer, nn.BatchNorm, "nn.BatchNorm", what)
    if not layer.track_running_stats:
        raise QuantError("a batch normalization must keep running statistics to be quantized")
    recorder = _active.get()
    op = None if recorder is None else recorder.follow(x, what)
    if op is not None and (op.weight is None or op.normalized or op.activation is not None):
        raise QuantError(
            "a batch normalization must directly follow a convolution or a linear layer"
        )
    out = layer(x)
    if op is not None:
        variance = _numpy(layer.running_var) + layer.eps
        scale = (1.0 if layer.weight is None else _numpy(layer.weight)) / np.sqrt(variance)
        shift = 0.0 if layer.bias is None else _numpy(layer.bias)
        op.weight = op.weight * scale.reshape(-1, *[1] * (op.weight.ndim - 1))
        op.bias = op.bias * scale + shift - _numpy(layer.running_mean) * scale
        op.normalized = True
        recorder.replace(x, out)
    return out


def activation(x: Tensor, fn: Callable[[Tensor], Tensor]) -> Tensor:
    """Any function of one value, directly after a layer: ``Tensor.relu6``,
    ``Tensor.sigmoid``, or your own. In the quantized model it is a table of
    256 entries, so it must treat every element alike and on its own."""
    what = "an activation"
    recorder = _active.get()
    op = None if recorder is None else recorder.follow(x, what)
    if op is not None and op.activation is not None:
        raise QuantError("a layer has one activation; combine the two into one function")
    out = fn(x)
    if not isinstance(out, Tensor) or out.shape != x.shape:
        raise QuantError("an activation must return a tensor of the shape it was given")
    if op is not None:
        op.activation = fn
        recorder.replace(x, out)
    return out


def relu(x: Tensor) -> Tensor:
    """ReLU, directly after a layer. It keeps the tensor's scale."""
    return activation(x, _relu)


def add(a: Tensor, b: Tensor) -> Tensor:
    """An elementwise add of two tensors of one shape: a residual
    connection."""
    what = "an add"
    if not isinstance(a, Tensor) or not isinstance(b, Tensor) or a.shape != b.shape:
        raise QuantError("an add reads two tensors of the same shape")
    out = a + b
    recorder = _active.get()
    if recorder is not None:
        inputs = (recorder.index(a, what), recorder.index(b, what))
        recorder.append(RealOp(kind=ADD, inputs=inputs), out)
    return out


def max_pool2d(
    x: Tensor,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Max pooling, as `st.max_pool2d`: the stride defaults to the kernel."""
    what = "a max pooling"
    _batch(x, 4, what)
    pool = MaxPoolParams(kernel, stride, padding)
    out = x.max_pool2d(pool.kernel, pool.stride, padding=pool.padding)
    recorder = _active.get()
    if recorder is not None:
        op = RealOp(
            kind=MAX_POOL2D,
            inputs=(recorder.index(x, what),),
            kernel=pool.kernel,
            stride=pool.stride,
            padding=pool.padding,
        )
        recorder.append(op, out)
    return out


def avg_pool2d(
    x: Tensor,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Average pooling, as `st.avg_pool2d`: the stride defaults to the
    kernel, and padding counts in the average as zeros."""
    what = "an average pooling"
    _batch(x, 4, what)
    kernel = _pair(kernel, "a pooling's kernel", 1)
    stride = kernel if stride is None else _pair(stride, "a pooling's stride", 1)
    padding = _pair(padding, "a pooling's padding", 0)
    out = x.avg_pool2d(kernel, stride, padding=padding)
    recorder = _active.get()
    if recorder is not None:
        op = RealOp(
            kind=AVG_POOL2D,
            inputs=(recorder.index(x, what),),
            kernel=kernel,
            stride=stride,
            padding=padding,
            channels=int(x.shape[1]),
        )
        recorder.append(op, out)
    return out


def flatten(x: Tensor) -> Tensor:
    """Each sample as one dimension. Only the shape changes."""
    if not isinstance(x, Tensor) or len(x.shape) < 2:
        raise QuantError("a flatten reads a batch")
    out = x.flatten(1)
    recorder = _active.get()
    if recorder is not None:
        recorder.alias(x, out, "a flatten")
    return out


# --------------------------------------------------------------------------
# Running what was recorded
# --------------------------------------------------------------------------


def run_ops(ops: list[RealOp], x: Tensor) -> list[tuple[Tensor, Tensor]]:
    """Every layer of the recorded model on the batch ``x``: its value before
    its activation and after. Uses the recorded weights alone, with the batch
    normalizations folded in."""
    values, out = [x.realize()], []

    def float32(a: np.ndarray) -> Tensor:
        return Tensor(a.astype(np.float32), device=x.device)

    for op in ops:
        h = values[op.inputs[0]]
        if op.kind == CONV2D:
            pre = h.conv2d(
                float32(op.weight), float32(op.bias), op.groups, op.stride, 1, op.padding
            )
        elif op.kind == LINEAR:
            pre = h.flatten(1).linear(float32(op.weight).transpose(), float32(op.bias))
        elif op.kind == ADD:
            pre = h + values[op.inputs[1]]
        elif op.kind == MAX_POOL2D:
            pre = h.max_pool2d(op.kernel, op.stride, padding=op.padding)
        else:
            pre = h.avg_pool2d(op.kernel, op.stride, padding=op.padding)
        pre = pre.realize()
        post = pre if op.activation is None else op.activation(pre).realize()
        out.append((pre, post))
        values.append(post)
    return out


__all__ = [
    "activation",
    "add",
    "avg_pool2d",
    "batch_norm",
    "conv2d",
    "flatten",
    "linear",
    "max_pool2d",
    "relu",
]
