"""The layer functions in real numbers, for a model that is to be quantized.

A model is written once, as a function of a batch, with these functions and
tinygrad's own ``nn`` layers:

    from tinystark import real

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

A block of a transformer, on tokens that are the places of a
(n, channels, height, width) batch:

    h = real.layer_norm(x, net.norm1)
    q, k, v = (real.conv2d(h, layer) for layer in (net.query, net.key, net.value))
    scores = real.channel_dot(q, k, groups=HEADS)
    average = real.softmax_average(scores, v, temperature=math.sqrt(HEAD_CHANNELS))
    x = real.add(x, real.conv2d(average, net.out))
    h = real.layer_norm(x, net.norm2)
    h = real.activation(real.conv2d(h, net.up), Tensor.gelu)
    x = real.add(x, real.conv2d(h, net.down))

A model of text reads a batch of token ids, (n, tokens) integers, and its
first layer is `embedding`, which gives (n, channels, 1, tokens): the tokens
are the places. Rotary position encoding is `rotary`, attention to the
tokens near each one a ``mask`` of `softmax_average`, and a gated
feed-forward layer `product`.

A padded model of text has a padding token, given to its `embedding`: a
text shorter than the model's length is its ids, then the padding token to
the end. Its lengths are `text_lengths`, and every `softmax_average` is given
them, so that it leaves out the keys at or after each text's length.

Nothing here is part of what a proof certifies.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from tinygrad import Tensor, dtypes, nn

from .quant import (
    CHANNELS,
    ConcatLayer,
    MaxPoolParams,
    QuantError,
    TakeLayer,
    _pair,
    check_ids,
    rotary_partner,
    text_lengths as _text_lengths,
    rotary_partners,
)

LINEAR, CONV2D, ADD, MAX_POOL2D, AVG_POOL2D = "linear", "conv2d", "add", "max_pool2d", "avg_pool2d"
CHANNEL_DOT, SOFTMAX_AVERAGE, LAYER_NORM = "channel_dot", "softmax_average", "layer_norm"
CONCAT, TAKE, CONSTANT = "concat", "take", "constant"
PRODUCT, ROTARY, EMBEDDING = "product", "rotary", "embedding"
#: A convolution of one by one and the argmax along the channels that
#: directly followed it: a model's last layer, where its output is a choice.
#: In the record it is its scores.
ARGMAX = "argmax"
#: A gain and an offset for each channel: a batch normalization, or the offset
#: of a layer normalization. `fold_affines` leaves none in a record.
AFFINE = "affine"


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
    #: The channels of what an average pooling or a channel dot reads.
    channels: int = 0
    #: The activation that followed, or None.
    activation: Callable[[Tensor], Tensor] | None = None
    normalized: bool = False
    #: The shape of the output, less the batch.
    shape: tuple[int, ...] = ()
    #: A layer normalization's gain for each channel, and what it adds to the
    #: variance. An affine's gain and offset.
    gain: np.ndarray | None = None
    offset: np.ndarray | None = None
    eps: float = 0.0
    #: What a layer normalization multiplies each channel it reads by, where its
    #: input holds them divided by that: see `hold_channels`.
    scale: np.ndarray | None = None
    #: What a softmax divides its scores by.
    temperature: float = 1.0
    #: How a join joins, or which part is taken.
    move: ConcatLayer | TakeLayer | None = None
    #: A constant's values, in float64, of shape (channels, height, width).
    #: An embedding's table, in float32, of (vocabulary, channels).
    value: np.ndarray | None = None
    #: A rotary's numbers, in float64, of the shape of what it reads, and the
    #: half of each run of channels it pairs.
    cos: np.ndarray | None = None
    sin: np.ndarray | None = None
    half: int = 0
    #: The keys a softmax's queries attend to, as booleans of (queries,
    #: keys), or None for all.
    mask: np.ndarray | None = None
    #: Whether a softmax leaves out the keys at or after its text's length.
    padded: bool = False
    #: An embedding's padding token, in a padded model.
    pad: int | None = None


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
        #: The input's texts' lengths, in a padded model: found by the
        #: embedding from its padding token.
        self.lengths: np.ndarray | None = None

    def index(self, x: Tensor, what: str) -> int:
        index = self._known.get(id(x))
        if index is None:
            raise QuantError(
                f"{what} must read the model's input or a tensor produced by a "
                "tinystark.real layer, unchanged. A tensor that went through any other "
                "operation is not one the int8 model could follow."
            )
        return index

    def append(self, op: RealOp, out: Tensor) -> None:
        op.shape = tuple(int(n) for n in out.shape[1:])
        self.ops.append(op)
        self._read.update(op.inputs)
        self._register(out, len(self.ops))
        self._direct[id(out)] = len(self.ops)

    def append_before(self, op: RealOp, like: Tensor) -> None:
        """A layer whose output, of the shape of ``like``, is only the next
        one's input. The model has no Tensor for it."""
        op.shape = tuple(int(n) for n in like.shape[1:])
        self.ops.append(op)
        self._read.update(op.inputs)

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
            raise QuantError("the model applied no tinystark.real layer")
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
    "tinystark_real_recorder", default=None
)


def record_real(model: Callable[[Tensor], Tensor], x: Tensor) -> tuple[list[RealOp], Tensor]:
    """Runs ``model`` on the batch ``x`` and returns its layers, with every
    normalization that can be folded into others folded, and its output."""
    if _active.get() is not None:
        raise QuantError("a model is already being recorded")
    recorder = RealRecorder(x)
    token = _active.set(recorder)
    try:
        result = model(x)
    finally:
        _active.reset(token)
    recorder.finish(result)
    _check_padded(recorder.ops)
    return fold_affines(recorder.ops), result


def _check_padded(ops: list[RealOp]) -> None:
    """A model whose embedding has a padding token gives every softmax the
    texts' lengths, and one whose embedding has none gives them to none."""
    pad = ops[0].pad if ops[0].kind == EMBEDDING else None
    for op in ops:
        if op.kind == SOFTMAX_AVERAGE and op.padded != (pad is not None):
            raise QuantError(
                "a softmax is given the texts' lengths in a model whose embedding has a padding "
                "token, and every softmax of such a model is given them"
            )


# --------------------------------------------------------------------------
# Folding gains and offsets into the layers that read them
# --------------------------------------------------------------------------


def _absorbs(op: RealOp, offset: np.ndarray) -> bool:
    """Whether a layer can take a gain and offset of its input into its own
    weights. Padding is zero after the offset is added, so a layer that pads
    can take a gain alone."""
    if op.kind in (LINEAR, AFFINE):
        return True
    # An argmax is a convolution of one by one with no padding.
    return op.kind == ARGMAX or op.kind == CONV2D and (
        op.padding == (0, 0) or not offset.any()
    )


def _absorbed(op: RealOp, gain: np.ndarray, offset: np.ndarray) -> RealOp:
    """The layer that does to ``x`` what ``op`` does to ``gain * x +
    offset``."""
    if op.kind in (LINEAR, AFFINE):
        # What it reads may be flattened: channels, each with as many
        # elements in a row.
        reads = op.weight.shape[1] if op.kind == LINEAR else len(op.gain)
        each = reads // len(gain)
        gain, offset = np.repeat(gain, each), np.repeat(offset, each)
        if op.kind == AFFINE:
            return replace(op, gain=op.gain * gain, offset=op.offset + op.gain * offset)
        return replace(op, weight=op.weight * gain, bias=op.bias + op.weight @ offset)
    c_out, c_in = op.weight.shape[:2]
    # The input channels of each output channel's group.
    group = np.arange(c_out) // (c_out // op.groups)
    channel = group[:, None] * c_in + np.arange(c_in)
    bias = op.bias + (op.weight.sum(axis=(2, 3)) * offset[channel]).sum(axis=1)
    return replace(op, weight=op.weight * gain[channel][:, :, None, None], bias=bias)


def _as_layer(op: RealOp) -> RealOp:
    """An affine as the layer it is, where nothing can take it in: a 1 x 1
    convolution with a group for each channel, or of a (n, features) batch a
    dense layer."""
    channels = len(op.gain)
    if len(op.shape) == 1:
        weight = np.diag(op.gain)
        return replace(op, kind=LINEAR, weight=weight, bias=op.offset, gain=None, offset=None)
    return replace(
        op,
        kind=CONV2D,
        weight=op.gain.reshape(channels, 1, 1, 1),
        bias=op.offset,
        gain=None,
        offset=None,
        kernel=(1, 1),
        groups=channels,
    )


def fold_affines(ops: list[RealOp]) -> list[RealOp]:
    """The same layers with no affine among them.

    An affine goes into the convolution or dense layer whose output it reads,
    if it alone reads that. Otherwise it goes into the convolutions, dense
    layers and other affines that read it. An average pooling without padding is in the way of nothing: the average of
    ``gain * x + offset`` is that of the average, so the affine moves past
    it. Where any reader can do neither, or an activation follows, or it is
    the model's output, the affine becomes a layer of its own.
    """
    ops = list(ops)
    while True:
        k = next((k for k, op in enumerate(ops) if op.kind == AFFINE), None)
        if k is None:
            return ops
        affine, tensor = ops[k], k + 1
        readers = [j for j, op in enumerate(ops) if tensor in op.inputs]
        source = affine.inputs[0]
        before = ops[source - 1] if source > 0 else None
        if (
            before is not None
            and before.weight is not None
            and before.activation is None
            # Of a flattened tensor each element has a gain, and not each channel.
            and before.weight.shape[0] == len(affine.gain)
            and [j for j, op in enumerate(ops) if source in op.inputs] == [k]
        ):
            ops[source - 1] = replace(
                before,
                weight=before.weight * affine.gain.reshape(-1, *[1] * (before.weight.ndim - 1)),
                bias=before.bias * affine.gain + affine.offset,
                activation=affine.activation,
                normalized=True,
            )
            ops = _without(ops, k, lambda op, reads: [op])
            continue

        def passes(op: RealOp) -> bool:
            return op.kind == AVG_POOL2D and op.padding == (0, 0) and op.activation is None

        if (
            affine.activation is not None
            or not readers
            or not all(_absorbs(ops[j], affine.offset) or passes(ops[j]) for j in readers)
        ):
            ops[k] = _as_layer(affine)
            continue

        def follow(op: RealOp, reads: bool) -> list[RealOp]:
            if not reads:
                return [op]
            if passes(op):
                # Where the affine reads is filled in by `_without`.
                return [op, replace(affine, shape=op.shape)]
            return [_absorbed(op, affine.gain, affine.offset)]

        ops = _without(ops, k, follow)


def _without(
    ops: list[RealOp], k: int, follow: Callable[[RealOp, bool], list[RealOp]]
) -> list[RealOp]:
    """The layers less layer ``k``, whose readers read what it read. Each
    other layer becomes what ``follow`` makes of it, given whether it read
    layer ``k``: one layer, or one and another that reads it alone."""
    out: list[RealOp] = []
    # Where each tensor of the old list is in the new one.
    place = {0: 0}
    for j, op in enumerate(ops):
        if j == k:
            place[j + 1] = place[op.inputs[0]]
            continue
        reads = k + 1 in op.inputs
        first, *rest = follow(replace(op, inputs=tuple(place[t] for t in op.inputs)), reads)
        out.append(first)
        for op in rest:
            out.append(replace(op, inputs=(len(out),)))
        place[j + 1] = len(out)
    return out


# --------------------------------------------------------------------------
# Streams: tensors that can hold their channels at scales of their own
# --------------------------------------------------------------------------


def embed(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The rows of ``table`` that a batch of ids names, as (n, channels, 1,
    tokens). In numpy: a gather from millions of rows, which tinygrad does as
    a sum over all of them."""
    rows = table[check_ids(ids, len(table))]
    return np.ascontiguousarray(rows.transpose(0, 2, 1)[:, :, None, :])


def _passes_channels(op: RealOp) -> bool:
    """Whether a layer's output holds each channel as its inputs do."""
    if op.activation is not None:
        return False
    return op.kind == ADD or (op.kind in (CONCAT, TAKE) and op.move.axis != CHANNELS)


def streams(ops: list[RealOp]) -> list[list[int]]:
    """The sets of tensors that a whole number for each channel can be divided
    out of, and that a layer normalization reads: a transformer's residual
    stream.

    The tensors of a set are tied together by adds, and by joins and parts of
    positions, which have nothing to do with the numbers as long as all they
    read and write have the same ones. What writes to the set from outside is
    a convolution, a constant or a layer normalization, whose own weights,
    values or gains can be divided.
    What reads it is a layer normalization, which is given the numbers, or a
    convolution or dense layer, whose weights can be multiplied. The model's
    input and output are in no set.
    """
    root = list(range(len(ops) + 1))

    def find(t: int) -> int:
        while root[t] != t:
            t = root[t]
        return t

    for k, op in enumerate(ops):
        if _passes_channels(op):
            for t in op.inputs:
                root[find(t)] = find(k + 1)
    sets: dict[int, list[int]] = {}
    for t in range(len(ops) + 1):
        sets.setdefault(find(t), []).append(t)

    def writes(t: int) -> bool:
        op = ops[t - 1]
        return _passes_channels(op) or (
            op.kind in (CONV2D, CONSTANT, LAYER_NORM) and op.activation is None
        )

    found = []
    for tensors in sets.values():
        inside = set(tensors)
        readers = [op for op in ops if inside & set(op.inputs)]
        if (
            not {0, len(ops)} & inside
            and all(writes(t) for t in tensors)
            and all(_passes_channels(op) or op.kind in (LAYER_NORM, CONV2D, LINEAR) for op in readers)
            and any(op.kind == LAYER_NORM for op in readers)
        ):
            found.append(tensors)
    return found


def hold_channels(ops: list[RealOp], tensors: list[int], numbers: np.ndarray) -> list[RealOp]:
    """The same model, with each channel of the tensors of a stream divided by
    its number. What every other tensor holds does not change."""
    numbers = np.asarray(numbers, dtype=np.float64)
    nothing, inside, out = np.zeros(len(numbers)), set(tensors), []
    for k, op in enumerate(ops):
        if not _passes_channels(op):
            if inside & set(op.inputs):
                if op.kind == LAYER_NORM:
                    op = replace(op, scale=numbers)
                else:
                    op = _absorbed(op, numbers, nothing)
            if k + 1 in inside:
                each = numbers.reshape(-1, *[1] * 3)
                if op.kind == CONSTANT:
                    op = replace(op, value=op.value / each[:, 0])
                elif op.kind == LAYER_NORM:
                    op = replace(op, gain=op.gain / numbers)
                else:
                    op = replace(op, weight=op.weight / each, bias=op.bias / numbers)
        out.append(op)
    return out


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
    """Batch normalization of a (n, channels, height, width) or (n, features)
    batch.

    In training this is tinygrad's. With the statistics it has gathered it
    scales and shifts each channel, so in the quantized model it is gone:
    folded into the weights and bias of the convolution or dense layer before
    it, or where it does not follow one that nothing else reads, of those
    that read it. Where neither will do it becomes a layer of its own.
    """
    what = "a batch normalization"
    _layer(layer, nn.BatchNorm, "nn.BatchNorm", what)
    if not layer.track_running_stats:
        raise QuantError("a batch normalization must keep running statistics to be quantized")
    out = layer(x)
    recorder = _active.get()
    if recorder is not None:
        variance = _numpy(layer.running_var) + layer.eps
        scale = (1.0 if layer.weight is None else _numpy(layer.weight)) / np.sqrt(variance)
        shift = 0.0 if layer.bias is None else _numpy(layer.bias)
        op = RealOp(
            kind=AFFINE,
            inputs=(recorder.index(x, what),),
            gain=scale,
            offset=shift - _numpy(layer.running_mean) * scale,
        )
        recorder.append(op, out)
    return out


def layer_norm(x: Tensor, layer: nn.LayerNorm | nn.LayerNorm2d) -> Tensor:
    """Layer normalization over the channels of each place of a
    (n, channels, height, width) batch, by an ``nn.LayerNorm`` or an
    ``nn.LayerNorm2d`` made for that many channels.

    Its gains are part of the int8 operation. Its offsets are folded into the
    layers that read it. What it adds to the variance, ``eps``, has no int8
    counterpart and is left out: where a place's channels vary by little more
    than that, the int8 model differs, and the report's error shows it.
    """
    what = "a layer normalization"
    kinds = (nn.LayerNorm, nn.LayerNorm2d)
    if not any(isinstance(layer, k) and type(layer).__call__ is k.__call__ for k in kinds):
        raise QuantError(f"{what} takes an nn.LayerNorm, got {type(layer).__name__}")
    _batch(x, 4, what)
    channels = int(x.shape[1])
    if tuple(layer.normalized_shape) != (channels,):
        raise QuantError(
            f"{what} is over the {channels} channels alone, not {tuple(layer.normalized_shape)}"
        )
    if (layer.weight is None) != (layer.bias is None):
        raise QuantError(
            f"{what} has gains and no offsets, or offsets and no gains, and tinygrad then uses "
            "neither; give it both, the offsets zero where it has none"
        )
    if isinstance(layer, nn.LayerNorm2d):
        out = layer(x)
    else:
        out = layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    recorder = _active.get()
    if recorder is not None:
        gain = np.ones(channels) if layer.weight is None else _numpy(layer.weight)
        op = RealOp(
            kind=LAYER_NORM, inputs=(recorder.index(x, what),), gain=gain, eps=float(layer.eps)
        )
        # Offsets of zero are none: an affine that adds nothing could only
        # become a layer of its own where an add reads the normalization.
        if layer.bias is None or not _numpy(layer.bias).any():
            recorder.append(op, out)
        else:
            recorder.append_before(op, out)
            affine = RealOp(
                kind=AFFINE,
                inputs=(len(recorder.ops),),
                gain=np.ones(channels),
                offset=_numpy(layer.bias),
            )
            recorder.append(affine, out)
    return out


def channel_dot(a: Tensor, b: Tensor, *, groups: int = 1) -> Tensor:
    """The dot product, over the channels, of every place of ``a`` with every
    place of ``b``, as `st.channel_dot`: attention scores, with ``groups`` the
    number of heads. Both are (n, channels, height, width); the result is
    (n, groups, places of a, places of b)."""
    what = "a channel dot"
    _batch(a, 4, what)
    _batch(b, 4, what)
    n, channels = a.shape[:2]
    if tuple(b.shape[:2]) != (n, channels):
        raise QuantError(f"{what} reads two batches of as many channels")
    if not isinstance(groups, int) or isinstance(groups, bool) or groups < 1 or channels % groups:
        raise QuantError(f"{what}'s groups must divide its {channels} channels, got {groups!r}")
    left = a.reshape(n, groups, channels // groups, -1)
    right = b.reshape(n, groups, channels // groups, -1)
    out = left.transpose(2, 3) @ right
    recorder = _active.get()
    if recorder is not None:
        inputs = (recorder.index(a, what), recorder.index(b, what))
        op = RealOp(kind=CHANNEL_DOT, inputs=inputs, groups=groups, channels=int(channels))
        recorder.append(op, out)
    return out


def text_lengths(ids: Tensor, pad: int) -> Tensor:
    """The lengths of a batch of padded texts, int32 of (n,): for each row
    of token ids, the ids before the first padding token. Every id after it
    must be the padding token. Give them to each `softmax_average` of a
    padded model."""
    if not isinstance(ids, Tensor) or dtypes.is_float(ids.dtype) or len(ids.shape) != 2:
        raise QuantError("a text's length is of a batch of token ids, integers of (n, tokens)")
    return Tensor(_text_lengths(ids.numpy(), pad), device=ids.device)


def _padded_keep(keep: np.ndarray, lengths: Tensor) -> Tensor:
    """Booleans of (n, 1, queries, keys): what ``keep`` keeps, of keys
    before each text's length and each query's own."""
    queries, keys = keep.shape
    k = Tensor(np.arange(keys, dtype=np.int32), device=lengths.device)
    before = k.reshape(1, 1, 1, keys) < lengths.reshape(-1, 1, 1, 1)
    own = k.reshape(1, 1, keys, 1) == k.reshape(1, 1, 1, keys)
    return Tensor(keep, device=lengths.device).reshape(1, 1, queries, keys) & (before | own)


def embedding(ids: Tensor, table: np.ndarray, *, pad: int | None = None) -> Tensor:
    """The rows of ``table``, real numbers of (vocabulary, channels), that a
    batch of token ids names, as `st.embedding`: (n, tokens) ids give (n,
    channels, 1, tokens). The ids are the model's input, and this is its
    first layer. ``pad`` is the padding token of a padded model."""
    what = "an embedding"
    table = table.numpy() if isinstance(table, Tensor) else np.asarray(table)
    if table.dtype.kind != "f" or table.ndim != 2:
        raise QuantError(f"{what}'s table is real numbers of (vocabulary, channels)")
    if not isinstance(ids, Tensor) or dtypes.is_float(ids.dtype) or len(ids.shape) != 2:
        raise QuantError(f"{what} reads a batch of token ids, integers of (n, tokens)")
    table = table.astype(np.float32)
    if pad is not None and (
        isinstance(pad, bool) or not isinstance(pad, (int, np.integer)) or not 0 <= pad < len(table)
    ):
        raise QuantError(f"{what}'s padding token is an id from 0 to {len(table) - 1}")
    out = Tensor(embed(table, ids.numpy()), device=ids.device)
    recorder = _active.get()
    if recorder is not None:
        if recorder.index(ids, what) != 0 or recorder.ops:
            raise QuantError(f"{what} reads the model's input, and is its first layer")
        if pad is not None:
            recorder.lengths = _text_lengths(ids.numpy(), int(pad))
        op = RealOp(kind=EMBEDDING, inputs=(0,), value=table, pad=None if pad is None else int(pad))
        recorder.append(op, out)
    return out


def product(a: Tensor, b: Tensor) -> Tensor:
    """The product of two batches of one shape, element by element, as
    `st.product`: the gate of a gated feed-forward layer."""
    what = "a product"
    for x in (a, b):
        if not isinstance(x, Tensor) or not dtypes.is_float(x.dtype):
            raise QuantError(f"{what} reads Tensors of real numbers")
    if tuple(a.shape) != tuple(b.shape):
        raise QuantError(f"{what} reads two batches of one shape, not {a.shape} and {b.shape}")
    out = a * b
    recorder = _active.get()
    if recorder is not None:
        inputs = (recorder.index(a, what), recorder.index(b, what))
        recorder.append(RealOp(kind=PRODUCT, inputs=inputs), out)
    return out


def rotary(x: Tensor, cos: np.ndarray, sin: np.ndarray, *, half: int) -> Tensor:
    """Rotary position encoding, as `st.rotary`: ``cos * x + sin * x'``,
    where ``x'`` is the channel paired with each, ``half`` channels on in
    each run of ``2 * half``. ``cos`` and ``sin`` are real numbers of the shape
    of a sample, (channels, height, width), with the sign of the sine for
    the first of each pair folded in: see `rotary_numbers`."""
    what = "a rotary"
    _batch(x, 4, what)
    cos, sin = (np.asarray(a, dtype=np.float64) for a in (cos, sin))
    if cos.shape != tuple(x.shape[1:]) or sin.shape != cos.shape:
        raise QuantError(f"{what}'s numbers have the shape of a sample, {tuple(x.shape[1:])}")
    if not isinstance(half, int) or isinstance(half, bool):
        raise QuantError(f"{what}'s half is an integer, got {half!r}")
    rotary_partners(int(x.shape[1]), half)
    device = x.device
    turned = Tensor(sin.astype(np.float32), device=device) * rotary_partner(x, half)
    out = Tensor(cos.astype(np.float32), device=device) * x + turned
    recorder = _active.get()
    if recorder is not None:
        op = RealOp(kind=ROTARY, inputs=(recorder.index(x, what),), cos=cos, sin=sin, half=half)
        recorder.append(op, out)
    return out


def rotary_numbers(
    channels: int, positions: int, *, head: int, base: float
) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of the rotary position encoding of Llama and ModernBERT,
    for a (channels, 1, positions) tensor of heads of ``head`` channels: in
    each head, channel ``i < head / 2`` is paired with ``i + head / 2``, and
    both are turned by ``p * base**(-2i / head)`` at position ``p``. Give
    ``half = head // 2`` to `rotary`."""
    if head % 2 or channels % head:
        raise QuantError(f"heads of {head} channels must be even and divide {channels}")
    half = head // 2
    i = np.arange(channels) % head % half
    angle = np.arange(positions)[None, :] * base ** (-2.0 * i / head)[:, None]
    first = (np.arange(channels) % head < half)[:, None]
    cos = np.cos(angle)
    sin = np.where(first, -np.sin(angle), np.sin(angle))
    return cos.reshape(channels, 1, positions), sin.reshape(channels, 1, positions)


def window_mask(tokens: int, reach: int) -> np.ndarray:
    """Attention to the tokens at most ``reach`` away from each, and to
    itself: a (tokens, tokens) boolean mask for `softmax_average`."""
    position = np.arange(tokens)
    return np.abs(position[:, None] - position[None, :]) <= reach


def softmax_average(
    scores: Tensor,
    values: Tensor,
    *,
    temperature: float = 1.0,
    shape: tuple[int, int] | None = None,
    mask: np.ndarray | None = None,
    lengths: Tensor | None = None,
) -> Tensor:
    """Softmax over each row of ``scores / temperature``, and the average of
    ``values`` with the probabilities it gives, as `st.softmax_average`.

    ``lengths``, in a padded model, are the texts' lengths from
    `text_lengths`: the keys at or after a text's length are left out, but
    that a query keeps its own key.

    ``scores`` are what `channel_dot` returns, of queries with keys, and
    ``values`` a (n, channels, height, width) batch with a place for each
    key. The output has a place for each query; ``shape`` is its height and
    width, and the values' if left out. The temperature of attention is the
    square root of the channels of a head.
    """
    what = "a softmax"
    _batch(scores, 4, what)
    _batch(values, 4, what)
    n, groups, queries, keys = scores.shape
    channels, h, w = values.shape[1:]
    if values.shape[0] != n or channels % groups or h * w != keys:
        raise QuantError(
            f"{what} over {keys} scores in {groups} groups needs values at as many places, of "
            f"channels the groups divide, not {tuple(values.shape)}"
        )
    shape = (int(h), int(w)) if shape is None else _pair(shape, "a softmax's shape", 1)
    if shape[0] * shape[1] != queries:
        raise QuantError(f"{what} with {queries} rows of scores cannot write places of shape {shape}")
    if not isinstance(temperature, (int, float)) or not 0 < temperature < float("inf"):
        raise QuantError(f"a softmax's temperature must be a positive number, got {temperature!r}")
    scaled = scores / temperature
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (queries, keys) or not mask.any(axis=1).all():
            raise QuantError(
                f"{what}'s mask is booleans of (queries, keys), {(queries, keys)}, keeping a key "
                "for every query"
            )
    if lengths is not None:
        if queries != keys or (mask is not None and not np.diagonal(mask).all()):
            raise QuantError(
                f"{what} of a padded text is of the text to itself, keeping each query's own key"
            )
        if not isinstance(lengths, Tensor) or tuple(lengths.shape) != (n,):
            raise QuantError(f"{what}'s lengths are a Tensor of one for each text of the batch")
        keep = np.ones((queries, keys), dtype=bool) if mask is None else mask
        scaled = _padded_keep(keep, lengths).where(scaled, float("-inf"))
    elif mask is not None:
        scaled = Tensor(mask, device=scores.device).where(scaled, float("-inf"))
    probabilities = scaled.softmax(-1)
    out = values.reshape(n, groups, channels // groups, keys) @ probabilities.transpose(2, 3)
    out = out.reshape(n, channels, *shape)
    recorder = _active.get()
    if recorder is not None:
        inputs = (recorder.index(scores, what), recorder.index(values, what))
        if lengths is not None and (
            recorder.lengths is None or not np.array_equal(lengths.numpy(), recorder.lengths)
        ):
            raise QuantError(
                f"{what}'s lengths are those of the model's input, from its embedding's padding "
                "token by text_lengths"
            )
        op = RealOp(
            kind=SOFTMAX_AVERAGE,
            inputs=inputs,
            temperature=float(temperature),
            mask=mask,
            padded=lengths is not None,
        )
        recorder.append(op, out)
    return out


def concat(
    tensors: Sequence[Tensor], *, axis: str, shape: tuple[int, int] | None = None
) -> Tensor:
    """Batches joined by their ``"channels"`` or by their ``"positions"``, as
    `st.concat`. In the int8 model they are brought to one scale first."""
    what = "a join"
    tensors = [_batch(x, 4, what) for x in tensors]
    move = ConcatLayer(axis, shape)
    out_shape = move.output_shape([tuple(x.shape[1:]) for x in tensors])
    n = tensors[0].shape[0]
    if any(x.shape[0] != n for x in tensors):
        raise QuantError(f"{what} reads batches of one size")
    matrices = [x.reshape(n, x.shape[1], -1) for x in tensors]
    out = matrices[0].cat(*matrices[1:], dim=1 if axis == CHANNELS else 2).reshape(n, *out_shape)
    recorder = _active.get()
    if recorder is not None:
        inputs = tuple(recorder.index(x, what) for x in tensors)
        recorder.append(RealOp(kind=CONCAT, inputs=inputs, move=move), out)
    return out


def take(
    x: Tensor, start: int, stop: int, *, axis: str, shape: tuple[int, int] | None = None
) -> Tensor:
    """The channels, or the positions, of a batch from ``start`` up to but not
    including ``stop``, as `st.take`."""
    what = "taking a part"
    _batch(x, 4, what)
    move = TakeLayer(axis, start, stop, shape)
    out_shape = move.output_shape(tuple(x.shape[1:]))
    matrix = x.reshape(x.shape[0], x.shape[1], -1)
    part = slice(move.start, move.stop)
    out = matrix[:, part] if axis == CHANNELS else matrix[:, :, part]
    out = out.reshape(x.shape[0], *out_shape)
    recorder = _active.get()
    if recorder is not None:
        recorder.append(RealOp(kind=TAKE, inputs=(recorder.index(x, what),), move=move), out)
    return out


def constant(value: Tensor, like: Tensor) -> Tensor:
    """A tensor that is the same for every input, such as a class token or a
    position embedding: ``value``, of shape (channels, height, width), for
    each sample of the batch ``like``. It can be trained."""
    if not isinstance(value, Tensor) or not dtypes.is_float(value.dtype) or len(value.shape) != 3:
        raise QuantError("a constant is a Tensor of real numbers of shape (channels, height, width)")
    if not isinstance(like, Tensor) or len(like.shape) < 2:
        raise QuantError("a constant needs a batch to be as long as")
    out = value.unsqueeze(0).expand(like.shape[0], *value.shape)
    recorder = _active.get()
    if recorder is not None:
        recorder.append(RealOp(kind=CONSTANT, inputs=(), value=_numpy(value)), out)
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
    if op is not None and op.kind in (CONCAT, TAKE, CONSTANT):
        raise QuantError(
            f"{what} cannot follow a join, a part or a constant, which compute nothing; apply it "
            "to the layers whose outputs they read"
        )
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


def argmax(x: Tensor, axis: int | None = None) -> Tensor:
    """``x.argmax(axis=1)``, as a model's last step: of the scores a
    convolution of one by one gave for a (n, channels, height, width) batch,
    the index of the largest at each place. For a language model, the token
    picked at each position. Ids out, int32 of (n, height, width).

        ids = real.argmax(real.conv2d(h, self.output), axis=1)

    It directly follows the convolution and is folded into it, as an
    activation is. In the integer model the convolution's sums are then
    compared as they are, exactly, with no rounding to int8 between; of two
    equal ones the lower index is chosen, as tinygrad chooses. The scores are
    not a tensor of the model, and nothing follows the argmax.
    """
    what = "an argmax"
    _batch(x, 4, what)
    if axis not in (1, -3):
        raise QuantError(f"{what} is along the channels, axis=1, and not axis={axis}")
    recorder = _active.get()
    op = None if recorder is None else recorder.follow(x, what)
    if op is not None:
        plain = (
            op.kind == CONV2D
            and tuple(op.kernel) == (1, 1)
            and op.stride == (1, 1)
            and op.padding == (0, 0)
            and op.groups == 1
        )
        if not plain:
            raise QuantError(
                f"{what} directly follows a convolution of 1 x 1, with a stride of 1, no padding "
                "and no groups"
            )
        if op.activation is not None:
            raise QuantError(f"{what} is of a layer's scores, with no activation between")
    if int(x.shape[1]) < 2:
        raise QuantError(f"{what} chooses among two outputs or more")
    out = x.argmax(axis=1)
    if op is not None:
        # The layer is the two together from here on. What is measured and
        # compared of it is still its scores, whose shape it keeps.
        op.kind = ARGMAX
        recorder.replace(x, out)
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


def run_ops(
    ops: list[RealOp], x: Tensor, lengths: Tensor | None = None
) -> list[tuple[Tensor, Tensor]]:
    """Every layer of the recorded model on the batch ``x``: its value before
    its activation and after. Uses the recorded weights alone, with the batch
    normalizations folded in. A padded model needs the texts' ``lengths``."""
    return list(each_op(ops, x, lengths))


def each_op(ops: list[RealOp], x: Tensor, lengths: Tensor | None = None):
    """`run_ops` a layer at a time: yields each layer's value before its
    activation and after, and lets go of a value once no later layer reads
    it, so that a caller that does the same holds only what is still to be
    read."""
    last = {t: k for k, op in enumerate(ops) for t in op.inputs}
    values = {0: x.realize()}

    def float32(a: np.ndarray) -> Tensor:
        return Tensor(a.astype(np.float32), device=x.device)

    for k, op in enumerate(ops):
        if op.kind == EMBEDDING:
            # In numpy, unless it was done already: then ``x`` is its output.
            if dtypes.is_float(x.dtype):
                pre = x
            else:
                pre = Tensor(embed(op.value, x.numpy()), device=x.device).realize()
            values[k + 1] = pre
            _let_go(values, last, op, k)
            yield pre, pre
            continue
        h = values[op.inputs[0]] if op.inputs else x
        if op.kind == ARGMAX:
            # Its scores: the choice among them is made by whoever compares.
            pre = h.conv2d(float32(op.weight), float32(op.bias))
        elif op.kind == CONV2D:
            pre = h.conv2d(
                float32(op.weight), float32(op.bias), op.groups, op.stride, 1, op.padding
            )
        elif op.kind == LINEAR:
            pre = h.flatten(1).linear(float32(op.weight).transpose(), float32(op.bias))
        elif op.kind == ADD:
            pre = h + values[op.inputs[1]]
        elif op.kind == LAYER_NORM:
            if op.scale is not None:
                h = h * float32(op.scale).reshape(1, -1, 1, 1)
            centred = h - h.mean(axis=1, keepdim=True)
            variance = (centred * centred).mean(axis=1, keepdim=True)
            pre = centred / (variance + op.eps).sqrt() * float32(op.gain).reshape(1, -1, 1, 1)
        elif op.kind == CHANNEL_DOT:
            pre = channel_dot(h, values[op.inputs[1]], groups=op.groups)
        elif op.kind == SOFTMAX_AVERAGE:
            pre = softmax_average(
                h,
                values[op.inputs[1]],
                temperature=op.temperature,
                shape=op.shape[1:],
                mask=op.mask,
                lengths=lengths if op.padded else None,
            )
        elif op.kind == PRODUCT:
            pre = h * values[op.inputs[1]]
        elif op.kind == ROTARY:
            pre = float32(op.cos) * h + float32(op.sin) * rotary_partner(h, op.half)
        elif op.kind == CONCAT:
            pre = concat([values[t] for t in op.inputs], axis=op.move.axis, shape=op.move.shape)
        elif op.kind == TAKE:
            move = op.move
            pre = take(h, move.start, move.stop, axis=move.axis, shape=move.shape)
        elif op.kind == CONSTANT:
            pre = constant(float32(op.value), x).contiguous()
        elif op.kind == MAX_POOL2D:
            pre = h.max_pool2d(op.kernel, op.stride, padding=op.padding)
        else:
            pre = h.avg_pool2d(op.kernel, op.stride, padding=op.padding)
        pre = pre.realize()
        post = pre if op.activation is None else op.activation(pre).realize()
        values[k + 1] = post
        _let_go(values, last, op, k)
        yield pre, post


def _let_go(values: dict, last: dict, op, k: int) -> None:
    """Drops the tensors that layer ``k``, which read them, was the last to
    read."""
    for t in set(op.inputs):
        if last.get(t) == k:
            values.pop(t, None)


__all__ = [
    "activation",
    "add",
    "avg_pool2d",
    "batch_norm",
    "channel_dot",
    "concat",
    "constant",
    "conv2d",
    "embed",
    "embedding",
    "flatten",
    "layer_norm",
    "linear",
    "max_pool2d",
    "argmax",
    "product",
    "relu",
    "rotary",
    "rotary_numbers",
    "softmax_average",
    "take",
    "text_lengths",
    "window_mask",
]
