"""The layer functions a model is written with, and the recorder behind them.

A model is an ordinary Python function that takes a tinygrad Tensor and
returns one, built from the functions here:

    def model(x):
        h = st.activation(st.conv2d(x, conv0), st.relu_table())
        r = st.conv2d(h, conv1)
        h = st.activation(st.add(r, h), st.relu_table())     # a residual
        return st.linear(st.flatten(h), fc)

Called normally, the functions just compute, with tinygrad. Called while a
:class:`Recorder` is active, they also note what they were asked to do and
keep every intermediate tensor. The exporter and the run mode are both a
recorded call of the model; neither looks inside tinygrad.

A model of a text reads token ids, int32, and its first layer is the
`embedding` that turns them into int8 tensors; nothing else reads them.

A recorded model is a graph of layers. A layer may read the model's input or
the output of any earlier layer, and a tensor may be read more than once. A
tensor is recognised by identity, so a model that applies a tinygrad
operation of its own between layers is refused: the tensor it then passes on
is not one the recorder produced.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from tinygrad import Tensor, dtypes

from . import quant
from .quant import (
    AddParams,
    ConcatLayer,
    ConstantLayer,
    ConvParams,
    DotParams,
    EmbeddingLayer,
    LayerNormParams,
    LinearParams,
    MaxPoolParams,
    ProductParams,
    QuantError,
    RotaryParams,
    SoftmaxParams,
    TakeLayer,
    ArgmaxParams,
)

LINEAR, CONV2D, ADD, MAX_POOL2D = "linear", "conv2d", "add", "max_pool2d"
CHANNEL_DOT, SOFTMAX_AVERAGE, LAYER_NORM = "channel_dot", "softmax_average", "layer_norm"
CONCAT, TAKE, CONSTANT = "concat", "take", "constant"
PRODUCT, ROTARY, EMBEDDING = "product", "rotary", "embedding"
#: The model's last layer, where its output is a choice: it writes ids.
ARGMAX = "argmax"
#: The kinds that compute nothing. They have no activation, and no values but
#: their output.
MOVING_KINDS = (CONCAT, TAKE, CONSTANT, EMBEDDING)


@dataclass
class RecordedOp:
    """One layer as it ran: its parameters and every intermediate tensor,
    each realized so that its buffer stays readable."""

    kind: str
    #: The parameters, of the class for its kind.
    params: (
        LinearParams
        | ConvParams
        | MaxPoolParams
        | AddParams
        | DotParams
        | SoftmaxParams
        | LayerNormParams
        | ProductParams
        | RotaryParams
        | ConcatLayer
        | TakeLayer
        | ConstantLayer
        | EmbeddingLayer
        | ArgmaxParams
    )
    #: The activation table, or None if no activation followed the layer.
    table: np.ndarray | None
    #: The tensors the layer read, as indices: 0 is the model's input and
    #: ``k + 1`` is the output of layer ``k``.
    inputs: tuple[int, ...]
    #: The same tensors, as the layer read them.
    input_tensors: tuple[Tensor, ...]
    #: The accumulators. None for a max pooling, a layer normalization and
    #: an add that does not shift; for an add that does, the sum of its shifted inputs, and
    #: for a softmax the weighted sums that it divides. Held in the host's
    #: memory once its layer has run, as is ``q``.
    acc: Held | Tensor | None
    #: The value that is saturated: the rescaled accumulator, or for an add
    #: the sum of its inputs. For a max pooling it is the maximum, and for a
    #: softmax the average, which are int8 already. For a layer
    #: normalization it is the rounded quotient. For a layer that computes
    #: nothing this, and the next, are its output.
    q: Held | Tensor
    #: The saturated value, before any activation.
    pre: Tensor
    #: The layer's output: ``pre``, or the activation of it.
    output: Tensor


class Held:
    """A recorded value kept in the host's memory: what is read of an
    accumulator or a quotient once its layer has run, ``numpy()`` and
    ``shape``. A model of hundreds of layers would otherwise hold all of them
    on the device at once, more than a GPU has for a text of 512 tokens."""

    def __init__(self, value: Tensor) -> None:
        self._array = value.numpy()
        self.dtype = value.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    def numpy(self) -> np.ndarray:
        return self._array


class Recorder:
    """Records the layers a model applies to one input."""

    def __init__(self, x: Tensor, input_bits: int = 8, length: int | None = None) -> None:
        self.input = x
        self.ops: list[RecordedOp] = []
        #: The width of each tensor: 0 is the model's input, ``k + 1`` the
        #: output of layer ``k``.
        self.widths: list[int] = [quant.check_bits(input_bits, "the input's width")]
        # Which tensor a Tensor object is. Compared by identity: a tensor
        # that went through any tinygrad operation of the model's own is a
        # different object, and is refused. The objects are kept alive so
        # that an identity cannot be reused.
        self._known: dict[int, int] = {id(x): 0}
        self._alive: list[Tensor] = [x]
        self._read: set[int] = set()
        #: Whether the input is token ids, which an embedding alone reads.
        self.ids = x.dtype == dtypes.int32
        #: The text's length, in a padded model: found from the ids by the
        #: embedding, which has the padding token, or given to a part of one
        #: that does not read them. None in another.
        self.length: int | None = length
        #: What the model returned: its last layer's output, as the model
        #: shaped it.
        self.result: Tensor | None = None

    @property
    def output(self) -> Tensor:
        return self.ops[-1].output

    def tensor_index(self, x: Tensor) -> int | None:
        """Which recorded tensor ``x`` is, if it is one."""
        return self._known.get(id(x))

    def unread(self) -> list[int]:
        """The tensors nothing reads, other than the model's output."""
        return [t for t in range(len(self.ops)) if t not in self._read]

    def _register(self, x: Tensor, index: int) -> None:
        self._known[id(x)] = index
        self._alive.append(x)

    def _require(self, x: Tensor, what: str, bits: int | None = 8) -> int:
        """The tensor ``x`` is, which must be of ``bits`` bits; any width, for
        a join or a part, with ``bits`` None."""
        index = self._known.get(id(x)) if isinstance(x, Tensor) else None
        if index is None:
            raise QuantError(
                f"{what} must read the model's input or a tensor produced by a tinystark "
                "layer, unchanged. A tensor that went through any other operation is not one "
                "the proof can account for."
            )
        if index == 0 and self.ids:
            raise QuantError(f"{what} cannot read token ids: an embedding reads them, and nothing else")
        self._not_after_an_argmax(what)
        if bits is not None and self.widths[index] != bits:
            raise QuantError(
                f"{what} reads a tensor of {self.widths[index]} bits, and was made for one of "
                f"{bits}"
            )
        return index

    def _not_after_an_argmax(self, what: str) -> None:
        """An argmax is the model's last layer: it writes ids, which
        nothing reads, and no layer comes after it."""
        if any(op.kind == ARGMAX for op in self.ops):
            raise QuantError(f"{what} cannot follow an argmax, which is a model's last layer")

    def _append(self, kind, params, inputs, tensors, acc, q, bits: int = 8) -> Tensor:
        pre = quant.saturate(q, bits).realize()
        self.ops.append(
            RecordedOp(
                kind=kind,
                params=params,
                table=None,
                inputs=inputs,
                input_tensors=tensors,
                acc=None if acc is None else Held(acc),
                q=Held(q),
                pre=pre,
                output=pre,
            )
        )
        self._read.update(inputs)
        self._register(pre, len(self.ops))
        self.widths.append(bits)
        return pre

    def linear(self, x: Tensor, params: LinearParams) -> Tensor:
        index = self._require(x, "a linear layer", params.input_bits)
        if tuple(x.shape) != (params.n_in,):
            raise QuantError(
                f"a linear layer with {params.n_in} inputs cannot read a tensor of shape "
                f"{tuple(x.shape)}; flatten it first"
            )
        acc = quant.linear_accumulate(x, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        return self._append(LINEAR, params, (index,), (x,), acc, q, params.bits)

    def conv2d(self, x: Tensor, params: ConvParams) -> Tensor:
        index = self._require(x, "a convolution", params.input_bits)
        acc = quant.conv_accumulate(x, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        return self._append(CONV2D, params, (index,), (x,), acc, q, params.bits)

    def add(self, a: Tensor, b: Tensor, params: AddParams) -> Tensor:
        ia = self._require(a, "an add", params.input_bits[0])
        ib = self._require(b, "an add", params.input_bits[1])
        total = quant.add_sum(a, b, params.input_shifts, params.input_bits).realize()
        if not params.scaled:
            return self._append(ADD, params, (ia, ib), (a, b), None, total, params.bits)
        # The sum is an accumulator, rescaled as a layer's is.
        q = quant.rescale(total, params.shift).realize()
        return self._append(ADD, params, (ia, ib), (a, b), total, q, params.bits)

    def channel_dot(self, a: Tensor, b: Tensor, params: DotParams) -> Tensor:
        ia, ib = self._require(a, "a channel dot"), self._require(b, "a channel dot")
        acc = quant.channel_dot_accumulate(a, b, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        return self._append(CHANNEL_DOT, params, (ia, ib), (a, b), acc, q)

    def softmax_average(self, scores: Tensor, values: Tensor, params: SoftmaxParams) -> Tensor:
        inputs = self._require(scores, "a softmax"), self._require(values, "a softmax", params.bits)
        if params.padded != (self.length is not None):
            raise QuantError(
                "a padded model's softmaxes are all padded, and a softmax is padded only in a "
                "model whose embedding has a padding token"
            )
        acc, total = quant.softmax_sums(scores, values, params, self.length)
        acc = acc.realize()
        q = quant.rounded_quotient(acc, total).realize()
        return self._append(SOFTMAX_AVERAGE, params, inputs, (scores, values), acc, q, params.bits)

    def product(self, a: Tensor, b: Tensor, params: ProductParams) -> Tensor:
        ia = self._require(a, "a product", params.input_bits[0])
        ib = self._require(b, "a product", params.input_bits[1])
        acc = quant.product_accumulate(a, b, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        return self._append(PRODUCT, params, (ia, ib), (a, b), acc, q, params.bits)

    def rotary(self, x: Tensor, params: RotaryParams) -> Tensor:
        index = self._require(x, "a rotary", params.input_bits)
        acc = quant.rotary_accumulate(x, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        return self._append(ROTARY, params, (index,), (x,), acc, q)

    def layer_norm(self, x: Tensor, params: LayerNormParams) -> Tensor:
        index = self._require(x, "a layer normalization", params.input_bits)
        params.output_shape(tuple(x.shape))
        q = quant.layer_norm_quotient(x, params).realize()
        return self._append(LAYER_NORM, params, (index,), (x,), None, q)

    def max_pool2d(self, x: Tensor, params: MaxPoolParams) -> Tensor:
        index = self._require(x, "a max pooling")
        q = quant.max_pool_max(x, params).realize()
        return self._append(MAX_POOL2D, params, (index,), (x,), None, q)

    def argmax(self, x: Tensor, params: ArgmaxParams) -> Tensor:
        index = self._require(x, "an argmax", params.input_bits)
        shape = params.output_shape(tuple(x.shape))
        acc = quant.argmax_accumulate(x, params).realize()
        out = quant.argmax_of(acc).reshape(*shape).realize()
        # Ids, and not a tensor of a width: nothing is saturated, and the
        # value before, the value after and the output are the one thing.
        self.ops.append(
            RecordedOp(
                kind=ARGMAX,
                params=params,
                table=None,
                inputs=(index,),
                input_tensors=(x,),
                acc=Held(acc),
                q=out,
                pre=out,
                output=out,
            )
        )
        self._read.add(index)
        self._register(out, len(self.ops))
        self.widths.append(8)
        return out

    def _append_moved(self, kind, layer, inputs, tensors, out: Tensor) -> Tensor:
        self._not_after_an_argmax("a layer")
        out = out.realize()
        self.ops.append(
            RecordedOp(
                kind=kind,
                params=layer,
                table=None,
                inputs=inputs,
                input_tensors=tensors,
                acc=None,
                q=out,
                pre=out,
                output=out,
            )
        )
        self._read.update(inputs)
        self._register(out, len(self.ops))
        # What a join or a part copies keeps its width; the rest are int8.
        self.widths.append(self.widths[inputs[0]] if kind in (CONCAT, TAKE) else 8)
        return out

    def concat(self, tensors: tuple[Tensor, ...], layer: ConcatLayer) -> Tensor:
        inputs = tuple(self._require(x, "a join", None) for x in tensors)
        if len({self.widths[t] for t in inputs}) != 1:
            raise QuantError("a join reads tensors of one width")
        return self._append_moved(CONCAT, layer, inputs, tensors, quant.concat(tensors, layer))

    def take(self, x: Tensor, layer: TakeLayer) -> Tensor:
        index = self._require(x, "taking a part", None)
        return self._append_moved(TAKE, layer, (index,), (x,), quant.take(x, layer))

    def constant(self, layer: ConstantLayer) -> Tensor:
        value = Tensor(layer.value, device=self.input.device)
        return self._append_moved(CONSTANT, layer, (), (), value)

    def embedding(self, ids: Tensor, layer: EmbeddingLayer) -> Tensor:
        if not self.ids or not isinstance(ids, Tensor) or self._known.get(id(ids)) != 0:
            raise QuantError("an embedding reads the model's input, which must be token ids")
        if self.ops:
            raise QuantError("an embedding of the token ids is the model's first layer")
        if layer.pad is not None:
            if self.length is not None:
                raise QuantError("a model that reads the ids finds the text's length from them")
            self.length = quant.text_length(ids.numpy(), layer.pad)
        return self._append_moved(EMBEDDING, layer, (0,), (ids,), quant.embedding(ids, layer))

    def activation(self, x: Tensor, table: np.ndarray) -> Tensor:
        bits = quant.table_bits(table)
        index = self._require(x, "an activation", bits)
        op = self.ops[index - 1] if index > 0 else None
        if bits > 8 and (op is None or op.kind not in (LINEAR, CONV2D)):
            raise QuantError(
                "an activation of a wide tensor follows a dense layer or a convolution alone"
            )
        if op is not None and op.kind in MOVING_KINDS:
            raise QuantError(
                "an activation cannot follow a join, a part or a constant, which compute "
                "nothing; apply it to the layers whose outputs they read"
            )
        # The table is applied inside the layer that produced the value, so
        # the value must come straight from a layer, must not have a table
        # already, and must not have been read by anything else.
        if op is None or x is not op.pre or op.table is not None or index in self._read:
            raise QuantError(
                "an activation must directly follow the layer whose output it reads, before "
                "anything else reads that output"
            )
        out = quant.activation(x, table).realize()
        op.table = table
        op.output = out
        # From here on the tensor is the activated one. The value before the
        # activation is not a tensor of the model.
        for key in [k for k, t in self._known.items() if t == index]:
            del self._known[key]
        self._register(out, index)
        return out

    def flatten(self, x: Tensor) -> Tensor:
        index = self._require(x, "a flatten")
        out = x.reshape(-1)
        # The same tensor under another shape: the elements keep their order.
        self._register(out, index)
        return out


_active: contextvars.ContextVar[Recorder | None] = contextvars.ContextVar(
    "tinystark_recorder", default=None
)


def linear(x: Tensor, params: LinearParams) -> Tensor:
    """A dense layer: accumulate, rescale and saturate. int8 in, int8 out."""
    recorder = _active.get()
    if recorder is None:
        return quant.linear(x, params)
    return recorder.linear(x, params)


def conv2d(x: Tensor, params: ConvParams) -> Tensor:
    """A 2-D convolution with zero padding: accumulate, rescale and saturate.
    Reads and writes (channels, height, width) int8 tensors."""
    recorder = _active.get()
    if recorder is None:
        return quant.conv2d(x, params)
    return recorder.conv2d(x, params)


def add(
    a: Tensor,
    b: Tensor,
    *,
    input_shifts: tuple[int, int] = (0, 0),
    shift: int = 0,
    input_bits: tuple[int, int] = (8, 8),
    bits: int = 8,
) -> Tensor:
    """An elementwise add of two tensors of the same shape, saturated. This
    is what a residual connection is made of.

    With no shifts the two tensors are at one scale, and so is the output.
    For tensors at different scales, or an output at another, each input is
    shifted left by its own input shift and the sum is rescaled by ``shift``:
    see `quant.AddParams`, and `ptq.add_shifts` for the shifts that three
    scales call for.

    ``input_bits`` are the widths of the two inputs and ``bits`` that of the
    output: 8 for int8, up to 16 for a wide tensor, such as a residual
    stream that holds very large values beside small ones.
    """
    params = AddParams(input_shifts, shift, input_bits, bits)
    recorder = _active.get()
    if recorder is None:
        return quant.add(a, b, params.input_shifts, params.shift, params.input_bits, params.bits)
    return recorder.add(a, b, params)


def channel_dot(a: Tensor, b: Tensor, *, shift: int, groups: int = 1) -> Tensor:
    """The dot product, over the channels, of every position of ``a`` with
    every position of ``b``, rescaled by ``shift`` and saturated. Both are
    (channels, height, width) int8 tensors that the model computes, with the
    same channels; the result is (groups, positions of a, positions of b).

    With queries and keys these are a transformer's attention scores, and
    ``groups`` is the number of heads: see `quant.DotParams`.
    """
    if not isinstance(a, Tensor) or len(a.shape) != 3:
        raise QuantError("a channel dot reads (channels, height, width) tensors")
    params = DotParams(int(a.shape[0]), shift, groups)
    recorder = _active.get()
    if recorder is None:
        return quant.channel_dot(a, b, params)
    return recorder.channel_dot(a, b, params)


def softmax_average(
    scores: Tensor,
    values: Tensor,
    weights: np.ndarray,
    *,
    shape: tuple[int, int] | None = None,
    mask: np.ndarray | None = None,
    padded: bool = False,
    length: int | None = None,
    bits: int = 8,
) -> Tensor:
    """Softmax over each row of ``scores``, and the average of ``values``
    with the probabilities it gives, as one operation.

    ``scores`` are int8 of shape (groups, queries, keys), which is what
    `channel_dot` returns, and ``values`` of shape (channels, h, w) with a
    position for each key, of ``bits`` bits, as is the average. ``weights`` is what `softmax_weights`
    gives for the scores' scale. The output has the values' channels and
    scale, and a position for each query. ``shape`` is its height and width;
    left out, it is the values', which takes as many queries as keys.

    ``mask``, uint8 or bool of (queries, keys), keeps for each query the keys
    it may attend to: attention to tokens near each one, or to those before
    it. It is part of the model. Left out, every key is kept.

    ``padded``, in a model whose `embedding` has a padding token, also
    leaves out the keys at or after the text's length, which a recorded model
    finds from its ids. Called outside a recording, give the ``length``.
    """
    if not isinstance(values, Tensor) or len(values.shape) != 3:
        raise QuantError("a softmax's values are a (channels, height, width) tensor")
    params = SoftmaxParams(
        weights, tuple(values.shape[1:]) if shape is None else shape, mask, padded, bits
    )
    recorder = _active.get()
    if recorder is None:
        return quant.softmax_average(scores, values, params, length)
    if length is not None:
        raise QuantError("a recorded model's softmax finds the text's length from its ids")
    return recorder.softmax_average(scores, values, params)


def product(
    a: Tensor, b: Tensor, *, shift: int, bits: int = 8, input_bits: tuple[int, int] = (8, 8)
) -> Tensor:
    """The product of two tensors of one shape, element by element,
    rescaled by ``shift`` and saturated: the gate of a gated feed-forward
    layer, ``activation(up) * gate``. ``shift`` is ``f_a + f_b - f_y``,
    ``input_bits`` the widths of the two, and ``bits`` the width of the
    output: a product of two int8 values has up to 15 bits, which an int8
    output cuts to its largest 8."""
    params = ProductParams(shift, bits, input_bits)
    recorder = _active.get()
    if recorder is None:
        return quant.product(a, b, params)
    return recorder.product(a, b, params)


def rotary(
    x: Tensor, cos: np.ndarray, sin: np.ndarray, *, shift: int, half: int, input_bits: int = 8
) -> Tensor:
    """Rotary position encoding of a (channels, height, width) tensor of
    ``input_bits`` bits: each channel paired with the one ``half`` after it,
    in runs of ``2 * half``, and rotated by the integers ``cos`` and ``sin``
    of its position, rescaled by ``shift`` and saturated to int8. See
    `quant.RotaryParams`."""
    params = RotaryParams(cos, sin, shift, half, input_bits)
    recorder = _active.get()
    if recorder is None:
        return quant.rotary(x, params)
    return recorder.rotary(x, params)


def embedding(ids: Tensor, rows: np.ndarray, *, pad: int | None = None) -> Tensor:
    """The rows of ``rows``, int8 of (vocabulary, channels), that the token
    ids name: int32 ids of (tokens,) give a (channels, 1, tokens) int8
    tensor. The ids are the model's input, and this is its first layer.

    ``pad`` is the padding token, for a padded model: the text is the ids
    before the first one, and every softmax is then padded. See
    `quant.text_length`."""
    layer = EmbeddingLayer(rows, pad)
    recorder = _active.get()
    if recorder is None:
        return quant.embedding(ids, layer)
    return recorder.embedding(ids, layer)


def layer_norm(x: Tensor, params: LayerNormParams) -> Tensor:
    """Layer normalization over the channels of each position of a (channels,
    height, width) int8 tensor: see `quant.LayerNormParams`, and
    `ptq.quantize_layer_norm` for the parameters a trained one calls for."""
    recorder = _active.get()
    if recorder is None:
        return quant.layer_norm(x, params)
    return recorder.layer_norm(x, params)


def concat(
    tensors: Sequence[Tensor], *, axis: str, shape: tuple[int, int] | None = None
) -> Tensor:
    """Two or more (channels, height, width) int8 tensors joined, in order.

    With ``axis="channels"`` they have one height and width. With
    ``axis="positions"`` they have as many channels, and any heights and
    widths: each channel has its positions from every tensor in turn, in
    row-major order. ``shape`` is then the output's height and width; left
    out, the positions are one row.

    Nothing is computed, so the tensors must be at one scale. A tensor may be
    joined to itself.
    """
    tensors = tuple(tensors)
    if any(not isinstance(x, Tensor) for x in tensors):
        raise QuantError("a join reads Tensors")
    layer = ConcatLayer(axis, shape)
    layer.output_shape([tuple(x.shape) for x in tensors])
    recorder = _active.get()
    if recorder is None:
        return quant.concat(tensors, layer)
    return recorder.concat(tensors, layer)


def take(
    x: Tensor, start: int, stop: int, *, axis: str, shape: tuple[int, int] | None = None
) -> Tensor:
    """The channels, or the positions, of a (channels, height, width) int8
    tensor from ``start`` up to but not including ``stop``. ``axis`` and
    ``shape`` are as for `concat`."""
    if not isinstance(x, Tensor):
        raise QuantError("taking a part reads a Tensor")
    layer = TakeLayer(axis, start, stop, shape)
    layer.output_shape(tuple(x.shape))
    recorder = _active.get()
    if recorder is None:
        return quant.take(x, layer)
    return recorder.take(x, layer)


def constant(value: np.ndarray, *, device: str | None = None) -> Tensor:
    """A (channels, height, width) int8 tensor that is the same for every
    input. It is part of the model, as a weight is, and other layers read it
    like any tensor.

    ``device`` matters only when the model is called outside of `export` and
    `run`, where a constant goes to the model input's device by itself.
    """
    layer = ConstantLayer(value)
    recorder = _active.get()
    if recorder is None:
        return Tensor(value, device=device)
    return recorder.constant(layer)


def activation(x: Tensor, table: np.ndarray) -> Tensor:
    """A table activation: ``y = table[x + 128]``."""
    recorder = _active.get()
    if recorder is None:
        return quant.activation(x, table)
    return recorder.activation(x, table)


def avg_pool2d(
    x: Tensor,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Average pooling of a (channels, height, width) int8 tensor. For global
    average pooling, give the tensor's height and width as the kernel.

    This is a convolution with constant weights, and is recorded, exported
    and proved as one: see `quant.avg_pool_params`. A window of a power-of-two
    number of elements gives the rounded average exactly; any other gives it
    to within one part in 127.
    """
    if not isinstance(x, Tensor) or len(x.shape) != 3:
        raise QuantError("average pooling reads a (channels, height, width) tensor")
    return conv2d(x, quant.avg_pool_params(int(x.shape[0]), kernel, stride, padding))


def argmax(x: Tensor, params: ArgmaxParams) -> Tensor:
    """The model's last layer, where its output is a choice: a dense layer
    at each position of a (channels, height, width) tensor, and for each
    position the index of the largest of its accumulators, the lowest among
    equals. For a language model, the token it picks at each position.

    The accumulators are compared as they are, with no rescale. What comes
    out is ids, an int32 Tensor of (height, width), which nothing in the
    model reads: see `quant.ArgmaxParams`.

    From a model of real numbers this is `real.argmax(real.conv2d(x, layer),
    axis=1)`. Here it is one function with the layer's weights, since the
    sums it compares are not a tensor of the integer model.
    """
    recorder = _active.get()
    if recorder is None:
        return quant.argmax(x, params)
    return recorder.argmax(x, params)


def max_pool2d(
    x: Tensor,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Max pooling of a (channels, height, width) int8 tensor: the largest
    element of each window. The stride defaults to the kernel. Padding does
    not count towards a maximum, and must be smaller than the kernel."""
    params = quant.MaxPoolParams(kernel, stride, padding)
    recorder = _active.get()
    if recorder is None:
        return quant.max_pool2d(x, params)
    return recorder.max_pool2d(x, params)


def flatten(x: Tensor) -> Tensor:
    """The same tensor as one dimension, elements in row-major order. Only
    the shape changes, so this is not a layer: nothing is proved about it."""
    recorder = _active.get()
    if recorder is None:
        return x.reshape(-1)
    return recorder.flatten(x)


def record(
    model: Callable[[Tensor], Tensor],
    x: Tensor,
    input_bits: int = 8,
    length: int | None = None,
) -> Recorder:
    """Runs ``model`` on ``x`` and returns what it did. ``input_bits`` is the
    width of ``x``, which is int16 where it is wide. ``length`` is the text's,
    for a part of a padded model that does not read the ids."""
    input_bits = quant.check_bits(input_bits, "the input's width")
    ids = isinstance(x, Tensor) and x.dtype == dtypes.int32 and len(x.shape) == 1
    held = isinstance(x, Tensor) and x.dtype == quant.tensor_dtype(input_bits)
    if not (ids and input_bits == 8 or held and len(x.shape) in (1, 3)):
        raise QuantError(
            "a model's input must be an int8 Tensor of one dimension, or of three: "
            "(channels, height, width), or int16 for a wide one; or token ids, an int32 "
            "Tensor of one"
        )
    if _active.get() is not None:
        raise QuantError("a model is already being recorded")
    recorder = Recorder(x, input_bits, length)
    token = _active.set(recorder)
    try:
        result = model(x)
    finally:
        _active.reset(token)
    if not recorder.ops:
        raise QuantError("the model applied no tinystark layer")
    if not isinstance(result, Tensor) or recorder.tensor_index(result) != len(recorder.ops):
        raise QuantError("the model must return the tensor its last layer produced, unchanged")
    recorder.result = result
    unread = recorder.unread()
    if unread:
        raise QuantError(
            f"the model computes {len(unread)} tensor(s) that nothing reads; every layer's "
            "output must be used, or be the model's output"
        )
    return recorder
