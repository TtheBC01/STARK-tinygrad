"""Evaluating an int8 model on a batch, to measure its accuracy.

Running a model for a proof takes one input at a time and keeps every value.
Measuring accuracy takes thousands of inputs and needs the outputs alone.
:func:`evaluate_batch` is the same integer arithmetic, a batch at a time,
for any model that can be exported. Tests hold it against the spec's numpy
reference.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes

from . import quant
from .export import Layer, ModelDescription
from .quant import (
    AddLayer,
    ConcatLayer,
    ConstantLayer,
    ConvLayer,
    DenseLayer,
    DotLayer,
    EmbeddingLayer,
    LayerNormLayer,
    ProductLayer,
    QuantError,
    RotaryLayer,
    SoftmaxLayer,
    TakeLayer,
    ArgmaxLayer,
)
from .trace import (
    activation,
    add,
    channel_dot,
    concat,
    constant,
    conv2d,
    embedding,
    flatten,
    layer_norm,
    linear,
    max_pool2d,
    product,
    rotary,
    softmax_average,
    take,
    argmax,
)

#: An operation as the functions here read it: its layer, and the tensors it
#: reads as indices. 0 is the model's input and ``k + 1`` the output of
#: operation ``k``.
Step = tuple[Layer, tuple[int, ...]]


def steps_of(ops: Sequence, input_name: str) -> list[Step]:
    """Operations that name their tensors, as steps."""
    index = {input_name: 0}
    steps = []
    for k, op in enumerate(ops):
        steps.append((op.layer, tuple(index[name] for name in op.inputs)))
        index[op.output] = k + 1
    return steps


def model_from_steps(steps: Sequence[Step]) -> Callable[[Tensor], Tensor]:
    """The model as a function made of the package's int8 layer functions,
    which `export` and `run` take like one written by hand."""
    identity = quant.identity_table()

    def model(x: Tensor) -> Tensor:
        values = [x]
        for layer, inputs in steps:
            if isinstance(layer, ConstantLayer):
                values.append(constant(layer.value, device=x.device))
                continue
            if isinstance(layer, EmbeddingLayer):
                values.append(embedding(values[inputs[0]], layer.rows, pad=layer.pad))
                continue
            h = values[inputs[0]]
            if isinstance(layer, ArgmaxLayer):
                # The model's last layer: ids, with no activation.
                values.append(argmax(h, layer.argmax))
                continue
            if isinstance(layer, DenseLayer):
                y = linear(h if len(h.shape) == 1 else flatten(h), layer.linear)
            elif isinstance(layer, ConvLayer):
                y = conv2d(h, layer.conv)
            elif isinstance(layer, AddLayer):
                other = values[inputs[1]]
                y = add(
                    h,
                    other,
                    input_shifts=layer.input_shifts,
                    shift=layer.shift,
                    input_bits=layer.input_bits,
                    bits=layer.bits,
                )
            elif isinstance(layer, DotLayer):
                y = channel_dot(
                    h, values[inputs[1]], shift=layer.dot.shift, groups=layer.dot.groups
                )
            elif isinstance(layer, SoftmaxLayer):
                softmax = layer.softmax
                y = softmax_average(
                    h,
                    values[inputs[1]],
                    softmax.weights,
                    shape=softmax.shape,
                    mask=softmax.mask,
                    padded=softmax.padded,
                    bits=softmax.bits,
                )
            elif isinstance(layer, ProductLayer):
                y = product(
                    h,
                    values[inputs[1]],
                    shift=layer.product.shift,
                    bits=layer.product.bits,
                    input_bits=layer.product.input_bits,
                )
            elif isinstance(layer, RotaryLayer):
                r = layer.rotary
                y = rotary(h, r.cos, r.sin, shift=r.shift, half=r.half, input_bits=r.input_bits)
            elif isinstance(layer, LayerNormLayer):
                y = layer_norm(h, layer.norm)
            elif isinstance(layer, ConcatLayer):
                y = concat([values[i] for i in inputs], axis=layer.axis, shape=layer.shape)
            elif isinstance(layer, TakeLayer):
                y = take(h, layer.start, layer.stop, axis=layer.axis, shape=layer.shape)
            else:
                pool = layer.pool
                y = max_pool2d(h, pool.kernel, pool.stride, pool.padding)
            if layer.table is not None and not np.array_equal(layer.table, identity):
                y = activation(y, layer.table)
            values.append(y)
        return values[-1]

    return model


def _windows(x: Tensor, kernel, stride, padding, pad_value: int) -> Tensor:
    """(n, c, h, w) to (n, c, oh, ow, kh, kw), by the pooling helper that
    `quant.conv_unfold` uses."""
    (ph, pw) = padding
    padded = x.pad(((0, 0), (0, 0), (ph, ph), (pw, pw)), value=pad_value)
    return padded._pool(kernel, stride)


def _accumulate(layer: Layer, inputs: list[Tensor], lengths: Tensor | None = None) -> Tensor:
    """What a layer rescales, or for a layer with no rescale the value
    before its activation, as int32. ``lengths`` are the texts' lengths, for
    a padded model."""
    h = inputs[0].cast(dtypes.int32)
    n = h.shape[0]

    def int32(a: np.ndarray) -> Tensor:
        return Tensor(a, device=h.device).cast(dtypes.int32)

    if isinstance(layer, DenseLayer):
        # (n, 1, k) * (outputs, k), summed over k.
        products = h.reshape(n, 1, layer.linear.n_in) * int32(layer.linear.weight)
        return products.sum(axis=2) + int32(layer.linear.bias)
    if isinstance(layer, ConvLayer):
        conv = layer.conv
        kh, kw = conv.kernel
        windows = _windows(h, conv.kernel, conv.stride, conv.padding, 0)
        oh, ow = windows.shape[2:4]
        groups, c_in, c_out = conv.groups, conv.weight.shape[1], conv.c_out // conv.groups
        windows = windows.reshape(n, groups, 1, c_in, oh, ow, kh, kw)
        weight = int32(conv.weight).reshape(1, groups, c_out, c_in, 1, 1, kh, kw)
        acc = (windows * weight).sum(axis=(3, 6, 7)).reshape(n, conv.c_out, oh, ow)
        return acc + int32(conv.bias).reshape(1, conv.c_out, 1, 1)
    if isinstance(layer, AddLayer):
        return quant.add_sum(inputs[0], inputs[1], layer.input_shifts, layer.input_bits)
    if isinstance(layer, DotLayer):
        # (n, groups, k, i, 1) * (n, groups, k, 1, j), summed over k.
        groups, pa, pb = layer.dot.output_shape(*(tuple(t.shape[1:]) for t in inputs))
        left = h.reshape(n, groups, -1, pa, 1)
        right = inputs[1].cast(dtypes.int32).reshape(n, groups, -1, 1, pb)
        return (left * right).sum(axis=2)
    if isinstance(layer, ProductLayer):
        return h * inputs[1].cast(dtypes.int32)
    if isinstance(layer, RotaryLayer):
        r = layer.rotary
        return int32(r.cos) * h + int32(r.sin) * quant.rotary_partner(h, r.half)
    if isinstance(layer, SoftmaxLayer):
        values = inputs[1].cast(dtypes.int32)
        channels, oh, ow = layer.softmax.output_shape(
            tuple(inputs[0].shape[1:]), tuple(values.shape[1:])
        )
        groups, queries, keys = inputs[0].shape[1:]
        keep = None
        if layer.softmax.padded:
            if lengths is None:
                raise QuantError("a padded softmax needs the texts' lengths")
            keep = quant.padded_keep(layer.softmax, queries, keys, lengths)
        weight = quant.softmax_weight_of(h, layer.softmax, axis=3, keep=keep)
        # (n, groups, k, 1, j) * (n, groups, 1, i, j), summed over the keys.
        products = values.reshape(n, groups, -1, 1, keys) * weight.unsqueeze(2)
        total = weight.sum(axis=3).unsqueeze(2)
        q = quant.rounded_quotient(products.sum(axis=4), total)
        return q.reshape(n, channels, oh, ow)
    if isinstance(layer, LayerNormLayer):
        return quant.layer_norm_quotient(inputs[0], layer.norm, axis=1)
    pool = layer.pool
    return _windows(h, pool.kernel, pool.stride, pool.padding, quant.INT8_MIN).max(axis=(4, 5))


def _move(layer: Layer, inputs: list[Tensor], x: Tensor) -> Tensor | None:
    """The output of a layer that computes nothing, for the batch ``x``. None
    for any other."""
    if isinstance(layer, ConcatLayer):
        return quant.concat(inputs, layer)
    if isinstance(layer, TakeLayer):
        return quant.take(inputs[0], layer)
    if isinstance(layer, ConstantLayer):
        value = Tensor(layer.value, device=x.device)
        return value.unsqueeze(0).expand(x.shape[0], *value.shape).contiguous()
    if isinstance(layer, EmbeddingLayer):
        return quant.embedding(inputs[0], layer)
    return None


def _argmax(layer: ArgmaxLayer, h: Tensor) -> Tensor:
    """A batch's choices, int32 of (n, height, width): `quant.argmax` for
    each of the batch."""
    choice = layer.argmax
    n, channels = int(h.shape[0]), choice.channels
    values = h.cast(dtypes.int32).reshape(n, 1, channels, -1)
    weight = Tensor(choice.weight, device=h.device).cast(dtypes.int32)
    bias = Tensor(choice.bias, device=h.device)
    # (1, choices, channels, 1) * (n, 1, channels, positions), over channels.
    acc = (weight.reshape(1, choice.choices, channels, 1) * values).sum(axis=2)
    acc = acc + bias.reshape(1, choice.choices, 1)
    index = Tensor(np.arange(choice.choices, dtype=np.int32), device=h.device)
    largest = acc.max(axis=1, keepdim=True)
    held = (acc == largest).where(index.reshape(1, choice.choices, 1), choice.choices)
    return held.min(axis=1).cast(dtypes.int32).reshape(n, *h.shape[2:])


def _shift(layer: Layer) -> int:
    if isinstance(layer, DenseLayer):
        return layer.linear.shift
    if isinstance(layer, ConvLayer):
        return layer.conv.shift
    if isinstance(layer, DotLayer):
        return layer.dot.shift
    if isinstance(layer, ProductLayer):
        return layer.product.shift
    if isinstance(layer, RotaryLayer):
        return layer.rotary.shift
    # A max pooling, a softmax and a layer normalization have none.
    return layer.shift if isinstance(layer, AddLayer) else 0


def _bits(layer: Layer) -> int:
    """The width of what a layer that computes writes."""
    if isinstance(layer, DenseLayer):
        return layer.linear.bits
    if isinstance(layer, ConvLayer):
        return layer.conv.bits
    if isinstance(layer, ProductLayer):
        return layer.product.bits
    if isinstance(layer, SoftmaxLayer):
        return layer.softmax.bits
    return layer.bits if isinstance(layer, AddLayer) else 8


def _activate(pre: Tensor, table: np.ndarray | None) -> Tensor:
    if table is None or np.array_equal(table, quant.identity_table()):
        return pre
    if len(table) != quant.ACTIVATION_TABLE_SIZE:
        return quant.activation(pre, table)
    if np.array_equal(table, quant.relu_table()):
        return pre.maximum(0)
    return quant.activation(pre, table)


def evaluate_steps(
    steps: Sequence[Step], x: Tensor, lengths: Tensor | None = None
) -> list[tuple[Tensor, Tensor]]:
    """Every operation on the int8 batch ``x``: the value it saturates, and
    its output. For one that computes nothing the two are the same. A padded
    model needs the texts' ``lengths``, int32 of (n,): see `lengths_of`."""
    return list(each_step(steps, x, lengths))


def each_step(steps: Sequence[Step], x: Tensor, lengths: Tensor | None = None):
    """`evaluate_steps` an operation at a time: yields each one's value
    before saturation and its output, and lets go of an output once no later
    operation reads it."""
    last = {t: k for k, (_, inputs) in enumerate(steps) for t in inputs}
    values, first = {0: x}, 0

    def let_go(k: int) -> None:
        for t in set(steps[k][1]):
            if last.get(t) == k:
                values.pop(t, None)

    if steps and isinstance(steps[0][0], EmbeddingLayer) and x.dtype == dtypes.int8:
        # The embedding was taken outside, in numpy, and ``x`` is its output.
        values[1] = x
        let_go(0)
        first = 1
        yield x, x
    for k, (layer, inputs) in enumerate(steps[first:], start=first):
        moved = _move(layer, [values[i] for i in inputs], x)
        if moved is not None:
            moved = moved.realize()
            values[k + 1] = moved
            let_go(k)
            yield moved, moved
            continue
        if isinstance(layer, ArgmaxLayer):
            ids = _argmax(layer, values[inputs[0]]).realize()
            values[k + 1] = ids
            let_go(k)
            yield ids, ids
            continue
        q = _accumulate(layer, [values[i] for i in inputs], lengths)
        shift = _shift(layer)
        q = (quant.rescale(q, shift) if shift else q).realize()
        bits = _bits(layer)
        # A wide tensor has an activation only after a dense layer's or a
        # convolution's rescale, by a table of its width.
        y = _activate(quant.saturate(q, bits), layer.table)
        y = y.realize()
        if y.dtype != quant.tensor_dtype(bits):
            raise QuantError(f"a layer gave {y.dtype} where {quant.tensor_dtype(bits)} was expected")
        values[k + 1] = y
        let_go(k)
        yield q, y


def embedder(layer: EmbeddingLayer) -> Callable[[np.ndarray], np.ndarray]:
    """The embedding of a batch of ids, in numpy: a gather from a table that
    may have millions of rows, which a compiled function cannot hold."""

    def embed(ids: np.ndarray) -> np.ndarray:
        rows = layer.rows[quant.check_ids(ids, layer.vocab)]
        return np.ascontiguousarray(rows.transpose(0, 2, 1)[:, :, None, :])

    return embed


def lengths_of(pad: int | None) -> Callable[[np.ndarray], np.ndarray] | None:
    """For a padded model, what gives a batch of ids' lengths; None for
    another."""
    if pad is None:
        return None
    return lambda ids: quant.text_lengths(np.asarray(ids), pad)


class Batched:
    """A function of a batch, compiled once for full batches. A smaller one,
    as the last may be, runs as it is.

    What a compiled call returns is overwritten by the next call, so it must
    be read before then.
    """

    def __init__(
        self,
        fn: Callable,
        batch: int,
        before: Callable | None = None,
        lengths: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.fn, self.batch, self.compiled = fn, batch, TinyJit(fn)
        #: What is done to a batch in numpy before it goes in: an embedding,
        #: which a compiled function cannot hold.
        self.before = before
        #: For a padded model, what gives the lengths of a batch of ids,
        #: which then go in as the function's second argument.
        self.lengths = lengths

    def __call__(self, x: np.ndarray, device: str | None = None):
        args = []
        if self.lengths is not None:
            args.append(Tensor(self.lengths(x), device=device).realize())
        if self.before is not None:
            x = self.before(x)
        part = Tensor(x, device=device).realize()
        return (self.compiled if part.shape[0] == self.batch else self.fn)(part, *args)


def evaluate_batch(
    description: ModelDescription,
    x: np.ndarray,
    *,
    batch: int = 100,
    device: str | None = None,
) -> np.ndarray:
    """The int8 outputs of a model for a batch of inputs, int8 or as wide as
    the model's input, of shape
    (n, *input shape). ``batch`` is how many go through at once. A model
    that ends in an argmax gives its ids, int32 of (n, height, width).

    This is for measuring a model. It proves nothing and keeps nothing: use
    `run` and `prove` for that. The outputs are the ones `run` gives.
    """
    ids = description.vocab is not None
    held = quant.numpy_dtype(description.input_bits)
    if not isinstance(x, np.ndarray) or (
        not np.issubdtype(x.dtype, np.integer) if ids else x.dtype != held
    ):
        raise QuantError(
            "a batch of inputs must be an "
            + ("integer numpy array of token ids" if ids else f"{np.dtype(held).name} numpy array")
        )
    if not ids and description.input_bits > 8:
        quant._check_int_array(x, description.input_bits, "a batch of inputs")
    if x.shape[1:] != description.input_shape or len(x) == 0:
        raise QuantError(
            f"a batch of inputs must have shape (n, {', '.join(map(str, description.input_shape))}), "
            f"got {x.shape}"
        )
    if batch < 1:
        raise QuantError("batch must be at least 1")
    steps = steps_of(description.ops, description.input_name)
    before = embedder(description.ops[0].layer) if ids else None
    outputs = Batched(
        lambda part, *lengths: evaluate_steps(steps, part, *lengths)[-1][1],
        batch,
        before,
        lengths_of(description.pad),
    )
    parts = (x[start : start + batch] for start in range(0, len(x), batch))
    return np.concatenate([outputs(part, device).numpy() for part in parts])
