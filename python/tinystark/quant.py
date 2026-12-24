"""Quantization spec v2.

This module defines the exact integer semantics that a proof certifies. It
holds two implementations of the same operations:

* The **numpy reference**, the functions ending in ``_ref``. It is normative:
  where it and any prose disagree, the prose is wrong. It is written to be
  obviously correct, not fast, and computes in int64 so that nothing can wrap.
* The **tinygrad implementation**, the functions without the suffix. It must
  agree with the reference bit for bit on every backend, and is what produces
  the witness.

Values
------
* Weights are int8 in [-128, 127]. Quantization is symmetric: the zero point
  is always 0. Since v2 the weights of a dense layer or a convolution may be
  wider: the layer has a weight width ``w`` of 8 to 16 bits, its weights are
  integers from ``-2**(w-1)`` to ``2**(w-1) - 1``, and they have one scale,
  as int8 weights do. Nothing else of a layer changes with it: the bound
  below is computed from the weights as they are.
* A tensor has a width ``b`` of 8 to 16 bits, and holds integers from
  ``-2**(b-1)`` to ``2**(b-1) - 1``. Most are int8, ``b = 8``, which is every
  tensor of spec v0. A wider one is written by a dense layer, a convolution,
  an add, a product, a softmax average of wide values, or a join or part of
  wide tensors, and read by a dense layer, a convolution, an add, a layer
  normalization, a product, a rotary, a softmax average as its values, or a
  join or part. Every other operation reads int8 alone, and a channel dot, a
  softmax's scores and a rotary's output are always int8.
* A tensor's scale is an integer ``f``, its number of fractional bits: real
  value = integer * 2**-f. It may be below zero since v1, for a tensor whose
  values pass what its width holds at scale 0.
* A bias is int32, stored at scale ``f_w + f_x`` so that it adds directly to
  the accumulator.
* An accumulator is an exact integer. The bound enforced by
  :func:`accumulator_bound` keeps it, and everything derived from it, below
  2**29 in absolute value. That is what lets the tinygrad implementation use
  int32 and the prover use a 31-bit field without either wrapping.

Operations
----------
* Linear: ``acc = b + sum_i w_i * x_i`` for each output element.
* Rescale by a shift ``s >= 1``: ``q = floor((acc + 2**(s-1)) / 2**s)``. The
  floor is toward negative infinity, so the effect is round-half-up.
* Saturate to the width ``b`` of the tensor written:
  ``y = min(max(q, -2**(b-1)), 2**(b-1) - 1)``, which for int8 is
  ``min(max(q, -128), 127)``.
* Activation: ``y = T[x + 128]`` for a 256-entry int8 table ``T``. A wide
  tensor has an activation only after the rescale of a dense layer or a
  convolution: ``y = T[x + 2**(b-1)]`` for a table of ``2**b`` entries of
  ``b`` bits, the width of the tensor written.
* Elementwise add of two tensors at the same scale: ``q = a + b``, then
  saturate.
* Elementwise add with shifts, for tensors at different scales or an output
  at another: ``acc = a * 2**s_a + b * 2**s_b``, then rescale by ``s >= 1``
  and saturate, as for a linear layer.
* Channel dot of two tensors: ``acc = sum_k a[k][i] * b[k][j]`` over the
  channels ``k`` of one group, for every position ``i`` of one tensor and
  ``j`` of the other, then rescale and saturate, as for a linear layer.
* Softmax average: for each row of scores, ``w_j = W[max - s_j]`` for a
  256-entry table ``W``, and for each channel of the values
  ``y = floor((2 * sum_j w_j * v_j + total) / (2 * total))`` with ``total``
  the sum of the row's weights: their weighted average, rounded half up. It
  is as wide as its values, and lies between the smallest and the largest.
  With a mask, which is part of the model, only the keys it keeps take
  part: the largest score, the weights and the total are over them alone.
  A padded softmax, in a model of text whose embedding has a padding token,
  also leaves out the keys at or after the text's length ``n``: query ``q``
  takes key ``k`` where the mask keeps it and ``k < n or k == q``. A query
  at or after ``n`` keeps its own key, so that it has one; nothing before
  ``n`` reads what it gives. See `text_length`.
* Product of two tensors: ``acc = a * b`` for each element, then rescale and
  saturate, as for a linear layer.
* Rotary: ``acc = cos * x + sin * x'`` for each element, where ``x'`` is the
  element at the same position of the channel paired with this one, and
  ``cos`` and ``sin`` are integers of the model, one for each element. Then
  rescale and saturate.
* Layer normalization: for the channels ``x_k`` of one position, scaled by
  integers ``a_k``, with ``m`` their sum, ``v = n * sum_k (a_k * x_k)**2 -
  m**2`` and ``d = (isqrt(v) + 1) * 2**s``: the quotient of
  ``(n * a_k * x_k - m) * g_k`` by ``d``, rounded half up, then saturate.
* Argmax: a dense layer at each position of a tensor, with no rescale,
  and for each position the index of its largest accumulator:
  ``y[p] = min {o : acc[o][p] >= acc[o'][p] for every o'}``, the lowest index
  among the largest, which is tinygrad's ``Tensor.argmax`` along the channels
  of the accumulators. It writes ids, as the model's input may be ids:
  integers from 0 to the number of its outputs less one, of (height, width).
  It is a model's last operation, and nothing in the model reads what it
  writes.
* Layer normalization of a wide tensor, since v1: as above with every
  ``a_k`` 1, but that where ``sigma = isqrt(v) + 1`` has more than 12 bits,
  it and the numerators are shifted right together by the position's
  ``t = bits(sigma) - 12``: ``sigma' = floor(sigma / 2**t)`` and
  ``N'_k = floor((n * x_k - m + 2**(t-1)) / 2**t)``, then the quotient of
  ``N'_k * g_k`` by ``d = sigma' * 2**s``, rounded half up, saturated to
  int8. See `wide_layer_norm_hints_ref`.

Four more compute nothing: joining tensors, taking part of one, a
constant, a tensor that is the same for every input, and an embedding, the
rows of a table of the model read by the token ids that are the model's
input. Their elements are other tensors' elements, or the model's own,
unchanged.

Token ids are the one input that is not int8: integers from 0 to the
vocabulary's size, read by an embedding and by nothing else. An embedding may
have a padding token. Its model is then padded: the text is the ids before the
first padding token, every id from there on must be the padding token, and
every softmax of the model is padded. Positions meet only in channel dots
read by those softmaxes, so the outputs at the text's positions are what the
model gives for the text alone.

A model that uses nothing of v1, no wide tensor and no scale below zero, is
a model of v0 and is described as one, so that its files are what they were.
In the same way a model with no weight wider than 8 bits is a model of v1 or
of v0, and only one that has such a weight is described as of v2.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from tinygrad import Tensor, dtypes

#: What a model with a wide tensor, and no weight wider than 8 bits, is
#: described as.
SPEC_ID = "tinystark-quant-v1"
#: What a model that uses nothing of v1 is described as.
SPEC_ID_V0 = "tinystark-quant-v0"
#: What a model with a weight wider than 8 bits is described as.
SPEC_ID_V2 = "tinystark-quant-v2"

INT8_MIN = -128
INT8_MAX = 127
#: Largest magnitude an int8 value can have. Note that it is 128, not 127.
INT8_ABS_MAX = 128
ACTIVATION_TABLE_SIZE = 256

#: A layer is accepted only if ``q_bits + shift <= MAX_RESCALE_BITS``. Both
#: sides of ``acc + 2**(s-1) = q * 2**s + r`` are then at most 2**29 in
#: absolute value, so their difference is below the field modulus 2**31 - 1
#: and equality in the field implies equality over the integers.
MAX_RESCALE_BITS = 30

#: The largest left shift an add may give an input. The sum of two int8
#: values shifted this far is at most 2**29 in size.
MAX_INPUT_SHIFT = 21

#: The widths a tensor may have, in bits: int8, which every tensor of v0 is,
#: up to 16 since v1.
MIN_BITS = 8
MAX_BITS = 16

#: The coarsest scale a tensor may have: since v1 a scale may be below zero.
MIN_SCALE = -24


class QuantError(ValueError):
    """A model or an input is outside what the quantization spec allows."""


def check_bits(bits, what: str = "a tensor's width") -> int:
    """``bits`` as an int, or an error if it is no width the spec allows."""
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool):
        raise QuantError(f"{what} must be an integer, got {bits!r}")
    if not MIN_BITS <= bits <= MAX_BITS:
        raise QuantError(f"{what} is from {MIN_BITS} to {MAX_BITS} bits, got {bits}")
    return int(bits)


def abs_max(bits: int) -> int:
    """The largest magnitude a value of ``bits`` bits can have: ``2**(b-1)``,
    reached by its smallest, as 128 is int8's."""
    return 1 << (check_bits(bits) - 1)


def int_range(bits: int) -> tuple[int, int]:
    """The smallest and the largest value of ``bits`` bits."""
    top = abs_max(bits)
    return -top, top - 1


def numpy_dtype(bits: int):
    """How a tensor of ``bits`` bits is held in numpy: int8, or int16."""
    return np.int8 if check_bits(bits) == 8 else np.int16


def tensor_dtype(bits: int):
    """How a tensor of ``bits`` bits is held in tinygrad: int8, or int16."""
    return dtypes.int8 if check_bits(bits) == 8 else dtypes.int16


# --------------------------------------------------------------------------
# Parameters and the accumulator bound
# --------------------------------------------------------------------------


def shift_from_scales(f_w: int, f_x: int, f_y: int) -> int:
    """The rescale shift for weights, input and output at the given scales."""
    for name, f in (("f_w", f_w), ("f_x", f_x), ("f_y", f_y)):
        _check_scale(name, f)
    shift = f_w + f_x - f_y
    if shift < 1:
        raise QuantError(f"shift f_w + f_x - f_y must be at least 1, got {shift}")
    return shift


@dataclass(frozen=True)
class AccumulatorBound:
    """Static bounds for one linear layer, computed from its actual weights."""

    #: Bound on |acc| over all output elements and all int8 inputs.
    abs_acc: int
    #: Bound on |acc + 2**(shift-1)|.
    abs_shifted: int
    #: Bound on |q|.
    abs_q: int
    #: B_q: the signed bit width the prover range-checks q to.
    q_bits: int
    shift: int


def accumulator_bound(
    weight: np.ndarray, bias: np.ndarray, shift: int, input_bits: int = 8, weight_bits: int = 8
) -> AccumulatorBound:
    """Computes the layer's static bounds, or raises if it cannot be proved.

    For each output element: ``A = 128 * sum|w_i| + |b|`` bounds ``|acc|``,
    because every ``|x_i| <= 128``; for an input of ``b`` bits, ``2**(b-1)``
    in place of 128. ``T = A + 2**(s-1)`` bounds the rescale's
    dividend, ``Q = ceil(T / 2**s)`` bounds ``|q|``, and ``B_q`` is the
    smallest signed width holding both ``Q`` and ``-Q``. The layer is refused
    unless ``B_q + s <= 30``.

    Weights are public and fixed, so the bound uses them instead of assuming
    every weight is extreme. That is also all a weight's width changes: a
    wider weight is a larger number in the same sum.
    """
    _check_weight_bias(weight, bias, weight_bits)
    _check_shift(shift)
    abs_w = np.abs(weight.astype(np.int64)).sum(axis=1)
    abs_b = np.abs(bias.astype(np.int64))
    # Python ints from here on: the bound itself must not be able to wrap.
    top = abs_max(input_bits)
    abs_acc = max(top * int(w) + int(b) for w, b in zip(abs_w, abs_b))
    return rescale_bound(abs_acc, shift)


def rescale_bound(abs_acc: int, shift: int, what: str = "layer") -> AccumulatorBound:
    """The bounds of a rescale by ``shift`` of a value of size at most
    ``abs_acc``, or an error if it cannot be proved."""
    _check_shift(shift)
    half = 1 << (shift - 1)
    abs_shifted = abs_acc + half
    abs_q = -((-abs_shifted) // (1 << shift))  # ceil
    q_bits = abs_q.bit_length() + 1
    if q_bits + shift > MAX_RESCALE_BITS:
        raise QuantError(
            f"{what} cannot be proved: q needs {q_bits} signed bits and the shift is "
            f"{shift}, total {q_bits + shift} > {MAX_RESCALE_BITS}. "
            f"|acc| can reach {abs_acc}. Reduce the fan-in, the weights or the bias."
        )
    return AccumulatorBound(
        abs_acc=abs_acc, abs_shifted=abs_shifted, abs_q=abs_q, q_bits=q_bits, shift=shift
    )


@dataclass(frozen=True)
class LinearParams:
    """One linear layer. Construction fails if the layer violates the spec, so
    every instance is safe to run in int32 and to prove in a 31-bit field."""

    #: Integers of ``weight_bits`` bits, held as int8 or int16, shape
    #: (n_out, n_in).
    weight: np.ndarray
    #: int32, shape (n_out,), at scale f_w + f_x.
    bias: np.ndarray
    #: The rescale shift s = f_w + f_x - f_y, at least 1.
    shift: int
    #: The widths of what it reads and of what it writes.
    input_bits: int = 8
    bits: int = 8
    #: The width of its weights: 8 for int8, more since v2.
    weight_bits: int = 8
    bound: AccumulatorBound = field(init=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_bits", check_bits(self.input_bits, "an input's width"))
        object.__setattr__(self, "bits", check_bits(self.bits, "an output's width"))
        object.__setattr__(self, "weight_bits", check_bits(self.weight_bits, "a weight's width"))
        bound = accumulator_bound(
            self.weight, self.bias, self.shift, self.input_bits, self.weight_bits
        )
        object.__setattr__(self, "bound", bound)

    @property
    def n_in(self) -> int:
        return self.weight.shape[1]

    @property
    def n_out(self) -> int:
        return self.weight.shape[0]


def _pair(value, what: str, minimum: int) -> tuple[int, int]:
    """A (height, width) pair of integers, each at least ``minimum``."""
    try:
        pair = (value, value) if isinstance(value, (int, np.integer)) else tuple(value)
    except TypeError:
        pair = ()
    if len(pair) != 2 or any(
        not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < minimum for v in pair
    ):
        raise QuantError(f"{what} must be one or two integers of at least {minimum}, got {value!r}")
    return (int(pair[0]), int(pair[1]))


@dataclass(frozen=True)
class ConvParams:
    """One 2-D convolution over a (channels, height, width) tensor, with
    zero padding. No dilation in version 0.

    A convolution is a linear layer applied at every output position: each
    output element is ``b + sum w_i * x_i`` over one window of the input. The
    accumulator bound is therefore the linear layer's, taken over the kernel
    of each output channel. Padding only removes terms, so it holds at the
    borders too.

    With ``groups`` g, the input channels and the output channels are each
    cut into g equal runs, and an output channel reads only the input
    channels of its own run. A depthwise convolution has a group for each
    input channel.
    """

    #: Integers of ``weight_bits`` bits, held as int8 or int16, shape
    #: (c_out, c_in / groups, kernel height, kernel width).
    weight: np.ndarray
    #: int32, shape (c_out,), at scale f_w + f_x.
    bias: np.ndarray
    #: The rescale shift s = f_w + f_x - f_y, at least 1.
    shift: int
    stride: tuple[int, int] = (1, 1)
    #: Zero padding added to both sides of the height and of the width.
    padding: tuple[int, int] = (0, 0)
    #: How many groups the channels are in. It divides the output channels.
    groups: int = 1
    #: The widths of what it reads and of what it writes.
    input_bits: int = 8
    bits: int = 8
    #: The width of its weights: 8 for int8, more since v2.
    weight_bits: int = 8
    bound: AccumulatorBound = field(init=False, compare=False)

    def __post_init__(self) -> None:
        weight = self.weight
        object.__setattr__(self, "weight_bits", check_bits(self.weight_bits, "a weight's width"))
        kind = numpy_dtype(self.weight_bits)
        if not isinstance(weight, np.ndarray) or weight.dtype != kind or weight.ndim != 4:
            raise QuantError(
                f"a convolution's weight of {self.weight_bits} bits must be a 4-D "
                f"{np.dtype(kind).name} numpy array"
            )
        if 0 in weight.shape:
            raise QuantError("a convolution's weight must have no empty dimension")
        groups = self.groups
        if not isinstance(groups, (int, np.integer)) or isinstance(groups, bool) or groups < 1:
            raise QuantError(f"groups must be a positive integer, got {groups!r}")
        if weight.shape[0] % groups:
            raise QuantError(
                f"a convolution's {groups} groups must divide its {weight.shape[0]} output channels"
            )
        object.__setattr__(self, "groups", int(groups))
        object.__setattr__(self, "stride", _pair(self.stride, "stride", 1))
        object.__setattr__(self, "padding", _pair(self.padding, "padding", 0))
        object.__setattr__(self, "input_bits", check_bits(self.input_bits, "an input's width"))
        object.__setattr__(self, "bits", check_bits(self.bits, "an output's width"))
        bound = accumulator_bound(
            self.matrix, self.bias, self.shift, self.input_bits, self.weight_bits
        )
        object.__setattr__(self, "bound", bound)

    @property
    def c_out(self) -> int:
        return self.weight.shape[0]

    @property
    def c_in(self) -> int:
        return self.weight.shape[1] * self.groups

    @property
    def kernel(self) -> tuple[int, int]:
        return (self.weight.shape[2], self.weight.shape[3])

    @property
    def matrix(self) -> np.ndarray:
        """The weights as a (c_out, c_in / groups * kh * kw) matrix: one row
        per output channel, one column per element of the window it reads."""
        return self.weight.reshape(self.c_out, -1)

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, int, int]:
        """The shape of the output for an input of shape (c_in, h, w)."""
        if len(input_shape) != 3 or input_shape[0] != self.c_in:
            raise QuantError(
                f"a convolution with {self.c_in} input channels cannot read a tensor of "
                f"shape {tuple(input_shape)}"
            )
        spatial = []
        for size, k, s, p in zip(input_shape[1:], self.kernel, self.stride, self.padding):
            if size + 2 * p < k:
                raise QuantError("the kernel is larger than the padded input")
            spatial.append((size + 2 * p - k) // s + 1)
        return (self.c_out, spatial[0], spatial[1])


# --------------------------------------------------------------------------
# Add
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AddParams:
    """The shifts of an elementwise add.

    With all three 0 the add is of two tensors at one scale:
    ``y = saturate(a + b)``.

    Otherwise each input is shifted left by its own input shift, which
    brings two tensors at different scales to one, and the sum is rescaled
    by ``shift``, which must then be at least 1:
    ``y = saturate(rescale(a * 2**s_a + b * 2**s_b, shift))``. The sum is an
    accumulator like a layer's, and the same bound applies to it.
    """

    input_shifts: tuple[int, int] = (0, 0)
    shift: int = 0
    #: The widths of the two inputs and of the output.
    input_bits: tuple[int, int] = (8, 8)
    bits: int = 8
    #: The bounds of the rescale. None when there is none.
    bound: AccumulatorBound | None = field(init=False, compare=False)

    def __post_init__(self) -> None:
        def integer(value) -> bool:
            return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

        try:
            shifts = tuple(self.input_shifts)
        except TypeError:
            shifts = ()
        if len(shifts) != 2 or not all(integer(s) and s >= 0 for s in shifts):
            raise QuantError(
                f"an add has two input shifts of 0 or more, got {self.input_shifts!r}"
            )
        if not integer(self.shift) or self.shift < 0:
            raise QuantError(f"an add's shift is 0 or more, got {self.shift!r}")
        shifts = (int(shifts[0]), int(shifts[1]))
        object.__setattr__(self, "input_shifts", shifts)
        object.__setattr__(self, "shift", int(self.shift))
        try:
            widths = tuple(self.input_bits)
        except TypeError:
            widths = ()
        if len(widths) != 2:
            raise QuantError(f"an add has two input widths, got {self.input_bits!r}")
        widths = tuple(check_bits(b, "an input's width") for b in widths)
        object.__setattr__(self, "input_bits", widths)
        object.__setattr__(self, "bits", check_bits(self.bits, "an output's width"))
        if shifts == (0, 0) and self.shift == 0:
            object.__setattr__(self, "bound", None)
            return
        if max(shifts) > MAX_INPUT_SHIFT:
            raise QuantError(f"an add's input shifts are at most {MAX_INPUT_SHIFT}")
        if self.shift == 0:
            raise QuantError(
                "an add that shifts an input must rescale by a shift of at least 1"
            )
        # Each input is at most 2**(b-1) in size: 128 for an int8.
        abs_acc = abs_max(widths[0]) * (1 << shifts[0]) + abs_max(widths[1]) * (1 << shifts[1])
        object.__setattr__(self, "bound", rescale_bound(abs_acc, self.shift, "add"))

    @property
    def scaled(self) -> bool:
        """Whether the add shifts and rescales."""
        return self.bound is not None


# --------------------------------------------------------------------------
# Channel dot
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DotParams:
    """The dot product, over the channels, of every position of one tensor
    with every position of another. In a transformer these are the attention
    scores, of queries with keys.

    Both tensors have shape (channels, height, width), with the same
    channels; a position is one (height, width). With ``groups`` g the
    channels are cut into g equal runs, each with scores of its own: the
    attention heads. The output has shape (groups, positions of the first,
    positions of the second).

    Neither side is fixed by the model, so the accumulator bound takes both
    at their largest: ``128 * 128`` for each channel of a group.
    """

    channels: int
    #: The rescale shift s = f_a + f_b - f_y, at least 1.
    shift: int
    #: How many groups the channels are in. It divides the channels.
    groups: int = 1
    bound: AccumulatorBound = field(init=False, compare=False)

    def __post_init__(self) -> None:
        for what, value in (("channels", self.channels), ("groups", self.groups)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise QuantError(f"{what} must be a positive integer, got {value!r}")
            object.__setattr__(self, what, int(value))
        if self.channels % self.groups:
            raise QuantError(
                f"a channel dot's {self.groups} groups must divide its {self.channels} channels"
            )
        _check_shift(self.shift)
        object.__setattr__(self, "shift", int(self.shift))
        abs_acc = INT8_ABS_MAX * INT8_ABS_MAX * (self.channels // self.groups)
        object.__setattr__(self, "bound", rescale_bound(abs_acc, self.shift, "channel dot"))

    def output_shape(
        self, a_shape: tuple[int, ...], b_shape: tuple[int, ...]
    ) -> tuple[int, int, int]:
        """The shape of the output for inputs of shape (channels, h, w)."""
        for shape in (a_shape, b_shape):
            if len(shape) != 3 or shape[0] != self.channels:
                raise QuantError(
                    f"a channel dot over {self.channels} channels cannot read a tensor of "
                    f"shape {tuple(shape)}"
                )
        (_, ha, wa), (_, hb, wb) = a_shape, b_shape
        return (self.groups, int(ha * wa), int(hb * wb))


# --------------------------------------------------------------------------
# Softmax average
# --------------------------------------------------------------------------

#: Entries of a softmax's weight table: one for each distance between two
#: int8 scores.
SOFTMAX_WEIGHTS = 256
#: The largest weight.
SOFTMAX_WEIGHT_MAX = 255
#: The most scores in a row of a softmax of int8 values. The sums of so many
#: weights and products keep the division's equation below the prover's
#: field size.
MAX_SOFTMAX_KEYS = 1 << 13


def max_softmax_keys(bits: int) -> int:
    """The most scores in a row of a softmax whose values have ``bits`` bits:
    half as many for each bit past 8, so that the weighted sums stay below
    2**28 as they do for int8 values."""
    return MAX_SOFTMAX_KEYS >> (check_bits(bits, "the values' width") - 8)


def validate_softmax_weights(weights: np.ndarray) -> None:
    if (
        not isinstance(weights, np.ndarray)
        or weights.dtype != np.uint8
        or weights.shape != (SOFTMAX_WEIGHTS,)
    ):
        raise QuantError("a softmax's weights must be a uint8 numpy array of shape (256,)")
    if weights[0] == 0:
        raise QuantError("the weight of a row's largest score must be at least 1")


def softmax_weights(scale: int, temperature: float = 1.0) -> np.ndarray:
    """The weights of a softmax over scores at scale ``scale``: the entry for
    a score ``d`` below the largest is ``floor(255 * exp(-d * 2**-scale /
    temperature) + 0.5)``, computed in float64.

    For attention with heads of ``k`` channels the temperature is
    ``sqrt(k)``. The scale may be negative here: the scores are read as they
    are, and only these weights depend on what they mean. The result is data,
    as an activation table is: the stored weights are what a proof is about.
    """
    if not isinstance(scale, (int, np.integer)) or isinstance(scale, bool):
        raise QuantError(f"a scale is an integer, got {scale!r}")
    if not np.isfinite(temperature) or temperature <= 0:
        raise QuantError(f"a temperature is above zero, got {temperature!r}")
    distance = np.arange(SOFTMAX_WEIGHTS, dtype=np.float64) * 2.0 ** -int(scale)
    weights = np.floor(SOFTMAX_WEIGHT_MAX * np.exp(-distance / temperature) + 0.5)
    return weights.astype(np.uint8)


@dataclass(frozen=True, eq=False)
class SoftmaxParams:
    """Softmax and the product after it: an average of values, weighted by
    the exponentials of scores.

    It reads scores of shape (groups, queries, keys), as a channel dot
    writes them, and values of shape (channels, h, w) with a position for
    each key. The channels are cut into ``groups`` equal runs, and each run
    is averaged with its own scores. The output has the values' channels and
    a position for each query.

    The probabilities of a softmax are never rounded: the output is the
    rounded quotient of two exact sums. An average of values of ``bits`` bits
    has as many, so nothing saturates, and the output has the values' scale
    and width. The scores are int8.
    """

    #: uint8, shape (256,): the weight of a score by its distance below the
    #: largest of its row. See `softmax_weights`.
    weights: np.ndarray
    #: The height and width of the output, whose product is the number of
    #: queries.
    shape: tuple[int, int]
    #: uint8, shape (queries, keys), 1 where a query may attend to a key and
    #: 0 where it may not; the same for every group. None: every key.
    mask: np.ndarray | None = None
    #: Whether the keys at or after the text's length are left out, in a
    #: padded model. See `keep`.
    padded: bool = False
    #: The width of the values, and of the average.
    bits: int = 8

    def __post_init__(self) -> None:
        validate_softmax_weights(self.weights)
        object.__setattr__(self, "bits", check_bits(self.bits, "the values' width"))
        if not isinstance(self.padded, (bool, np.bool_)):
            raise QuantError("a softmax's padded is True or False")
        object.__setattr__(self, "padded", bool(self.padded))
        object.__setattr__(self, "shape", _pair(self.shape, "shape", 1))
        if self.mask is not None:
            mask = self.mask
            if isinstance(mask, np.ndarray) and mask.dtype == np.bool_:
                mask = mask.astype(np.uint8)
            if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2:
                raise QuantError("a softmax's mask is a uint8 numpy array of (queries, keys)")
            if mask.max(initial=0) > 1:
                raise QuantError("a softmax's mask holds only 0 and 1")
            if not mask.any(axis=1).all():
                raise QuantError("a softmax's mask must keep at least one key for every query")
            object.__setattr__(self, "mask", mask)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SoftmaxParams):
            return NotImplemented
        if (self.mask is None) != (other.mask is None):
            return False
        same_mask = self.mask is None or np.array_equal(self.mask, other.mask)
        return (
            same_mask
            and self.padded == other.padded
            and self.bits == other.bits
            and self.shape == other.shape
            and np.array_equal(self.weights, other.weights)
        )

    def keep(self, queries: int, keys: int, length: int | None = None) -> np.ndarray:
        """Which keys each query attends to, as booleans of (queries, keys).
        A padded softmax needs the text's ``length``, and keeps for query
        ``q`` the keys before it and ``q`` itself; another takes none."""
        fixed = np.ones((queries, keys), dtype=bool) if self.mask is None else self.mask.astype(bool)
        if not self.padded:
            if length is not None:
                raise QuantError("a softmax that is not padded takes no text length")
            return fixed
        if queries != keys:
            raise QuantError("a padded softmax has a query for each key: attention of a text to itself")
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or not 1 <= length <= keys:
            raise QuantError(f"a padded softmax needs the text's length, from 1 to {keys}, got {length!r}")
        k = np.arange(keys)
        return fixed & ((k[None, :] < length) | (k[None, :] == k[:, None]))

    def output_shape(
        self, scores_shape: tuple[int, ...], values_shape: tuple[int, ...]
    ) -> tuple[int, int, int]:
        if len(scores_shape) != 3 or len(values_shape) != 3:
            raise QuantError(
                "a softmax reads (groups, queries, keys) scores and (channels, height, width) "
                f"values, not tensors of shape {tuple(scores_shape)} and {tuple(values_shape)}"
            )
        (groups, queries, keys), (channels, h, w) = scores_shape, values_shape
        if channels % groups:
            raise QuantError(
                f"a softmax's {groups} groups must divide its values' {channels} channels"
            )
        if h * w != keys:
            raise QuantError(
                f"a softmax over {keys} scores needs values at as many positions, not {h} x {w}"
            )
        if keys > max_softmax_keys(self.bits):
            raise QuantError(
                f"a softmax of values of {self.bits} bits has at most "
                f"{max_softmax_keys(self.bits)} scores in a row"
            )
        if self.shape[0] * self.shape[1] != queries:
            raise QuantError(
                f"a softmax with {queries} rows of scores cannot write a tensor of height and "
                f"width {self.shape}"
            )
        if self.mask is not None and self.mask.shape != (queries, keys):
            raise QuantError(
                f"a softmax's mask has shape {self.mask.shape}, and its scores are "
                f"{queries} queries by {keys} keys"
            )
        if self.padded:
            if queries != keys:
                raise QuantError(
                    "a padded softmax has a query for each key: attention of a text to itself"
                )
            if self.mask is not None and not np.diagonal(self.mask).all():
                raise QuantError("a padded softmax's mask keeps each query's own key")
        return (int(channels), *self.shape)


# --------------------------------------------------------------------------
# Layer normalization
# --------------------------------------------------------------------------

#: The sum of the squares of a position's scaled channels is below two to
#: this, and that times the number of channels below two to the next.
NORM_SQUARES_BITS = 30
NORM_VARIANCE_BITS = 36
#: Both sides of a layer normalization's division are at most this.
NORM_DIVISION_MAX = 2**30 - 2

#: A layer normalization of a wide tensor brings each position's divisor
#: below two to this, shifting it and the numerators right together where it
#: is larger. Twelve bits leave the quotient a relative error below 2**-11 and
#: the gains room for about ten bits.
WIDE_NORM_DIVISOR_BITS = 12
#: For a wide tensor, ``n * sum x**2 - m**2`` is below two to this. It is wider
#: than the field: the prover holds it in limbs.
WIDE_NORM_VARIANCE_BITS = 52


@dataclass(frozen=True)
class NormBound:
    """What a layer normalization's values can reach, for any input of its
    width."""

    #: Bound on the root.
    root: int
    #: Bound on the size of the division's numerator.
    numerator: int
    #: The width the prover range-checks the division to.
    bits: int
    #: For a wide tensor, the most a position's divisor and numerators are
    #: shifted right by. 0 for int8, which is never shifted.
    position_shift: int = 0


def _check_norm_shift(shift) -> None:
    if not isinstance(shift, (int, np.integer)) or isinstance(shift, bool) or not 0 <= shift < 30:
        raise QuantError(f"a layer normalization's shift is from 0 to 29, got {shift!r}")


def layer_norm_bound(scale: np.ndarray, gain: np.ndarray, shift: int) -> NormBound:
    """The static bounds of a layer normalization of an int8 tensor, or an
    error if it cannot be proved. They use the actual scales and gains."""
    _check_norm_shift(shift)
    # Python ints: the bound itself must not be able to wrap.
    a, g, n = [int(v) for v in scale], [int(v) for v in gain], len(scale)
    total, squares = sum(a), sum(v * v for v in a)
    largest = INT8_ABS_MAX**2 * squares
    if largest >= 2**NORM_SQUARES_BITS or n * largest >= 2**NORM_VARIANCE_BITS:
        raise QuantError(
            f"a layer normalization of {n} channels whose scales' squares add up to {squares} "
            "cannot be proved. Reduce the scales"
        )
    root = math.isqrt(n * largest)
    # How far one channel can be from the sum of them all, where it is in
    # the sum too.
    numerator = max(abs(gk) * INT8_ABS_MAX * ((n - 2) * ak + total) for ak, gk in zip(a, g))
    reach = 2 * numerator + 258 * ((root + 1) << int(shift))
    if reach > NORM_DIVISION_MAX:
        raise QuantError(
            f"a layer normalization cannot be proved: its division can reach {reach}, more than "
            f"{NORM_DIVISION_MAX}. Reduce the gains and the shift together"
        )
    return NormBound(root=root, numerator=numerator, bits=reach.bit_length())


def wide_layer_norm_bound(gain: np.ndarray, shift: int, input_bits: int) -> NormBound:
    """The static bounds of a layer normalization of a tensor of
    ``input_bits`` bits, or an error if it cannot be proved.

    With ``n`` channels each at most ``2**(b-1)`` in size, ``n * sum x**2 -
    m**2`` is at most ``n**2 * 2**(2b-2)``. A numerator is at most
    ``sqrt((n-1) * v)``, since no channel is further from the mean than
    ``sqrt(n-1)`` standard deviations, and the divisor is above ``sqrt(v)``:
    so after the position's shift a numerator is below ``sqrt(n-1) *
    2**12 + 1``, whatever the input. The gains and the shift must keep the
    division's two sides below `NORM_DIVISION_MAX`.
    """
    _check_norm_shift(shift)
    n, top = len(gain), abs_max(input_bits)
    variance = n * n * top * top
    if variance >= 1 << WIDE_NORM_VARIANCE_BITS:
        raise QuantError(
            f"a layer normalization of {n} channels of {input_bits} bits cannot be proved: its "
            f"variance can need more than {WIDE_NORM_VARIANCE_BITS} bits"
        )
    root = math.isqrt(variance)
    position_shift = max(0, (root + 1).bit_length() - WIDE_NORM_DIVISOR_BITS)
    # Python ints: the bound itself must not be able to wrap.
    per_gain = math.isqrt((n - 1) << (2 * WIDE_NORM_DIVISOR_BITS)) + 2
    numerator = max(abs(int(g)) for g in gain) * per_gain
    reach = 2 * numerator + 258 * ((1 << WIDE_NORM_DIVISOR_BITS) << int(shift))
    if reach > NORM_DIVISION_MAX:
        raise QuantError(
            f"a layer normalization cannot be proved: its division can reach {reach}, more than "
            f"{NORM_DIVISION_MAX}. Reduce the gains and the shift together"
        )
    return NormBound(
        root=root, numerator=numerator, bits=reach.bit_length(), position_shift=position_shift
    )


@dataclass(frozen=True, eq=False)
class LayerNormParams:
    """Layer normalization over the channels of each position of a
    (channels, height, width) tensor.

    Each channel has two integers. ``scale`` is what its values are
    multiplied by to be at one scale with the others': it lets a tensor keep
    a few unusually large channels at a coarser scale than the rest. All 1,
    it changes nothing. ``gain / 2**shift`` is the normalization's learned
    gain, times ``2**f`` for an output at scale ``f``. The learned offset is
    not here: it goes into the bias of the layer that reads the output.

    `ptq.quantize_layer_norm` computes these. The scale of the input does not
    matter, because normalizing removes it.

    With ``input_bits`` above 8 it normalizes a wide tensor: every scale is
    1, and a position whose divisor is wide is shifted, as
    `wide_layer_norm_hints_ref` says. Its output is int8 either way.
    """

    #: int32, shape (channels,), each at least 1.
    scale: np.ndarray
    #: int32, shape (channels,).
    gain: np.ndarray
    shift: int
    #: The width of what it reads.
    input_bits: int = 8
    bound: NormBound = field(init=False)

    def __post_init__(self) -> None:
        for what, array in (("scale", self.scale), ("gain", self.gain)):
            if not isinstance(array, np.ndarray) or array.dtype != np.int32 or array.ndim != 1:
                raise QuantError(f"a layer normalization's {what} must be a 1-D int32 numpy array")
        if self.scale.shape != self.gain.shape or self.scale.size == 0:
            raise QuantError("a layer normalization has a scale and a gain for each channel")
        if self.scale.min() < 1 or self.scale.max() >= 1 << 16:
            raise QuantError("a layer normalization's scales are between 1 and 65535")
        object.__setattr__(self, "input_bits", check_bits(self.input_bits, "an input's width"))
        if self.wide:
            if (self.scale != 1).any():
                raise QuantError("a layer normalization of a wide tensor has every scale 1")
            bound = wide_layer_norm_bound(self.gain, self.shift, self.input_bits)
        else:
            bound = layer_norm_bound(self.scale, self.gain, self.shift)
        object.__setattr__(self, "bound", bound)
        object.__setattr__(self, "shift", int(self.shift))

    @classmethod
    def wide_of(cls, gain: np.ndarray, shift: int, input_bits: int) -> LayerNormParams:
        """A layer normalization of a wide tensor: every scale 1."""
        return cls(np.ones(np.shape(gain), dtype=np.int32), gain, shift, input_bits)

    @property
    def wide(self) -> bool:
        """Whether it reads a wide tensor."""
        return self.input_bits > 8

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LayerNormParams):
            return NotImplemented
        return (
            self.shift == other.shift
            and self.input_bits == other.input_bits
            and np.array_equal(self.scale, other.scale)
            and np.array_equal(self.gain, other.gain)
        )

    @property
    def channels(self) -> int:
        return len(self.scale)

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, int, int]:
        if len(input_shape) != 3 or input_shape[0] != self.channels:
            raise QuantError(
                f"a layer normalization of {self.channels} channels cannot read a tensor of "
                f"shape {tuple(input_shape)}"
            )
        return tuple(int(n) for n in input_shape)


# --------------------------------------------------------------------------
# Max pooling
# --------------------------------------------------------------------------

#: The most elements a max pooling's window may have. The prover's table for
#: a pooling has a handful of columns for each.
MAX_POOL_WINDOW = 256


@dataclass(frozen=True)
class MaxPoolParams:
    """One 2-D max pooling over a (channels, height, width) tensor.

    Each output element is the largest element of one window of its channel.
    A window element that falls on padding does not count, so padding must be
    smaller than the kernel: then every window has an element that does.
    There is no rescale, and the output has the input's scale.
    """

    kernel: tuple[int, int]
    #: Left out, the stride is the kernel: windows that do not overlap.
    stride: tuple[int, int] | None = None
    padding: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        kernel = _pair(self.kernel, "kernel", 1)
        stride = kernel if self.stride is None else _pair(self.stride, "stride", 1)
        padding = _pair(self.padding, "padding", 0)
        if padding[0] >= kernel[0] or padding[1] >= kernel[1]:
            raise QuantError("a max pooling's padding must be smaller than its kernel")
        if kernel[0] * kernel[1] > MAX_POOL_WINDOW:
            raise QuantError(f"a max pooling's window has at most {MAX_POOL_WINDOW} elements")
        object.__setattr__(self, "kernel", kernel)
        object.__setattr__(self, "stride", stride)
        object.__setattr__(self, "padding", padding)

    @property
    def window(self) -> int:
        """Elements of one window."""
        return self.kernel[0] * self.kernel[1]

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, int, int]:
        """The shape of the output for an input of shape (channels, h, w)."""
        if len(input_shape) != 3:
            raise QuantError(
                "a max pooling reads a (channels, height, width) tensor, not one of shape "
                f"{tuple(input_shape)}"
            )
        spatial = []
        for size, k, s, p in zip(input_shape[1:], self.kernel, self.stride, self.padding):
            if size + 2 * p < k:
                raise QuantError("the kernel is larger than the padded input")
            spatial.append((size + 2 * p - k) // s + 1)
        return (int(input_shape[0]), spatial[0], spatial[1])


# --------------------------------------------------------------------------
# Joining tensors, taking part of one, and constants
# --------------------------------------------------------------------------

#: A (channels, height, width) tensor is a matrix of channels by positions.
#: These say along which of the two tensors are joined or cut.
CHANNELS, POSITIONS = "channels", "positions"


def _check_axis(axis: str, shape: tuple[int, int] | None) -> tuple[int, int] | None:
    if axis not in (CHANNELS, POSITIONS):
        raise QuantError(f"an axis is {CHANNELS!r} or {POSITIONS!r}, got {axis!r}")
    if shape is None:
        return None
    if axis == CHANNELS:
        raise QuantError("a shape is for new positions; along the channels they stay as they are")
    return _pair(shape, "shape", 1)


def _arranged(shape: tuple[int, int] | None, positions: int) -> tuple[int, int]:
    """The height and width of an output of that many positions: one row,
    unless the model says otherwise."""
    if shape is None:
        return (1, positions)
    if shape[0] * shape[1] != positions:
        raise QuantError(f"{positions} positions cannot have height and width {shape}")
    return shape


def _matrix_shape(shape: tuple[int, ...], what: str) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise QuantError(f"{what} reads (channels, height, width) tensors, not {tuple(shape)}")
    return tuple(int(n) for n in shape)


@dataclass(frozen=True)
class ConcatLayer:
    """Two or more tensors joined, in order, by their channels or by their
    positions. They must be at one scale: nothing is computed."""

    axis: str
    #: The height and width of the output, where positions are joined. Left
    #: out, its positions are one row.
    shape: tuple[int, int] | None = None
    #: A join has no activation. Give it to the layers that are joined.
    table: ClassVar[None] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _check_axis(self.axis, self.shape))

    def output_shape(self, shapes: Sequence[tuple[int, ...]]) -> tuple[int, int, int]:
        shapes = [_matrix_shape(shape, "a join") for shape in shapes]
        if len(shapes) < 2:
            raise QuantError("a join reads two tensors or more")
        channels, h, w = shapes[0]
        if self.axis == CHANNELS:
            if any(shape[1:] != (h, w) for shape in shapes):
                raise QuantError("tensors joined by their channels must have one height and width")
            return (sum(shape[0] for shape in shapes), h, w)
        if any(shape[0] != channels for shape in shapes):
            raise QuantError("tensors joined by their positions must have as many channels")
        return (channels, *_arranged(self.shape, sum(a * b for _, a, b in shapes)))


@dataclass(frozen=True)
class TakeLayer:
    """The channels, or the positions, of a tensor from ``start`` up to but not
    including ``stop``."""

    axis: str
    start: int
    stop: int
    #: As a join's.
    shape: tuple[int, int] | None = None
    table: ClassVar[None] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _check_axis(self.axis, self.shape))
        for name in ("start", "stop"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
                raise QuantError(f"{name} must be a non-negative integer, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.start >= self.stop:
            raise QuantError(f"there is nothing from {self.start} up to {self.stop}")

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, int, int]:
        channels, h, w = _matrix_shape(input_shape, "taking a part")
        whole = channels if self.axis == CHANNELS else h * w
        if self.stop > whole:
            raise QuantError(f"cannot take up to {self.stop} of {whole} {self.axis}")
        taken = self.stop - self.start
        if self.axis == CHANNELS:
            return (taken, h, w)
        return (channels, *_arranged(self.shape, taken))


@dataclass(frozen=True, eq=False)
class ConstantLayer:
    """A tensor that is part of the model: the same for every input."""

    #: int8, shape (channels, height, width).
    value: np.ndarray
    table: ClassVar[None] = None

    def __post_init__(self) -> None:
        value = self.value
        if not isinstance(value, np.ndarray) or value.dtype != np.int8:
            raise QuantError("a constant must be an int8 numpy array")
        if value.ndim != 3 or value.size == 0:
            raise QuantError(f"a constant has shape (channels, height, width), got {value.shape}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConstantLayer):
            return NotImplemented
        return np.array_equal(self.value, other.value)


# --------------------------------------------------------------------------
# Product, rotary and embedding
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductParams:
    """The product of two tensors of one shape, element by element, rescaled
    and saturated: a gated feed-forward layer's gate.

    Neither side is fixed by the model, so the bound takes both at their
    largest: ``128 * 128`` for two int8 inputs, ``2**(a-1) * 2**(b-1)`` for
    inputs of ``a`` and ``b`` bits.
    """

    #: The rescale shift s = f_a + f_b - f_y, at least 1.
    shift: int
    #: The width of what it writes.
    bits: int = 8
    #: The widths of the two tensors it reads.
    input_bits: tuple[int, int] = (8, 8)
    bound: AccumulatorBound = field(init=False, compare=False)

    def __post_init__(self) -> None:
        _check_shift(self.shift)
        object.__setattr__(self, "shift", int(self.shift))
        object.__setattr__(self, "bits", check_bits(self.bits, "an output's width"))
        widths = tuple(self.input_bits) if isinstance(self.input_bits, (tuple, list)) else ()
        if len(widths) != 2:
            raise QuantError(f"a product has two input widths, got {self.input_bits!r}")
        widths = tuple(check_bits(b, "an input's width") for b in widths)
        object.__setattr__(self, "input_bits", widths)
        abs_acc = abs_max(widths[0]) * abs_max(widths[1])
        object.__setattr__(self, "bound", rescale_bound(abs_acc, self.shift, "product"))

    def output_shape(
        self, a_shape: tuple[int, ...], b_shape: tuple[int, ...]
    ) -> tuple[int, ...]:
        if tuple(a_shape) != tuple(b_shape):
            raise QuantError(
                f"a product reads two tensors of one shape, not {tuple(a_shape)} and "
                f"{tuple(b_shape)}"
            )
        return tuple(int(n) for n in a_shape)


#: The largest magnitude of a rotary's integers: they have 15 bits and a sign.
ROTARY_MAX = (1 << 15) - 1


def rotary_partners(channels: int, half: int) -> np.ndarray:
    """For each channel, the channel it is paired with: in each run of
    ``2 * half`` channels, the first half with the second, in order."""
    if half < 1 or channels % (2 * half):
        raise QuantError(f"a rotary pairs runs of {2 * half} channels, and has {channels}")
    c = np.arange(channels)
    return np.where(c % (2 * half) < half, c + half, c - half)


@dataclass(frozen=True, eq=False)
class RotaryParams:
    """A rotation of each pair of channels, by an angle for each position:
    ``acc = cos * x + sin * x'``, where ``x'`` is the paired channel's
    element at the same position, then rescale and saturate.

    ``cos`` and ``sin`` are int32 of the input's shape, at most ``ROTARY_MAX``
    in size, and part of the model as weights are. For a rotation by ``a``,
    the first of a pair has ``-sin(a)`` and the second ``+sin(a)``: the sign
    is in the integers. Nothing here requires them to be a rotation.
    """

    cos: np.ndarray
    sin: np.ndarray
    #: The rescale shift s = f_x + f_c - f_y, at least 1, where ``f_c`` is
    #: the integers' scale.
    shift: int
    #: Channels are paired in runs of ``2 * half``: channel ``i`` of a run
    #: with channel ``i + half``. A head's channels, for attention.
    half: int
    #: The width of what it reads. What it writes is int8, which a channel
    #: dot reads.
    input_bits: int = 8
    bound: AccumulatorBound = field(init=False)

    def __post_init__(self) -> None:
        for name in ("cos", "sin"):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.dtype != np.int32 or a.ndim != 3:
                raise QuantError(f"a rotary's {name} is an int32 numpy array of (channels, h, w)")
            if a.size and np.abs(a.astype(np.int64)).max() > ROTARY_MAX:
                raise QuantError(f"a rotary's {name} is at most {ROTARY_MAX} in size")
        if self.cos.shape != self.sin.shape:
            raise QuantError("a rotary's cos and sin have one shape")
        if not isinstance(self.half, (int, np.integer)) or isinstance(self.half, bool):
            raise QuantError(f"half must be an integer, got {self.half!r}")
        object.__setattr__(self, "half", int(self.half))
        rotary_partners(self.cos.shape[0], self.half)
        _check_shift(self.shift)
        object.__setattr__(self, "shift", int(self.shift))
        object.__setattr__(self, "input_bits", check_bits(self.input_bits, "an input's width"))
        largest = np.abs(self.cos.astype(np.int64)) + np.abs(self.sin.astype(np.int64))
        abs_acc = abs_max(self.input_bits) * int(largest.max(initial=0))
        object.__setattr__(self, "bound", rescale_bound(abs_acc, self.shift, "rotary"))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RotaryParams):
            return NotImplemented
        return (
            (self.shift, self.half, self.input_bits) == (other.shift, other.half, other.input_bits)
            and np.array_equal(self.cos, other.cos)
            and np.array_equal(self.sin, other.sin)
        )

    def output_shape(self, x_shape: tuple[int, ...]) -> tuple[int, ...]:
        if tuple(x_shape) != self.cos.shape:
            raise QuantError(
                f"a rotary for tensors of shape {self.cos.shape} cannot read one of shape "
                f"{tuple(x_shape)}"
            )
        return self.cos.shape


#: The most ids an argmax may write and scores it may compare, both as a
#: table's rows: 2**26.
MAX_ARGMAX_SCORES = 1 << 26


@dataclass(frozen=True)
class ArgmaxParams:
    """The model's last layer, where its output is a choice: a dense layer
    applied at each position of a (channels, height, width) tensor, and for
    each position the index of the largest of its accumulators, the lowest
    index among equals. In tinygrad, a convolution of one by one and
    ``Tensor.argmax(axis=0)`` of its sums; `real.argmax` is how a model of
    real numbers says so.

    The accumulators are compared as they are. There is no rescale, so no
    shift, and what the layer writes has no scale: it is ids, from 0 to
    ``choices - 1``, one for each position.

    The bound is the one every accumulator has, with no rescale's rounding
    added: ``A = 2**(b-1) * sum|w| + |bias|`` over the rows is below 2**29.
    Two accumulators then differ by less than 2**30, and their difference is
    the same number in the prover's 31-bit field as over the integers.
    """

    #: Integers of ``weight_bits`` bits, held as int8 or int16, shape
    #: (choices, channels).
    weight: np.ndarray
    #: int32, shape (choices,), at the accumulators' scale.
    bias: np.ndarray
    #: The width of what it reads, and of its weights.
    input_bits: int = 8
    weight_bits: int = 8
    #: The bound on any accumulator's size.
    abs_acc: int = field(init=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_bits", check_bits(self.input_bits, "an input's width"))
        object.__setattr__(self, "weight_bits", check_bits(self.weight_bits, "a weight's width"))
        _check_weight_bias(self.weight, self.bias, self.weight_bits)
        if self.weight.shape[0] < 2:
            raise QuantError("an argmax chooses among two outputs or more")
        rows = np.abs(self.weight.astype(np.int64)).sum(axis=1)
        offsets = np.abs(self.bias.astype(np.int64))
        top = abs_max(self.input_bits)
        abs_acc = max(top * int(w) + int(b) for w, b in zip(rows, offsets))
        if abs_acc >= 1 << (MAX_RESCALE_BITS - 1):
            raise QuantError(
                f"an argmax cannot be proved: |acc| can reach {abs_acc}, and it must stay below "
                f"2**{MAX_RESCALE_BITS - 1}. Reduce the fan-in, the weights or the bias."
            )
        object.__setattr__(self, "abs_acc", abs_acc)

    @property
    def choices(self) -> int:
        """How many outputs it chooses among: a vocabulary's size."""
        return int(self.weight.shape[0])

    @property
    def channels(self) -> int:
        return int(self.weight.shape[1])

    @property
    def difference_bits(self) -> int:
        """The width the prover checks a difference of two accumulators to."""
        return max((2 * self.abs_acc).bit_length(), 1)

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, int]:
        """One id for each position of an input of (channels, height, width):
        (height, width), the shape `Tensor.argmax(axis=0)` gives of scores of
        (choices, height, width)."""
        if len(input_shape) != 3 or input_shape[0] != self.channels:
            raise QuantError(
                f"an argmax of {self.channels} channels cannot read a tensor of shape "
                f"{tuple(input_shape)}"
            )
        positions = int(input_shape[1]) * int(input_shape[2])
        if positions * self.choices > MAX_ARGMAX_SCORES:
            raise QuantError(
                f"an argmax compares at most {MAX_ARGMAX_SCORES} scores, and "
                f"{self.choices} at each of {positions} positions is more"
            )
        return (int(input_shape[1]), int(input_shape[2]))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArgmaxParams):
            return NotImplemented
        return (
            (self.input_bits, self.weight_bits) == (other.input_bits, other.weight_bits)
            and np.array_equal(self.weight, other.weight)
            and np.array_equal(self.bias, other.bias)
        )

    __hash__ = None


#: The most entries an embedding's table may have: as any table, 2**26.
MAX_EMBEDDING_ENTRIES = 1 << 26


@dataclass(frozen=True, eq=False)
class EmbeddingLayer:
    """The rows of a table read by token ids: for ids of shape (tokens,), a
    tensor of (channels, 1, tokens) whose column ``t`` is row ``ids[t]``.

    It computes nothing, as a constant does. Its table is part of the model.
    """

    #: int8, shape (vocabulary, channels).
    rows: np.ndarray
    #: The padding token's id, in a padded model; None in another. See
    #: `text_length`.
    pad: int | None = None
    table: ClassVar[None] = None

    def __post_init__(self) -> None:
        rows = self.rows
        if not isinstance(rows, np.ndarray) or rows.dtype != np.int8 or rows.ndim != 2:
            raise QuantError("an embedding's rows are an int8 numpy array of (vocabulary, channels)")
        if rows.size == 0 or rows.size > MAX_EMBEDDING_ENTRIES:
            raise QuantError(
                f"an embedding has 1 to {MAX_EMBEDDING_ENTRIES} entries, not {rows.size}"
            )
        if self.pad is not None:
            if isinstance(self.pad, bool) or not isinstance(self.pad, (int, np.integer)):
                raise QuantError("an embedding's padding token is an id")
            if not 0 <= self.pad < rows.shape[0]:
                raise QuantError(f"an embedding's padding token is an id from 0 to {rows.shape[0] - 1}")
            object.__setattr__(self, "pad", int(self.pad))

    @property
    def vocab(self) -> int:
        return int(self.rows.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmbeddingLayer):
            return NotImplemented
        return self.pad == other.pad and np.array_equal(self.rows, other.rows)

    def output_shape(self, ids_shape: tuple[int, ...]) -> tuple[int, int, int]:
        if len(ids_shape) != 1:
            raise QuantError(f"an embedding reads ids of shape (tokens,), not {tuple(ids_shape)}")
        return (int(self.rows.shape[1]), 1, int(ids_shape[0]))


def check_ids(ids: np.ndarray, vocab: int) -> np.ndarray:
    """Token ids as int64, refused unless each is below ``vocab``."""
    if not isinstance(ids, np.ndarray) or not np.issubdtype(ids.dtype, np.integer):
        raise QuantError("token ids are an integer numpy array")
    ids = ids.astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= vocab):
        raise QuantError(f"token ids are from 0 to {vocab - 1}")
    return ids


def text_length(ids: np.ndarray, pad: int) -> int:
    """The length of the text that the token ids of (tokens,) hold, in a
    padded model whose padding token is ``pad``: the number of ids before the
    first padding token. Refused unless every id from there on is the
    padding token, and the text has at least one."""
    return int(text_lengths(np.asarray(ids).reshape(1, -1), pad)[0])


def text_lengths(ids: np.ndarray, pad: int) -> np.ndarray:
    """`text_length` of each row of a batch of ids of (n, tokens), as
    int32 of (n,)."""
    if not isinstance(ids, np.ndarray) or not np.issubdtype(ids.dtype, np.integer) or ids.ndim != 2:
        raise QuantError("token ids are an integer numpy array of (n, tokens)")
    padding = ids == pad
    lengths = np.where(padding.any(axis=1), padding.argmax(axis=1), ids.shape[1])
    after = np.arange(ids.shape[1])[None, :] >= lengths[:, None]
    if (padding != after).any():
        raise QuantError(
            f"a padded text's ids are its tokens, then the padding token {pad} to the end, "
            "and the padding token is nowhere else"
        )
    if (lengths < 1).any():
        raise QuantError("a padded text has at least one token")
    return lengths.astype(np.int32)


# --------------------------------------------------------------------------
# Average pooling
# --------------------------------------------------------------------------


def avg_pool_scale(window: int) -> tuple[int, int]:
    """The multiplier ``m`` and shift ``s`` of an average over ``window``
    elements: ``y = saturate(floor((m * sum + 2**(s-1)) / 2**s))``.

    The spec has power-of-two scales only, so an average is a sum times
    ``m / 2**s``:

    - A window of ``2**k`` elements has ``m = 1`` and ``s = k``. That is the
      average exactly, rounded half up.
    - Any other window has the largest ``s`` with ``2**s <= 127 * window``,
      and ``m = round(2**s / window)``, which is between 64 and 127. Then
      ``m / 2**s`` is ``1 / window`` to within one part in 127: 0.49% high
      for a window of 49, 0.20% high for 9.
    """
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window < 2:
        raise QuantError(f"an average is over at least 2 elements, got {window!r}")
    window = int(window)
    if window & (window - 1) == 0:
        return 1, window.bit_length() - 1
    shift = (INT8_MAX * window).bit_length() - 1
    multiplier = (2**shift + window // 2) // window
    return multiplier, shift


def avg_pool_params(
    channels: int,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> ConvParams:
    """Average pooling of a (channels, height, width) tensor, as the
    convolution it is: each output channel reads its own input channel with
    the weight ``m`` of [`avg_pool_scale`] at every element of the window,
    there is no bias, and the shift is that function's ``s``.

    It is not a new operation. It is proved, exported and run as a
    convolution with a group for each channel, and its weights, one for each
    element of each channel's window, are the model's like any others. The
    stride is the kernel unless given. Padding is zero padding and counts in
    the average: the divisor is always the window.
    """
    if not isinstance(channels, (int, np.integer)) or isinstance(channels, bool) or channels < 1:
        raise QuantError(f"channels must be a positive integer, got {channels!r}")
    kh, kw = _pair(kernel, "kernel", 1)
    multiplier, shift = avg_pool_scale(kh * kw)
    weight = np.full((channels, 1, kh, kw), multiplier, dtype=np.int8)
    return ConvParams(
        weight,
        np.zeros(channels, dtype=np.int32),
        shift,
        (kh, kw) if stride is None else stride,
        padding,
        groups=int(channels),
    )


def _check_scale(name: str, f: int) -> None:
    if not isinstance(f, (int, np.integer)) or isinstance(f, bool) or f < MIN_SCALE:
        raise QuantError(f"{name} must be an integer of at least {MIN_SCALE}, got {f!r}")


def _check_shift(shift: int) -> None:
    if not isinstance(shift, (int, np.integer)) or isinstance(shift, bool) or shift < 1:
        raise QuantError(f"shift must be an integer of at least 1, got {shift!r}")


def _check_weight_bias(weight: np.ndarray, bias: np.ndarray, weight_bits: int = 8) -> None:
    """Weights of ``weight_bits`` bits are held as `numpy_dtype` holds a
    tensor of that width, int8 or int16, and every one is within the width:
    an int16 array says nothing by itself of a width of 9 to 15."""
    kind = numpy_dtype(check_bits(weight_bits, "a weight's width"))
    if not isinstance(weight, np.ndarray) or weight.dtype != kind or weight.ndim != 2:
        raise QuantError(
            f"weight of {weight_bits} bits must be a 2-D {np.dtype(kind).name} numpy array of "
            "shape (n_out, n_in)"
        )
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        raise QuantError("weight must have at least one row and one column")
    low, high = int_range(weight_bits)
    if weight.min() < low or weight.max() > high:
        raise QuantError(f"a weight is outside its width of {weight_bits} bits, {low} to {high}")
    if not isinstance(bias, np.ndarray) or bias.dtype != np.int32 or bias.shape != weight.shape[:1]:
        raise QuantError("bias must be an int32 numpy array of shape (n_out,)")


def _check_int8_array(x: np.ndarray, what: str) -> None:
    # The dtype is checked, never converted: a silent cast is how a value that
    # is not int8 would slip into a statement about int8 values.
    if not isinstance(x, np.ndarray) or x.dtype != np.int8:
        raise QuantError(f"{what} must be an int8 numpy array")


def _check_int_array(x: np.ndarray, bits: int, what: str) -> None:
    """An array of ``bits`` bits: int8, or int16 with every value within the
    width, which int16 alone does not say."""
    if bits == 8:
        _check_int8_array(x, what)
        return
    if not isinstance(x, np.ndarray) or x.dtype != np.int16:
        raise QuantError(f"{what} must be an int16 numpy array, for a tensor of {bits} bits")
    low, high = int_range(bits)
    if x.size and (int(x.min()) < low or int(x.max()) > high):
        raise QuantError(f"{what} has values outside {bits} bits")


def bits_of(x: np.ndarray | Tensor) -> int:
    """The width of the type an array or a tensor is held in: 8 for int8,
    16 for int16. A tensor of 9 to 15 bits is held as int16 too."""
    if isinstance(x, Tensor):
        widths = {dtypes.int8: 8, dtypes.int16: 16}
    else:
        widths = {np.dtype(np.int8): 8, np.dtype(np.int16): 16}
    if x.dtype not in widths:
        raise QuantError(f"a tensor is int8, or int16 where it is wide, not {x.dtype}")
    return widths[x.dtype]


# --------------------------------------------------------------------------
# Activation tables
# --------------------------------------------------------------------------


def validate_table(table: np.ndarray, bits: int = 8) -> None:
    """An activation table for a tensor of ``bits`` bits: int8 of 256
    entries, or for a wide one int16 of ``2**bits`` entries of ``bits``
    bits."""
    bits = check_bits(bits, "a table's width")
    if bits == 8:
        if (
            not isinstance(table, np.ndarray)
            or table.dtype != np.int8
            or table.shape != (ACTIVATION_TABLE_SIZE,)
        ):
            raise QuantError("an activation table must be an int8 numpy array of shape (256,)")
        return
    if not isinstance(table, np.ndarray) or table.dtype != np.int16 or table.shape != (1 << bits,):
        raise QuantError(
            f"an activation table of {bits} bits must be an int16 numpy array of shape ({1 << bits},)"
        )
    _check_int_array(table, bits, "an activation table")


def table_bits(table: np.ndarray) -> int:
    """The width of the tensors a valid activation table maps: 8 for 256
    entries, ``b`` for ``2**b``."""
    size = int(np.shape(table)[0]) if np.ndim(table) == 1 else 0
    bits = size.bit_length() - 1
    if size < ACTIVATION_TABLE_SIZE or size != 1 << bits or bits > MAX_BITS:
        raise QuantError("an activation table has 2**b entries, for b of 8 to 16")
    validate_table(table, bits)
    return bits


def relu_table() -> np.ndarray:
    """T[x + 128] = max(x, 0)."""
    x = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    return np.maximum(x, 0).astype(np.int8)


def identity_table() -> np.ndarray:
    """T[x + 128] = x: a layer with no activation."""
    return np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64).astype(np.int8)


def table_from_function(
    fn: Callable[[float], float], f_in: int, f_out: int, bits: int = 8
) -> np.ndarray:
    """Builds the table of a real function for input scale f_in and output
    scale f_out, for tensors of ``bits`` bits.

    ``T[x + 2**(b-1)] = saturate(floor(fn(x * 2**-f_in) * 2**f_out + 0.5))``,
    computed in float64. The result is data: the stored values are what a
    proof is about, so a table built on another machine with a slightly
    different ``fn`` is simply a different model.
    """
    _check_scale("f_in", f_in)
    _check_scale("f_out", f_out)
    low, high = int_range(bits)
    values = []
    for x in range(low, high + 1):
        real = float(fn(x * 2.0**-f_in)) * 2.0**f_out
        if not np.isfinite(real):
            raise QuantError(f"activation function is not finite at x = {x}")
        values.append(min(max(int(np.floor(real + 0.5)), low), high))
    return np.array(values, dtype=numpy_dtype(bits))


# --------------------------------------------------------------------------
# The numpy reference (normative)
# --------------------------------------------------------------------------


def linear_accumulate_ref(x: np.ndarray, params: LinearParams) -> np.ndarray:
    """acc = b + sum_i w_i * x_i. Input int8 of shape (..., n_in), or of the
    layer's input width; output int64 of shape (..., n_out)."""
    _check_int_array(x, params.input_bits, "x")
    if x.shape[-1:] != (params.n_in,):
        raise QuantError(f"x has last dimension {x.shape[-1:]}, expected ({params.n_in},)")
    x64 = x.astype(np.int64)
    w64 = params.weight.astype(np.int64)
    return x64 @ w64.T + params.bias.astype(np.int64)


def conv_accumulate_ref(x: np.ndarray, params: ConvParams) -> np.ndarray:
    """acc = b + sum w * window, for every output channel and position.
    Input int8 of shape (c_in, h, w); output int64 of shape (c_out, oh, ow).

    Written as the definition: a loop over output positions, each taking its
    window from the zero-padded input. It shares nothing with the unfold the
    tinygrad implementation and the exporter use.
    """
    _check_int_array(x, params.input_bits, "x")
    c_out, oh, ow = params.output_shape(x.shape)
    (kh, kw), (sh, sw), (ph, pw) = params.kernel, params.stride, params.padding
    padded = np.zeros((x.shape[0], x.shape[1] + 2 * ph, x.shape[2] + 2 * pw), dtype=np.int64)
    padded[:, ph : ph + x.shape[1], pw : pw + x.shape[2]] = x
    w64 = params.weight.astype(np.int64)
    acc = np.empty((c_out, oh, ow), dtype=np.int64)
    # The channels of one group: how many it reads and how many it writes.
    reads, writes = params.c_in // params.groups, c_out // params.groups
    for oy in range(oh):
        for ox in range(ow):
            window = padded[:, oy * sh : oy * sh + kh, ox * sw : ox * sw + kw]
            for g in range(params.groups):
                outputs = slice(g * writes, (g + 1) * writes)
                own = window[g * reads : (g + 1) * reads]
                acc[outputs, oy, ox] = (w64[outputs] * own).sum(axis=(1, 2, 3))
    return acc + params.bias.astype(np.int64)[:, None, None]


def conv2d_ref(x: np.ndarray, params: ConvParams) -> np.ndarray:
    """Convolution, rescale and saturate."""
    q = rescale_ref(conv_accumulate_ref(x, params), params.shift)
    return saturate_ref(q, params.bits)


def avg_pool2d_ref(
    x: np.ndarray,
    kernel: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> np.ndarray:
    """Average pooling by its definition: for each channel and each window
    of the zero-padded input, the sum of the window times ``m / 2**s``,
    rounded half up and saturated. Input and output int8, shapes
    (channels, height, width).

    It shares the scale with [`avg_pool_params`] and nothing else: no
    convolution, no weights.
    """
    _check_int8_array(x, "x")
    if x.ndim != 3:
        raise QuantError("average pooling reads a (channels, height, width) tensor")
    kh, kw = _pair(kernel, "kernel", 1)
    sh, sw = (kh, kw) if stride is None else _pair(stride, "stride", 1)
    ph, pw = _pair(padding, "padding", 0)
    multiplier, shift = avg_pool_scale(kh * kw)
    channels, height, width = x.shape
    if height + 2 * ph < kh or width + 2 * pw < kw:
        raise QuantError("the kernel is larger than the padded input")
    padded = np.zeros((channels, height + 2 * ph, width + 2 * pw), dtype=np.int64)
    padded[:, ph : ph + height, pw : pw + width] = x
    oh, ow = (height + 2 * ph - kh) // sh + 1, (width + 2 * pw - kw) // sw + 1
    out = np.empty((channels, oh, ow), dtype=np.int64)
    for c in range(channels):
        for oy in range(oh):
            for ox in range(ow):
                total = int(padded[c, oy * sh : oy * sh + kh, ox * sw : ox * sw + kw].sum())
                # Floor division: Python's // rounds toward minus infinity.
                out[c, oy, ox] = (multiplier * total + (1 << (shift - 1))) // (1 << shift)
    return np.clip(out, INT8_MIN, INT8_MAX).astype(np.int8)


def argmax_accumulate_ref(x: np.ndarray, params: ArgmaxParams) -> np.ndarray:
    """acc[o][p] = b[o] + sum_c w[o][c] * x[c][p]: every output's accumulator
    at every position, int64 of (choices, positions). The positions are the
    input's in row-major order."""
    _check_int_array(x, params.input_bits, "x")
    height, width = params.output_shape(x.shape)
    x64 = x.astype(np.int64).reshape(params.channels, height * width)
    return params.weight.astype(np.int64) @ x64 + params.bias.astype(np.int64)[:, None]


def argmax_of_ref(acc: np.ndarray) -> np.ndarray:
    """For each column of ``acc``, of (choices, positions), the lowest index
    among its largest: int32 of (positions,). Written as the definition, the
    smallest of the indices that hold the largest, and not with a library's
    argmax, whose choice among equals is its own."""
    choices = acc.shape[0]
    index = np.arange(choices, dtype=np.int64)[:, None]
    held = np.where(acc == acc.max(axis=0, keepdims=True), index, choices)
    return held.min(axis=0).astype(np.int32)


def argmax_ref(x: np.ndarray, params: ArgmaxParams) -> np.ndarray:
    """For each position, the lowest index among its largest accumulators:
    int32 of (height, width)."""
    return argmax_of_ref(argmax_accumulate_ref(x, params)).reshape(x.shape[1:])


def max_pool2d_ref(x: np.ndarray, params: MaxPoolParams) -> np.ndarray:
    """Max pooling by its definition: for each channel and each window, the
    largest of the window's elements that are inside the input. Input and
    output int8, shapes (channels, height, width)."""
    _check_int8_array(x, "x")
    channels, oh, ow = params.output_shape(x.shape)
    (kh, kw), (sh, sw), (ph, pw) = params.kernel, params.stride, params.padding
    _, height, width = x.shape
    out = np.empty((channels, oh, ow), dtype=np.int8)
    for c in range(channels):
        for oy in range(oh):
            for ox in range(ow):
                # The window's rows and columns, cut off at the input's edge.
                top, left = oy * sh - ph, ox * sw - pw
                rows = slice(max(top, 0), min(top + kh, height))
                cols = slice(max(left, 0), min(left + kw, width))
                out[c, oy, ox] = x[c, rows, cols].max()
    return out


def rescale_ref(acc: np.ndarray, shift: int) -> np.ndarray:
    """q = floor((acc + 2**(s-1)) / 2**s), in int64."""
    _check_shift(shift)
    if not isinstance(acc, np.ndarray) or acc.dtype != np.int64:
        raise QuantError("acc must be an int64 numpy array")
    return np.floor_divide(acc + (1 << (shift - 1)), 1 << shift)


def saturate_ref(q: np.ndarray, bits: int = 8) -> np.ndarray:
    """y = min(max(q, -128), 127), as int8; or to ``bits`` bits, as int16."""
    if not isinstance(q, np.ndarray) or q.dtype != np.int64:
        raise QuantError("q must be an int64 numpy array")
    low, high = int_range(bits)
    return np.clip(q, low, high).astype(numpy_dtype(bits))


def linear_ref(x: np.ndarray, params: LinearParams) -> np.ndarray:
    """Linear, rescale and saturate."""
    q = rescale_ref(linear_accumulate_ref(x, params), params.shift)
    return saturate_ref(q, params.bits)


def activation_ref(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """y = T[x + 128], or for a table of ``2**b`` entries T[x + 2**(b-1)],
    with ``x`` of ``b`` bits."""
    bits = table_bits(table)
    _check_int_array(x, bits, "x")
    return table[x.astype(np.int64) + abs_max(bits)]


def add_sum_ref(
    a: np.ndarray,
    b: np.ndarray,
    input_shifts: tuple[int, int] = (0, 0),
    input_bits: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """``a * 2**s_a + b * 2**s_b`` in int64: the value an add saturates, or
    with shifts the accumulator it rescales."""
    _check_int_array(a, input_bits[0], "a")
    _check_int_array(b, input_bits[1], "b")
    if a.shape != b.shape:
        raise QuantError(f"add needs equal shapes in v0, got {a.shape} and {b.shape}")
    s_a, s_b = input_shifts
    return a.astype(np.int64) * (1 << s_a) + b.astype(np.int64) * (1 << s_b)


def add_ref(
    a: np.ndarray,
    b: np.ndarray,
    input_shifts: tuple[int, int] = (0, 0),
    shift: int = 0,
    input_bits: tuple[int, int] = (8, 8),
    bits: int = 8,
) -> np.ndarray:
    """Elementwise add, saturated. With no shifts the two tensors are at one
    scale and their sum is saturated as it is. With shifts each input is
    shifted left by its own, and the sum is rescaled by ``shift`` first."""
    params = AddParams(input_shifts, shift, input_bits, bits)
    total = add_sum_ref(a, b, params.input_shifts, params.input_bits)
    q = rescale_ref(total, params.shift) if params.scaled else total
    return saturate_ref(q, params.bits)


def channel_dot_accumulate_ref(a: np.ndarray, b: np.ndarray, params: DotParams) -> np.ndarray:
    """acc = sum_k a[k][i] * b[k][j] over the channels of each group, in
    int64. Inputs int8 of shape (channels, h, w), each with its own h and w.

    Written as the definition: a loop over the output's elements.
    """
    _check_int8_array(a, "a")
    _check_int8_array(b, "b")
    groups, pa, pb = params.output_shape(a.shape, b.shape)
    terms = params.channels // groups
    a64 = a.astype(np.int64).reshape(params.channels, pa)
    b64 = b.astype(np.int64).reshape(params.channels, pb)
    acc = np.empty((groups, pa, pb), dtype=np.int64)
    for g in range(groups):
        own = slice(g * terms, (g + 1) * terms)
        for i in range(pa):
            for j in range(pb):
                acc[g, i, j] = (a64[own, i] * b64[own, j]).sum()
    return acc


def channel_dot_sums(a: np.ndarray, b: np.ndarray, params: DotParams) -> np.ndarray:
    """What `channel_dot_accumulate_ref` gives, without its loops: for the
    self-check of a long text, whose scores are millions. It is not the
    reference: a test holds it to that. In int64, which numpy multiplies
    exactly."""
    _check_int8_array(a, "a")
    _check_int8_array(b, "b")
    groups, pa, pb = params.output_shape(a.shape, b.shape)
    terms = params.channels // groups
    left = a.astype(np.int64).reshape(groups, terms, pa).transpose(0, 2, 1)
    return left @ b.astype(np.int64).reshape(groups, terms, pb)


def channel_dot_ref(a: np.ndarray, b: np.ndarray, params: DotParams) -> np.ndarray:
    """Channel dot, rescale and saturate."""
    return saturate_ref(rescale_ref(channel_dot_accumulate_ref(a, b, params), params.shift))


def product_accumulate_ref(a: np.ndarray, b: np.ndarray, params: ProductParams) -> np.ndarray:
    """acc = a * b, element by element, in int64."""
    _check_int_array(a, params.input_bits[0], "a")
    _check_int_array(b, params.input_bits[1], "b")
    params.output_shape(a.shape, b.shape)
    return a.astype(np.int64) * b.astype(np.int64)


def product_ref(a: np.ndarray, b: np.ndarray, params: ProductParams) -> np.ndarray:
    """Product, rescale and saturate."""
    q = rescale_ref(product_accumulate_ref(a, b, params), params.shift)
    return saturate_ref(q, params.bits)


def rotary_accumulate_ref(x: np.ndarray, params: RotaryParams) -> np.ndarray:
    """acc = cos * x + sin * x', in int64. Written as the definition: a loop
    over the channels."""
    _check_int_array(x, params.input_bits, "x")
    params.output_shape(x.shape)
    partners = rotary_partners(x.shape[0], params.half)
    x64 = x.astype(np.int64)
    cos, sin = params.cos.astype(np.int64), params.sin.astype(np.int64)
    acc = np.empty(x.shape, dtype=np.int64)
    for c in range(x.shape[0]):
        acc[c] = cos[c] * x64[c] + sin[c] * x64[partners[c]]
    return acc


def rotary_ref(x: np.ndarray, params: RotaryParams) -> np.ndarray:
    """Rotary, rescale and saturate."""
    return saturate_ref(rescale_ref(rotary_accumulate_ref(x, params), params.shift))


def embedding_ref(ids: np.ndarray, layer: EmbeddingLayer) -> np.ndarray:
    """The rows the ids name, as (channels, 1, tokens) int8."""
    channels, _, tokens = layer.output_shape(ids.shape)
    ids = check_ids(ids, layer.vocab)
    out = np.empty((channels, 1, tokens), dtype=np.int8)
    for t in range(tokens):
        out[:, 0, t] = layer.rows[ids[t]]
    return out


@dataclass
class SoftmaxHints:
    """Every value of a softmax average, in int64: what the prover supplies,
    and the output. They satisfy, with ``total`` the one of the output
    element's row, ``2 * acc + total == y * 2 * total + r`` and
    ``0 <= r < 2 * total``."""

    #: For each row of scores, shape (groups, queries): the largest score,
    #: the first position that holds it, and the sum of the weights.
    max: np.ndarray
    arg: np.ndarray
    total: np.ndarray
    #: The weight of every score, in the scores' shape.
    weight: np.ndarray
    #: For each output element, in the output's shape: the weighted sum of
    #: the values, the rounded average and the remainder of its division.
    acc: np.ndarray
    y: np.ndarray
    r: np.ndarray


def softmax_hints_ref(
    scores: np.ndarray, values: np.ndarray, params: SoftmaxParams, length: int | None = None
) -> SoftmaxHints:
    """The softmax average by its definition, with every value on the way.

    A loop over the rows of scores and the channels they weight. The scores
    are int8 and the values of the params' width. A padded softmax needs the
    text's ``length``.
    """
    _check_int8_array(scores, "scores")
    _check_int_array(values, params.bits, "values")
    channels, oh, ow = params.output_shape(scores.shape, values.shape)
    groups, queries, keys = scores.shape
    per_group = channels // groups
    s64, v64 = scores.astype(np.int64), values.astype(np.int64).reshape(channels, keys)
    table = params.weights.astype(np.int64)
    keep = params.keep(queries, keys, length)
    largest, arg, total = (np.empty((groups, queries), dtype=np.int64) for _ in range(3))
    weight = np.zeros((groups, queries, keys), dtype=np.int64)
    acc, y, r = (np.empty((channels, queries), dtype=np.int64) for _ in range(3))
    for g in range(groups):
        for i in range(queries):
            row = s64[g, i]
            kept = np.flatnonzero(keep[i])
            # The largest of the kept scores, and the first kept key with it.
            largest[g, i] = row[kept].max()
            arg[g, i] = kept[np.argmax(row[kept])]
            weight[g, i, kept] = table[largest[g, i] - row[kept]]
            total[g, i] = t = weight[g, i].sum()
            for c in range(g * per_group, (g + 1) * per_group):
                acc[c, i] = (weight[g, i] * v64[c]).sum()
                # Floor division: Python's divmod rounds toward minus
                # infinity, and leaves a remainder of the divisor's sign.
                y[c, i], r[c, i] = divmod(2 * acc[c, i] + t, 2 * t)
    shaped = (a.reshape(channels, oh, ow) for a in (acc, y, r))
    return SoftmaxHints(largest, arg, total, weight, *shaped)


def softmax_average_ref(
    scores: np.ndarray, values: np.ndarray, params: SoftmaxParams, length: int | None = None
) -> np.ndarray:
    """The average, of the values' width. It is one without saturating: it
    lies between the smallest value and the largest."""
    return _int8_average(softmax_hints_ref(scores, values, params, length).y, params.bits)


def _int8_average(y: np.ndarray, bits: int = 8) -> np.ndarray:
    low, high = int_range(bits)
    if y.size and (y.min() < low or y.max() > high):
        raise AssertionError(f"an average of values of {bits} bits has {bits} bits")
    return y.astype(numpy_dtype(bits))


def softmax_hints(
    scores: np.ndarray, values: np.ndarray, params: SoftmaxParams, length: int | None = None
) -> SoftmaxHints:
    """What `softmax_hints_ref` gives, without its loops, for a run. It is not
    the reference: a test holds it to that."""
    _check_int8_array(scores, "scores")
    _check_int_array(values, params.bits, "values")
    channels, oh, ow = params.output_shape(scores.shape, values.shape)
    groups, queries, keys = scores.shape
    keep = params.keep(queries, keys, length)[None]
    # Below every int8 score, so that a key not kept is never the largest.
    s64 = np.where(keep, scores.astype(np.int64), INT8_MIN - 1)
    largest, arg = s64.max(axis=2), s64.argmax(axis=2)
    distance = np.where(keep, largest[:, :, None] - s64, 0)
    weight = np.where(keep, params.weights.astype(np.int64)[distance], 0)
    total = weight.sum(axis=2)
    # In float64, where numpy has a fast product. Every sum is an integer of
    # at most 255 * 2**20 (`max_softmax_keys`), so it is exact.
    v = values.reshape(groups, channels // groups, keys).astype(np.float64)
    acc = (v @ weight.transpose(0, 2, 1).astype(np.float64)).astype(np.int64)
    y, r = np.divmod(2 * acc + total[:, None], 2 * total[:, None])
    shaped = (a.reshape(channels, oh, ow) for a in (acc, y, r))
    return SoftmaxHints(largest, arg, total, weight, *shaped)


@dataclass
class LayerNormHints:
    """Every value of a layer normalization, in int64: for each position, in
    row-major order, the sum of its scaled channels, the sum of their squares
    and the root; and in the input's shape the quotient before saturation."""

    sum: np.ndarray
    squares: np.ndarray
    root: np.ndarray
    q: np.ndarray


def layer_norm_hints_ref(x: np.ndarray, params: LayerNormParams) -> LayerNormHints:
    """Layer normalization by its definition, a position at a time, with
    every value on the way. The root is Python's exact integer square root."""
    if params.wide:
        return wide_layer_norm_hints_ref(x, params)
    _check_int8_array(x, "x")
    n, _, _ = params.output_shape(x.shape)
    flat = x.astype(np.int64).reshape(n, -1)
    scale, gain = params.scale.astype(np.int64), params.gain.astype(np.int64)
    positions = flat.shape[1]
    total, squares, root = (np.empty(positions, dtype=np.int64) for _ in range(3))
    q = np.empty_like(flat)
    for p in range(positions):
        scaled = scale * flat[:, p]
        total[p], squares[p] = m, s = scaled.sum(), (scaled * scaled).sum()
        root[p] = math.isqrt(int(n * s - m * m))
        divisor = (root[p] + 1) << params.shift
        numerator = (n * scaled - m) * gain
        q[:, p] = np.floor_divide(2 * numerator + divisor, 2 * divisor)
    return LayerNormHints(total, squares, root, q.reshape(x.shape))


def wide_position_shift(root: int) -> int:
    """How far a position of a wide layer normalization is shifted right: by
    as much as its divisor, ``root + 1``, has bits past twelve."""
    return max(0, (int(root) + 1).bit_length() - WIDE_NORM_DIVISOR_BITS)


def wide_layer_norm_hints_ref(x: np.ndarray, params: LayerNormParams) -> LayerNormHints:
    """Layer normalization of a wide tensor by its definition, a position at
    a time, in Python's integers, with every value on the way.

    For the ``n`` channels ``x_k`` of a position, with ``m`` their sum and
    ``Q`` the sum of their squares::

        v      = n * Q - m**2
        sigma  = isqrt(v) + 1
        t      = max(0, bits(sigma) - 12)
        sigma' = floor(sigma / 2**t)
        N'_k   = floor((n * x_k - m + 2**(t-1)) / 2**t)     N'_k = n * x_k - m where t = 0
        d      = sigma' * 2**s
        q_k    = floor((2 * N'_k * g_k + d) / (2 * d))

    With ``t = 0`` it is the layer normalization of an int8 tensor with every
    scale 1. The shift brings a wide position's divisor below 2**12, and its
    numerators with it, so that the division fits the field; the quotient is
    then off by a relative 2**-11 at most.
    """
    _check_int_array(x, params.input_bits, "x")
    n, _, _ = params.output_shape(x.shape)
    flat = x.astype(np.int64).reshape(n, -1)
    gain = [int(g) for g in params.gain]
    positions = flat.shape[1]
    total, squares, root = (np.empty(positions, dtype=np.int64) for _ in range(3))
    q = np.empty_like(flat)
    for p in range(positions):
        column = [int(v) for v in flat[:, p]]
        m, squared = sum(column), sum(v * v for v in column)
        rho = math.isqrt(n * squared - m * m)
        total[p], squares[p], root[p] = m, squared, rho
        t = wide_position_shift(rho)
        divisor = ((rho + 1) >> t) << params.shift
        half = (1 << t) >> 1
        for k, v in enumerate(column):
            numerator = (n * v - m + half) >> t
            q[k, p] = (2 * numerator * gain[k] + divisor) // (2 * divisor)
    return LayerNormHints(total, squares, root, q.reshape(x.shape))


def layer_norm_ref(x: np.ndarray, params: LayerNormParams) -> np.ndarray:
    """Layer normalization, rounded and saturated to int8."""
    return saturate_ref(layer_norm_hints_ref(x, params).q)


# --------------------------------------------------------------------------
# Prover hints (reference)
# --------------------------------------------------------------------------


def concat_ref(tensors: Sequence[np.ndarray], layer: ConcatLayer) -> np.ndarray:
    """The tensors' channels one after another, or for each channel its
    positions from every tensor in turn. They are all int8, or all wide."""
    _check_copied([x.dtype for x in tensors], "joined tensors")
    shape = layer.output_shape([x.shape for x in tensors])
    matrices = [x.reshape(x.shape[0], -1) for x in tensors]
    return np.concatenate(matrices, axis=0 if layer.axis == CHANNELS else 1).reshape(shape)


def _check_copied(kinds: Sequence, what: str) -> None:
    """What a join or a part copies is int8, or int16 for a wide tensor, and
    one or the other for all it reads."""
    allowed = {np.dtype(np.int8), np.dtype(np.int16), dtypes.int8, dtypes.int16}
    if not kinds or any(k not in allowed for k in kinds) or len(set(kinds)) != 1:
        raise QuantError(f"{what} must all be int8, or all int16 where they are wide")


def take_ref(x: np.ndarray, layer: TakeLayer) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise QuantError("x must be a numpy array")
    _check_copied([x.dtype], "x")
    shape = layer.output_shape(x.shape)
    matrix = x.reshape(x.shape[0], -1)
    part = slice(layer.start, layer.stop)
    return (matrix[part] if layer.axis == CHANNELS else matrix[:, part]).reshape(shape)


def rescale_hints_ref(acc: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """The quotient and remainder the prover supplies for a rescale.

    They satisfy ``acc + 2**(s-1) == q * 2**s + r`` with ``0 <= r < 2**s``.
    """
    q = rescale_ref(acc, shift)
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    return q, r


def saturate_hints_ref(
    q: np.ndarray, bits: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The values the prover supplies for a saturate: ``(y, b_lo, b_hi, d)``.

    ``b_hi`` is 1 where q is above 127 and ``b_lo`` is 1 where q is below
    -128, or above and below the bounds of ``bits`` bits. ``d`` is how far q
    is past the bound it crossed, and 0 otherwise. All but ``y`` are int64.
    """
    if not isinstance(q, np.ndarray) or q.dtype != np.int64:
        raise QuantError("q must be an int64 numpy array")
    low, high = int_range(bits)
    b_hi = (q > high).astype(np.int64)
    b_lo = (q < low).astype(np.int64)
    d = b_hi * (q - (high + 1)) + b_lo * ((low - 1) - q)
    return saturate_ref(q, bits), b_lo, b_hi, d


# --------------------------------------------------------------------------
# The tinygrad implementation
# --------------------------------------------------------------------------
#
# Three rules, each of which the pinned tinygrad silently breaks if ignored
# (tests/test_tinygrad_semantics.py pins the behaviour down):
#
# 1. Cast to int32 before multiplying. int8 * int8 stays int8 and wraps.
# 2. Do all arithmetic in int32. A Python integer constant takes the tensor's
#    dtype, so adding 128 to an int8 tensor wraps the constant.
# 3. Index tables with an int32 index. An int8 index gives wrong answers.


def _require_dtype(t: Tensor, dtype, what: str) -> None:
    if not isinstance(t, Tensor) or t.dtype != dtype:
        got = t.dtype if isinstance(t, Tensor) else type(t).__name__
        raise QuantError(f"{what} must be a {dtype} Tensor, got {got}")


def dense_unfold(t: Tensor, n_out: int) -> Tensor:
    """Lays an input of shape (..., n_in) out as the (..., n_out, n_in) grid a
    dense layer multiplies: row ``j`` holds the inputs that output ``j`` reads.

    This is movement only: it copies nothing and computes nothing. The same
    function is applied to the values and, at export, to a tensor of element
    indices. What comes out of the second call is the layer's wiring, so the
    wiring cannot drift from what the values actually did.
    """
    return t.unsqueeze(-2).expand(*t.shape[:-1], n_out, t.shape[-1])


def linear_accumulate(x: Tensor, params: LinearParams) -> Tensor:
    """acc = b + sum_i w_i * x_i, as int32. ``LinearParams`` guarantees the
    result fits."""
    _require_dtype(x, tensor_dtype(params.input_bits), "x")
    if x.shape[-1:] != (params.n_in,):
        raise QuantError(f"x has last dimension {x.shape[-1:]}, expected ({params.n_in},)")
    weight = Tensor(params.weight, device=x.device).cast(dtypes.int32)
    bias = Tensor(params.bias, device=x.device)
    grid = dense_unfold(x.cast(dtypes.int32), params.n_out)
    return (grid * weight).sum(axis=-1) + bias


def conv_unfold(
    t: Tensor,
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    pad_value: int,
) -> Tensor:
    """Lays a (c, h, w) input out as the (c * kh * kw, oh * ow) grid a
    convolution multiplies: column ``p`` holds the window of output position
    ``p``, and row ``k`` holds what element ``k`` of the kernel reads at
    every position.

    Movement only, like :func:`dense_unfold`. The values go through it padded
    with 0; at export a tensor of element indices goes through it padded with
    -1, and what comes out is the layer's wiring.

    The windows come from tinygrad's own pooling helper, the one its
    ``conv2d`` uses. It is private, so tests pin its behaviour.
    """
    if len(t.shape) != 3:
        raise QuantError(f"a convolution reads a (channels, height, width) tensor, got {t.shape}")
    (kh, kw), (ph, pw) = kernel, padding
    padded = t.pad(((0, 0), (ph, ph), (pw, pw)), value=pad_value)
    windows = padded._pool(kernel, stride)  # (c, oh, ow, kh, kw)
    c, oh, ow = windows.shape[:3]
    return windows.permute(0, 3, 4, 1, 2).reshape(c * kh * kw, oh * ow)


def conv_accumulate(x: Tensor, params: ConvParams) -> Tensor:
    """acc = b + sum w * window, as int32 of shape (c_out, oh, ow)."""
    _require_dtype(x, tensor_dtype(params.input_bits), "x")
    c_out, oh, ow = params.output_shape(tuple(x.shape))
    grid = conv_unfold(x.cast(dtypes.int32), params.kernel, params.stride, params.padding, 0)
    # A group at a time: the rows of the grid are the channels' windows in
    # order, so a group's are consecutive, and so are its output channels.
    groups, window = params.groups, params.matrix.shape[1]
    weight = Tensor(params.matrix.reshape(groups, c_out // groups, window), device=x.device)
    bias = Tensor(params.bias, device=x.device)
    grid = grid.reshape(groups, 1, window, oh * ow)
    # (groups, outputs, k, 1) * (groups, 1, k, positions), summed over k.
    acc = (weight.cast(dtypes.int32).unsqueeze(-1) * grid).sum(axis=2)
    return acc.reshape(c_out, oh * ow).add(bias.unsqueeze(-1)).reshape(c_out, oh, ow)


def conv2d(x: Tensor, params: ConvParams) -> Tensor:
    """Convolution, rescale and saturate."""
    return saturate(rescale(conv_accumulate(x, params), params.shift), params.bits)


def max_pool_max(x: Tensor, params: MaxPoolParams) -> Tensor:
    """The largest element of each window, as int32 of shape (c, oh, ow).

    The windows are the convolution's unfold, with -128 where a window
    element is on padding. A window always has an element that is not, and
    no element is below -128, so the padding never decides the maximum:
    this is the largest of the elements that count.
    """
    _require_dtype(x, dtypes.int8, "x")
    c, oh, ow = params.output_shape(tuple(x.shape))
    grid = conv_unfold(x.cast(dtypes.int32), params.kernel, params.stride, params.padding, INT8_MIN)
    return grid.reshape(c, params.window, oh * ow).max(axis=1).reshape(c, oh, ow)


def argmax_accumulate(x: Tensor, params: ArgmaxParams) -> Tensor:
    """Every output's accumulator at every position, int32 of
    (choices, positions). ``ArgmaxParams`` guarantees they fit."""
    _require_dtype(x, tensor_dtype(params.input_bits), "x")
    height, width = params.output_shape(tuple(x.shape))
    weight = Tensor(params.weight, device=x.device).cast(dtypes.int32)
    bias = Tensor(params.bias, device=x.device)
    values = x.cast(dtypes.int32).reshape(1, params.channels, height * width)
    # (choices, channels, 1) * (1, channels, positions), summed over channels.
    return (weight.unsqueeze(-1) * values).sum(axis=1) + bias.unsqueeze(-1)


def argmax_of(acc: Tensor) -> Tensor:
    """The lowest index among the largest of each column of ``acc``, int32
    of (positions,). What ``Tensor.argmax(axis=0)`` gives, at the tinygrad
    this was written against, and a test holds the two equal. It is written
    out all the same: which of two equals is taken is the spec's to say."""
    _require_dtype(acc, dtypes.int32, "acc")
    choices = int(acc.shape[0])
    index = Tensor(np.arange(choices, dtype=np.int32), device=acc.device).reshape(choices, 1)
    largest = acc.max(axis=0, keepdim=True)
    # An index that is not of a largest counts as past the end.
    return (acc == largest).where(index, choices).min(axis=0).cast(dtypes.int32)


def argmax(x: Tensor, params: ArgmaxParams) -> Tensor:
    """A dense layer at each position and the index of its largest
    accumulator, the lowest among equals. Ids out: int32 of (height, width),
    as ``Tensor.argmax(axis=0)`` of the accumulators would have."""
    return argmax_of(argmax_accumulate(x, params)).reshape(*x.shape[1:])


def max_pool2d(x: Tensor, params: MaxPoolParams) -> Tensor:
    """Max pooling. int8 in, int8 out."""
    return max_pool_max(x, params).cast(dtypes.int8)


def rescale(acc: Tensor, shift: int) -> Tensor:
    """q = floor((acc + 2**(s-1)) / 2**s), as int32. On signed integers ``>>``
    is an arithmetic shift, which floors."""
    _check_shift(shift)
    _require_dtype(acc, dtypes.int32, "acc")
    return (acc + (1 << (shift - 1))) >> shift


def saturate(q: Tensor, bits: int = 8) -> Tensor:
    """y = min(max(q, -128), 127), as int8; or to ``bits`` bits, as int16."""
    _require_dtype(q, dtypes.int32, "q")
    low, high = int_range(bits)
    return q.clip(low, high).cast(tensor_dtype(bits))


def linear(x: Tensor, params: LinearParams) -> Tensor:
    """Linear, rescale and saturate."""
    return saturate(rescale(linear_accumulate(x, params), params.shift), params.bits)


def activation(x: Tensor, table: np.ndarray) -> Tensor:
    """y = T[x + 128], or for a table of ``2**b`` entries T[x + 2**(b-1)]."""
    bits = table_bits(table)
    _require_dtype(x, tensor_dtype(bits), "x")
    return Tensor(table, device=x.device)[x.cast(dtypes.int32) + abs_max(bits)]


def add_sum(
    a: Tensor,
    b: Tensor,
    input_shifts: tuple[int, int] = (0, 0),
    input_bits: tuple[int, int] = (8, 8),
) -> Tensor:
    """``a * 2**s_a + b * 2**s_b`` as int32, before any rescale or
    saturation. `AddParams` guarantees the result fits."""
    _require_dtype(a, tensor_dtype(input_bits[0]), "a")
    _require_dtype(b, tensor_dtype(input_bits[1]), "b")
    if a.shape != b.shape:
        raise QuantError(f"add needs equal shapes in v0, got {a.shape} and {b.shape}")
    s_a, s_b = input_shifts
    return a.cast(dtypes.int32) * (1 << s_a) + b.cast(dtypes.int32) * (1 << s_b)


def add(
    a: Tensor,
    b: Tensor,
    input_shifts: tuple[int, int] = (0, 0),
    shift: int = 0,
    input_bits: tuple[int, int] = (8, 8),
    bits: int = 8,
) -> Tensor:
    """Elementwise add, saturated: of two tensors at one scale, or with
    shifts, of each input shifted left and the sum rescaled."""
    params = AddParams(input_shifts, shift, input_bits, bits)
    total = add_sum(a, b, params.input_shifts, params.input_bits)
    return saturate(rescale(total, params.shift) if params.scaled else total, params.bits)


def channel_dot_accumulate(a: Tensor, b: Tensor, params: DotParams) -> Tensor:
    """acc = sum_k a[k][i] * b[k][j], as int32 of shape (groups, positions
    of a, positions of b). `DotParams` guarantees the result fits."""
    _require_dtype(a, dtypes.int8, "a")
    _require_dtype(b, dtypes.int8, "b")
    groups, pa, pb = params.output_shape(tuple(a.shape), tuple(b.shape))
    terms = params.channels // groups
    # (groups, k, i, 1) * (groups, k, 1, j), summed over k.
    left = a.cast(dtypes.int32).reshape(groups, terms, pa, 1)
    right = b.cast(dtypes.int32).reshape(groups, terms, 1, pb)
    return (left * right).sum(axis=1)


def channel_dot(a: Tensor, b: Tensor, params: DotParams) -> Tensor:
    """Channel dot, rescale and saturate."""
    return saturate(rescale(channel_dot_accumulate(a, b, params), params.shift))


def softmax_sums(
    scores: Tensor, values: Tensor, params: SoftmaxParams, length: int | None = None
) -> tuple[Tensor, Tensor]:
    """The weighted sums of the values, and for each the total of its
    weights, both int32 and in the output's shape. A padded softmax needs the
    text's ``length``."""
    _require_dtype(scores, dtypes.int8, "scores")
    _require_dtype(values, tensor_dtype(params.bits), "values")
    channels, oh, ow = params.output_shape(tuple(scores.shape), tuple(values.shape))
    groups, queries, keys = scores.shape
    per_group = channels // groups
    s = scores.cast(dtypes.int32)
    keep = None
    if params.padded or length is not None:
        keep = Tensor(params.keep(queries, keys, length), device=s.device)
    weight = softmax_weight_of(s, params, axis=2, keep=keep)
    # (groups, k, 1, j) * (groups, 1, i, j), summed over the keys j.
    v = values.cast(dtypes.int32).reshape(groups, per_group, 1, keys)
    acc = (v * weight.reshape(groups, 1, queries, keys)).sum(axis=3)
    total = weight.sum(axis=2).reshape(groups, 1, queries).expand(groups, per_group, queries)
    return acc.reshape(channels, oh, ow), total.reshape(channels, oh, ow)


def softmax_weight_of(
    s: Tensor, params: SoftmaxParams, axis: int, keep: Tensor | None = None
) -> Tensor:
    """The weight of each score of int32 scores ``s`` whose last two axes
    are (queries, keys): ``W[max - s]`` over the keys a query keeps, and 0
    for the others. ``axis`` is the keys' axis. ``keep``, booleans that end
    in (queries, keys), says which keys are kept where a padded softmax's
    depend on the text: see `padded_keep`."""
    table = Tensor(params.weights.astype(np.int32), device=s.device)
    if keep is None and params.padded:
        raise QuantError("a padded softmax needs the text's length")
    if keep is None and params.mask is None:
        return table[s.max(axis=axis, keepdim=True) - s]
    queries, keys = s.shape[-2:]
    if keep is None:
        keep = Tensor(params.keep(queries, keys), device=s.device)
    largest = keep.where(s, INT8_MIN - 1).max(axis=axis, keepdim=True)
    return keep.where(table[keep.where(largest - s, 0)], 0)


def rounded_quotient(acc: Tensor, total: Tensor) -> Tensor:
    """``floor((2 * acc + total) / (2 * total))``, as int32. ``//`` floors,
    which tests pin down for negative sums."""
    _require_dtype(acc, dtypes.int32, "acc")
    _require_dtype(total, dtypes.int32, "total")
    return (acc * 2 + total) // (total * 2)


def softmax_average(
    scores: Tensor, values: Tensor, params: SoftmaxParams, length: int | None = None
) -> Tensor:
    """Softmax and the product after it: int8 scores, and values and an
    output of the params' width. A padded softmax needs the text's
    ``length``."""
    average = rounded_quotient(*softmax_sums(scores, values, params, length))
    return average.cast(tensor_dtype(params.bits))


def padded_keep(params: SoftmaxParams, queries: int, keys: int, lengths: Tensor) -> Tensor:
    """Which keys each query keeps in a padded softmax, for a batch of
    texts of ``lengths``, int32 of (n,): booleans of (n, 1, queries, keys),
    `SoftmaxParams.keep` for each."""
    if not params.padded or queries != keys:
        raise QuantError("only a padded softmax keeps keys by a text's length")
    fixed = Tensor(params.keep(queries, keys, keys), device=lengths.device).reshape(1, 1, queries, keys)
    k = Tensor(np.arange(keys, dtype=np.int32), device=lengths.device)
    before = k.reshape(1, 1, 1, keys) < lengths.reshape(-1, 1, 1, 1)
    own = k.reshape(1, 1, keys, 1) == k.reshape(1, 1, 1, keys)
    return fixed & (before | own)


def product_accumulate(a: Tensor, b: Tensor, params: ProductParams) -> Tensor:
    """acc = a * b, as int32. `ProductParams` guarantees the result fits."""
    _require_dtype(a, tensor_dtype(params.input_bits[0]), "a")
    _require_dtype(b, tensor_dtype(params.input_bits[1]), "b")
    params.output_shape(tuple(a.shape), tuple(b.shape))
    return a.cast(dtypes.int32) * b.cast(dtypes.int32)


def product(a: Tensor, b: Tensor, params: ProductParams) -> Tensor:
    """Product, rescale and saturate."""
    return saturate(rescale(product_accumulate(a, b, params), params.shift), params.bits)


def rotary_partner(x: Tensor, half: int) -> Tensor:
    """Each channel's partner, in its place: the halves of each run of
    ``2 * half`` channels exchanged. ``x`` may have a batch axis before the
    channels."""
    lead, (channels, *rest) = x.shape[:-3], x.shape[-3:]
    runs = x.reshape(*lead, channels // (2 * half), 2, half, *rest)
    return runs.flip(len(lead) + 1).reshape(x.shape)


def rotary_accumulate(x: Tensor, params: RotaryParams) -> Tensor:
    """acc = cos * x + sin * x', as int32. `RotaryParams` guarantees the
    result fits."""
    _require_dtype(x, tensor_dtype(params.input_bits), "x")
    params.output_shape(tuple(x.shape))
    h = x.cast(dtypes.int32)
    cos = Tensor(params.cos, device=x.device)
    sin = Tensor(params.sin, device=x.device)
    return cos * h + sin * rotary_partner(h, params.half)


def rotary(x: Tensor, params: RotaryParams) -> Tensor:
    """Rotary, rescale and saturate."""
    return saturate(rescale(rotary_accumulate(x, params), params.shift))


def embedding(ids: Tensor, layer: EmbeddingLayer) -> Tensor:
    """The rows the ids name: int32 ids of (tokens,), or of (n, tokens) for a
    batch, to int8 of (channels, 1, tokens) or (n, channels, 1, tokens).

    A gather from a table of millions of rows, which tinygrad does as a sum
    over all of them, so it is done in numpy: it is a copy, with no
    arithmetic to differ."""
    _require_dtype(ids, dtypes.int32, "ids")
    values = check_ids(ids.numpy(), layer.vocab)
    if values.ndim == 1:
        out = embedding_ref(values, layer)
    else:
        layer.output_shape(values.shape[1:])
        out = layer.rows[values].transpose(0, 2, 1)[:, :, None, :]
    return Tensor(np.ascontiguousarray(out), device=ids.device)


def concat(tensors: Sequence[Tensor], layer: ConcatLayer) -> Tensor:
    """Joins (channels, height, width) tensors, or batches of them."""
    if not all(isinstance(x, Tensor) for x in tensors):
        raise QuantError("joined tensors must be Tensors")
    _check_copied([x.dtype for x in tensors], "joined tensors")
    shape = layer.output_shape([tuple(x.shape[-3:]) for x in tensors])
    batch = tuple(tensors[0].shape[:-3])
    matrices = [x.reshape(*batch, x.shape[-3], -1) for x in tensors]
    joined = matrices[0].cat(*matrices[1:], dim=-2 if layer.axis == CHANNELS else -1)
    return joined.reshape(*batch, *shape)


def take(x: Tensor, layer: TakeLayer) -> Tensor:
    """Takes part of a (channels, height, width) tensor, or of a batch."""
    if not isinstance(x, Tensor):
        raise QuantError("x must be a Tensor")
    _check_copied([x.dtype], "x")
    shape = layer.output_shape(tuple(x.shape[-3:]))
    batch = tuple(x.shape[:-3])
    matrix = x.reshape(*batch, x.shape[-3], -1)
    part = slice(layer.start, layer.stop)
    taken = matrix[..., part, :] if layer.axis == CHANNELS else matrix[..., part]
    return taken.reshape(*batch, *shape)


def integer_root(v: Tensor) -> Tensor:
    """The square root of every element, rounded down, as int64. For int64
    numbers from 0 to below 2**36.

    A float32 has 24 bits, so its root of such a number is off by at most one,
    and is then corrected in integers.
    """
    _require_dtype(v, dtypes.int64, "v")
    root = v.cast(dtypes.float32).sqrt().cast(dtypes.int64)
    root = root - (root * root > v).cast(dtypes.int64)
    return root + ((root + 1) * (root + 1) <= v).cast(dtypes.int64)


def wide_integer_root(v: Tensor) -> Tensor:
    """The square root of every element, rounded down, as int64, for numbers
    from 0 to below 2**52: a wide layer normalization's variance.

    A float32's root of such a number can be off by a few. One step of
    Newton's method in integers brings it within one, which two corrections
    each way then remove. No float64 is needed, which not every backend has.
    """
    _require_dtype(v, dtypes.int64, "v")
    guess = v.cast(dtypes.float32).sqrt().cast(dtypes.int64).maximum(1)
    root = (guess + v // guess) // 2
    for _ in range(2):
        root = root - (root * root > v).cast(dtypes.int64)
    for _ in range(2):
        root = root + ((root + 1) * (root + 1) <= v).cast(dtypes.int64)
    return root


def layer_norm_quotient(x: Tensor, params: LayerNormParams, axis: int = 0) -> Tensor:
    """The rounded quotient of every element, as int32, before saturation.
    ``axis`` is the channels': 0 for a tensor, 1 for a batch of them.

    The variance can need 36 bits, so it and the root are found in int64.
    What follows is within int32 by `LayerNormParams`' bound.
    """
    if params.wide:
        return wide_layer_norm_quotient(x, params, axis)
    _require_dtype(x, dtypes.int8, "x")
    n = params.channels
    shape = [1] * len(x.shape)
    shape[axis] = n

    def column(values: np.ndarray) -> Tensor:
        return Tensor(values, device=x.device).reshape(*shape)

    scaled = x.cast(dtypes.int32) * column(params.scale)
    total = scaled.sum(axis=axis, keepdim=True)
    squares = (scaled * scaled).sum(axis=axis, keepdim=True).cast(dtypes.int64)
    wide = total.cast(dtypes.int64)
    variance = squares * n - wide * wide
    divisor = (integer_root(variance).cast(dtypes.int32) + 1) * (1 << params.shift)
    numerator = (scaled * n - total) * column(params.gain)
    return (numerator * 2 + divisor) // (divisor * 2)


def wide_layer_norm_quotient(x: Tensor, params: LayerNormParams, axis: int = 0) -> Tensor:
    """`layer_norm_quotient` for a wide tensor, as `wide_layer_norm_hints_ref`
    defines it.

    The sums and the variance, of up to 52 bits, are in int64. A position's
    shift is found from the bits of its divisor, and its power of two from
    the shift, by comparisons. The shifted divisor and numerators are within
    int32 by `wide_layer_norm_bound`, and so is the division.
    """
    _require_dtype(x, tensor_dtype(params.input_bits), "x")
    n = params.channels
    shape = [1] * len(x.shape)
    shape[axis] = n
    wide = x.cast(dtypes.int64)
    total = wide.sum(axis=axis, keepdim=True)
    squares = (wide * wide).sum(axis=axis, keepdim=True)
    sigma = wide_integer_root(squares * n - total * total) + 1
    # The bits of sigma, which is below 2**27, and from them the shift.
    bits = sum((sigma >= (1 << i)).cast(dtypes.int64) for i in range(27))
    t = (bits - WIDE_NORM_DIVISOR_BITS).maximum(0)
    power = sum((t == i).cast(dtypes.int64) * (1 << i) for i in range(28 - WIDE_NORM_DIVISOR_BITS))
    divisor = ((sigma // power) * (1 << params.shift)).cast(dtypes.int32)
    numerator = ((wide * n - total + power // 2) // power).cast(dtypes.int32)
    gain = Tensor(params.gain, device=x.device).reshape(*shape)
    return (numerator * gain * 2 + divisor) // (divisor * 2)


def layer_norm(x: Tensor, params: LayerNormParams) -> Tensor:
    """Layer normalization, rounded and saturated. int8 in, or of the
    layer's input width; int8 out."""
    params.output_shape(tuple(x.shape))
    return saturate(layer_norm_quotient(x, params))


# --------------------------------------------------------------------------
# A small MLP, both ways
# --------------------------------------------------------------------------


def _check_layer_table(table: np.ndarray | None, bits: int, wide: bool = False) -> None:
    """A layer's activation table: one of 256 entries, or none. A layer that
    writes a wide tensor has none, but a dense layer or a convolution
    (``wide``), whose activation follows its rescale, may have one of
    ``2**bits`` entries."""
    if table is None:
        return
    if bits > 8 and not wide:
        raise QuantError("a layer that writes a wide tensor has no activation")
    validate_table(table, bits)


@dataclass(frozen=True)
class DenseLayer:
    """A linear layer followed by an optional table activation."""

    linear: LinearParams
    #: int8 table of 256 entries, or None for no activation; for a wide
    #: output, int16 of 2**bits entries.
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_layer_table(self.table, self.linear.bits, wide=True)


@dataclass(frozen=True)
class ConvLayer:
    """A convolution followed by an optional table activation."""

    conv: ConvParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_layer_table(self.table, self.conv.bits, wide=True)


@dataclass(frozen=True)
class AddLayer:
    """An elementwise add of two tensors, saturated, followed by an optional
    table activation. With shifts, see `AddParams`."""

    table: np.ndarray | None = None
    input_shifts: tuple[int, int] = (0, 0)
    shift: int = 0
    #: The widths of the two inputs and of the output.
    input_bits: tuple[int, int] = (8, 8)
    bits: int = 8

    def __post_init__(self) -> None:
        params = AddParams(self.input_shifts, self.shift, self.input_bits, self.bits)
        _check_layer_table(self.table, params.bits)
        object.__setattr__(self, "input_shifts", params.input_shifts)
        object.__setattr__(self, "input_bits", params.input_bits)
        object.__setattr__(self, "bits", params.bits)

    @property
    def params(self) -> AddParams:
        return AddParams(self.input_shifts, self.shift, self.input_bits, self.bits)


@dataclass(frozen=True)
class MaxPoolLayer:
    """A max pooling followed by an optional table activation."""

    pool: MaxPoolParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            validate_table(self.table)


@dataclass(frozen=True)
class DotLayer:
    """A channel dot followed by an optional table activation."""

    dot: DotParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            validate_table(self.table)


@dataclass(frozen=True)
class SoftmaxLayer:
    """A softmax average followed by an optional table activation."""

    softmax: SoftmaxParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_layer_table(self.table, self.softmax.bits)


@dataclass(frozen=True)
class ProductLayer:
    """A product of two tensors followed by an optional table activation."""

    product: ProductParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_layer_table(self.table, self.product.bits)


@dataclass(frozen=True)
class RotaryLayer:
    """A rotary followed by an optional table activation."""

    rotary: RotaryParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            validate_table(self.table)


@dataclass(frozen=True)
class LayerNormLayer:
    """A layer normalization followed by an optional table activation."""

    norm: LayerNormParams
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            validate_table(self.table)


@dataclass(frozen=True)
class ArgmaxLayer:
    """An argmax. It has no activation: what it writes is ids."""

    argmax: ArgmaxParams
    table: ClassVar[None] = None


@dataclass(frozen=True)
class LayerTrace:
    """Every intermediate value of one layer. In the reference these are numpy
    arrays (acc and q in int64); in the tinygrad run they are realized
    Tensors (acc and q in int32)."""

    acc: object
    q: object
    pre_activation: object
    output: object


def mlp_forward_ref(layers: Sequence[DenseLayer], x: np.ndarray) -> tuple[np.ndarray, list[LayerTrace]]:
    """Runs the MLP in the reference and returns the output and every
    intermediate."""
    traces = []
    for layer in layers:
        acc = linear_accumulate_ref(x, layer.linear)
        q = rescale_ref(acc, layer.linear.shift)
        pre = saturate_ref(q)
        out = pre if layer.table is None else activation_ref(pre, layer.table)
        traces.append(LayerTrace(acc=acc, q=q, pre_activation=pre, output=out))
        x = out
    return x, traces


def mlp_forward(layers: Sequence[DenseLayer], x: Tensor) -> tuple[Tensor, list[LayerTrace]]:
    """Runs the MLP in tinygrad and returns the output and every intermediate,
    each realized so its buffer stays readable."""
    traces = []
    for layer in layers:
        acc = linear_accumulate(x, layer.linear).realize()
        q = rescale(acc, layer.linear.shift).realize()
        pre = saturate(q).realize()
        out = pre if layer.table is None else activation(pre, layer.table).realize()
        traces.append(LayerTrace(acc=acc, q=q, pre_activation=pre, output=out))
        x = out
    return x, traces
