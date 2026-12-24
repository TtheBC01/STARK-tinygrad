"""Post-training quantization to the quantization spec.

A trained model has real weights. The spec has int8 weights, int8
activations or wider ones, and power-of-two scales: a tensor's real value is
its integer times ``2**-f``. By default every tensor is int8 and every scale
at least 0, as in spec v0; a wider tensor, or a scale below 0, is asked for,
and so are weights wider than int8. The functions here choose those scales and round a layer's
weights to them. They are the simplest thing that fits the spec: one scale
for each tensor, picked from a largest magnitude, and rounding to nearest.

Nothing here is part of what a proof certifies. A proof is about the
integers these functions produce, whatever the real model they came from;
how well the integers follow the real model is a matter of accuracy, which
is measured, not proved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quant
from .quant import LayerNormParams, QuantError

#: The largest scale chosen for a tensor. A tensor of very small values
#: gains nothing from more fractional bits than this.
MAX_SCALE = 24


def _check_lowest(lowest) -> int:
    if (
        not isinstance(lowest, (int, np.integer))
        or isinstance(lowest, bool)
        or not quant.MIN_SCALE <= lowest <= 0
    ):
        raise QuantError(f"the lowest scale is from {quant.MIN_SCALE} to 0, got {lowest!r}")
    return int(lowest)


def scale_for(max_abs: float, bits: int = 8, lowest: int = 0) -> int:
    """The largest scale ``f``, from ``lowest`` to `MAX_SCALE`, at which a
    value of magnitude ``max_abs`` rounds to an integer of ``bits`` bits
    without saturating: for int8, ``round(max_abs * 2**f) <= 127``.

    If even ``f = lowest`` does not hold it, the result is ``lowest``, and
    larger values saturate when they are quantized. ``lowest`` is 0 in spec
    v0, and may be as low as `quant.MIN_SCALE` in v1.
    """
    top = quant.int_range(quant.check_bits(bits))[1]
    lowest = _check_lowest(lowest)
    max_abs = float(max_abs)
    if not np.isfinite(max_abs) or max_abs < 0:
        raise QuantError(f"a magnitude must be finite and not negative, got {max_abs!r}")
    f = lowest
    while f < MAX_SCALE and np.rint(max_abs * 2.0 ** (f + 1)) <= top:
        f += 1
    return f


def largest_held(f: int, bits: int = 8) -> float:
    """The largest magnitude that scale ``f`` holds in ``bits`` bits: the
    size for which `scale_for` gives ``f``."""
    return quant.int_range(bits)[1] * 2.0**-f


def quantize_values(values: np.ndarray, f: int, bits: int = 8) -> np.ndarray:
    """``values`` at scale ``f`` as integers of ``bits`` bits, held as int8
    or int16: ``round(values * 2**f)``, rounding halves to even, saturated."""
    low, high = quant.int_range(quant.check_bits(bits))
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 2.0**f)
    if not np.isfinite(scaled).all():
        raise QuantError("values to quantize must be finite")
    return np.clip(scaled, low, high).astype(quant.numpy_dtype(bits))


def dequantize(values: np.ndarray, f: int) -> np.ndarray:
    """The real values integers at scale ``f`` stand for."""
    return np.asarray(values, dtype=np.float64) * 2.0**-f


@dataclass(frozen=True)
class QuantizedLayer:
    """One dense layer or convolution, quantized."""

    #: Integers of ``weight_bits`` bits, in the shape of the real weight.
    weight: np.ndarray
    #: int32, at scale ``f_w + f_x``.
    bias: np.ndarray
    #: The rescale shift ``f_w + f_x - f_y``, at least 1.
    shift: int
    #: The scales of the weight and of the output.
    f_w: int
    f_y: int
    #: The width of the weights: 8 for int8.
    weight_bits: int = 8


def quantize_layer(
    weight: np.ndarray,
    bias: np.ndarray,
    f_x: int,
    output_max_abs: float,
    bits: int = 8,
    lowest: int = 0,
    weight_bits: int = 8,
) -> QuantizedLayer:
    """Quantizes a layer that reads a tensor at scale ``f_x``, and writes
    one of ``bits`` bits, to weights of ``weight_bits`` bits.

    The weight's scale is the largest that holds its largest magnitude. The
    output's scale is the largest that holds ``output_max_abs``, the largest
    magnitude the real layer's output takes on calibration data, but no
    larger than ``f_w + f_x - 1``, because the spec's shift is at least 1.
    An output that would want more fractional bits than that simply uses
    less of its range. No scale is below ``lowest``: see `scale_for`.

    The bias is rounded at the accumulator's scale, ``f_w + f_x``.
    """
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    lowest = _check_lowest(lowest)
    if not isinstance(f_x, (int, np.integer)) or isinstance(f_x, bool) or f_x < lowest:
        raise QuantError(f"f_x must be an integer of at least {lowest}, got {f_x!r}")
    if weight.size == 0 or bias.shape != (weight.shape[0],):
        raise QuantError("a layer has a weight and one bias for each of its rows")
    f_w = scale_for(np.abs(weight).max(), weight_bits)
    if f_w + f_x - 1 < lowest:
        raise QuantError(
            f"the weight and the input are at scales {f_w} and {f_x}, which leaves no shift to "
            f"an output at scale {lowest} or more; the spec needs a shift of at least 1"
        )
    f_y = min(scale_for(output_max_abs, bits, lowest), f_w + int(f_x) - 1)
    scaled_bias = np.rint(bias * 2.0 ** (f_w + int(f_x)))
    if not np.isfinite(scaled_bias).all() or np.abs(scaled_bias).max(initial=0) >= 2**31:
        raise QuantError("a bias does not fit int32 at the accumulator's scale")
    return QuantizedLayer(
        weight=quantize_values(weight, f_w, weight_bits),
        bias=scaled_bias.astype(np.int32),
        shift=f_w + int(f_x) - f_y,
        f_w=f_w,
        f_y=f_y,
        weight_bits=weight_bits,
    )


#: The most bits a layer normalization's gains are kept to, beyond their
#: whole part at the output's scale.
NORM_GAIN_BITS = 6


def quantize_layer_norm(
    gain: np.ndarray, f_y: int, scale: np.ndarray | None = None, input_bits: int = 8
) -> LayerNormParams:
    """The parameters of a layer normalization with the given real gains and
    an output at scale ``f_y``, reading a tensor of ``input_bits`` bits.

    ``scale`` is an integer for each channel, where the input's channels are
    not all at one scale: a channel with the integer ``a`` holds its values
    divided by ``a``. Left out, every channel has 1, as it must for a wide
    input.

    Each gain becomes the integer nearest to ``gain * 2**(f_y + e)``, with the
    largest ``e`` of up to `NORM_GAIN_BITS` that the spec's bounds allow.
    """
    gain = np.asarray(gain, dtype=np.float64)
    if gain.ndim != 1 or gain.size == 0 or not np.isfinite(gain).all():
        raise QuantError("a layer normalization has a finite gain for each channel")
    if not isinstance(f_y, (int, np.integer)) or isinstance(f_y, bool) or f_y < 0:
        raise QuantError(f"f_y must be a non-negative integer, got {f_y!r}")
    wide = quant.check_bits(input_bits) > 8
    if wide and scale is not None:
        raise QuantError("a layer normalization of a wide tensor has no channel scales")
    if scale is None:
        scale = np.ones(gain.size, dtype=np.int32)
    refused = None
    for e in range(NORM_GAIN_BITS, -1, -1):
        integers = np.rint(gain * 2.0 ** (int(f_y) + e))
        if np.abs(integers).max() >= 2**31:
            continue
        try:
            if wide:
                return LayerNormParams.wide_of(integers.astype(np.int32), e, input_bits)
            return LayerNormParams(scale, integers.astype(np.int32), e)
        except QuantError as error:
            refused = error
    raise QuantError("a layer normalization's gains are too large for the spec") from refused


def channel_scales(sizes: np.ndarray, largest: int = 4) -> np.ndarray:
    """An integer for each channel of a tensor, from how large each channel
    gets, so that a few large channels do not cost the others their
    precision: the largest channel has ``largest``, and another its share of
    that, rounded, and at least 1.

    A tensor held this way has each channel's values divided by its integer.
    Where a residual stream has the same integers throughout, its adds need
    nothing, and the layer normalizations that read it are given them.
    """
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.ndim != 1 or sizes.size == 0 or not np.isfinite(sizes).all() or sizes.min() < 0:
        raise QuantError("channel sizes are finite, not negative, and one for each channel")
    if not isinstance(largest, (int, np.integer)) or isinstance(largest, bool) or largest < 1:
        raise QuantError(f"the largest channel scale must be a positive integer, got {largest!r}")
    if sizes.max() == 0:
        return np.ones(sizes.size, dtype=np.int32)
    return np.maximum(np.rint(sizes / sizes.max() * int(largest)), 1).astype(np.int32)


def add_shifts(f_a: int, f_b: int, f_y: int, lowest: int = 0) -> tuple[tuple[int, int], int]:
    """The shifts of an add of tensors at scales ``f_a`` and ``f_b`` whose
    output is at scale ``f_y``: ``(input_shifts, shift)``, as `st.add` takes
    them. No scale is below ``lowest``: see `scale_for`.

    Three equal scales need no shifts. Otherwise both inputs are shifted
    left to a common scale, the larger of their own and one more than the
    output's, and the sum is shifted right from there to the output's. The
    extra bit is what gives the rescale a shift of at least 1, which the
    spec requires, where the output is as fine as the finer input.
    """
    lowest = _check_lowest(lowest)
    for name, f in (("f_a", f_a), ("f_b", f_b), ("f_y", f_y)):
        if not isinstance(f, (int, np.integer)) or isinstance(f, bool) or f < lowest:
            raise QuantError(f"{name} must be an integer of at least {lowest}, got {f!r}")
    if f_a == f_b == f_y:
        return (0, 0), 0
    common = max(f_a, f_b, f_y + 1)
    return (int(common - f_a), int(common - f_b)), int(common - f_y)
