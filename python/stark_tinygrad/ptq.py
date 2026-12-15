"""Post-training quantization to quantization spec v0.

A trained model has real weights. The spec has int8 weights and activations
and power-of-two scales: a tensor's real value is its integer times
``2**-f``. The functions here choose those scales and round a layer's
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

from .quant import INT8_MAX, INT8_MIN, QuantError

#: The largest scale chosen for a tensor. A tensor of very small values
#: gains nothing from more fractional bits than this.
MAX_SCALE = 24


def scale_for(max_abs: float) -> int:
    """The largest scale ``f``, from 0 to `MAX_SCALE`, at which a value of
    magnitude ``max_abs`` rounds to an int8 without saturating:
    ``round(max_abs * 2**f) <= 127``.

    If even ``f = 0`` does not hold it, the result is 0, and values past
    127 saturate when they are quantized.
    """
    max_abs = float(max_abs)
    if not np.isfinite(max_abs) or max_abs < 0:
        raise QuantError(f"a magnitude must be finite and not negative, got {max_abs!r}")
    f = 0
    while f < MAX_SCALE and np.rint(max_abs * 2.0 ** (f + 1)) <= INT8_MAX:
        f += 1
    return f


def quantize_values(values: np.ndarray, f: int) -> np.ndarray:
    """``values`` at scale ``f`` as int8: ``round(values * 2**f)``, rounding
    halves to even, saturated."""
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 2.0**f)
    if not np.isfinite(scaled).all():
        raise QuantError("values to quantize must be finite")
    return np.clip(scaled, INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize(values: np.ndarray, f: int) -> np.ndarray:
    """The real values integers at scale ``f`` stand for."""
    return np.asarray(values, dtype=np.float64) * 2.0**-f


@dataclass(frozen=True)
class QuantizedLayer:
    """One dense layer or convolution, quantized."""

    #: int8, in the shape of the real weight.
    weight: np.ndarray
    #: int32, at scale ``f_w + f_x``.
    bias: np.ndarray
    #: The rescale shift ``f_w + f_x - f_y``, at least 1.
    shift: int
    #: The scales of the weight and of the output.
    f_w: int
    f_y: int


def quantize_layer(
    weight: np.ndarray, bias: np.ndarray, f_x: int, output_max_abs: float
) -> QuantizedLayer:
    """Quantizes a layer that reads a tensor at scale ``f_x``.

    The weight's scale is the largest that holds its largest magnitude. The
    output's scale is the largest that holds ``output_max_abs``, the largest
    magnitude the real layer's output takes on calibration data, but no
    larger than ``f_w + f_x - 1``, because the spec's shift is at least 1.
    An output that would want more fractional bits than that simply uses
    less of the int8 range.

    The bias is rounded at the accumulator's scale, ``f_w + f_x``.
    """
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if not isinstance(f_x, (int, np.integer)) or isinstance(f_x, bool) or f_x < 0:
        raise QuantError(f"f_x must be a non-negative integer, got {f_x!r}")
    if weight.size == 0 or bias.shape != (weight.shape[0],):
        raise QuantError("a layer has a weight and one bias for each of its rows")
    f_w = scale_for(np.abs(weight).max())
    if f_w + f_x < 1:
        raise QuantError(
            "the weight and the input are both at scale 0, which leaves no shift; the spec "
            "needs a shift of at least 1"
        )
    f_y = min(scale_for(output_max_abs), f_w + int(f_x) - 1)
    scaled_bias = np.rint(bias * 2.0 ** (f_w + int(f_x)))
    if not np.isfinite(scaled_bias).all() or np.abs(scaled_bias).max(initial=0) >= 2**31:
        raise QuantError("a bias does not fit int32 at the accumulator's scale")
    return QuantizedLayer(
        weight=quantize_values(weight, f_w),
        bias=scaled_bias.astype(np.int32),
        shift=f_w + int(f_x) - f_y,
        f_w=f_w,
        f_y=f_y,
    )


def add_shifts(f_a: int, f_b: int, f_y: int) -> tuple[tuple[int, int], int]:
    """The shifts of an add of tensors at scales ``f_a`` and ``f_b`` whose
    output is at scale ``f_y``: ``(input_shifts, shift)``, as `st.add` takes
    them.

    Three equal scales need no shifts. Otherwise both inputs are shifted
    left to a common scale, the larger of their own and one more than the
    output's, and the sum is shifted right from there to the output's. The
    extra bit is what gives the rescale a shift of at least 1, which the
    spec requires, where the output is as fine as the finer input.
    """
    for name, f in (("f_a", f_a), ("f_b", f_b), ("f_y", f_y)):
        if not isinstance(f, (int, np.integer)) or isinstance(f, bool) or f < 0:
            raise QuantError(f"{name} must be a non-negative integer, got {f!r}")
    if f_a == f_b == f_y:
        return (0, 0), 0
    common = max(f_a, f_b, f_y + 1)
    return (int(common - f_a), int(common - f_b)), int(common - f_y)
