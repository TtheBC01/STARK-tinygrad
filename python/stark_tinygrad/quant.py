"""Quantization spec v0.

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
* Weights and activations are int8 in [-128, 127]. Quantization is symmetric:
  the zero point is always 0.
* A tensor's scale is a non-negative integer ``f``, its number of fractional
  bits: real value = integer * 2**-f.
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
* Saturate: ``y = min(max(q, -128), 127)``.
* Activation: ``y = T[x + 128]`` for a 256-entry int8 table ``T``.
* Elementwise add of two tensors at the same scale: ``q = a + b``, then
  saturate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from tinygrad import Tensor, dtypes

SPEC_ID = "stark-tinygrad-quant-v0"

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


class QuantError(ValueError):
    """A model or an input is outside what quantization spec v0 allows."""


# --------------------------------------------------------------------------
# Parameters and the accumulator bound
# --------------------------------------------------------------------------


def shift_from_scales(f_w: int, f_x: int, f_y: int) -> int:
    """The rescale shift for weights, input and output at the given scales."""
    for name, f in (("f_w", f_w), ("f_x", f_x), ("f_y", f_y)):
        _check_scale(name, f)
    shift = f_w + f_x - f_y
    if shift < 1:
        raise QuantError(f"shift f_w + f_x - f_y must be at least 1 in v0, got {shift}")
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


def accumulator_bound(weight: np.ndarray, bias: np.ndarray, shift: int) -> AccumulatorBound:
    """Computes the layer's static bounds, or raises if it cannot be proved.

    For each output element: ``A = 128 * sum|w_i| + |b|`` bounds ``|acc|``,
    because every ``|x_i| <= 128``. ``T = A + 2**(s-1)`` bounds the rescale's
    dividend, ``Q = ceil(T / 2**s)`` bounds ``|q|``, and ``B_q`` is the
    smallest signed width holding both ``Q`` and ``-Q``. The layer is refused
    unless ``B_q + s <= 30``.

    Weights are public and fixed, so the bound uses them instead of assuming
    every weight is extreme.
    """
    _check_weight_bias(weight, bias)
    _check_shift(shift)
    half = 1 << (shift - 1)
    abs_w = np.abs(weight.astype(np.int64)).sum(axis=1)
    abs_b = np.abs(bias.astype(np.int64))
    # Python ints from here on: the bound itself must not be able to wrap.
    abs_acc = max(INT8_ABS_MAX * int(w) + int(b) for w, b in zip(abs_w, abs_b))
    abs_shifted = abs_acc + half
    abs_q = -((-abs_shifted) // (1 << shift))  # ceil
    q_bits = abs_q.bit_length() + 1
    if q_bits + shift > MAX_RESCALE_BITS:
        raise QuantError(
            f"layer cannot be proved: q needs {q_bits} signed bits and the shift is "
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

    #: int8, shape (n_out, n_in).
    weight: np.ndarray
    #: int32, shape (n_out,), at scale f_w + f_x.
    bias: np.ndarray
    #: The rescale shift s = f_w + f_x - f_y, at least 1.
    shift: int
    bound: AccumulatorBound = field(init=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bound", accumulator_bound(self.weight, self.bias, self.shift))

    @property
    def n_in(self) -> int:
        return self.weight.shape[1]

    @property
    def n_out(self) -> int:
        return self.weight.shape[0]


def _check_scale(name: str, f: int) -> None:
    if not isinstance(f, int) or isinstance(f, bool) or f < 0:
        raise QuantError(f"{name} must be a non-negative integer, got {f!r}")


def _check_shift(shift: int) -> None:
    if not isinstance(shift, (int, np.integer)) or isinstance(shift, bool) or shift < 1:
        raise QuantError(f"shift must be an integer of at least 1, got {shift!r}")


def _check_weight_bias(weight: np.ndarray, bias: np.ndarray) -> None:
    if not isinstance(weight, np.ndarray) or weight.dtype != np.int8 or weight.ndim != 2:
        raise QuantError("weight must be a 2-D int8 numpy array of shape (n_out, n_in)")
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        raise QuantError("weight must have at least one row and one column")
    if not isinstance(bias, np.ndarray) or bias.dtype != np.int32 or bias.shape != weight.shape[:1]:
        raise QuantError("bias must be an int32 numpy array of shape (n_out,)")


def _check_int8_array(x: np.ndarray, what: str) -> None:
    # The dtype is checked, never converted: a silent cast is how a value that
    # is not int8 would slip into a statement about int8 values.
    if not isinstance(x, np.ndarray) or x.dtype != np.int8:
        raise QuantError(f"{what} must be an int8 numpy array")


# --------------------------------------------------------------------------
# Activation tables
# --------------------------------------------------------------------------


def validate_table(table: np.ndarray) -> None:
    if (
        not isinstance(table, np.ndarray)
        or table.dtype != np.int8
        or table.shape != (ACTIVATION_TABLE_SIZE,)
    ):
        raise QuantError("an activation table must be an int8 numpy array of shape (256,)")


def relu_table() -> np.ndarray:
    """T[x + 128] = max(x, 0)."""
    x = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    return np.maximum(x, 0).astype(np.int8)


def identity_table() -> np.ndarray:
    """T[x + 128] = x: a layer with no activation."""
    return np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64).astype(np.int8)


def table_from_function(fn: Callable[[float], float], f_in: int, f_out: int) -> np.ndarray:
    """Builds the table of a real function for input scale f_in and output
    scale f_out.

    ``T[x + 128] = saturate(floor(fn(x * 2**-f_in) * 2**f_out + 0.5))``,
    computed in float64. The result is data: the stored values are what a
    proof is about, so a table built on another machine with a slightly
    different ``fn`` is simply a different model.
    """
    _check_scale("f_in", f_in)
    _check_scale("f_out", f_out)
    values = []
    for x in range(INT8_MIN, INT8_MAX + 1):
        real = float(fn(x * 2.0**-f_in)) * 2.0**f_out
        if not np.isfinite(real):
            raise QuantError(f"activation function is not finite at x = {x}")
        values.append(min(max(int(np.floor(real + 0.5)), INT8_MIN), INT8_MAX))
    return np.array(values, dtype=np.int8)


# --------------------------------------------------------------------------
# The numpy reference (normative)
# --------------------------------------------------------------------------


def linear_accumulate_ref(x: np.ndarray, params: LinearParams) -> np.ndarray:
    """acc = b + sum_i w_i * x_i. Input int8 of shape (..., n_in); output
    int64 of shape (..., n_out)."""
    _check_int8_array(x, "x")
    if x.shape[-1:] != (params.n_in,):
        raise QuantError(f"x has last dimension {x.shape[-1:]}, expected ({params.n_in},)")
    x64 = x.astype(np.int64)
    w64 = params.weight.astype(np.int64)
    return x64 @ w64.T + params.bias.astype(np.int64)


def rescale_ref(acc: np.ndarray, shift: int) -> np.ndarray:
    """q = floor((acc + 2**(s-1)) / 2**s), in int64."""
    _check_shift(shift)
    if not isinstance(acc, np.ndarray) or acc.dtype != np.int64:
        raise QuantError("acc must be an int64 numpy array")
    return np.floor_divide(acc + (1 << (shift - 1)), 1 << shift)


def saturate_ref(q: np.ndarray) -> np.ndarray:
    """y = min(max(q, -128), 127), as int8."""
    if not isinstance(q, np.ndarray) or q.dtype != np.int64:
        raise QuantError("q must be an int64 numpy array")
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)


def linear_ref(x: np.ndarray, params: LinearParams) -> np.ndarray:
    """Linear, rescale and saturate."""
    return saturate_ref(rescale_ref(linear_accumulate_ref(x, params), params.shift))


def activation_ref(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """y = T[x + 128]."""
    _check_int8_array(x, "x")
    validate_table(table)
    return table[x.astype(np.int64) + INT8_ABS_MAX]


def add_ref(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise add of two tensors at the same scale, saturated."""
    _check_int8_array(a, "a")
    _check_int8_array(b, "b")
    if a.shape != b.shape:
        raise QuantError(f"add needs equal shapes in v0, got {a.shape} and {b.shape}")
    return saturate_ref(a.astype(np.int64) + b.astype(np.int64))


# --------------------------------------------------------------------------
# Prover hints (reference)
# --------------------------------------------------------------------------


def rescale_hints_ref(acc: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """The quotient and remainder the prover supplies for a rescale.

    They satisfy ``acc + 2**(s-1) == q * 2**s + r`` with ``0 <= r < 2**s``.
    """
    q = rescale_ref(acc, shift)
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    return q, r


def saturate_hints_ref(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The values the prover supplies for a saturate: ``(y, b_lo, b_hi, d)``.

    ``b_hi`` is 1 where q is above 127 and ``b_lo`` is 1 where q is below
    -128. ``d`` is how far q is past the bound it crossed, and 0 otherwise.
    All but ``y`` are int64.
    """
    if not isinstance(q, np.ndarray) or q.dtype != np.int64:
        raise QuantError("q must be an int64 numpy array")
    b_hi = (q > INT8_MAX).astype(np.int64)
    b_lo = (q < INT8_MIN).astype(np.int64)
    d = b_hi * (q - (INT8_MAX + 1)) + b_lo * ((INT8_MIN - 1) - q)
    return saturate_ref(q), b_lo, b_hi, d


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
    _require_dtype(x, dtypes.int8, "x")
    if x.shape[-1:] != (params.n_in,):
        raise QuantError(f"x has last dimension {x.shape[-1:]}, expected ({params.n_in},)")
    weight = Tensor(params.weight, device=x.device).cast(dtypes.int32)
    bias = Tensor(params.bias, device=x.device)
    grid = dense_unfold(x.cast(dtypes.int32), params.n_out)
    return (grid * weight).sum(axis=-1) + bias


def rescale(acc: Tensor, shift: int) -> Tensor:
    """q = floor((acc + 2**(s-1)) / 2**s), as int32. On signed integers ``>>``
    is an arithmetic shift, which floors."""
    _check_shift(shift)
    _require_dtype(acc, dtypes.int32, "acc")
    return (acc + (1 << (shift - 1))) >> shift


def saturate(q: Tensor) -> Tensor:
    """y = min(max(q, -128), 127), as int8."""
    _require_dtype(q, dtypes.int32, "q")
    return q.clip(INT8_MIN, INT8_MAX).cast(dtypes.int8)


def linear(x: Tensor, params: LinearParams) -> Tensor:
    """Linear, rescale and saturate."""
    return saturate(rescale(linear_accumulate(x, params), params.shift))


def activation(x: Tensor, table: np.ndarray) -> Tensor:
    """y = T[x + 128]."""
    _require_dtype(x, dtypes.int8, "x")
    validate_table(table)
    return Tensor(table, device=x.device)[x.cast(dtypes.int32) + INT8_ABS_MAX]


def add(a: Tensor, b: Tensor) -> Tensor:
    """Elementwise add of two tensors at the same scale, saturated."""
    _require_dtype(a, dtypes.int8, "a")
    _require_dtype(b, dtypes.int8, "b")
    if a.shape != b.shape:
        raise QuantError(f"add needs equal shapes in v0, got {a.shape} and {b.shape}")
    return saturate(a.cast(dtypes.int32) + b.cast(dtypes.int32))


# --------------------------------------------------------------------------
# A small MLP, both ways
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DenseLayer:
    """A linear layer followed by an optional table activation."""

    linear: LinearParams
    #: int8 table of 256 entries, or None for no activation.
    table: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            validate_table(self.table)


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
