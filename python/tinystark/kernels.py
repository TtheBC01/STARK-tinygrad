"""Kernels for the prover's tinygrad backend, written by tinygrad.

The prover's heavy arithmetic can be done by kernels in place of the proof
library's own SIMD code (``docs/TINYGRAD_BACKEND.md``). Each kernel is a
tinygrad program over whole columns of field elements. tinygrad writes it as
source for a device, here, where Python is present. The Rust prover loads and
launches what was written, with no Python.

What is written is a **kernel pack**, a directory of two files:

- ``kernels.c``: every kernel as a C function, as tinygrad rendered it;
- ``kernels.json``: for each, what it computes, its function's name, how many
  times it is launched, and its arguments in order with their sizes and types;
  with the device, the tinygrad version and a hash of the source.

A pack is how the prover computes. It is not part of a commitment or of a
proof, and a verifier never reads one. **It is code**: whoever can write a
pack decides what the prover runs, so keep one where you keep the prover.

The operations so far, for the CPU:

- ``blake2s_compress``: BLAKE2s's compression function on many rows at once,
  which is all of a Merkle tree's hashing.
- ``evaluate_layer`` and ``interpolate_layer``: a layer of the circle FFT
  over M31, from coefficients to evaluations and back. With ``scale``, which
  multiplies a column by one value, they are the proof library's
  ``evaluate`` and ``interpolate``.
- ``inner_product``: the sum of a column's values each times a weight in the
  extension field, which is how the proof library evaluates a column at a
  point outside its domain.
- ``accumulate_numerators`` and ``combine_quotients``: FRI's quotients. The
  first is the sum of a few columns each times a value of the extension
  field; the second is one sample point's term of the quotient, with the
  inverse of its denominator, at every row.
- ``fold_line`` and ``fold_circle_into_line``: FRI's folds, each pair of
  values of the extension field to one.
- ``lookup_fractions``, ``sum_rows`` and ``prefix_sum``: the lookup
  argument's columns, which are running sums of fractions.
- ``constraint``: one constraint of a table, at each row, times its
  coefficient.

None but the last depends on a model. A kernel is for one size, and the
prover does a column of any size with the kernels of a few: it hashes rows a
block at a time, takes a large column through the FFT 2^14 values at a time,
and folds and sums 2^12 rows at a time. So every pack has those kernels the
same. A constraint's kernel is for the shape of a constraint, which the
prover names: a pack has one for each shape its model's tables have.

    python -m tinystark kernels <pack dir> [--constraints <file>]
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from tinygrad import Tensor, dtypes

FORMAT = "tinystark-kernels/4"
SOURCE_FILE = "kernels.c"
MANIFEST_FILE = "kernels.json"

# The field: integers modulo 2^31 - 1.
P = (1 << 31) - 1

EVALUATE_LAYER = "evaluate_layer"
INTERPOLATE_LAYER = "interpolate_layer"
SCALE = "scale"
INNER_PRODUCT = "inner_product"
ACCUMULATE_NUMERATORS = "accumulate_numerators"
COMBINE_QUOTIENTS = "combine_quotients"
FOLD_LINE = "fold_line"
FOLD_CIRCLE_INTO_LINE = "fold_circle_into_line"
CONSTRAINT = "constraint"
LOOKUP_FRACTIONS = "lookup_fractions"
SUM_ROWS = "sum_rows"
PREFIX_SUM = "prefix_sum"
BLAKE2S_COMPRESS = "blake2s_compress"

# The format of a file of constraints' structures, which the prover writes
# for a model: ``tinystark-prover symbols``.
STRUCTURES_FORMAT = "tinystark-constraints/1"

# The sizes a pack has the FFT's layers for, as powers of two. 2^5 is the
# smallest column the proof library's SIMD backend uses its FFT for; the
# smaller ones it does a value at a time, and the prover leaves them to it.
# 2^14 values and the buffer they are written to are 128 kB, inside the cache
# a core has to itself: the prover does a larger column in pieces of that
# size, so no larger kernel is needed.
FFT_LOG_SIZES = tuple(range(5, 15))

# The numbers of rows a pack has the inner product for. The proof library
# holds a column in vectors of 16 values, so 2^4 is the smallest; a column
# of more than 2^12 rows is summed 2^12 at a time, each sum carried into the
# next.
INNER_PRODUCT_LOG_ROWS = tuple(range(4, 13))

# The numbers of rows a pack has the quotients' and the folds' kernels for,
# as powers of two: for a fold, the rows it writes. The proof library's SIMD
# backend does these only from 2^4 rows up, and the prover leaves the
# smaller ones to it. A column is done in blocks of the largest of these
# that fits it: 2^12 rows of the extension field are 64 kB.
SECURE_LOG_ROWS = (4, 8, 12)

# How many columns a kernel of ``accumulate_numerators`` adds in at once.
# The prover takes a sample point's columns sixteen at a time, then four,
# then one.
NUMERATOR_COLUMNS = (16, 4, 1)

# How many entries of the lookup argument a kernel of ``lookup_fractions``
# adds up in a column: the prover batches a table's entries two to a
# column, and a table with an odd number has one left over.
LOOKUP_ENTRIES = (2, 1)

# The most values an entry of the lookup argument has, which is the most the
# prover's relation combines.
LOOKUP_TUPLE = 6

# The rows a pack has ``prefix_sum`` for, as powers of two. A row's sum is of
# every row before it in the block, so a block is small: 32 rows, and 16 for
# the smallest table.
PREFIX_SUM_LOG_ROWS = (4, 5)

# The rows a constraint's kernel does in a call, as a power of two: 32,
# which is what the proof library's SIMD backend evaluates a table's
# constraints on at a time. The prover gathers a block's values into one
# buffer for it, so the kernel is the same for a table of any size.
CONSTRAINT_LOG_ROWS = 5

# The numbers of rows a pack has the compression for, as powers of two. The
# prover takes the largest that fits what is left to hash: a block of 2^10
# rows is 64 kB of message and as much of states, inside a core's own cache;
# 2^3 is one step of the compiler's 8-lane loop; 2^0 is for what is left.
BLAKE2S_LOG_ROWS = (0, 3, 10)


# ---------------------------------------------------------------------------
# The arithmetic, as tinygrad programs
# ---------------------------------------------------------------------------
#
# A column is uint32 with every value in [0, P]. **P is allowed, and stands
# for zero**: the proof library's SIMD backend holds values that way, and
# hashes what it holds. So a kernel must return P exactly where that
# backend's own code would, and each function below says where it does.
#
# The arithmetic is unsigned 32-bit, with one product in 64 bits. At the
# pinned tinygrad the simplifier is wrong about unsigned arithmetic that
# wraps: it moves a constant across a comparison as if nothing could. Two
# other ways of writing this file's butterfly came out wrong for that
# reason. What is written here gives it nothing to move:
#
# - no sum reaches 2^32, and the one product is below 2^62;
# - a comparison is of a sum with a constant, or of two values, and never of
#   a difference;
# - a difference that would be negative is only ever the branch not taken.
#
# Every kernel is held to the proof library's own result, bit for bit, by a
# test of the prover's.


def _wrapped(x: Tensor) -> Tensor:
    """``x`` in [0, 2P] as the value in [0, P] that the proof library's
    addition gives: ``x - P`` from P up, so 2P is P and P is zero."""
    return (x >= P).where(x - P, x)


def _difference(a: Tensor, b: Tensor) -> Tensor:
    """``a - b`` for ``a`` and ``b`` in [0, P], in [0, P], as the proof
    library's subtraction gives it: P only for P less zero."""
    return (a < b).where(a + (P - b), a - b)


def mulmod(a: Tensor, b: Tensor) -> Tensor:
    """``a * b`` modulo P, in [0, P) always, for uint32 ``a`` and ``b`` in
    [0, P]."""
    product = a.cast(dtypes.uint64) * b.cast(dtypes.uint64)  # at most P^2, below 2^62
    # 2^31 is 1 modulo P, so the high part is added to the low. The low part
    # is at most P and the high at most P - 1: the sum is below 2P.
    return _wrapped((product & P).cast(dtypes.uint32) + (product >> 31).cast(dtypes.uint32))


def butterfly(v0: Tensor, v1: Tensor, twiddle: Tensor) -> tuple[Tensor, Tensor]:
    """The proof library's butterfly: ``(v0 + v1 t, v0 - v1 t)`` modulo P.
    The sum is below P. The difference is P where ``v0`` is P and ``v1 t``
    is zero."""
    m = mulmod(v1, twiddle)
    return _wrapped(v0 + m), _difference(v0, m)


def ibutterfly(v0: Tensor, v1: Tensor, twiddle: Tensor) -> tuple[Tensor, Tensor]:
    """The proof library's inverse butterfly: ``(v0 + v1, (v0 - v1) t)``
    modulo P. The sum is P where both are P. The product is below P."""
    return _wrapped(v0 + v1), mulmod(_difference(v0, v1), twiddle)


def _fft_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int, op) -> Tensor:
    """One layer of the circle FFT in either direction: ``op`` on the two
    halves of each block of ``2^(layer + 1)`` values, with the block's
    twiddle.

    ``values`` are ``2^log_size`` uint32. ``twiddles`` are as the proof
    library's SIMD backend keeps them, each **doubled**, uint32:

    - for a layer above 0, the layer's own ``2^(log_size - layer - 1)``, one
      for each block;
    - for layer 0, **layer 1's** ``2^(log_size - 2)``. Layer 0's are made
      from them here, as the proof library makes them: each pair ``(x, y)``
      gives ``y, -y, -x, x`` for four pairs of values.
    """
    n = 1 << log_size
    plain = twiddles >> 1
    if layer:
        blocks, half = n >> (layer + 1), 1 << layer
        assert values.shape == (n,) and twiddles.shape == (blocks,), (values.shape, twiddles.shape)
        x = values.reshape(blocks, 2, half)
        low, high = op(x[:, 0, :], x[:, 1, :], plain.reshape(blocks, 1))
        return Tensor.stack(low, high, dim=1).reshape(n).contiguous()
    fours = n >> 3
    assert values.shape == (n,) and twiddles.shape == (2 * fours,), (values.shape, twiddles.shape)
    pairs, x = plain.reshape(fours, 2), values.reshape(fours, 8)
    tx, ty = pairs[:, 0], pairs[:, 1]
    out = []
    for pair, twiddle in enumerate((ty, P - ty, P - tx, tx)):
        out.extend(op(x[:, 2 * pair], x[:, 2 * pair + 1], twiddle))
    return Tensor.stack(*out, dim=1).reshape(n).contiguous()


def evaluate_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int) -> Tensor:
    """One layer of the circle FFT from coefficients to evaluations. The
    layers run from ``log_size - 1`` down to 0, and what comes out of layer
    0 is the evaluations in bit-reversed order. See :func:`_fft_layer`."""
    return _fft_layer(values, twiddles, log_size, layer, butterfly)


def interpolate_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int) -> Tensor:
    """One layer of the circle FFT from evaluations back towards
    coefficients, with the twiddles' inverses. The layers run from 0 up to
    ``log_size - 1``, and what comes out is the coefficients times
    ``2^log_size``: :func:`scale` divides. See :func:`_fft_layer`."""
    return _fft_layer(values, twiddles, log_size, layer, ibutterfly)


def scale(values: Tensor, factor: Tensor) -> Tensor:
    """Every value times ``factor``'s one value, modulo P, in [0, P)."""
    assert factor.shape == (1,)
    return mulmod(values, factor.expand(values.shape[0])).contiguous()


def inner_product(values: Tensor, weights: Tensor, carry: Tensor) -> Tensor:
    """``carry`` plus the sum over the rows of ``values`` times ``weights``,
    in the extension field: four values in [0, P).

    ``values`` are ``rows`` uint32. ``weights`` are ``4 * rows`` uint32, as
    the proof library's SIMD backend keeps a column of the extension field:
    for each 16 rows, their first coordinates, then their second, their
    third and their fourth. ``carry`` is four uint32 in [0, P], a sum so
    far, so that a column is summed a block after another.
    """
    rows = values.shape[0]
    assert rows % 16 == 0 and weights.shape == (4 * rows,) and carry.shape == (4,)
    v = values.reshape(rows // 16, 1, 16).cast(dtypes.uint64)
    w = weights.reshape(rows // 16, 4, 16).cast(dtypes.uint64)
    product = v * w
    # 2^31 is 1 modulo P, so a product's high part is added to its low.
    # Each term is then below 2^32, and there are at most 2^12 rows to a
    # block: the sum is far below 2^60.
    total = ((product & P) + (product >> 31)).sum(axis=(0, 2)) + carry.cast(dtypes.uint64)
    # The same once more: the low part is at most P and the high part below
    # 2^29, so the sum is below 2P.
    return _wrapped((total & P) + (total >> 31)).cast(dtypes.uint32).contiguous()


# ---------------------------------------------------------------------------
# The extension field, for FRI's quotients and folds
# ---------------------------------------------------------------------------
#
# A value of the extension field is four of the base field: ``(a + bi) +
# (c + di)u``, where ``i`` squared is -1 and ``u`` squared is ``2 + i``. A
# column of them is four columns, a coordinate each, and a kernel here
# writes its four one after another in one buffer.
#
# What these kernels write is always below P. The proof library's own
# results are too, for these operations: each ends in a sum or a difference
# of products, and a product is never P. So there is one right answer, and
# the order of the arithmetic is free. It is done with sums in 64 bits:
#
# - a product is folded once, to a value below 2^32 that is the product
#   modulo P;
# - a term to take away is added as ``2P`` less it, which is above zero;
# - a sum of them, far below 2^62, is folded and brought below P at the end.


def _folded(a: Tensor, b: Tensor) -> Tensor:
    """``a * b`` modulo P as uint64 below 2^32, for uint32 ``a`` and ``b``
    in [0, P]."""
    product = a.cast(dtypes.uint64) * b.cast(dtypes.uint64)
    return (product & P) + (product >> 31)


def _taken(term: Tensor) -> Tensor:
    """What to add in place of taking ``term`` away: ``2P - term``, for a
    folded product, which is below ``2P``."""
    return 2 * P - term


def _reduced(total: Tensor) -> Tensor:
    """A uint64 sum below 2^62 - 1 as its value modulo P, uint32 below P."""
    return _wrapped((total & P) + (total >> 31)).cast(dtypes.uint32)


def _secure_product(a: list, b: list, folded=None, taken=None) -> list:
    """``a * b`` in the extension field, each given as its four coordinates:
    four uint64 sums, each the coordinate modulo P and below 2^36.

    ``(a0 + a1 u)(b0 + b1 u) = (a0 b0 + (2 + i) a1 b1) + (a0 b1 + a1 b0) u``,
    with each of those a product of two values ``x + yi``.

    ``folded`` and ``taken`` stand in for :func:`_folded` and
    :func:`_taken` where a coordinate may be a number and not a column.
    """
    _folded, _taken = folded or globals()["_folded"], taken or globals()["_taken"]
    f = [[_folded(a[i], b[j]) for j in range(4)] for i in range(4)]
    return [
        f[0][0] + _taken(f[1][1]) + f[2][2] + f[2][2] + _taken(f[3][3]) + _taken(f[3][3])
        + _taken(f[2][3]) + _taken(f[3][2]),
        f[0][1] + f[1][0] + f[2][2] + _taken(f[3][3]) + f[2][3] + f[2][3] + f[3][2] + f[3][2],
        f[0][2] + _taken(f[1][3]) + f[2][0] + _taken(f[3][1]),
        f[0][3] + f[1][2] + f[2][1] + f[3][0],
    ]  # fmt: skip


def _coordinates(out: list[Tensor]) -> Tensor:
    """Four columns of ``rows`` as one of ``4 * rows``: the first
    coordinate of every row, then the second, the third and the fourth."""
    return Tensor.stack(*out, dim=0).reshape(4 * out[0].shape[0]).contiguous()


def _fold(values: list[Tensor], twiddle: Tensor, alpha: Tensor) -> Tensor:
    """Each pair of values folded into one: ``(v0 + v1) + alpha (v0 - v1) t``
    for the pair's twiddle ``t``, which is the proof library's inverse
    butterfly on each coordinate and then ``alpha`` times the second half
    added to the first.

    ``values`` are the four coordinates, ``2 * rows`` uint32 each, a pair's
    two values together. ``twiddle`` is ``rows`` uint32 in [0, P], a pair's
    own. ``alpha`` is four uint32 below P.
    """
    rows = twiddle.shape[0]
    assert len(values) == 4 and all(v.shape == (2 * rows,) for v in values) and alpha.shape == (4,)
    pairs = [v.reshape(rows, 2) for v in values]
    v0, v1 = [pair[:, 0] for pair in pairs], [pair[:, 1] for pair in pairs]
    second = [mulmod(_difference(v0[c], v1[c]), twiddle) for c in range(4)]
    product = _secure_product([alpha[i].reshape(1).expand(rows) for i in range(4)], second)
    wide = dtypes.uint64
    return _coordinates(
        [_reduced(product[c] + v0[c].cast(wide) + v1[c].cast(wide)) for c in range(4)]
    )


def fold_line(values: list[Tensor], twiddles: Tensor, alpha: Tensor) -> Tensor:
    """One fold of a line of FRI: the proof library's ``fold_line`` for a
    step of one. ``twiddles`` are the line's, ``rows`` uint32 **doubled**
    as the SIMD backend keeps them. See :func:`_fold`."""
    return _fold(values, twiddles >> 1, alpha)


def fold_circle_into_line(values: list[Tensor], twiddles: Tensor, alpha: Tensor) -> Tensor:
    """The fold of FRI's first layer, a circle's evaluations into a line's:
    the proof library's ``fold_circle_into_line``.

    ``twiddles`` are ``rows / 2`` uint32 doubled: the first of the circle
    domain's line twiddles, which are layer 1's of its FFT. The circle's own
    are made from them here as the FFT's layer 0 makes them: each pair
    ``(x, y)`` gives ``y, -y, -x, x`` for four pairs of values. See
    :func:`_fold`.
    """
    fours = twiddles.shape[0] // 2
    assert twiddles.shape == (2 * fours,)
    pairs = (twiddles >> 1).reshape(fours, 2)
    tx, ty = pairs[:, 0], pairs[:, 1]
    own = Tensor.stack(ty, P - ty, P - tx, tx, dim=1).reshape(4 * fours)
    return _fold(values, own, alpha)


def accumulate_numerators(carry: Tensor, coefficients: Tensor, columns: list[Tensor]) -> Tensor:
    """``carry`` plus each column times its coefficient, a value of the
    extension field: the sum the proof library's ``accumulate_numerators``
    makes of a sample point's columns, a few of them at a time.

    ``carry`` is ``4 * rows`` uint32 in [0, P], the four coordinates one
    after another. ``columns`` are ``rows`` uint32 each. ``coefficients``
    are four uint32 below P for each column, a column's four together.
    """
    rows, count = columns[0].shape[0], len(columns)
    assert all(column.shape == (rows,) for column in columns)
    assert carry.shape == (4 * rows,) and coefficients.shape == (4 * count,)
    sums = carry.reshape(4, rows)
    weights = coefficients.reshape(count, 4)
    out = []
    for c in range(4):
        total = sums[c].cast(dtypes.uint64)
        for k, column in enumerate(columns):
            total = total + _folded(weights[k, c].reshape(1).expand(rows), column)
        out.append(_reduced(total))
    return _coordinates(out)


def _inverse(x: Tensor) -> Tensor:
    """``1 / x`` modulo P, which is ``x`` to the power ``P - 2``, by 30
    squarings and 7 products."""

    def squared(value: Tensor, times: int) -> Tensor:
        for _ in range(times):
            value = mulmod(value, value)
        return value

    x5 = mulmod(squared(x, 2), x)
    x15 = mulmod(squared(x5, 1), x5)
    x125 = mulmod(squared(x15, 3), x5)
    x255 = mulmod(squared(x125, 1), x5)
    x65535 = mulmod(squared(x255, 8), x255)
    x16777215 = mulmod(squared(x65535, 8), x255)
    return mulmod(squared(x16777215, 7), x125)


def combine_quotients(
    carry: Tensor, numerators: list[Tensor], x: Tensor, y: Tensor, constants: Tensor
) -> Tensor:
    """``carry`` plus one sample point's term of FRI's quotient at each row:
    ``(numerator - first y) / denominator``, as the proof library's
    ``compute_quotients_and_combine`` adds them up.

    ``carry`` is ``4 * rows`` uint32 in [0, P], the four coordinates one
    after another. ``numerators`` are the four coordinates of the point's
    accumulated numerators at each row, ``rows`` uint32 each. ``x`` and
    ``y`` are the row's point of the domain, ``rows`` uint32 each.

    ``constants`` are ten uint32 below P, of the sample point ``(px, py)``
    with ``px = prx + pix u`` and ``py = pry + piy u``: the four of the
    numerators' first linear term; the two of ``pix``; the two of ``piy``;
    and the two of ``prx piy - pry pix``. The denominator is then
    ``y pix - x piy`` plus the last, a value ``a + bi``, and its inverse is
    ``(a - bi) / (a^2 + b^2)``.
    """
    rows = x.shape[0]
    assert len(numerators) == 4 and all(n.shape == (rows,) for n in numerators)
    assert carry.shape == (4 * rows,) and y.shape == (rows,) and constants.shape == (10,)
    wide = dtypes.uint64
    k = [constants[i].reshape(1).expand(rows) for i in range(10)]
    first, pix, piy, rest = k[0:4], k[4:6], k[6:8], k[8:10]
    denominator = [
        _reduced(_folded(y, pix[c]) + _taken(_folded(x, piy[c])) + rest[c].cast(wide))
        for c in range(2)
    ]
    norm = _reduced(
        _folded(denominator[0], denominator[0]) + _folded(denominator[1], denominator[1])
    )
    inverse = _inverse(norm)
    e0, e1 = mulmod(denominator[0], inverse), mulmod(P - denominator[1], inverse)
    m = [_reduced(numerators[c].cast(wide) + _taken(_folded(first[c], y))) for c in range(4)]
    sums = carry.reshape(4, rows)
    out = []
    for half in (0, 2):
        real = _folded(m[half], e0) + _taken(_folded(m[half + 1], e1))
        imaginary = _folded(m[half], e1) + _folded(m[half + 1], e0)
        out.append(_reduced(sums[half].cast(wide) + real))
        out.append(_reduced(sums[half + 1].cast(wide) + imaginary))
    return _coordinates(out)


# ---------------------------------------------------------------------------
# A constraint, from its structure
# ---------------------------------------------------------------------------
#
# The prover records each constraint of each table as symbols
# (``prover/src/symbols.rs``): a list of operations on values of the table's
# columns and on constants, with the constants' values left out. That list
# is a structure, and here it is written as a tinygrad program. The
# constants, among them the lookup and matmul challenges and a table's
# claimed sum, are the kernel's parameters, so a kernel serves every proof
# and every constraint of the same shape, in whichever table.
#
# As for FRI's quotients, what the proof library's SIMD backend adds to its
# accumulator is always below P, so the order of the arithmetic is free.


def structure_name(text: str) -> str:
    """The name of a structure: the BLAKE2s hash of its text, as the prover
    names it."""
    return hashlib.blake2s(text.encode()).hexdigest()


def constraint(
    structure: dict,
    carry: Tensor,
    values: Tensor,
    secure: Tensor | None = None,
    base: Tensor | None = None,
) -> Tensor:
    """``carry`` plus a constraint at each row times the row's coefficient:
    what the constraint framework adds to a proof's accumulator for it.

    ``carry`` is ``4 * rows`` uint32 in [0, P], the four coordinates one
    after another. ``values`` are ``rows`` uint32 for each value the
    structure reads, a value's rows together: a column of the table at the
    row, or at a row before or after it. After them are the four
    coordinates of each row's coefficient, ``rows`` uint32 each: the
    constraint's power of the proof's random coefficient, times the inverse
    of the table's vanishing polynomial at the row. ``base`` is the
    structure's constants of the base field, one uint32 each, and
    ``secure`` its constants of the extension field, four uint32 each;
    either is left out where the structure has none.
    """
    rows = carry.shape[0] // 4
    wide = dtypes.uint64
    assert values.shape == ((structure["values"] + 4) * rows,)
    assert (secure is None) == (structure["secure"] == 0)
    assert secure is None or secure.shape == (4 * structure["secure"],)
    assert (base is None) == (structure["base"] == 0)
    assert base is None or base.shape == (structure["base"],)
    columns = values.reshape(structure["values"] + 4, rows)

    def each(scalar: Tensor) -> Tensor:
        return scalar.reshape(1).expand(rows)

    def secure_constant(index: int) -> list[Tensor]:
        return [each(secure[4 * index + c]) for c in range(4)]

    # A value of the base field is a column, uint32 in [0, P], or a number
    # below P where the structure has a literal zero or one: a number is
    # worked out here and never becomes a column of its own. A value of the
    # extension field is four of either.
    #
    # The negative of a column is kept as what it is the negative of, and
    # never made: ``P - x`` added to another column and compared with P is
    # where the pinned tinygrad's simplifier goes wrong, moving P across the
    # comparison. A sum with a negative is a difference, a product with one
    # is the negative of a product, and what is left at the end is taken
    # away in the 64-bit sums, where nothing is compared.

    class Negative:
        def __init__(self, of):
            self.of = of

    def number(x) -> bool:
        return isinstance(x, int)

    def negative(x) -> bool:
        return isinstance(x, Negative)

    def neg(a):
        if number(a):
            return -a % P
        return a.of if negative(a) else Negative(a)

    def add(a, b):
        if negative(a) and negative(b):
            return Negative(add(a.of, b.of))
        if negative(a):
            return sub(b, a.of)
        if negative(b):
            return sub(a, b.of)
        if number(a) and number(b):
            return (a + b) % P
        if number(a):
            a, b = b, a
        return a if number(b) and b == 0 else _wrapped(a + b)

    def sub(a, b):
        if negative(b):
            return add(a, b.of)
        if negative(a):
            return Negative(add(a.of, b))
        if number(a) and number(b):
            return (a - b) % P
        if number(b):
            return a if b == 0 else (a < b).where(a + (P - b), a - b)
        if number(a):
            return Negative(b) if a == 0 else (b > a).where((P - b) + a, a - b)
        return _difference(a, b)

    def taken(term):
        return -term % P if number(term) else _taken(term)

    def folded(a, b):
        """``a * b`` modulo P: a number, or uint64 below 2^32."""
        if negative(a) or negative(b):
            product = folded(neg(a) if negative(a) else a, neg(b) if negative(b) else b)
            return product if negative(a) and negative(b) else taken(product)
        if number(a) and number(b):
            return a * b % P
        if number(a):
            a, b = b, a
        if number(b):
            if b == 0:
                return 0
            product = a.cast(wide) * b
            return (product & P) + (product >> 31)
        return _folded(a, b)

    def reduced(total):
        return total % P if number(total) else _reduced(total)

    def mul(a, b):
        if negative(a) or negative(b):
            product = mul(neg(a) if negative(a) else a, neg(b) if negative(b) else b)
            return product if negative(a) and negative(b) else neg(product)
        if number(a) and a == 1:
            return b
        if number(b) and b == 1:
            return a
        return reduced(folded(a, b))

    made: list = []
    for operation, *of in structure["nodes"]:
        a = made[of[0]] if of and operation not in ("value", "base", "secure") else None
        b = made[of[1]] if len(of) > 1 else None
        if operation == "zero":
            node = 0
        elif operation == "one":
            node = 1
        elif operation == "value":
            node = columns[of[0]]
        elif operation == "base":
            node = each(base[of[0]])
        elif operation == "add":
            node = add(a, b)
        elif operation == "sub":
            node = sub(a, b)
        elif operation == "mul":
            node = mul(a, b)
        elif operation == "neg":
            node = neg(a)
        elif operation == "secure_zero":
            node = [0, 0, 0, 0]
        elif operation == "secure_one":
            node = [1, 0, 0, 0]
        elif operation == "secure":
            node = secure_constant(of[0])
        elif operation == "lifted":
            node = [a, 0, 0, 0]
        elif operation == "combined":
            node = [made[index] for index in of]
        elif operation == "secure_add":
            node = [add(a[c], b[c]) for c in range(4)]
        elif operation == "secure_sub":
            node = [sub(a[c], b[c]) for c in range(4)]
        elif operation == "secure_neg":
            node = [neg(a[c]) for c in range(4)]
        elif operation == "secure_mul":
            node = [reduced(total) for total in _secure_product(a, b, folded, taken)]
        elif operation == "scaled":
            node = [mul(a[c], b) for c in range(4)]
        else:
            raise ValueError(f"a structure with the operation {operation!r}")
        made.append(node)

    coefficient = [columns[structure["values"] + c] for c in range(4)]
    product = _secure_product(coefficient, made[structure["constraint"]], folded, taken)
    sums = carry.reshape(4, rows)
    return _coordinates([_reduced(sums[c].cast(wide) + product[c]) for c in range(4)])


# ---------------------------------------------------------------------------
# The lookup argument's columns
# ---------------------------------------------------------------------------
#
# A table's interaction columns are running sums of fractions: for each of
# its entries, a multiplicity over the entry's values combined with the
# proof's lookup elements. The proof library's SIMD backend makes them a
# column at a time: the fractions of a column's entries added up at each
# row, over a common denominator, plus the column before; and for the last
# column, less a shift, the sum of every row so far. As for FRI's quotients,
# what it writes is below P, so the order of the arithmetic is free.


def _complex_product(a: list[Tensor], b: list[Tensor]) -> list[Tensor]:
    """``(a0 + a1 i)(b0 + b1 i)`` as two uint64 sums, each the part modulo P
    and below 2^34."""
    return [
        _folded(a[0], b[0]) + _taken(_folded(a[1], b[1])),
        _folded(a[0], b[1]) + _folded(a[1], b[0]),
    ]


def _secure_inverse(d: list[Tensor]) -> list[Tensor]:
    """``1 / d`` in the extension field, for ``d`` as four uint32 in [0, P]:
    four uint32 in [0, P], to be multiplied by and not added to.

    With ``d = a + bu``: ``(a + bu)(a - bu) = a^2 - (2 + i) b^2``, a value
    ``w = x + yi`` whose inverse is ``(x - yi) / (x^2 + y^2)``. So ``1 / d``
    is ``a / w - (b / w) u``.
    """
    wide = dtypes.uint64
    a, b = d[0:2], d[2:4]
    a2 = [_reduced(part).cast(wide) for part in _complex_product(a, a)]
    b2 = [_reduced(part).cast(wide) for part in _complex_product(b, b)]
    # (2 + i)(x + yi) = (2x - y) + (x + 2y)i, taken from a^2.
    w = [
        _reduced(a2[0] + (P - b2[0]) + (P - b2[0]) + b2[1]),
        _reduced(a2[1] + (P - b2[0]) + (P - b2[1]) + (P - b2[1])),
    ]
    norm = _reduced(_folded(w[0], w[0]) + _folded(w[1], w[1]))
    inverse = _inverse(norm)
    of_w = [mulmod(w[0], inverse), mulmod(P - w[1], inverse)]
    first = [_reduced(part) for part in _complex_product(a, of_w)]
    second = [_reduced(part) for part in _complex_product([P - b[0], P - b[1]], of_w)]
    return first + second


def lookup_fractions(
    previous: Tensor, values: Tensor, elements: Tensor, signs: Tensor, entries: int
) -> Tensor:
    """``previous`` plus the fractions of one or two entries of the lookup
    argument at each row: a column of the running sum across a row, as the
    proof library's ``LogupTraceGenerator`` makes it.

    An entry's fraction is its multiplicity over its denominator:
    ``sum of power_i value_i - z``, for the entry's values and the lookup
    elements. Two fractions are added over the product of their
    denominators.

    ``previous`` is ``4 * rows`` uint32 in [0, P], the four coordinates one
    after another. ``values`` are, for each entry, its six values and then
    its multiplicity, ``rows`` uint32 each: a value the entry does not have
    is zero. ``elements`` are the six powers and then ``z``, four uint32
    each, below P. ``signs`` is one uint32 for each entry, 1 or ``P - 1``:
    what its multiplicity is multiplied by.
    """
    rows = previous.shape[0] // 4
    width = LOOKUP_TUPLE + 1
    assert entries in LOOKUP_ENTRIES and values.shape == (width * entries * rows,)
    assert elements.shape == (4 * width,) and signs.shape == (entries,)
    wide = dtypes.uint64
    columns = values.reshape(width * entries, rows)
    element = elements.reshape(width, 4)

    def each(scalar: Tensor) -> Tensor:
        return scalar.reshape(1).expand(rows)

    numerators, denominators = [], []
    for entry in range(entries):
        mine = columns[width * entry : width * (entry + 1)]
        denominator = []
        for c in range(4):
            total = (P - each(element[LOOKUP_TUPLE, c])).cast(wide)
            for i in range(LOOKUP_TUPLE):
                total = total + _folded(each(element[i, c]), mine[i])
            denominator.append(_reduced(total))
        denominators.append(denominator)
        numerators.append(mulmod(mine[LOOKUP_TUPLE], each(signs[entry])))

    if entries == 2:
        # n0 / d0 + n1 / d1 = (n0 d1 + n1 d0) / (d0 d1)
        numerator = [
            _reduced(
                _folded(numerators[0], denominators[1][c])
                + _folded(numerators[1], denominators[0][c])
            )
            for c in range(4)
        ]
        denominator = [_reduced(total) for total in _secure_product(*denominators)]
        fraction = _secure_product(numerator, _secure_inverse(denominator))
    else:
        inverse = _secure_inverse(denominators[0])
        fraction = [_folded(numerators[0], inverse[c]) for c in range(4)]
    sums = previous.reshape(4, rows)
    return _coordinates([_reduced(sums[c].cast(wide) + fraction[c]) for c in range(4)])


def sum_rows(carry: Tensor, values: Tensor) -> Tensor:
    """``carry`` plus the sum of a column of the extension field over its
    rows: four uint32 below P. ``values`` is ``4 * rows`` uint32 in [0, P],
    the four coordinates one after another; ``carry`` is four."""
    rows = values.shape[0] // 4
    assert carry.shape == (4,) and rows <= 1 << 20
    total = values.reshape(4, rows).cast(dtypes.uint64).sum(axis=1) + carry.cast(dtypes.uint64)
    return _reduced(total).contiguous()


def prefix_sum(carry: Tensor, values: Tensor, shift: Tensor) -> Tensor:
    """At each row, ``carry`` plus the sum of every value up to and with the
    row's own, each less ``shift``: the last column of the lookup argument,
    a block of rows at a time, with what the block before ended on carried
    in. ``values`` is ``4 * rows`` uint32 in [0, P], the four coordinates
    one after another, the rows in the table's own order; ``carry`` and
    ``shift`` are four uint32 in [0, P] and below P."""
    rows = values.shape[0] // 4
    assert carry.shape == (4,) and shift.shape == (4,) and rows <= 1 << 10
    wide = dtypes.uint64
    less = (P - shift).cast(wide).reshape(4, 1).expand(4, rows)
    running = (values.reshape(4, rows).cast(wide) + less).cumsum(axis=1)
    total = running + carry.cast(wide).reshape(4, 1).expand(4, rows)
    return _reduced(total).reshape(4 * rows).contiguous()


# ---------------------------------------------------------------------------
# BLAKE2s's compression function, as a tinygrad program
# ---------------------------------------------------------------------------
#
# RFC 7693, section 3.2, on unsigned 32-bit words, a row to a hash. Nothing
# here compares or divides, which is where the pinned tinygrad's simplifier
# goes wrong on unsigned numbers: additions wrap, and every shift is of the
# result of an exclusive or. The prover's tests hold the kernel to the proof
# library's own hashes.

_WORD = 0xFFFFFFFF
BLAKE2S_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)  # fmt: skip
BLAKE2S_SIGMA = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
    (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
    (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
    (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
    (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
    (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
    (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
    (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
    (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0),
)

# A word here is a uint32 Tensor or, for a constant, a Python int below 2^32.
# The constants are kept as ints for as long as they meet only one another, so
# that tinygrad is handed a wrapped sum and never one it would have to wrap.


def _add(*words):
    constant = sum(word for word in words if isinstance(word, int)) & _WORD
    tensors = [word for word in words if not isinstance(word, int)]
    if not tensors:
        return constant
    total = tensors[0]
    for tensor in tensors[1:]:
        total = total + tensor
    return total + constant if constant else total


def _xor(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a ^ b
    return b ^ a if isinstance(a, int) else a ^ b


def _rotate_right(word, bits: int):
    if isinstance(word, int):
        return ((word >> bits) | (word << (32 - bits))) & _WORD
    return (word >> bits) | (word << (32 - bits))


def blake2s_compress(state, message, counter, final):
    """BLAKE2s's compression function ``F``: the eight words of the next
    state, from the eight of ``state`` and the sixteen of ``message``.

    ``counter`` is how many bytes have been hashed, this block's included,
    which the prover keeps below 2^32; ``final`` is all ones for a hash's
    last block and zero for the others.
    """
    iv = BLAKE2S_IV
    v = [*state, iv[0], iv[1], iv[2], iv[3], _xor(counter, iv[4]), iv[5], _xor(final, iv[6]), iv[7]]

    def mix(a: int, b: int, c: int, d: int, x, y) -> None:
        v[a] = _add(v[a], v[b], x)
        v[d] = _rotate_right(_xor(v[d], v[a]), 16)
        v[c] = _add(v[c], v[d])
        v[b] = _rotate_right(_xor(v[b], v[c]), 12)
        v[a] = _add(v[a], v[b], y)
        v[d] = _rotate_right(_xor(v[d], v[a]), 8)
        v[c] = _add(v[c], v[d])
        v[b] = _rotate_right(_xor(v[b], v[c]), 7)

    for order in BLAKE2S_SIGMA:
        m = [message[index] for index in order]
        mix(0, 4, 8, 12, m[0], m[1])
        mix(1, 5, 9, 13, m[2], m[3])
        mix(2, 6, 10, 14, m[4], m[5])
        mix(3, 7, 11, 15, m[6], m[7])
        mix(0, 5, 10, 15, m[8], m[9])
        mix(1, 6, 11, 12, m[10], m[11])
        mix(2, 7, 8, 13, m[12], m[13])
        mix(3, 4, 9, 14, m[14], m[15])
    return [_xor(_xor(state[i], v[i]), v[i + 8]) for i in range(8)]


def blake2s_compress_rows(state: Tensor, message: list[Tensor], parameters: Tensor) -> Tensor:
    """The compression of every row: ``rows`` states of eight words each, a
    hash after another, from as many states and sixteen columns of message
    words.

    ``state`` is ``8 * rows`` uint32, row by row: a hash's eight words
    together, as the proof library keeps a hash. ``message[j]`` is each
    row's word ``j``, ``rows`` uint32: a column of a trace, as it is.
    ``parameters`` is the counter and the final flag of
    :func:`blake2s_compress`, the same for every row.
    """
    rows = message[0].shape[0]
    assert state.shape == (8 * rows,) and len(message) == 16 and parameters.shape == (2,)
    assert all(word.shape == (rows,) for word in message)
    words = state.reshape(rows, 8)
    out = blake2s_compress([words[:, i] for i in range(8)], message, parameters[0], parameters[1])
    return Tensor.stack(*out, dim=1).reshape(8 * rows).contiguous()


# ---------------------------------------------------------------------------
# Rendering: a tinygrad program as a device's source, without running it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Argument:
    """One buffer a kernel takes, in the order of its function's parameters."""

    role: str
    dtype: str
    size: int

    def as_json(self) -> dict:
        return {"role": self.role, "dtype": self.dtype, "size": self.size}


@dataclass(frozen=True)
class Kernel:
    """One kernel of a pack: a C function that is called once to do the
    whole of its work.

    ``log_size`` is the size the kernel is for, as a power of two: values
    for a layer of the FFT or for ``scale``, rows for the compression, the
    inner product and the quotients, rows written for a fold. ``layer`` is
    ``None`` for an operation that has no layers.
    """

    operation: str
    log_size: int
    layer: int | None
    function: str
    arguments: tuple[Argument, ...]
    source: str
    # For a constraint's kernel, the name of the structure it was written from.
    structure: str | None = None

    def as_json(self) -> dict:
        return {
            "operation": self.operation,
            "log_size": self.log_size,
            **({} if self.layer is None else {"layer": self.layer}),
            **({} if self.structure is None else {"structure": self.structure}),
            "function": self.function,
            "arguments": [argument.as_json() for argument in self.arguments],
        }


def _c_renderer():
    """tinygrad's C renderer for the CPU, asked for C that any compiler takes.

    tinygrad's own CPU device hands its kernels to clang and writes them with
    clang's vector types. With those turned off it writes plain loops, which
    gcc compiles as well, and the compiler is left to vectorize them.
    """
    from tinygrad.renderer import Target
    from tinygrad.renderer.cstyle import ClangRenderer

    class PlainC(ClangRenderer):
        supports_float4 = False

    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    # The architecture names the compiler tinygrad would run. Nothing is
    # compiled here, and the source does not depend on it.
    return PlainC(Target(device="CPU", renderer="CLANG", arch=f"{arch},native"))


def _render(output: Tensor, inputs: list[Tensor], unrolled: int | None = None):
    """The one kernel that computes ``output`` from ``inputs``, as source.

    These are the steps tinygrad takes to make a program of a kernel, without
    the last, which hands the source to the device's compiler: no compiler
    and no device is needed to write a pack. Returns the program's
    description, the order its function takes the inputs in, as indices into
    ``inputs``, and its source.

    ``unrolled`` names an axis of the output to write out in full, in place
    of tinygrad's own choice of how to loop: one statement for each place
    along it, inside the loops over the others.

    The kernel is one function called once: tinygrad is not let cut it into
    parts for threads. The prover has threads of its own, and hands each a
    piece that fits a core's cache.
    """
    import dataclasses

    from tinygrad.codegen import do_linearize, full_rewrite_to_sink
    from tinygrad.codegen.opt import Opt, OptOps
    from tinygrad.helpers import Context
    from tinygrad.uop.ops import Ops, ProgramInfo, UOp

    renderer = _c_renderer()
    with Context(ALLOW_DEVICE_USAGE=0, NUM_CPU_THREADS=1):
        linear, variables = output.linear_with_vars()
        if len(linear.src) != 1 or variables:
            raise RuntimeError(f"expected one kernel, got {len(linear.src)}")
        call = linear.src[0]
        ast, buffers = call.src[0], call.src[1:]
        # The output's buffer first, then every input once, in an order that
        # is tinygrad's to choose.
        bases = [tensor.uop.base for tensor in inputs]
        order = [
            next((index for index, base in enumerate(bases) if base is buffer), None)
            for buffer in buffers[1:]
        ]
        if sorted(order, key=lambda index: -1 if index is None else index) != list(
            range(len(inputs))
        ):
            raise RuntimeError("the kernel's buffers are not the output and then each input once")
        if unrolled is not None:
            unroll = (Opt(OptOps.UPCAST, unrolled, 0),)
            ast = ast.replace(arg=dataclasses.replace(ast.arg, opts_to_apply=unroll))
        sink = full_rewrite_to_sink(ast, renderer, optimize=ast.tag is None)
        info = ProgramInfo.from_sink(sink, renderer.target)
        program = do_linearize(renderer, UOp(Ops.PROGRAM, src=(sink,), arg=info), sink)
        source = renderer.render(list(program.src[1].src))
    count = len(buffers)
    if info.globals != tuple(range(count)) or info.outs != (0,) or info.ins != tuple(range(1, count)):
        raise RuntimeError(f"unexpected buffers: {info.globals}, {info.outs}, {info.ins}")
    if info.vars or tuple(info.global_size) != (1, 1, 1):
        raise RuntimeError(f"the kernel was cut into parts: {info.global_size}")
    return info, order, source


def _renamed(info, source: str, function: str) -> str:
    """The source with its one function given the pack's name for it."""
    opening = f"void {info.function_name}("
    if source.count(opening) != 1:
        raise RuntimeError(f"{info.function_name} is not defined once in its source")
    return source.replace(opening, f"void {function}(").strip() + "\n"


def _kernel(
    operation: str,
    log_size: int,
    layer: int | None,
    output: Tensor,
    takes: list[tuple[Tensor, Argument]],
    *,
    in_order: bool,
    unrolled: int | None = None,
    suffix: str = "",
) -> Kernel:
    """``output`` as a kernel of the pack, as C for the CPU.

    ``takes`` are the buffers it is computed from, each with what the
    manifest says of it. The function takes them in an order tinygrad
    chooses, which the kernel's arguments give. ``in_order`` says that the
    prover hands them over in the order given here, and so that tinygrad
    must have kept it.
    """
    info, order, source = _render(output, [tensor for tensor, _ in takes], unrolled)
    if in_order and order != list(range(len(takes))):
        raise RuntimeError(f"{operation}'s buffers are in the order {order}")
    function = f"tinystark_{operation}_{log_size}" + ("" if layer is None else f"_{layer}")
    function += suffix
    if output.dtype != dtypes.uint32:
        raise RuntimeError(f"{operation} writes {output.dtype}, and a column is uint32")
    result = Argument("output", "uint32", output.shape[0])
    return Kernel(
        operation=operation,
        log_size=log_size,
        layer=layer,
        function=function,
        arguments=(result, *[takes[index][1] for index in order]),
        source=_renamed(info, source, function),
    )


def _empty(role: str, size: int) -> tuple[Tensor, Argument]:
    """A buffer of ``size`` uint32 that a kernel reads, and what the
    manifest says of it."""
    return Tensor.empty(size, dtype=dtypes.uint32, device="CPU"), Argument(role, "uint32", size)


def _render_fft_layer(operation: str, program, log_size: int, layer: int) -> Kernel:
    if log_size not in FFT_LOG_SIZES or not 0 <= layer < log_size:
        raise ValueError(f"no layer {layer} of size 2^{log_size}")
    n = 1 << log_size
    values = _empty("values", n)
    # Layer 0 is given layer 1's twiddles, and makes its own from them.
    twiddles = _empty("twiddles", n >> (max(layer, 1) + 1))
    output = program(values[0], twiddles[0], log_size, layer)
    # Layer 0 is one loop over groups of eight values, with the eight
    # written out in it.
    unrolled = None if layer else 1
    return _kernel(
        operation, log_size, layer, output, [values, twiddles], in_order=True, unrolled=unrolled
    )


@functools.lru_cache(maxsize=None)
def render_evaluate_layer(log_size: int, layer: int) -> Kernel:
    """The kernel for one layer of ``evaluate`` at one size."""
    return _render_fft_layer(EVALUATE_LAYER, evaluate_layer, log_size, layer)


@functools.lru_cache(maxsize=None)
def render_interpolate_layer(log_size: int, layer: int) -> Kernel:
    """The kernel for one layer of ``interpolate`` at one size."""
    return _render_fft_layer(INTERPOLATE_LAYER, interpolate_layer, log_size, layer)


@functools.lru_cache(maxsize=None)
def render_scale(log_size: int) -> Kernel:
    """The kernel that multiplies ``2^log_size`` values by one."""
    if log_size not in FFT_LOG_SIZES:
        raise ValueError(f"no scale of size 2^{log_size}")
    values, factor = _empty("values", 1 << log_size), _empty("factor", 1)
    output = scale(values[0], factor[0])
    return _kernel(SCALE, log_size, None, output, [values, factor], in_order=True)


@functools.lru_cache(maxsize=None)
def render_inner_product(log_rows: int) -> Kernel:
    """The kernel for the inner product of ``2^log_rows`` rows."""
    if log_rows not in INNER_PRODUCT_LOG_ROWS:
        raise ValueError(f"no inner product of 2^{log_rows} rows")
    rows = 1 << log_rows
    values, weights, carry = _empty("values", rows), _empty("weights", 4 * rows), _empty("carry", 4)
    output = inner_product(values[0], weights[0], carry[0])
    return _kernel(INNER_PRODUCT, log_rows, None, output, [values, weights, carry], in_order=True)


@functools.lru_cache(maxsize=None)
def render_blake2s_compress(log_rows: int) -> Kernel:
    """The kernel that compresses ``2^log_rows`` rows.

    One loop over the rows, with a row's eight words written out in it. The
    function takes its buffers in an order tinygrad chooses, which the
    kernel's arguments give, and the prover hands them over by role.

    Writing one takes about a second, and every pack has the same ones: what
    was written is kept for the rest of the process.
    """
    if not 0 <= log_rows <= 27:
        raise ValueError(f"no compression of 2^{log_rows} rows")
    rows = 1 << log_rows
    state = _empty("state", 8 * rows)
    message = [_empty(f"message_{word}", rows) for word in range(16)]
    parameters = _empty("parameters", 2)
    output = blake2s_compress_rows(state[0], [word for word, _ in message], parameters[0])
    # The output is rows by words. The words are the second axis of the
    # kernel's loops, and the only one where there is a single row.
    return _kernel(
        BLAKE2S_COMPRESS,
        log_rows,
        None,
        output,
        [state, *message, parameters],
        in_order=False,
        unrolled=1 if log_rows else 0,
    )


def _secure_rows(log_rows: int, what: str) -> int:
    if log_rows not in SECURE_LOG_ROWS:
        raise ValueError(f"no {what} of 2^{log_rows} rows")
    return 1 << log_rows


def _render_fold(operation: str, program, log_rows: int, twiddles: int) -> Kernel:
    rows = _secure_rows(log_rows, "fold")
    values = [_empty(f"values_{c}", 2 * rows) for c in range(4)]
    line, alpha = _empty("twiddles", twiddles), _empty("alpha", 4)
    output = program([value for value, _ in values], line[0], alpha[0])
    # The output is coordinates by rows: one loop over the rows, with a
    # row's four coordinates written out in it.
    return _kernel(
        operation, log_rows, None, output, [*values, line, alpha], in_order=False, unrolled=0
    )


@functools.lru_cache(maxsize=None)
def render_fold_line(log_rows: int) -> Kernel:
    """The kernel that folds ``2 * 2^log_rows`` values of a line into
    ``2^log_rows``. It takes its buffers in an order tinygrad chooses, as
    the kernels below do: the prover hands them over by role."""
    return _render_fold(FOLD_LINE, fold_line, log_rows, 1 << log_rows)


@functools.lru_cache(maxsize=None)
def render_fold_circle_into_line(log_rows: int) -> Kernel:
    """The kernel that folds ``2 * 2^log_rows`` values of a circle domain
    into ``2^log_rows`` of a line."""
    return _render_fold(FOLD_CIRCLE_INTO_LINE, fold_circle_into_line, log_rows, 1 << log_rows >> 1)


@functools.lru_cache(maxsize=None)
def render_accumulate_numerators(log_rows: int, columns: int) -> Kernel:
    """The kernel that adds ``columns`` columns of ``2^log_rows`` rows,
    each times its coefficient, to a sum."""
    rows = _secure_rows(log_rows, "sum of numerators")
    if columns not in NUMERATOR_COLUMNS:
        raise ValueError(f"no sum of {columns} columns' numerators")
    carry, coefficients = _empty("carry", 4 * rows), _empty("coefficients", 4 * columns)
    takes = [_empty(f"column_{k}", rows) for k in range(columns)]
    output = accumulate_numerators(carry[0], coefficients[0], [column for column, _ in takes])
    return _kernel(
        ACCUMULATE_NUMERATORS,
        log_rows,
        None,
        output,
        [carry, coefficients, *takes],
        in_order=False,
        unrolled=0,
        suffix=f"_{columns}",
    )


@functools.lru_cache(maxsize=None)
def render_combine_quotients(log_rows: int) -> Kernel:
    """The kernel that adds one sample point's term of the quotient at
    ``2^log_rows`` rows."""
    rows = _secure_rows(log_rows, "quotient")
    carry = _empty("carry", 4 * rows)
    numerators = [_empty(f"numerator_{c}", rows) for c in range(4)]
    x, y, constants = _empty("x", rows), _empty("y", rows), _empty("constants", 10)
    output = combine_quotients(
        carry[0], [numerator for numerator, _ in numerators], x[0], y[0], constants[0]
    )
    return _kernel(
        COMBINE_QUOTIENTS,
        log_rows,
        None,
        output,
        [carry, *numerators, x, y, constants],
        in_order=False,
        unrolled=0,
    )


@functools.lru_cache(maxsize=None)
def render_lookup_fractions(log_rows: int, entries: int) -> Kernel:
    """The kernel for a column of the lookup argument's fractions over
    ``2^log_rows`` rows, of one entry or of two."""
    rows = _secure_rows(log_rows, "column of fractions")
    if entries not in LOOKUP_ENTRIES:
        raise ValueError(f"no column of {entries} entries' fractions")
    width = LOOKUP_TUPLE + 1
    previous = _empty("previous", 4 * rows)
    values = _empty("values", width * entries * rows)
    elements, signs = _empty("elements", 4 * width), _empty("signs", entries)
    output = lookup_fractions(previous[0], values[0], elements[0], signs[0], entries)
    return _kernel(
        LOOKUP_FRACTIONS,
        log_rows,
        None,
        output,
        [previous, values, elements, signs],
        in_order=False,
        unrolled=0,
        suffix=f"_{entries}",
    )


@functools.lru_cache(maxsize=None)
def render_sum_rows(log_rows: int) -> Kernel:
    """The kernel that sums ``2^log_rows`` rows of a column of the extension
    field."""
    rows = _secure_rows(log_rows, "sum of rows")
    carry, values = _empty("carry", 4), _empty("values", 4 * rows)
    return _kernel(
        SUM_ROWS, log_rows, None, sum_rows(carry[0], values[0]), [carry, values], in_order=False
    )


@functools.lru_cache(maxsize=None)
def render_prefix_sum(log_rows: int) -> Kernel:
    """The kernel for the running sum down ``2^log_rows`` rows."""
    if log_rows not in PREFIX_SUM_LOG_ROWS:
        raise ValueError(f"no running sum of 2^{log_rows} rows")
    rows = 1 << log_rows
    carry, values, shift = _empty("carry", 4), _empty("values", 4 * rows), _empty("shift", 4)
    output = prefix_sum(carry[0], values[0], shift[0])
    return _kernel(PREFIX_SUM, log_rows, None, output, [carry, values, shift], in_order=False)


@functools.lru_cache(maxsize=None)
def render_constraint(text: str) -> Kernel:
    """The kernel for the constraint whose structure has this text, as the
    prover wrote it: 32 rows a call."""
    import dataclasses

    structure = json.loads(text)
    rows, name = 1 << CONSTRAINT_LOG_ROWS, structure_name(text)
    carry = _empty("carry", 4 * rows)
    values = _empty("values", (structure["values"] + 4) * rows)
    takes = [carry, values]
    secure = base = None
    if structure["secure"]:
        secure = _empty("secure", 4 * structure["secure"])
        takes.append(secure)
    if structure["base"]:
        base = _empty("base", structure["base"])
        takes.append(base)
    output = constraint(
        structure,
        carry[0],
        values[0],
        None if secure is None else secure[0],
        None if base is None else base[0],
    )
    kernel = _kernel(
        CONSTRAINT,
        CONSTRAINT_LOG_ROWS,
        None,
        output,
        takes,
        in_order=False,
        unrolled=0,
        suffix=f"_{name[:16]}",
    )
    return dataclasses.replace(kernel, structure=name)


def parse_structures(text: str) -> tuple[str, ...]:
    """The texts of the structures in what ``tinystark-prover symbols``
    printed for a model."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("format") != STRUCTURES_FORMAT:
        raise ValueError(f"not constraints' structures of the format {STRUCTURES_FORMAT}")
    texts = tuple(data["structures"])
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("a structure is its text")
    return texts


def read_structures(path: Path | str) -> tuple[str, ...]:
    """The texts of the structures in a file the prover wrote."""
    try:
        return parse_structures(Path(path).read_text())
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


# ---------------------------------------------------------------------------
# A pack
# ---------------------------------------------------------------------------


def tinygrad_version() -> str:
    return metadata.version("tinygrad")


@functools.lru_cache(maxsize=None)
def render_pack(structures: tuple[str, ...] = ()) -> tuple[str, str]:
    """The two files of a pack: the source and the manifest, as text.

    Without ``structures`` every pack is the same pack: none of those
    kernels depends on a model. ``structures`` are the texts of the
    structures of a model's constraints, and each adds its kernel, in the
    order of their names."""
    by_name = sorted(set(structures), key=structure_name)
    kernels = (
        [render_blake2s_compress(log_rows) for log_rows in BLAKE2S_LOG_ROWS]
        + [render_inner_product(log_rows) for log_rows in INNER_PRODUCT_LOG_ROWS]
        + [
            render(log_size, layer)
            for render in (render_evaluate_layer, render_interpolate_layer)
            for log_size in FFT_LOG_SIZES
            for layer in range(log_size)
        ]
        + [render_scale(log_size) for log_size in FFT_LOG_SIZES]
        + [
            render_accumulate_numerators(log_rows, columns)
            for log_rows in SECURE_LOG_ROWS
            for columns in NUMERATOR_COLUMNS
        ]
        + [
            render(log_rows)
            for render in (render_combine_quotients, render_fold_line, render_fold_circle_into_line)
            for log_rows in SECURE_LOG_ROWS
        ]
        + [
            render_lookup_fractions(log_rows, entries)
            for log_rows in SECURE_LOG_ROWS
            for entries in LOOKUP_ENTRIES
        ]
        + [render_sum_rows(log_rows) for log_rows in SECURE_LOG_ROWS]
        + [render_prefix_sum(log_rows) for log_rows in PREFIX_SUM_LOG_ROWS]
        + [render_constraint(text) for text in by_name]
    )
    names = [kernel.function for kernel in kernels]
    assert len(set(names)) == len(names), "two kernels of one name"
    source = (
        "/* Written by tinygrad for tinystark's prover: python -m tinystark kernels.\n"
        "   Not to be edited: kernels.json holds this file's hash. */\n\n"
        + "\n".join(kernel.source for kernel in kernels)
    )
    head = {
        "format": FORMAT,
        "device": "CPU",
        "language": "C",
        "tinygrad": tinygrad_version(),
        "source": {
            "file": SOURCE_FILE,
            "blake2s": hashlib.blake2s(source.encode()).hexdigest(),
        },
    }
    # A kernel to a line, so that a pack kept in a repository reads and
    # compares line by line.
    lines = ",\n".join("  " + json.dumps(kernel.as_json()) for kernel in kernels)
    manifest = json.dumps(head, indent=1)[:-2] + ',\n "kernels": [\n' + lines + "\n ]\n}\n"
    json.loads(manifest)
    return source, manifest


def write_pack(directory: Path | str, structures: tuple[str, ...] = ()) -> Path:
    """Writes the kernel pack for the CPU into ``directory`` and returns it,
    with a constraint kernel for each of ``structures``."""
    directory = Path(directory)
    source, manifest = render_pack(tuple(structures))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SOURCE_FILE).write_text(source)
    (directory / MANIFEST_FILE).write_text(manifest)
    return directory
