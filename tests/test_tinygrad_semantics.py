"""Pins down the tinygrad integer behaviour that quant.py depends on.

The first group are requirements: quant.py is wrong if any of them stops
holding. The second group documents traps. A trap test failing after a pin
change is good news about tinygrad, and only means the comment in quant.py
needs updating.
"""

import numpy as np
from tinygrad import Tensor, dtypes

NEGATIVES_AND_EDGES = np.array(
    [-9, -8, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 9, -(2**29), 2**29 - 1],
    dtype=np.int32,
)


# ---- requirements --------------------------------------------------------


def test_right_shift_on_signed_int32_floors(device):
    t = Tensor(NEGATIVES_AND_EDGES, device=device)
    for shift in (1, 2, 3, 7):
        expected = [int(v) >> shift for v in NEGATIVES_AND_EDGES.tolist()]
        result = t >> shift
        assert result.dtype == dtypes.int32
        assert result.tolist() == expected, shift


def test_python_constant_added_to_int32_is_exact(device):
    t = Tensor(NEGATIVES_AND_EDGES[:-2], device=device)
    assert (t + (1 << 20)).tolist() == [int(v) + (1 << 20) for v in NEGATIVES_AND_EDGES[:-2]]


def test_int32_matmul_is_exact_at_int8_extremes(device):
    x = np.full((2, 16), -128, dtype=np.int8)
    w = np.full((3, 16), -128, dtype=np.int8)
    result = Tensor(x, device=device).cast(dtypes.int32) @ Tensor(w, device=device).cast(dtypes.int32).T
    assert result.dtype == dtypes.int32
    assert result.tolist() == [[16 * 128 * 128] * 3] * 2


def test_clip_and_cast_to_int8_saturate(device):
    q = Tensor(np.array([-(2**29), -129, -128, -1, 0, 127, 128, 2**29 - 1], dtype=np.int32), device=device)
    y = q.clip(-128, 127).cast(dtypes.int8)
    assert y.dtype == dtypes.int8
    assert y.tolist() == [-128, -128, -128, -1, 0, 127, 127, 127]


def test_table_lookup_with_int32_index(device):
    table = (np.arange(256, dtype=np.int64) * 7 % 256 - 128).astype(np.int8)
    x = np.array([-128, -127, -1, 0, 1, 126, 127], dtype=np.int8)
    result = Tensor(table, device=device)[Tensor(x, device=device).cast(dtypes.int32) + 128]
    assert result.dtype == dtypes.int8
    assert result.tolist() == table[x.astype(np.int64) + 128].tolist()


def test_realized_tensor_stays_readable(device):
    a = (Tensor(np.arange(6, dtype=np.int32), device=device) * 3).realize()
    b = (a + 1).realize()
    assert a.tolist() == [0, 3, 6, 9, 12, 15]
    assert b.tolist() == [1, 4, 7, 10, 13, 16]


# ---- traps ---------------------------------------------------------------


def test_trap_int8_times_int8_stays_int8(device):
    a = Tensor(np.array([100], dtype=np.int8), device=device)
    assert (a * a).dtype == dtypes.int8, "tinygrad now widens int8 products"


def test_trap_int8_dot_product_is_computed_in_int8(device):
    a = Tensor(np.array([100, 100], dtype=np.int8), device=device)
    assert a.dot(a).dtype == dtypes.int8, "tinygrad now widens int8 dot products"
