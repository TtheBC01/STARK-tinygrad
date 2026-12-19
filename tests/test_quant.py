"""Quantization spec v0: the reference against first principles, and tinygrad
against the reference, bit for bit.

Three implementations are compared:

* a scalar oracle in plain Python integers, which is the spec's definition
  written out literally;
* the numpy reference in quant.py, which is normative;
* the tinygrad implementation in quant.py, on every working backend.
"""

import math

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor, dtypes

from stark_tinygrad import quant as Q
from stark_tinygrad.quant import DenseLayer, LinearParams, QuantError

# --------------------------------------------------------------------------
# The scalar oracle: the spec, in Python integers
# --------------------------------------------------------------------------


def oracle_rescale(acc: int, shift: int) -> int:
    # Python's // floors toward negative infinity, which is the spec's rule.
    return (acc + (1 << (shift - 1))) // (1 << shift)


def oracle_saturate(q: int) -> int:
    return min(max(q, -128), 127)


def oracle_linear(x: list[int], weight: list[list[int]], bias: list[int], shift: int) -> list[int]:
    out = []
    for w_row, b in zip(weight, bias):
        acc = b + sum(w * xi for w, xi in zip(w_row, x))
        out.append(oracle_saturate(oracle_rescale(acc, shift)))
    return out


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------


def random_int8(rng, shape, spread="full"):
    """int8 values. 'full' includes the extremes often; 'small' stays near 0."""
    if spread == "small":
        return rng.integers(-8, 9, size=shape, dtype=np.int64).astype(np.int8)
    values = rng.integers(-128, 128, size=shape, dtype=np.int64)
    extremes = rng.random(shape) < 0.15
    values[extremes] = rng.choice([-128, -127, 127, 0], size=int(extremes.sum()))
    return values.astype(np.int8)


def random_linear(rng, n_in, n_out, shift, spread="full", bias_scale=None):
    weight = random_int8(rng, (n_out, n_in), spread)
    if bias_scale is None:
        bias_scale = 1 << (shift + 6)
    bias = rng.integers(-bias_scale, bias_scale + 1, size=n_out, dtype=np.int64).astype(np.int32)
    return LinearParams(weight=weight, bias=bias, shift=shift)


def sizes_for(device):
    """(batch, n_in, n_out) triples, kept small on slow backends."""
    if device in SLOW_DEVICES:
        return [(1, 5, 3), (2, 9, 4)]
    return [(1, 1, 1), (1, 7, 3), (4, 32, 16), (3, 257, 5), (2, 784, 64)]


def to_numpy(t: Tensor) -> np.ndarray:
    return t.numpy()


# --------------------------------------------------------------------------
# Reference against the oracle
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "acc, shift, expected",
    [
        # s = 1: halves round up, toward +infinity, on both sides of zero.
        (-3, 1, -1),  # -1.5 -> -1
        (-2, 1, -1),
        (-1, 1, 0),  # -0.5 -> 0
        (0, 1, 0),
        (1, 1, 1),  # 0.5 -> 1
        (2, 1, 1),
        (3, 1, 2),  # 1.5 -> 2
        # s = 3
        (-12, 3, -1),  # -1.5 -> -1
        (-13, 3, -2),  # -1.625 -> -2
        (-4, 3, 0),  # -0.5 -> 0
        (-5, 3, -1),  # -0.625 -> -1
        (4, 3, 1),  # 0.5 -> 1
        (3, 3, 0),
        (12, 3, 2),  # 1.5 -> 2
    ],
)
def test_rescale_rounds_half_up(acc, shift, expected):
    assert oracle_rescale(acc, shift) == expected
    assert Q.rescale_ref(np.array([acc], dtype=np.int64), shift).tolist() == [expected]


def test_rescale_is_not_truncating_division():
    """The spec floors. C's `/` truncates toward zero, which gives a different
    answer whenever the dividend is negative and not a multiple of 2**s."""
    acc = np.array([-3, -5, -7], dtype=np.int64)
    assert Q.rescale_ref(acc, 2).tolist() == [-1, -1, -2]
    truncating = [int((a + 2) / 4) for a in acc.tolist()]
    assert truncating == [0, 0, -1]
    assert Q.rescale_ref(acc, 2).tolist() != truncating


def test_rescale_ref_matches_oracle_exhaustively_on_a_small_range():
    acc = np.arange(-(1 << 13), (1 << 13) + 1, dtype=np.int64)
    for shift in range(1, 9):
        expected = [oracle_rescale(int(a), shift) for a in acc]
        assert Q.rescale_ref(acc, shift).tolist() == expected, shift


def test_rescale_ref_matches_oracle_at_the_largest_allowed_magnitudes():
    rng = np.random.default_rng(101)
    edges = [-(1 << 29), -(1 << 29) + 1, (1 << 29) - 1, (1 << 29) - 2, 0, -1, 1]
    for shift in (1, 2, 8, 15, 22, 28):
        acc = np.array(
            edges + rng.integers(-(1 << 29), 1 << 29, size=500).tolist(), dtype=np.int64
        )
        expected = [oracle_rescale(int(a), shift) for a in acc]
        assert Q.rescale_ref(acc, shift).tolist() == expected, shift


def test_saturate_ref_matches_oracle():
    q = np.array([-(1 << 29), -130, -129, -128, -127, -1, 0, 126, 127, 128, 129, (1 << 29)], dtype=np.int64)
    result = Q.saturate_ref(q)
    assert result.dtype == np.int8
    assert result.tolist() == [oracle_saturate(int(v)) for v in q]


def test_linear_ref_matches_oracle():
    rng = np.random.default_rng(202)
    for n_in, n_out, shift in [(1, 1, 1), (5, 3, 4), (64, 10, 7), (300, 4, 9)]:
        params = random_linear(rng, n_in, n_out, shift)
        for _ in range(20):
            x = random_int8(rng, (n_in,))
            expected = oracle_linear(
                x.tolist(), params.weight.tolist(), params.bias.tolist(), shift
            )
            assert Q.linear_ref(x, params).tolist() == expected


def test_linear_ref_broadcasts_over_leading_dimensions():
    rng = np.random.default_rng(203)
    params = random_linear(rng, 12, 5, 5)
    x = random_int8(rng, (2, 3, 12))
    batched = Q.linear_ref(x, params)
    assert batched.shape == (2, 3, 5)
    for i in range(2):
        for j in range(3):
            assert batched[i, j].tolist() == Q.linear_ref(x[i, j], params).tolist()


def test_activation_ref_indexes_by_x_plus_128():
    table = np.arange(-128, 128, dtype=np.int64)[::-1].astype(np.int8)  # T[x + 128] = -x - 1
    x = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
    assert Q.activation_ref(x, table).tolist() == [127, 0, -1, -2, -128]


def test_add_ref_saturates_both_ways():
    a = np.array([100, -100, 127, -128, 5, -128], dtype=np.int8)
    b = np.array([100, -100, 1, -1, -7, 127], dtype=np.int8)
    assert Q.add_ref(a, b).tolist() == [127, -128, 127, -128, -2, -1]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def test_relu_table():
    table = Q.relu_table()
    assert table.dtype == np.int8 and table.shape == (256,)
    for x in range(-128, 128):
        assert int(table[x + 128]) == max(x, 0)


def test_table_from_function_rounds_half_up_and_saturates():
    identity = Q.table_from_function(lambda v: v, f_in=0, f_out=0)
    assert identity.tolist() == list(range(-128, 128))

    # f_in = 1 halves the input; the .5 cases must round up.
    halves = Q.table_from_function(lambda v: v, f_in=1, f_out=0)
    assert int(halves[-3 + 128]) == -1  # -1.5 -> -1
    assert int(halves[-1 + 128]) == 0  # -0.5 -> 0
    assert int(halves[1 + 128]) == 1  # 0.5 -> 1
    assert int(halves[3 + 128]) == 2  # 1.5 -> 2

    doubled = Q.table_from_function(lambda v: 2 * v, f_in=0, f_out=0)
    assert int(doubled[127 + 128]) == 127 and int(doubled[-128 + 128]) == -128
    assert int(doubled[10 + 128]) == 20


def test_table_from_function_sigmoid_is_monotone_and_bounded():
    table = Q.table_from_function(lambda v: 1.0 / (1.0 + math.exp(-v)), f_in=4, f_out=7)
    assert table.dtype == np.int8
    assert all(int(a) <= int(b) for a, b in zip(table, table[1:]))
    assert int(table.min()) >= 0 and int(table.max()) == 127
    assert int(table[0 + 128]) == 64  # sigmoid(0) = 0.5 at 7 fractional bits


def test_table_from_function_rejects_non_finite_values():
    with pytest.raises(QuantError):
        Q.table_from_function(lambda v: math.inf if v > 0 else 0.0, f_in=0, f_out=0)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(256, dtype=np.int16),
        np.zeros(255, dtype=np.int8),
        np.zeros((2, 128), dtype=np.int8),
        list(range(256)),
    ],
)
def test_malformed_tables_are_rejected(bad):
    with pytest.raises(QuantError):
        Q.validate_table(bad)
    with pytest.raises(QuantError):
        Q.activation_ref(np.zeros(3, dtype=np.int8), bad)


# --------------------------------------------------------------------------
# The accumulator bound
# --------------------------------------------------------------------------


def worst_case_input(weight_row: np.ndarray, sign: int) -> np.ndarray:
    """The int8 input that drives one output's accumulator furthest in the
    direction of `sign`."""
    w = weight_row.astype(np.int64)
    # Large and positive: x = 127 where w > 0 and x = -128 where w <= 0.
    # Large and negative: the other way round.
    return np.where((w > 0) == (sign > 0), 127, -128).astype(np.int8)


def test_bound_formula_on_a_hand_worked_layer():
    weight = np.array([[3, -4], [100, 0]], dtype=np.int8)
    bias = np.array([10, -50], dtype=np.int32)
    bound = Q.accumulator_bound(weight, bias, shift=3)
    # Row 0: A = 128 * 7 + 10 = 906. Row 1: A = 128 * 100 + 50 = 12850.
    assert bound.abs_acc == 12850
    assert bound.abs_shifted == 12850 + 4
    assert bound.abs_q == math.ceil(12854 / 8) == 1607
    # 1607 needs 11 bits unsigned, so 12 signed.
    assert bound.q_bits == 12
    assert bound.shift == 3


def test_bound_is_a_true_bound_and_is_nearly_attained():
    rng = np.random.default_rng(303)
    for n_in, shift in [(1, 1), (9, 4), (128, 6), (2000, 10)]:
        params = random_linear(rng, n_in, 6, shift)
        bound = params.bound
        attained = []
        for row in range(params.n_out):
            row_worst = 0
            for sign in (1, -1):
                x = worst_case_input(params.weight[row], sign)
                acc = int(Q.linear_accumulate_ref(x, params)[row])
                q = oracle_rescale(acc, shift)
                assert abs(acc) <= bound.abs_acc
                assert abs(acc + (1 << (shift - 1))) <= bound.abs_shifted
                assert abs(q) <= bound.abs_q
                assert -(1 << (bound.q_bits - 1)) <= q < (1 << (bound.q_bits - 1))
                row_worst = max(row_worst, abs(acc))
            # The bound takes |x| = 128 everywhere, while the true extreme has
            # 127 wherever x must be positive. In the direction of the bias the
            # accumulator therefore reaches at least 127 * sum|w| + |b|, so the
            # bound is loose by at most sum|w|.
            sum_abs_w = int(np.abs(params.weight[row].astype(np.int64)).sum())
            abs_b = abs(int(params.bias[row]))
            assert row_worst >= 127 * sum_abs_w + abs_b
            assert row_worst <= 128 * sum_abs_w + abs_b
            attained.append(128 * sum_abs_w + abs_b)
        assert bound.abs_acc == max(attained)


def test_bound_guarantees_the_field_and_int32_margins():
    """For every accepted layer, both sides of the rescale equation stay at or
    below 2**29, which is the property the 31-bit field needs."""
    rng = np.random.default_rng(304)
    for _ in range(200):
        n_in = int(rng.integers(1, 3000))
        shift = int(rng.integers(1, 20))
        try:
            params = random_linear(rng, n_in, 3, shift)
        except QuantError:
            continue
        b = params.bound
        assert b.q_bits + shift <= 30
        assert b.abs_shifted <= (1 << 29)
        # The largest |q * 2**s + r| a prover could present within the checked ranges.
        assert (1 << (b.q_bits - 1)) * (1 << shift) <= (1 << 29)
        assert b.abs_acc < (1 << 31) - 1


def test_bound_accepts_exactly_up_to_the_limit():
    """Worst-case weights with no bias: q_bits + shift is exactly 30 at a
    fan-in just under 2**15 and exceeds it just above."""
    shift = 4

    def worst_case_layer(n_in):
        return LinearParams(
            weight=np.full((1, n_in), -128, dtype=np.int8),
            bias=np.zeros(1, dtype=np.int32),
            shift=shift,
        )

    # A = n * 2**14. Find the largest accepted fan-in by bisection.
    lo, hi = 1, 1 << 17
    while hi - lo > 1:
        mid = (lo + hi) // 2
        try:
            worst_case_layer(mid)
            lo = mid
        except QuantError:
            hi = mid
    accepted = worst_case_layer(lo)
    assert accepted.bound.q_bits + shift == 30
    with pytest.raises(QuantError):
        worst_case_layer(lo + 1)
    # About 2**15, as DESIGN.md says.
    assert (1 << 14) < lo < (1 << 15)


def test_bound_counts_the_bias():
    weight = np.zeros((1, 4), dtype=np.int8)
    ok = LinearParams(weight=weight, bias=np.array([(1 << 28)], dtype=np.int32), shift=1)
    assert ok.bound.abs_acc == 1 << 28
    with pytest.raises(QuantError):
        LinearParams(weight=weight, bias=np.array([(1 << 29)], dtype=np.int32), shift=1)
    with pytest.raises(QuantError):
        LinearParams(weight=weight, bias=np.array([-(1 << 31)], dtype=np.int32), shift=1)


def test_bound_uses_actual_weights_not_the_worst_case():
    """A wide layer of small weights is accepted where the same width of
    extreme weights is not."""
    n_in = 60000
    small = np.ones((1, n_in), dtype=np.int8)
    LinearParams(weight=small, bias=np.zeros(1, dtype=np.int32), shift=4)
    with pytest.raises(QuantError):
        LinearParams(
            weight=np.full((1, n_in), 127, dtype=np.int8),
            bias=np.zeros(1, dtype=np.int32),
            shift=4,
        )


@pytest.mark.parametrize(
    "weight, bias, shift",
    [
        (np.zeros((2, 3), dtype=np.int16), np.zeros(2, dtype=np.int32), 1),  # weight dtype
        (np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int64), 1),  # bias dtype
        (np.zeros((2, 3), dtype=np.int8), np.zeros(3, dtype=np.int32), 1),  # bias shape
        (np.zeros(6, dtype=np.int8), np.zeros(6, dtype=np.int32), 1),  # weight rank
        (np.zeros((0, 3), dtype=np.int8), np.zeros(0, dtype=np.int32), 1),  # empty
        (np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), 0),  # shift 0
        (np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), -1),
        (np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), 1.0),
        (np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), True),
    ],
)
def test_malformed_layers_are_rejected(weight, bias, shift):
    with pytest.raises(QuantError):
        LinearParams(weight=weight, bias=bias, shift=shift)


def test_shift_from_scales():
    assert Q.shift_from_scales(7, 4, 5) == 6
    # In spec v1 a scale may be below 0, down to MIN_SCALE.
    assert Q.shift_from_scales(-1, 4, 1) == 2
    assert Q.shift_from_scales(Q.MIN_SCALE, 30, -3) == 9
    low = Q.MIN_SCALE - 1
    for bad in [(3, 2, 5), (3, 2, 6), (low, 30, 1), (3, low, -30), (3, 2, low), (3, 2.0, 1)]:
        with pytest.raises(QuantError):
            Q.shift_from_scales(*bad)


# --------------------------------------------------------------------------
# Prover hints
# --------------------------------------------------------------------------


def test_rescale_hints_satisfy_the_constraint():
    rng = np.random.default_rng(404)
    for shift in (1, 2, 5, 13, 20):
        acc = rng.integers(-(1 << 28), 1 << 28, size=2000, dtype=np.int64)
        q, r = Q.rescale_hints_ref(acc, shift)
        assert np.array_equal(acc + (1 << (shift - 1)), q * (1 << shift) + r)
        assert int(r.min()) >= 0 and int(r.max()) < (1 << shift)
        assert np.array_equal(q, Q.rescale_ref(acc, shift))


def test_saturate_hints_satisfy_the_constraints():
    q = np.array(
        [-(1 << 20), -130, -129, -128, -127, -1, 0, 1, 126, 127, 128, 129, 1 << 20], dtype=np.int64
    )
    y, b_lo, b_hi, d = Q.saturate_hints_ref(q)
    y64 = y.astype(np.int64)
    # The constraints from DESIGN.md, written out.
    assert set(b_lo.tolist()) <= {0, 1} and set(b_hi.tolist()) <= {0, 1}
    assert np.array_equal(b_lo * b_hi, np.zeros_like(q))
    assert np.array_equal(y64, (1 - b_lo - b_hi) * q + 127 * b_hi - 128 * b_lo)
    assert np.array_equal(d, b_hi * (q - 128) + b_lo * (-129 - q))
    assert int(d.min()) >= 0
    assert int((y64 + 128).min()) >= 0 and int((y64 + 128).max()) < 256
    # All three cases are present, and d is zero exactly when in range.
    assert b_lo.sum() == 3 and b_hi.sum() == 3
    assert np.array_equal(d == 0, (b_lo + b_hi == 0) | (q == 128) | (q == -129))


# --------------------------------------------------------------------------
# tinygrad against the reference, bit for bit
# --------------------------------------------------------------------------


def test_linear_matches_reference(device):
    rng = np.random.default_rng(505)
    for batch, n_in, n_out in sizes_for(device):
        for shift in (1, 3, 8):
            params = random_linear(rng, n_in, n_out, shift)
            x = random_int8(rng, (batch, n_in))
            xt = Tensor(x, device=device)

            acc = Q.linear_accumulate(xt, params)
            assert acc.dtype == dtypes.int32
            acc_ref = Q.linear_accumulate_ref(x, params)
            assert np.array_equal(to_numpy(acc).astype(np.int64), acc_ref)

            q = Q.rescale(acc, shift)
            assert q.dtype == dtypes.int32
            assert np.array_equal(to_numpy(q).astype(np.int64), Q.rescale_ref(acc_ref, shift))

            y = Q.linear(xt, params)
            assert y.dtype == dtypes.int8 and y.shape == (batch, n_out)
            assert np.array_equal(to_numpy(y), Q.linear_ref(x, params))


def test_linear_matches_reference_at_the_bound(device):
    """Accumulators as large as the spec allows, on worst-case inputs. This is
    where an int32 implementation would wrap if the bound were wrong."""
    n_in = 32 if device in SLOW_DEVICES else 20000
    rng = np.random.default_rng(506)
    weight = rng.choice(np.array([-128, 127], dtype=np.int8), size=(2, n_in))
    # Push the bias as far as the bound allows.
    shift = 6
    headroom = 0
    for candidate in range(27, 0, -1):
        bias = np.array([1 << candidate, -(1 << candidate)], dtype=np.int32)
        try:
            params = LinearParams(weight=weight, bias=bias, shift=shift)
            headroom = candidate
            break
        except QuantError:
            continue
    assert headroom > 0
    if device not in SLOW_DEVICES:
        assert params.bound.q_bits + shift >= 29, "the fixture should sit near the limit"

    xs = np.stack(
        [worst_case_input(weight[0], 1), worst_case_input(weight[1], -1), random_int8(rng, (n_in,))]
    )
    acc_ref = Q.linear_accumulate_ref(xs, params)
    acc = Q.linear_accumulate(Tensor(xs, device=device), params)
    assert np.array_equal(to_numpy(acc).astype(np.int64), acc_ref)
    assert np.array_equal(to_numpy(Q.linear(Tensor(xs, device=device), params)), Q.linear_ref(xs, params))
    if device not in SLOW_DEVICES:
        assert int(np.abs(acc_ref).max()) > (1 << 27), "the fixture should reach large accumulators"


def test_rescale_matches_reference_on_negative_halves(device):
    """The values where floor and truncation differ, and where the rounding
    offset matters."""
    acc = np.array(
        [-9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        + [-(1 << 29) + 1, (1 << 29) - 1 - (1 << 20), -(1 << 20) - 1, (1 << 20) + 1],
        dtype=np.int64,
    )
    for shift in (1, 2, 3, 4, 11, 20):
        result = Q.rescale(Tensor(acc.astype(np.int32), device=device), shift)
        assert to_numpy(result).astype(np.int64).tolist() == Q.rescale_ref(acc, shift).tolist(), shift
        assert to_numpy(result).astype(np.int64).tolist() == [
            oracle_rescale(int(a), shift) for a in acc
        ]


def test_saturate_matches_reference(device):
    q = np.array([-(1 << 29), -130, -129, -128, -127, -1, 0, 126, 127, 128, 129, 1 << 29], dtype=np.int64)
    result = Q.saturate(Tensor(q.astype(np.int32), device=device))
    assert result.dtype == dtypes.int8
    assert to_numpy(result).tolist() == Q.saturate_ref(q).tolist()


def test_activation_matches_reference_on_every_input(device):
    rng = np.random.default_rng(507)
    x = np.arange(-128, 128, dtype=np.int64).astype(np.int8)
    tables = [
        Q.relu_table(),
        Q.table_from_function(math.tanh, f_in=5, f_out=7),
        rng.integers(-128, 128, size=256, dtype=np.int64).astype(np.int8),
    ]
    for table in tables:
        result = Q.activation(Tensor(x, device=device), table)
        assert result.dtype == dtypes.int8
        assert to_numpy(result).tolist() == Q.activation_ref(x, table).tolist()
    # And on a shaped tensor.
    shaped = random_int8(rng, (3, 4, 5))
    assert np.array_equal(
        to_numpy(Q.activation(Tensor(shaped, device=device), tables[2])),
        Q.activation_ref(shaped, tables[2]),
    )


def test_add_matches_reference(device):
    rng = np.random.default_rng(508)
    a = np.concatenate([np.array([127, -128, 127, -128, 100, -100], dtype=np.int8), random_int8(rng, (200,))])
    b = np.concatenate([np.array([127, -128, -128, 127, 100, -100], dtype=np.int8), random_int8(rng, (200,))])
    result = Q.add(Tensor(a, device=device), Tensor(b, device=device))
    assert result.dtype == dtypes.int8
    assert to_numpy(result).tolist() == Q.add_ref(a, b).tolist()


def build_mlp(rng, widths, shifts, tables):
    layers = []
    for n_in, n_out, shift, table in zip(widths, widths[1:], shifts, tables):
        layers.append(DenseLayer(linear=random_linear(rng, n_in, n_out, shift), table=table))
    return layers


def test_mlp_matches_reference_at_every_intermediate(device):
    """The milestone 1 exit test: an MLP's output, and every value on the way
    to it, is bit-identical between tinygrad and the numpy reference."""
    rng = np.random.default_rng(509)
    if device in SLOW_DEVICES:
        widths, batch = [12, 8, 6, 4], 2
    else:
        widths, batch = [784, 128, 64, 10], 8
    shifts = [9, 8, 7]
    tables = [Q.relu_table(), Q.table_from_function(math.tanh, f_in=5, f_out=7), None]
    layers = build_mlp(rng, widths, shifts, tables)

    saw_high = saw_low = saw_negative_half = False
    for _ in range(3):
        x = random_int8(rng, (batch, widths[0]))
        y_ref, traces_ref = Q.mlp_forward_ref(layers, x)
        y, traces = Q.mlp_forward(layers, Tensor(x, device=device))

        assert y.dtype == dtypes.int8
        assert np.array_equal(to_numpy(y), y_ref)
        assert len(traces) == len(traces_ref) == len(layers)
        for layer, got, want in zip(layers, traces, traces_ref):
            assert got.acc.dtype == dtypes.int32 and got.q.dtype == dtypes.int32
            assert np.array_equal(to_numpy(got.acc).astype(np.int64), want.acc)
            assert np.array_equal(to_numpy(got.q).astype(np.int64), want.q)
            assert np.array_equal(to_numpy(got.pre_activation), want.pre_activation)
            assert np.array_equal(to_numpy(got.output), want.output)

            saw_high |= bool((want.q > 127).any())
            saw_low |= bool((want.q < -128).any())
            half = 1 << (layer.linear.shift - 1)
            remainder = (want.acc + half) % (1 << layer.linear.shift)
            saw_negative_half |= bool(((want.acc < 0) & (remainder == 0)).any())

    if device not in SLOW_DEVICES:
        # The data must actually exercise the interesting branches.
        assert saw_high and saw_low, "the fixture never saturated in both directions"
        assert saw_negative_half, "the fixture never hit a negative exact half"


def test_mlp_matches_reference_with_small_weights(device):
    """A regime with no saturation, so the unsaturated path is compared too."""
    rng = np.random.default_rng(510)
    widths = [10, 6, 4] if device in SLOW_DEVICES else [100, 40, 10]
    layers = [
        DenseLayer(linear=random_linear(rng, a, b, 4, spread="small", bias_scale=8), table=None)
        for a, b in zip(widths, widths[1:])
    ]
    x = random_int8(rng, (3, widths[0]), spread="small")
    y_ref, traces_ref = Q.mlp_forward_ref(layers, x)
    y, _ = Q.mlp_forward(layers, Tensor(x, device=device))
    assert np.array_equal(to_numpy(y), y_ref)
    assert not any((t.q > 127).any() or (t.q < -128).any() for t in traces_ref)


# --------------------------------------------------------------------------
# Inputs of the wrong type are refused, never converted
# --------------------------------------------------------------------------


def test_reference_refuses_inputs_that_are_not_int8():
    params = LinearParams(
        weight=np.ones((2, 3), dtype=np.int8), bias=np.zeros(2, dtype=np.int32), shift=1
    )
    for bad in [np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.float32), [1, 2, 3]]:
        with pytest.raises(QuantError):
            Q.linear_ref(bad, params)
        with pytest.raises(QuantError):
            Q.activation_ref(bad, Q.relu_table())
    with pytest.raises(QuantError):
        Q.linear_ref(np.zeros(4, dtype=np.int8), params)  # wrong width
    with pytest.raises(QuantError):
        Q.add_ref(np.zeros(3, dtype=np.int8), np.zeros(4, dtype=np.int8))
    with pytest.raises(QuantError):
        Q.rescale_ref(np.zeros(3, dtype=np.int32), 1)  # acc must be int64 in the reference


def test_tinygrad_refuses_inputs_that_are_not_int8(device):
    params = LinearParams(
        weight=np.ones((2, 3), dtype=np.int8), bias=np.zeros(2, dtype=np.int32), shift=1
    )
    wide = Tensor(np.zeros(3, dtype=np.int32), device=device)
    narrow = Tensor(np.zeros(3, dtype=np.int8), device=device)
    with pytest.raises(QuantError):
        Q.linear(wide, params)
    with pytest.raises(QuantError):
        Q.activation(wide, Q.relu_table())
    with pytest.raises(QuantError):
        Q.add(narrow, wide)
    with pytest.raises(QuantError):
        Q.rescale(narrow, 1)  # acc must be int32
    with pytest.raises(QuantError):
        Q.saturate(narrow)
    with pytest.raises(QuantError):
        Q.linear(Tensor(np.zeros(4, dtype=np.int8), device=device), params)
    with pytest.raises(QuantError):
        Q.linear(np.zeros(3, dtype=np.int8), params)  # a numpy array is not a Tensor
