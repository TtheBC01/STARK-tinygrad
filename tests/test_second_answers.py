"""A search for second answers: values other than the right one that a
gadget's equations would accept.

The soundness audit of December 2026 wrote each gadget's equations again from
the constraints in `prover/src/air.rs`, over the field, and tried every
candidate answer. This is that search, smaller, kept so that a change to a
bound is tried against it: see docs/SOUNDNESS_AUDIT.md. It does not read the
constraints, so a constraint that is changed must be changed here by hand.

The bounds come from the package, and the inputs go up to them.
"""

from math import isqrt

import numpy as np
import pytest

from stark_tinygrad import quant

P = 2**31 - 1
INT8 = np.arange(-128, 128, dtype=object)


def cut(v):
    return max(-128, min(127, v))


def int8(v):
    """The int8 a field element stands for, or None."""
    return v if v < 128 else v - P if v >= P - 128 else None


def rescales(acc, shift, q_bits):
    """Every output of a rescale and saturation of ``acc``."""
    found = set()
    q = np.arange(-(1 << (q_bits - 1)), 1 << (q_bits - 1), dtype=np.int64)
    r = (acc + (1 << (shift - 1)) - q * (1 << shift)) % P
    for q in map(int, q[r < 1 << shift]):
        found |= saturates(q, 1 << q_bits)
    return found


def saturates(q, distances):
    """Every output of the saturation of ``q``, whose distance past a bound is
    looked up among so many."""
    found = set()
    for low in (0, 1):
        for high in (0, 1):
            distance = (high * (q - 128) + low * (-129 - q)) % P
            y = int8((q - (low + high) * q + 127 * high - 128 * low) % P)
            if distance < distances and y is not None:
                found.add(y)
    return found


@pytest.mark.parametrize("shift", [1, 2, 8, 15, 20, 25, 28])
def test_rescale(shift):
    rng = np.random.default_rng(shift)
    # Wider quotients than 20 bits take long to try, and are no different.
    q_bits = min(quant.MAX_RESCALE_BITS - shift, 20)
    top = (1 << (q_bits + shift - 1)) - (1 << (shift - 1)) - 1
    half = 1 << (shift - 1)
    edges = [k * (1 << shift) + e for k in (-129, -128, 127, 128) for e in (-half - 1, -half, half - 1)]
    accs = [0, 1, -1, top, -top, *(max(-top, min(top, e)) for e in edges)]
    for acc in accs + [int(v) for v in rng.integers(-top, top + 1, 10)]:
        assert rescales(acc, shift, q_bits) == {cut((acc + half) >> shift)}, acc


def test_the_search_finds_what_a_rescale_past_the_limit_lets_through():
    half = 1 << 20
    for acc in (P - half, -P - 1 + half, P - 1 - half):
        assert len(rescales(acc, 21, quant.MAX_RESCALE_BITS + 2 - 21)) > 1


def test_add():
    for q in range(-256, 255):
        assert saturates(q, 256) == {cut(q)}


def test_softmax_division():
    rng = np.random.default_rng(1)
    for keys in (1, 2, 128, 129, 1024, quant.MAX_SOFTMAX_KEYS):
        largest = quant.SOFTMAX_WEIGHT_MAX * keys
        # As `softmax_limbs` in model.rs has it.
        reach = 1 << 8 * (2 if 2 * largest <= 1 << 16 else 3)
        for total in {1, largest, largest // 2 + 1, *map(int, rng.integers(1, largest + 1, 15))}:
            accs = map(int, rng.integers(-128 * total, 127 * total + 1, 10))
            for acc in {-128 * total, 127 * total, 0, *accs}:
                r = (2 * acc + total - 2 * INT8 * total) % P
                fits = (r < reach) & ((2 * total - 1 - r) % P < reach)
                assert INT8[fits].tolist() == [(2 * acc + total) // (2 * total)], (total, acc)


def test_softmax_largest_score():
    rng = np.random.default_rng(2)
    for _ in range(300):
        scores = [int(v) for v in rng.integers(-128, 128, int(rng.integers(1, 9)))]
        # Every distance is a table entry, and the selected score has none.
        fits = [m for m in range(-128, 384) if m in scores and all(0 <= m - s < 256 for s in scores)]
        assert fits == [max(scores)]


def test_layer_norm_quotient():
    rng = np.random.default_rng(3)
    for _ in range(1000):
        divisor = int(2 ** rng.uniform(0, 21.9))
        # The largest numerator the spec's bound leaves room for.
        most = (quant.NORM_DIVISION_MAX - 258 * divisor) // 2
        near = ((2 * int(rng.integers(-130, 130)) - 1) * divisor + int(rng.integers(-1, 2))) // 2
        bits = (2 * most + 258 * divisor).bit_length()
        for numerator in (most, -most, 0, max(-most, min(most, near))):
            rest = (2 * numerator + divisor - 2 * INT8 * divisor) % P
            above = (INT8 == -128) | (rest < 1 << bits)
            below = (INT8 == 127) | ((2 * divisor - 1 - rest) % P < 1 << bits)
            want = cut((2 * numerator + divisor) // (2 * divisor))
            assert INT8[above & below].tolist() == [want], (numerator, divisor)


def roots(n, squares, total, low_byte=True):
    """Every root of ``n * squares - total**2`` the equations accept."""
    root = np.arange(1 << 18, dtype=np.int64)
    above = (n * squares - total * total - root * root) % P
    fits = (above < 1 << 24) & ((2 * root - above) % P < 1 << 24)
    if low_byte:
        rest = (n % 256) * (squares % 256) - (total % 256) ** 2 - (root % 256) ** 2 - above % 256
        carry = rest * pow(256, -1, P) % P
        fits &= (carry + 512) % P < 1 << 16
    return root[fits].tolist()


def test_layer_norm_root():
    rng = np.random.default_rng(4)
    others = 0
    for k in range(100):
        n = int(rng.integers(1, 1025))
        most = min((1 << quant.NORM_SQUARES_BITS) - 1, ((1 << quant.NORM_VARIANCE_BITS) - 1) // n)
        squares = most if k % 5 == 0 else int(2 ** rng.uniform(0, np.log2(most)))
        top = min(isqrt(n * squares), (1 << 23) - 1)
        for total in (0, top, -top, int(rng.integers(-top, top + 1))):
            want = [isqrt(n * squares - total * total)]
            assert roots(n, squares, total) == want, (n, squares, total)
            others += roots(n, squares, total, low_byte=False) != want
    # Without the check modulo 256 the same search finds another root.
    assert others > 300


@pytest.mark.parametrize("shift", [1, 7, 14, 15])
def test_product(shift):
    """``acc = a * b`` of two int8 values read from tensors, rescaled with the
    quotient width the product's bound gives."""
    bound = quant.ProductParams(shift).bound
    assert bound.abs_acc == 128 * 128 and bound.q_bits + shift <= quant.MAX_RESCALE_BITS
    rng = np.random.default_rng(10 + shift)
    half = 1 << (shift - 1)
    pairs = [(-128, -128), (-128, 127), (127, 127), (127, -127), (0, 0), (1, -1), (-1, 1)]
    pairs += zip(map(int, rng.integers(-128, 128, 20)), map(int, rng.integers(-128, 128, 20)))
    for a, b in pairs:
        acc = a * b
        assert rescales(acc, shift, bound.q_bits) == {cut((acc + half) >> shift)}, (a, b)


@pytest.mark.parametrize("shift", [4, 14, 15, 22])
def test_rotary(shift):
    """``acc = cos * a + sin * b`` with the integers at their largest, and
    every sign, rescaled with the quotient width the rotary's bound gives."""
    m = quant.ROTARY_MAX
    rng = np.random.default_rng(20 + shift)
    cases = [(c, s, a, b) for c in (m, -m) for s in (m, -m) for a in (-128, 127) for b in (-128, 127)]
    cases += [(m, 0, -128, 5), (0, -m, 3, -128), (1, 1, 0, 0)]
    cases += [
        (int(c), int(s), int(a), int(b))
        for c, s, a, b in zip(
            rng.integers(-m, m + 1, 10),
            rng.integers(-m, m + 1, 10),
            rng.integers(-128, 128, 10),
            rng.integers(-128, 128, 10),
        )
    ]
    half = 1 << (shift - 1)
    for c, s, a, b in cases:
        integers = [np.full((2, 1, 1), v, np.int32) for v in (c, s)]
        bound = quant.RotaryParams(*integers, shift, 1).bound
        assert bound.q_bits + shift <= quant.MAX_RESCALE_BITS
        acc = c * a + s * b
        assert abs(acc) <= bound.abs_acc < P // 2
        want = {cut((acc + half) >> shift)}
        assert rescales(acc, shift, bound.q_bits) == want, (c, s, a, b)
