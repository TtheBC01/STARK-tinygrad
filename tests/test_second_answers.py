"""A search for second answers: values other than the right one that a
gadget's equations would accept.

The soundness audit of December 2026 wrote each gadget's equations again from
the constraints in `prover/src/air.rs`, over the field, and tried every
candidate answer. This is that search, smaller, kept so that a change to a
bound is tried against it: see docs/SOUNDNESS_AUDIT.md. It does not read the
constraints, so a constraint that is changed must be changed here by hand.

The bounds come from the package, and the inputs go up to them.
"""

import itertools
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


# --------------------------------------------------------------------------
# The layer normalization of a wide tensor, as designed in milestone 25
# (docs/WIDER_NUMBERS.md). Not yet in air.rs: these search the design.
# --------------------------------------------------------------------------

#: Channels of a position, at most.
WIDE_N = 2047


def wide_offset(x):
    """z = x + 2**15, of 16 bits unsigned, and its two bytes."""
    z = x + (1 << 15)
    return z, z & 255, z >> 8


def test_wide_layer_norm_sums_are_exact_in_the_field():
    """The element rows keep m = sum z and the sums of the bytes' products,
    each of which stays below the field over 2,047 channels; the variance
    and the numerators are the same from z as from x."""
    top = (1 << 16) - 1
    assert WIDE_N * top < P // 2 and WIDE_N * 255 * 255 < P // 2
    assert WIDE_N * 255 * 255 < 1 << 27
    # The variance's bound: n**2 * 2**30 below 2**52.
    assert WIDE_N**2 << 30 < 1 << quant.WIDE_NORM_VARIANCE_BITS <= (WIDE_N + 1) ** 2 << 30
    rng = np.random.default_rng(30)
    for n in (1, 2, 7, 1024, WIDE_N):
        x = [int(v) for v in rng.integers(-(1 << 15), 1 << 15, n)]
        x[0] = -(1 << 15)
        z, low, high = zip(*map(wide_offset, x))
        s0, s1, s2 = (sum(a * b for a, b in zip(u, w)) for u, w in ((low, low), (low, high), (high, high)))
        assert sum(v * v for v in z) == s0 + 2**9 * s1 + 2**16 * s2
        m, mz = sum(x), sum(z)
        assert n * sum(v * v for v in x) - m * m == n * (s0 + 2**9 * s1 + 2**16 * s2) - mz * mz
        assert all(n * xk - m == n * zk - mz for xk, zk in zip(x, z))


def byte_limbs(v, count):
    return [(v >> (8 * i)) & 255 for i in range(count)]


def wide_root_columns(n, s, mz, rho, a):
    """The column sums of n (S0 + 2**9 S1 + 2**16 S2) - mz**2 - rho**2 - a in
    bytes, with the carries that make them zero, or None where no carries
    in range do. Every value is four bytes."""
    s0, s1, s2, mz, rho, a = (byte_limbs(v, 4) for v in (*s, mz, rho, a))
    carry, carries = 0, []
    for k in range(8):
        column = carry
        column += n * (s0[k] if k < 4 else 0)
        column += 2 * n * (s1[k - 1] if 1 <= k <= 4 else 0)
        column += n * (s2[k - 2] if 2 <= k <= 5 else 0)
        column -= sum(mz[i] * mz[k - i] + rho[i] * rho[k - i] for i in range(4) if 0 <= k - i < 4)
        column -= a[k] if k < 4 else 0
        if column % 256:
            return None
        carry = column // 256
        # The carries' range check: a column is below 2**21 in size.
        if not -(1 << 14) <= carry < 1 << 14:
            return None
        carries.append(carry)
    return carries if carry == 0 else None


def test_wide_layer_norm_columns_stay_inside_the_field():
    """Each column of the root's limb equation, with its carry in, is far
    below the field, so that it holds over the integers."""
    lhs = WIDE_N * 255 + 2 * WIDE_N * 255 + WIDE_N * 255
    rhs = 2 * 4 * 255 * 255 + 255
    reach = lhs + rhs + (1 << 14)
    # So a carry out is below 2**14 in size, as its range check has it.
    assert reach // 256 < 1 << 14 and 256 * (1 << 14) + reach < P // 2


def test_wide_layer_norm_root():
    rng = np.random.default_rng(31)
    others = 0
    for k in range(40):
        n = int(rng.choice([2, 7, 64, 1024, WIDE_N]))
        x = rng.integers(-(1 << 15), 1 << 15, n) if k % 4 else np.full(n, 1 << 15) - (np.arange(n) % 2) * (1 << 16)
        z, low, high = wide_offset(x.astype(np.int64))
        s = tuple(int((u * w).sum()) for u, w in ((low, low), (low, high), (high, high)))
        mz = int(z.sum())
        v = n * (s[0] + 2**9 * s[1] + 2**16 * s[2]) - mz * mz
        rho = isqrt(v)
        assert v < 1 << quant.WIDE_NORM_VARIANCE_BITS and rho < 1 << 26
        # Candidates: near the root, and every root the field alone accepts
        # among a sample, with a = v - rho**2 mod p of four bytes and 2 rho - a
        # not negative.
        sample = rng.integers(0, 1 << 26, 1 << 16)
        lhs = (n * (s[0] + 2**9 * s[1] + 2**16 * s[2]) - mz * mz) % P
        field_a = (lhs - sample * sample % P) % P
        alias = sample[(field_a <= 2 * sample) & (field_a < 1 << 27)]
        near = np.arange(max(0, rho - 300), rho + 300)
        accepted = []
        for r in map(int, np.concatenate([near, alias])):
            a = (lhs - r * r) % P
            if a > 2 * r or a >= 1 << 32:
                continue
            if wide_root_columns(n, s, mz, r, a) is not None:
                accepted.append(r)
        assert accepted == [rho], (n, k)
        others += len(set(map(int, alias)) - {rho})
    # Without the limbs the field alone finds other roots.
    assert others > 100


def wide_shifts(sigma, scaled=True):
    """Every (t, sigma') the shift's equations accept for the divisor sigma:
    sigma = sigma' * 2**t + r, r below 2**15 and, scaled by 2**(15 - t),
    still below 2**15; sigma' of 12 bits, and at least 2**11 where t > 0."""
    found = []
    shifted = np.arange(1 << quant.WIDE_NORM_DIVISOR_BITS, dtype=np.int64)
    for t in range(16):
        r = (sigma - shifted * (1 << t)) % P
        fits = (r < 1 << 15) & (shifted >= (1 << 11 if t else 1))
        if scaled:
            fits &= (r * (1 << (15 - t))) % P < 1 << 15
        found += [(t, int(s)) for s in shifted[fits]]
    return found


def test_wide_layer_norm_shift():
    rng = np.random.default_rng(32)
    edges = [1, 2, 4095, 4096, 4097, 8191, 8192, (1 << 26) + 1, (1 << 26), (1 << 25) - 1]
    others = 0
    for sigma in edges + [int(v) for v in 2 ** rng.uniform(0, 26, 40)]:
        t = max(0, sigma.bit_length() - quant.WIDE_NORM_DIVISOR_BITS)
        assert wide_shifts(sigma) == [(t, sigma >> t)], sigma
        others += len(wide_shifts(sigma, scaled=False)) > 1
    # Without the scaled check a remainder of 2**t or more lets another t in.
    assert others > 20


def wide_numerators(numerator, t, checks=("r scaled", "N scaled")):
    """Every N' the equations accept for n z_k - m_z = numerator at shift t:
    numerator + floor(2**(t-1)) = N' * 2**t + r, with r and N' checked
    as the design has it."""
    half = (1 << t) >> 1
    r = np.arange(1 << 15, dtype=np.int64)
    shifted = ((numerator + half - r) % P) * pow(2, -t, P) % P
    bound = 1 << min(18, 27 - t)
    fits = (shifted + (1 << 18)) % P < 1 << 19
    if "r scaled" in checks:
        fits &= (r * (1 << (15 - t))) % P < 1 << 15
    if "N scaled" in checks:
        fits &= ((shifted + bound) % P) * (1 << 18) // bound % P < 1 << 19
    return sorted({int(v) - P if v > P // 2 else int(v) for v in shifted[fits]})


def test_wide_layer_norm_numerator():
    rng = np.random.default_rng(33)
    others = 0
    for t in range(16):
        # As large as a numerator gets at this shift: n z_k - m_z is a sum
        # of n - 1 differences of 16 bits, and below sqrt(n - 1) times the
        # divisor, which is below 2**(12 + t).
        top = min((WIDE_N - 1) * ((1 << 16) - 1), isqrt((WIDE_N - 1) << 24) << t)
        for numerator in [0, top, -top, 1, -1, *map(int, rng.integers(-top, top + 1, 6))]:
            want = (numerator + ((1 << t) >> 1)) >> t
            assert wide_numerators(numerator, t) == [want], (t, numerator)
            others += wide_numerators(numerator, t, checks=("r scaled",)) != [want]
    # Without the second check of N' a quotient 2**(31 - t) away gets in,
    # at the largest shifts.
    assert others > 0


# The padded softmax of docs/PADDING.md, step 2: a cell's flag `on` in place
# of `real` where the cell takes part, from the key's bit `l` that the
# verifier gives, and the weight of a cell that is off held to 0.

PADDED_CHECKS = ("weight", "on", "own")
#: Field values a weight left free might take, beside the table's.
FREE_WEIGHTS = (0, 1, 2, 255, P - 1)


def padded_run_answers(scores, real, own, live, table, checks=PADDED_CHECKS):
    """Every (largest, weights) that the equations of one run of a padded
    softmax allow, for the run's cells that are real. ``live`` is each key's
    bit, which the length table fixes by the verifier's. The equations, with
    ``on = real * l + own * (1 - l)``:

    * ``(on - ...) = 0`` as above, a field equation with ``l`` a bit;
    * ``(real - on) * weight = 0`` ("weight");
    * ``(m - s, weight)`` in the exponential table, with multiplicity ``on``
      ("on"; ``real`` without it);
    * selectors that are bits, ``sum sel * on = 1`` and
      ``sum sel * on * (m - s) = 0`` over the run.

    Without "own" a cell's flag is ``real * l``.
    """
    cells = [t for t in range(len(scores)) if real[t]]
    on = {t: live[t] or ("own" in checks and own[t]) for t in cells}
    looked = {t: on[t] if "on" in checks else True for t in cells}
    found = set()
    for m in range(-128, 384):
        # One selected cell that is on, at distance 0: every term of the
        # sums is a bit times a distance from 0 to 255.
        if not any(on[t] and scores[t] == m for t in cells):
            continue
        choices = []
        for t in cells:
            d = m - scores[t]
            if looked[t]:
                if not 0 <= d < len(table):
                    break
                options = [int(table[d])]
            else:
                options = list(FREE_WEIGHTS)
            if "weight" in checks and not on[t]:
                options = [w for w in options if w == 0]
            if not options:
                break
            choices.append(options)
        else:
            for weights in itertools.product(*choices):
                found.add((m, weights))
    return found


def padded_case(rng):
    keys = int(rng.integers(1, 8))
    n, q = int(rng.integers(1, keys + 1)), int(rng.integers(0, keys))
    scores = rng.integers(-128, 128, (1, keys, keys)).astype(np.int8)
    at = np.arange(keys)
    window = (np.abs(at[:, None] - at[None, :]) <= int(rng.integers(0, keys))).astype(np.uint8)
    table = quant.softmax_weights(2)
    params = quant.SoftmaxParams(table, (1, keys), window, padded=True)
    hints = quant.softmax_hints_ref(scores, np.zeros((1, 1, keys), dtype=np.int8), params, n)
    real = window[q].astype(bool)
    own = real & (np.arange(keys) == q)
    live = np.arange(keys) < n
    want = (int(hints.max[0, q]), tuple(int(w) for w in hints.weight[0, q][real]))
    return [int(s) for s in scores[0, q]], real, own, live, table, want


def test_padded_softmax():
    rng = np.random.default_rng(34)
    for _ in range(400):
        scores, real, own, live, table, want = padded_case(rng)
        assert padded_run_answers(scores, real, own, live, table) == {want}


@pytest.mark.parametrize("left_out", PADDED_CHECKS)
def test_the_search_finds_what_each_check_of_the_padded_softmax_keeps_out(left_out):
    """Without the weight's check a key that is off takes any weight; with
    `real` for `on` in the lookup a key that is off sets the largest score;
    without a query's own key one past the text may have no key at all."""
    rng = np.random.default_rng(35)
    differ = 0
    for _ in range(400):
        scores, real, own, live, table, want = padded_case(rng)
        checks = tuple(c for c in PADDED_CHECKS if c != left_out)
        differ += padded_run_answers(scores, real, own, live, table, checks) != {want}
    assert differ > 0
