"""Milestone 20: layer normalization.

For each position of a tensor, its channels less their mean, over their
standard deviation, times a gain for each channel. All in integers: the
square root is an exact integer one and the division rounds to nearest.
These tests check the reference by hand and against exact fractions, what
the integers mean, the parameters chosen for a trained normalization, the
tinygrad implementation against the reference, and that a network with
layer normalization is proved end to end and a false sum, root or quotient
is not.
"""

import json
import math
from fractions import Fraction

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import export_mod, load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor, dtypes

import stark_tinygrad as st
from stark_tinygrad import ptq
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover


def int32(values):
    return np.array(values, dtype=np.int32)


CASES = [
    # (channels, shape of the positions, largest scale, largest gain, shift)
    (1, (1, 1), 1, 5, 0),
    (2, (3, 1), 1, 500, 6),
    (6, (2, 5), 3, 900, 3),
    (64, (3, 3), 4, 1500, 5),
    (192, (2, 2), 4, 1000, 5),
    (600, (1, 2), 1, 60, 2),  # a variance of more than 31 bits
]


def random_norm(case, seed=0):
    channels, hw, largest, gain, shift = case
    rng = np.random.default_rng(seed + channels)
    scale = int32(rng.integers(1, largest + 1, channels))
    params = st.LayerNormParams(scale, int32(rng.integers(-gain, gain + 1, channels)), shift)
    x = random_image(rng, (channels, *hw))
    # The first position at the ends of int8, half and half, which is as
    # large as a variance gets.
    x[:, 0, 0] = np.where(np.arange(channels) % 2, 127, -128)
    return x, params


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_a_layer_normalizations_parameters_are_checked():
    p = st.LayerNormParams(int32([1] * 192), int32([1000] * 192), 5)
    # The same numbers as the prover's own test has.
    assert (p.bound.root, p.bound.numerator) == (192 * 128, 1000 * 128 * (192 + 190))
    assert p.bound.bits == 29 and p.channels == 192
    assert p == st.LayerNormParams(p.scale.copy(), p.gain.copy(), np.int64(5))
    for other in [(p.scale * 2, p.gain, 5), (p.scale, p.gain + 1, 5), (p.scale, p.gain, 4)]:
        assert p != st.LayerNormParams(int32(other[0]), int32(other[1]), other[2])
    assert p.output_shape((192, 3, 4)) == (192, 3, 4)
    for shape in [(191, 3, 4), (192, 12), (192,)]:
        with pytest.raises(Q.QuantError):
            p.output_shape(shape)
    one = int32([1, 1])
    for bad in [
        (int32([1, 0]), one, 0),
        (int32([1, -1]), one, 0),
        (int32([1, 1 << 16]), one, 0),
        (one, int32([1]), 0),
        (one, int32([-(2**31), 1]), 0),
        (int32([]), int32([]), 0),
        (one.astype(np.int64), one, 0),
        (one, one.astype(np.int8), 0),
        (one.reshape(2, 1), one.reshape(2, 1), 0),
        (one, one, -1),
        (one, one, 30),
        (one, one, 1.0),
        (one, one, True),
    ]:
        with pytest.raises(Q.QuantError):
            st.LayerNormParams(*bad)
    with pytest.raises(Q.QuantError):
        st.LayerNormLayer(p, np.zeros(255, dtype=np.int8))


def test_the_limits_are_the_provers():
    """The same edges as `a_layer_normalizations_bounds` in the prover."""

    def accepted(scale, gain, shift):
        try:
            st.LayerNormParams(int32(scale), int32(gain), shift)
        except Q.QuantError:
            return False
        return True

    assert accepted([1] * 2047, [1] * 2047, 0) and not accepted([1] * 2048, [1] * 2048, 0)
    assert accepted([4] * 511, [1] * 511, 0) and not accepted([4] * 512, [1] * 512, 0)
    assert accepted([255], [1], 0) and not accepted([256], [1], 0)
    assert accepted([1] * 192, [8000] * 192, 5) and not accepted([1] * 192, [11000] * 192, 5)
    assert accepted([1] * 192, [1] * 192, 7) and not accepted([1] * 192, [1] * 192, 8)


@pytest.mark.parametrize("case", CASES)
def test_nothing_passes_its_bound(case):
    x, params = random_norm(case)
    h = Q.layer_norm_hints_ref(x, params)
    n, bound = params.channels, params.bound
    assert h.root.max() <= bound.root
    assert h.squares.max() < 2**Q.NORM_SQUARES_BITS
    scaled = x.reshape(n, -1) * params.scale.astype(np.int64)[:, None]
    numerator = (n * scaled - h.sum) * params.gain.astype(np.int64)[:, None]
    assert np.abs(numerator).max() <= bound.numerator
    divisor = (h.root + 1) << params.shift
    for y in (-128, 127):
        rest = 2 * numerator + divisor - 2 * y * divisor
        assert np.abs(rest).max() < 2**bound.bits
        assert np.abs(2 * divisor - 1 - rest).max() < 2**bound.bits
    assert bound.bits <= 30


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    x = np.array([[5, 100, 0], [2, -50, 0]], dtype=np.int8).reshape(2, 1, 3)
    p = st.LayerNormParams(int32([1, 2]), int32([10, -3]), 0)
    h = Q.layer_norm_hints_ref(x, p)
    # Scaled: 5 and 4, 100 and -100, 0 and 0.
    assert h.sum.tolist() == [9, 0, 0] and h.squares.tolist() == [41, 20000, 0]
    assert h.root.tolist() == [1, 200, 0]
    # Deviations 1 and -1, times 10 and -3, over 2; then 200 and -200 over
    # 201; then nothing over 1.
    assert Q.layer_norm_ref(x, p).reshape(2, 3).tolist() == [[5, 10, 0], [2, 3, 0]]
    half = st.LayerNormParams(p.scale, p.gain, 1)
    assert Q.layer_norm_ref(x, half).reshape(2, 3).tolist() == [[3, 5, 0], [1, 1, 0]]
    with pytest.raises(Q.QuantError):
        Q.layer_norm_ref(x.astype(np.int16), p)


@pytest.mark.parametrize("case", CASES)
def test_the_reference_is_the_exact_rounded_quotient(case):
    """Against fractions: the variance as a mean of squared deviations, and
    a root that is checked and not computed."""
    x, params = random_norm(case)
    n = params.channels
    got = Q.layer_norm_ref(x, params).reshape(n, -1)
    roots = Q.layer_norm_hints_ref(x, params).root
    for p in range(min(got.shape[1], 3)):
        scaled = [int(a) * int(v) for a, v in zip(params.scale, x.reshape(n, -1)[:, p])]
        mean = Fraction(sum(scaled), n)
        # n times the standard deviation, squared.
        variance = n * sum((v - mean) ** 2 for v in scaled)
        root = int(roots[p])
        assert root**2 <= variance < (root + 1) ** 2
        for k in range(n):
            exact = n * (scaled[k] - mean) * int(params.gain[k]) / ((root + 1) << params.shift)
            rounded = (exact + Fraction(1, 2)).__floor__()
            assert got[k, p] == min(max(rounded, -128), 127)


# --------------------------------------------------------------------------
# What the integers mean
# --------------------------------------------------------------------------


def real_layer_norm(x, gain):
    """In floating point, over the first axis."""
    centred = x - x.mean(0, keepdims=True)
    return centred / np.sqrt((centred**2).mean(0, keepdims=True)) * gain[:, None, None]


def test_quantized_parameters_give_the_real_normalization():
    rng = np.random.default_rng(20)
    for channels, f_x, f_y in [(32, 4, 5), (128, 2, 4), (192, 6, 3)]:
        real = rng.normal(size=(channels, 6, 6)) * 2.0 ** (4 - f_x)
        gain = rng.uniform(-1.5, 1.5, channels)
        params = ptq.quantize_layer_norm(gain, f_y)
        assert params.shift == ptq.NORM_GAIN_BITS
        x = ptq.quantize_values(real, f_x)
        got = ptq.dequantize(Q.layer_norm_ref(x, params), f_y)
        want = real_layer_norm(ptq.dequantize(x, f_x), gain)
        inside = np.abs(want) < 120 * 2.0**-f_y
        # Half a step for the rounding, and a little for the root, which is
        # rounded up, and the gains.
        assert np.abs(got - want)[inside].max() <= 0.8 * 2.0**-f_y


def test_channel_scales_keep_the_precision_a_few_large_channels_cost():
    """What they are for, and what DeiT-Tiny needs them for: two channels far
    larger than the others."""
    rng = np.random.default_rng(21)
    channels, f_y = 192, 5
    real = rng.normal(size=(channels, 8, 8))
    real[[7, 100]] *= 16
    gain = rng.uniform(0.5, 1.5, channels)
    sizes = np.abs(real).max(axis=(1, 2))
    want = real_layer_norm(real, gain)
    error = {}
    for largest in (1, 4):
        scale = ptq.channel_scales(sizes, largest)
        assert scale.max() == largest and (largest == 1 or (scale > 1).sum() == 2)
        held = real / scale[:, None, None]
        f_x = ptq.scale_for(np.abs(held).max())
        params = ptq.quantize_layer_norm(gain, f_y, scale)
        got = ptq.dequantize(Q.layer_norm_ref(ptq.quantize_values(held, f_x), params), f_y)
        small = np.delete(np.arange(channels), [7, 100])
        error[largest] = np.abs(got - want)[small].mean()
    assert error[4] < error[1] / 2


def test_channel_scales():
    assert ptq.channel_scales(np.array([1.0, 2.0, 8.0, 0.0, 3.1])).tolist() == [1, 1, 4, 1, 2]
    assert ptq.channel_scales(np.array([1.0, 2.0]), 1).tolist() == [1, 1]
    assert ptq.channel_scales(np.zeros(3)).tolist() == [1, 1, 1]
    for bad in [([1.0, -1.0], 4), ([np.inf], 4), ([], 4), ([[1.0]], 4), ([1.0], 0), ([1.0], 1.5)]:
        with pytest.raises(Q.QuantError):
            ptq.channel_scales(np.array(bad[0]), bad[1])


def test_gains_lose_bits_only_where_the_bounds_call_for_it():
    small = ptq.quantize_layer_norm(np.full(192, 0.7), 5)
    assert small.shift == 6 and small.gain[0] == round(0.7 * 2**11)
    # Four times the scale for every channel: four times the root, and the
    # divisor with it.
    wide = ptq.quantize_layer_norm(np.full(192, 0.7), 5, int32([4] * 192))
    assert wide.shift < 6 and wide.gain[0] == round(0.7 * 2.0 ** (5 + wide.shift))
    for gain, f_y in [([1e9] * 8, 5), ([np.nan], 5), ([], 5), ([1.0], -1), ([1.0], 2.0)]:
        with pytest.raises(Q.QuantError):
            ptq.quantize_layer_norm(np.array(gain), f_y)


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_layer_norm_matches_the_reference(device, case):
    if device in SLOW_DEVICES and case[0] > 64:
        pytest.skip("too slow on the emulator")
    x, params = random_norm(case, seed=1)
    tx = Tensor(x, device=device)
    q = Q.layer_norm_quotient(tx, params)
    assert q.dtype == dtypes.int32
    assert np.array_equal(q.numpy(), Q.layer_norm_hints_ref(x, params).q)
    want = Q.layer_norm_ref(x, params)
    assert np.array_equal(Q.layer_norm(tx, params).numpy(), want)
    # The layer function, with nothing recording, is the same.
    assert np.array_equal(st.layer_norm(tx, params).numpy(), want)


def test_the_root_is_exact_on_every_backend(device):
    """At squares and on either side of them, over all the range a variance
    has, which is where a root from floating point is off by one."""
    roots = np.unique(np.concatenate([np.arange(60), np.geomspace(60, 2**18 - 1, 400).astype(np.int64)]))
    v = np.concatenate([roots**2, roots**2 + 2 * roots, roots[1:] ** 2 + 1])
    want = np.array([math.isqrt(int(n)) for n in v])
    got = Q.integer_root(Tensor(v, device=device))
    assert got.dtype == dtypes.int64 and np.array_equal(got.numpy(), want)
    # These are numbers that need it: the plain root is wrong for many.
    plain = np.sqrt(v.astype(np.float32)).astype(np.int64)
    assert (plain != want).sum() > 100 and np.abs(plain - want).max() == 1
    with pytest.raises(Q.QuantError):
        Q.integer_root(Tensor(v.astype(np.float32), device=device))


def test_layer_norm_refuses_what_it_cannot_normalize():
    params = st.LayerNormParams(int32([1] * 4), int32([1] * 4), 0)
    x = Tensor(np.zeros((4, 2, 3), dtype=np.int8))
    for bad in [x[:3], x.reshape(-1), x.reshape(4, 6), x.cast(dtypes.int32)]:
        with pytest.raises(Q.QuantError):
            st.layer_norm(bad, params)


# --------------------------------------------------------------------------
# A network with layer normalization, end to end
# --------------------------------------------------------------------------

INPUT = (3, 4, 4)
#: The operation that is the first layer normalization.
NORM = 1


def norm_layers(seed=51):
    rng = np.random.default_rng(seed)
    gain = lambda top: int32(rng.integers(top // 2, top, 8))  # noqa: E731
    return {
        "stem": random_conv(rng, 8, 3, shift=9),
        # Two channels at four and three times the scale of the rest.
        "norm1": st.LayerNormParams(int32([1, 1, 4, 1, 1, 3, 1, 1]), gain(5000), 5),
        "mix": random_conv(rng, 8, 8, (1, 1), 7, 1, 0),
        "norm2": st.LayerNormParams(int32([1] * 8), gain(5000), 5),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(20, 128), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=20, dtype=np.int64).astype(np.int32),
            11,
        ),
    }


def make_norm(layers):
    relu = st.relu_table()

    def model(x):
        h = st.conv2d(x, layers["stem"])
        r = st.activation(st.conv2d(st.layer_norm(h, layers["norm1"]), layers["mix"]), relu)
        h = st.activation(st.layer_norm(st.add(h, r), layers["norm2"]), relu)
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Normalized:
    """A small residual network normalized before its branch and at its end,
    exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=51, device=None, layers=None):
        self.prover = prover
        self.model = make_norm(layers or norm_layers(seed))
        self.x = random_image(np.random.default_rng(seed + 1), INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"

    def outcome(self):
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"

    def claim(self, **claimed):
        """Rewrites the witness so that the first normalization's values
        named are as given, its quotients follow from them unless they are
        given too, every later layer is honest, and the output that results
        is claimed. Returns whether the model's output changed."""
        arrays = load_npz(self.run_dir / "witness.npz")
        ops, shapes = self.description.ops, self.description.shapes
        op = ops[NORM]
        p, n = op.params, op.params.channels
        part = lambda name: claimed.get(name, arrays[f"{op.name}.{name}"])  # noqa: E731
        scaled = arrays[op.input].astype(np.int64).reshape(n, -1) * p.scale[:, None]
        divisor = (part("root") + 1) << p.shift
        numerator = (n * scaled - part("sum")) * p.gain.astype(np.int64)[:, None]
        pre = claimed.get("pre", np.clip((2 * numerator + divisor) // (2 * divisor), -128, 127))
        for name in ("sum", "squares", "root"):
            arrays[f"{op.name}.{name}"] = part(name)
        arrays[f"{op.name}.pre"] = pre.reshape(-1).astype(np.int8)
        arrays[op.output] = Q.activation_ref(arrays[f"{op.name}.pre"], op.table)
        for later in ops[NORM + 1 :]:
            if later.kind == "add":
                a, b = (arrays[name] for name in later.inputs)
                values = export_mod.add_values(later, a, b, Q.add_sum_ref(a, b))
            else:
                shape = shapes[later.input]
                one = export_mod.ModelDescription(ops=(later,), input_shape=shape)
                (values,) = export_mod.evaluate_ref(one, arrays[later.input].reshape(shape))
            arrays[later.output], arrays[f"{later.name}.pre"] = values.y, values.pre
            for name in export_mod.hint_parts(later):
                arrays[f"{later.name}.{name}"] = getattr(values, name)
        np.savez(self.run_dir / "witness.npz", **arrays)
        name = self.description.output_name
        changed = not np.array_equal(arrays[name], load_npz(self.io)[name])
        np.savez(self.io, **{self.description.input_name: arrays["t0"], name: arrays[name]})
        return changed


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def normalized(prover, tmp_path):
    return Normalized(prover, tmp_path)


def test_a_network_with_layer_normalization_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    s = Normalized(prover, tmp_path, device=device)
    assert s.outcome() == "accepted"
    assert st.verify(s.commitment, public_input=s.x, public_output=s.y.numpy(), proof=s.proof)
    wrong = s.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(s.commitment, public_input=s.x, public_output=wrong, proof=s.proof)


def test_the_proved_tensor_is_normalized(normalized):
    s = normalized
    assert s.outcome() == "accepted"
    arrays = load_npz(s.run_dir / "witness.npz")
    kinds = [op.kind for op in s.description.ops]
    assert kinds == ["conv2d", "layer_norm", "conv2d", "add", "layer_norm", "linear"]
    for op in (s.description.ops[1], s.description.ops[4]):
        p = op.params
        x = arrays[op.input].astype(np.float64).reshape(8, 4, 4) * p.scale[:, None, None]
        want = real_layer_norm(x, p.gain / 2.0**p.shift).reshape(-1)
        got = arrays[f"{op.name}.pre"].astype(np.float64)
        inside = np.abs(want) < 127
        # The root is rounded up by at most one part in its own size.
        slack = 0.5 + np.abs(want) / np.tile(arrays[f"{op.name}.root"], 8)
        assert (np.abs(got - want) <= slack + 1e-9)[inside].all()
        # Worth proving: spread out, some past a bound.
        assert len(set(got.tolist())) > 30 and (np.abs(got) >= 127).any()
    assert len(set(s.y.numpy().tolist())) > 5


def test_what_setup_writes_for_a_layer_normalization(normalized):
    s = normalized
    commitment = json.loads(s.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m25"
    tables = commitment["tables"]
    bits = [s.description.ops[k].params.bound.bits for k in (1, 4)]
    norms = [(t["ops"], t["bits"]) for t in tables if t["kind"] == "layer_norm"]
    assert sorted((op, b) for ops, b in norms for op in ops) == [(1, bits[0]), (4, bits[1])]
    assert [t for t in tables if t["kind"] == "root"] == [
        {"kind": "root", "ops": [1, 4], "log_size": 5}
    ]
    info = commitment["info"][NORM]
    assert info == {"name": "op1", "kind": "layer_norm", "n_in": 128, "n_out": 128}
    op = json.loads((s.model_dir / "model.json").read_text())["operations"][NORM]
    assert set(op) == {"name", "type", "input", "output", "shift", "table"}
    assert (op["type"], op["input"], op["shift"]) == ("layer_norm", "t1", 5)
    weights = load_npz(s.model_dir / "weights.npz")
    assert weights["op1.scale"].tolist() == [1, 1, 4, 1, 1, 3, 1, 1]
    assert weights["op1.gain"].dtype == np.int32 and weights["op1.gain"].shape == (8,)
    assert not [key for key in load_npz(s.model_dir / "wiring.npz") if key.startswith("op1.")]


def test_a_description_with_a_layer_normalization_round_trips(normalized, tmp_path):
    s = normalized
    read = export_mod.ModelDescription.read(s.model_dir)
    for got, want in zip(read.ops, s.description.ops):
        assert got.kind == want.kind and got.inputs == want.inputs
    assert read.ops[NORM].params == s.description.ops[NORM].params
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (s.model_dir / name).read_bytes(), name
    values = export_mod.evaluate_ref(read, s.x)
    assert isinstance(values[NORM], export_mod.NormValues)
    for layer, ran, op in zip(values, s.witness.layers, read.ops):
        for part in ("pre", "y") + export_mod.hint_parts(op):
            assert np.array_equal(getattr(layer, part), getattr(ran, part)), (op.name, part)


@pytest.mark.parametrize("key", ["t1", "t2", "op1.pre", "op1.sum", "op1.squares", "op1.root"])
def test_an_altered_value_of_a_layer_normalization_is_not_accepted(normalized, key):
    def edit(array):
        array[5] += 1 if array[5] < 100 else -1

    rewrite_npz(normalized.run_dir / "witness.npz", key, edit)
    assert normalized.outcome() != "accepted"


def test_false_normalizations_with_everything_after_them_consistent_are_not_accepted(normalized):
    """The exit test's claims: a false root, sum or quotient, with everything
    after it honest and the output that results."""
    s = normalized
    honest, io = load_npz(s.run_dir / "witness.npz"), load_npz(s.io)
    total, squares, root = (honest[f"op1.{name}"] for name in ("sum", "squares", "root"))
    pre = honest["op1.pre"].astype(np.int64).reshape(8, -1)

    def replaced(array, at, value):
        array = array.copy()
        array[at] = value
        return array

    def root_of(m, q):
        return np.array([math.isqrt(int(8 * b - a * a)) for a, b in zip(m, q)])

    other_sum = replaced(total, 3, total[3] + 150)
    other_squares = replaced(squares, 3, squares[3] * 3)
    within = tuple(np.argwhere(np.abs(pre) < 100)[0])
    claims = {
        "a root too large": dict(root=replaced(root, 3, root[3] * 2)),
        "a root too small": dict(root=replaced(root, 3, root[3] // 2)),
        "no root": dict(root=np.zeros_like(root)),
        "another position's root": dict(root=np.roll(root, 1)),
        "a false sum": dict(sum=other_sum),
        "a false sum and the root it gives": dict(sum=other_sum, root=root_of(other_sum, squares)),
        "false squares and the root they give": dict(
            squares=other_squares, root=root_of(total, other_squares)
        ),
        "a quotient one too large": dict(pre=replaced(pre, within, pre[within] + 1)),
        "a quotient past the bound": dict(pre=replaced(pre, within, 127)),
        "a quotient below the bound": dict(pre=replaced(pre, within, -128)),
    }
    reached = {}
    for what, claim in claims.items():
        reached[what] = s.claim(**claim)
        assert s.outcome() != "accepted", what
        np.savez(s.run_dir / "witness.npz", **honest)
        np.savez(s.io, **io)
    assert sum(reached.values()) >= 8, reached
    # The helper is the spec: with nothing claimed it writes the honest
    # witness, which is accepted.
    assert not s.claim()
    again = load_npz(s.run_dir / "witness.npz")
    assert set(again) == set(honest)
    assert all(np.array_equal(again[key], honest[key]) for key in honest)
    assert s.outcome() == "accepted"


def test_other_scales_or_gains_are_another_model(prover, tmp_path, normalized):
    s = normalized
    assert s.outcome() == "accepted"
    p = norm_layers()["norm1"]
    for k, other in enumerate(
        [
            st.LayerNormParams(int32([1] * 8), p.gain, p.shift),
            st.LayerNormParams(p.scale, int32(p.gain * 3 // 4), p.shift),
            st.LayerNormParams(p.scale, p.gain, p.shift - 1),
        ]
    ):
        changed = Normalized(prover, tmp_path / str(k), layers={**norm_layers(), "norm1": other})
        assert changed.outcome() == "accepted"
        for commitment, run in ((s.commitment, changed), (changed.commitment, s)):
            assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_a_layer_normalization_that_is_not_its_tensors(normalized):
    s = normalized
    model_path, weights_path = s.model_dir / "model.json", s.model_dir / "weights.npz"
    good, weights = model_path.read_text(), load_npz(weights_path)

    def setup(edit):
        model, arrays = json.loads(good), {k: v.copy() for k, v in weights.items()}
        edit(model["operations"][NORM], model["tensors"], arrays)
        model_path.write_text(json.dumps(model))
        np.savez(weights_path, **arrays)
        return s.prover.setup(s.model_dir).returncode

    assert setup(lambda op, t, w: None) == 0
    edits = {
        "an input of other channels": lambda op, t, w: op.update(input="t0"),
        "two inputs": lambda op, t, w: op.update(inputs=["t1", "t1"]),
        "a gain too few": lambda op, t, w: w.update({"op1.gain": w["op1.gain"][:-1]}),
        "gains of another type": lambda op, t, w: w.update(
            {"op1.gain": w["op1.gain"].astype(np.int64)}
        ),
        "a scale of zero": lambda op, t, w: w["op1.scale"].__setitem__(0, 0),
        "a negative scale": lambda op, t, w: w["op1.scale"].__setitem__(0, -1),
        "no scales": lambda op, t, w: w.pop("op1.scale"),
        "gains past the bound": lambda op, t, w: w["op1.gain"].__setitem__(0, 2**30),
        "a shift past the bound": lambda op, t, w: op.update(shift=20),
        "a shift of 64": lambda op, t, w: op.update(shift=64),
        "another output shape": lambda op, t, w: t[2].update(shape=[8, 2, 8]),
        "an unknown field": lambda op, t, w: op.update(groups=1),
    }
    for what, edit in edits.items():
        assert setup(edit) == 1, what


def test_run_refuses_another_normalization_than_the_exported_one():
    layers = norm_layers()
    description = st.export(make_norm(layers), INPUT)
    x = Tensor(random_image(np.random.default_rng(1), INPUT))
    st.run(make_norm(layers), x, description)
    p = layers["norm1"]
    for other in [
        st.LayerNormParams(p.scale, int32(p.gain + 1), p.shift),
        st.LayerNormParams(int32([1] * 8), p.gain, p.shift),
        st.LayerNormParams(p.scale, p.gain, p.shift - 1),
    ]:
        with pytest.raises(Q.QuantError, match="ran differently"):
            st.run(make_norm({**layers, "norm1": other}), x, description)


def test_run_refuses_a_backend_that_normalizes_wrongly(monkeypatch):
    """A run takes the quotients from tinygrad and finds the sums and roots
    itself. If the two disagree it must say so."""
    model = make_norm(norm_layers())
    description = st.export(model, INPUT)
    x = Tensor(random_image(np.random.default_rng(1), INPUT))
    quotient = Q.layer_norm_quotient
    monkeypatch.setattr(Q, "layer_norm_quotient", lambda *a, **k: quotient(*a, **k) + 1)
    with pytest.raises(Q.QuantError, match="are not the spec's"):
        st.run(model, x, description)


def test_evaluate_batch_takes_a_layer_normalization():
    description = st.export(make_norm(norm_layers()), INPUT)
    x = random_image(np.random.default_rng(8), (5, *INPUT))
    got = st.evaluate_batch(description, x, batch=2)
    want = [export_mod.evaluate_ref(description, one)[-1].y for one in x]
    assert np.array_equal(got, np.stack(want))
    # And the description can be turned back into a model.
    from stark_tinygrad.evaluate import model_from_steps, steps_of

    again = model_from_steps(steps_of(description.ops, description.input_name))
    assert np.array_equal(again(Tensor(x[0])).numpy(), want[0])
