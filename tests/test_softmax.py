"""Milestone 19: softmax, as a weighted average.

Softmax and the product after it are one operation: each row of scores gives
weights, looked up by the distance from its largest score, and the output is
the rounded quotient of the weighted sum of the values by the sum of the
weights. These tests check the reference by hand and against exact
fractions, how close it comes to a softmax in real numbers, the tinygrad
implementation against the reference, and that attention is proved end to
end and a false maximum, weight, sum or quotient is not.
"""

import json
from fractions import Fraction

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import export_mod, load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor, dtypes

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

#: Not exponential. With true exponentials a maximum that is too large scales
#: every weight of its row alike and the average hardly moves; with these a
#: false maximum is a false output.
FALLING = np.array([round(255 / (1 + (d / 8) ** 2)) for d in range(256)], dtype=np.uint8)

CASES = [
    # (groups, queries, channels, shape of the values, shape of the output)
    (1, 1, 1, (1, 1), (1, 1)),
    (1, 12, 4, (3, 4), (3, 4)),
    (3, 12, 6, (1, 5), (4, 3)),
    (4, 2, 4, (3, 3), (1, 2)),
    (2, 3, 8, (13, 10), (3, 1)),
]


def random_inputs(case, seed=0):
    groups, queries, channels, hw, shape = case
    rng = np.random.default_rng(seed + queries)
    scores = random_image(rng, (groups, queries, hw[0] * hw[1]))
    return scores, random_image(rng, (channels, *hw)), st.SoftmaxParams(FALLING, shape)


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_softmax_weights():
    w = st.softmax_weights(4)
    assert w.dtype == np.uint8 and w.shape == (256,)
    # 255 exp(-d / 16), rounded.
    assert w[:5].tolist() == [255, 240, 225, 211, 199]
    assert w[16] == round(255 / np.e) and w[255] == 0
    assert (np.diff(w.astype(int)) <= 0).all()
    # Heads of 64 channels divide the scores by 8, which is three bits.
    assert np.array_equal(st.softmax_weights(1, 8.0), st.softmax_weights(4))
    # Scores so large that a step is worth 2: a scale of -1.
    assert st.softmax_weights(-1)[:4].tolist() == [255, 35, 5, 1]
    for bad in [(1.5,), (True,), (4, 0.0), (4, -1.0), (4, float("nan")), (4, float("inf"))]:
        with pytest.raises(Q.QuantError):
            st.softmax_weights(*bad)


def test_a_softmaxs_parameters_are_checked():
    p = st.SoftmaxParams(FALLING, (4, 3))
    assert p.shape == (4, 3) and p == st.SoftmaxParams(FALLING.copy(), [4, 3])
    assert p != st.SoftmaxParams(FALLING, (3, 4)) and p != st.SoftmaxParams(st.softmax_weights(4), (4, 3))
    assert p.output_shape((3, 12, 5), (6, 1, 5)) == (6, 4, 3)
    nothing = np.zeros(256, dtype=np.uint8)
    for weights in [nothing, FALLING[:255], FALLING.astype(np.int64), FALLING.tolist()]:
        with pytest.raises(Q.QuantError):
            st.SoftmaxParams(weights, (4, 3))
    for shape in [(4, 0), (4,), 1.5, (1, 2, 3)]:
        with pytest.raises(Q.QuantError):
            st.SoftmaxParams(FALLING, shape)
    for scores, values in [
        ((3, 12, 5), (7, 1, 5)),  # the groups do not divide the channels
        ((3, 12, 5), (6, 2, 5)),  # a value for each score
        ((3, 11, 5), (6, 1, 5)),  # a position for each row
        ((36, 5), (6, 1, 5)),
        ((3, 12, 5), (30,)),
    ]:
        with pytest.raises(Q.QuantError):
            p.output_shape(scores, values)
    assert p.output_shape((1, 12, 8192), (2, 1, 8192))
    with pytest.raises(Q.QuantError, match="at most 8192"):
        p.output_shape((1, 12, 8193), (2, 1, 8193))
    with pytest.raises(Q.QuantError):
        st.SoftmaxLayer(p, np.zeros(255, dtype=np.int8))


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    # 100 for the largest score, one less for each step below it.
    linear = np.maximum(100 - np.arange(256), 0).astype(np.uint8)
    scores = np.array([[[5, -35, 5], [-128, 127, 100]]], dtype=np.int8)
    values = np.array([[10, 20, -31], [100, -128, 127]], dtype=np.int8).reshape(2, 1, 3)
    h = Q.softmax_hints_ref(scores, values, st.SoftmaxParams(linear, (1, 2)))
    assert (h.max.tolist(), h.arg.tolist()) == ([[5, 127]], [[0, 1]])
    assert h.weight.tolist() == [[[100, 60, 100], [0, 100, 73]]]
    assert h.total.tolist() == [[260, 173]]
    assert h.acc.tolist() == [[[-900, -263]], [[15020, -3529]]]
    # -3.46, -1.52, 57.77, -20.40.
    assert h.y.tolist() == [[[-3, -2]], [[58, -20]]]
    # Halves round up, for either sign: 1/2 and -1/2.
    even = np.zeros((1, 1, 2), dtype=np.int8)
    pair = np.array([[0, 1], [0, -1]], dtype=np.int8).reshape(2, 1, 2)
    assert Q.softmax_average_ref(even, pair, st.SoftmaxParams(linear, (1, 1))).ravel().tolist() == [1, 0]


@pytest.mark.parametrize("case", CASES)
def test_the_reference_is_the_exact_rounded_average(case):
    """Against arithmetic with no machine integers in it."""
    scores, values, params = random_inputs(case)
    groups, queries, channels, hw, shape = case
    h = Q.softmax_hints_ref(scores, values, params)
    got = Q.softmax_average_ref(scores, values, params)
    assert got.shape == (channels, *shape) and got.dtype == np.int8
    flat = values.reshape(channels, -1)
    for c in range(channels):
        for i in range(queries):
            row = scores[c // (channels // groups), i].astype(int).tolist()
            w = [int(FALLING[max(row) - s]) for s in row]
            exact = sum(Fraction(a * int(v), sum(w)) for a, v in zip(w, flat[c]))
            assert got[c].ravel()[i] == (exact + Fraction(1, 2)).__floor__()
    # The hints are what the prover's equation needs.
    total = np.repeat(h.total, channels // groups, axis=0).reshape(h.acc.shape)
    assert np.array_equal(2 * h.acc + total, h.y * 2 * total + h.r)
    assert (h.r >= 0).all() and (h.r < 2 * total).all()
    assert np.array_equal(np.take_along_axis(scores, h.arg[..., None], 2)[..., 0], h.max)


@pytest.mark.parametrize("case", [*CASES, (3, 197, 192, (197, 1), (1, 197)), (1, 2, 1, (64, 128), (2, 1))])
def test_the_fast_hints_are_the_references(case):
    """What a run uses, at DeiT-Tiny's shape and at the most scores a row may
    have as well, and with ties for the largest score and values at the ends
    of int8."""
    for seed in (6, 7):
        scores, values, params = random_inputs(case, seed=seed)
        if seed == 7:
            scores, values = scores // 64, np.where(values < 0, -128, 127).astype(np.int8)
        fast, slow = (f(scores, values, params) for f in (Q.softmax_hints, Q.softmax_hints_ref))
        for name in ("max", "arg", "total", "weight", "acc", "y", "r"):
            got, want = getattr(fast, name), getattr(slow, name)
            assert got.dtype == np.int64 and np.array_equal(got, want), name
    with pytest.raises(Q.QuantError):
        Q.softmax_hints(scores.astype(np.int16), values, params)


def test_it_is_a_softmax():
    """What the weights are for: with the scores and values at their scales,
    the output is the real softmax average to within its own rounding and
    what rounding the weights to eight bits can do. Each weight is off by at
    most a half, which moves the average by at most that, times how far the
    value is from it, over the total."""
    rng = np.random.default_rng(5)
    for f_s, f_v, heads in [(4, 5, 2), (2, 4, 3), (0, 3, 1)]:
        scores = np.clip(rng.normal(0, 2.0 * 2**f_s, (heads, 20, 50)).round(), -128, 127).astype(np.int8)
        values = random_image(rng, (heads * 4, 5, 10))
        real = scores * 2.0**-f_s
        p = np.exp(real - real.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        v = values.reshape(heads, 4, 50) * 2.0**-f_v
        want = np.einsum("gij,gkj->gki", p, v).reshape(heads * 4, 4, 5)
        params = st.SoftmaxParams(st.softmax_weights(f_s), (4, 5))
        h = Q.softmax_hints_ref(scores, values, params)
        error = np.abs(h.y * 2.0**-f_v - want) * 2.0**f_v  # in steps of the output
        total = np.repeat(h.total, 4, axis=0).reshape(error.shape)
        assert (error <= 0.5 + 0.5 * 50 * 255 / total).all()
        # In practice the weights' rounding hardly shows.
        assert error.mean() < 0.5 and np.percentile(error, 95) < 1.5


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_softmax_matches_the_reference(device, case):
    scores, values, params = random_inputs(case, seed=1)
    ts, tv = Tensor(scores, device=device), Tensor(values, device=device)
    h = Q.softmax_hints_ref(scores, values, params)
    acc, total = Q.softmax_sums(ts, tv, params)
    assert np.array_equal(acc.numpy(), h.acc)
    per_group = values.shape[0] // scores.shape[0]
    assert np.array_equal(total.numpy(), np.repeat(h.total, per_group, 0).reshape(h.acc.shape))
    want = Q.softmax_average_ref(scores, values, params)
    assert np.array_equal(Q.softmax_average(ts, tv, params).numpy(), want)
    # The layer function, with nothing recording, is the same.
    got = st.softmax_average(ts, tv, FALLING, shape=params.shape)
    assert np.array_equal(got.numpy(), want)


def test_the_quotient_floors_on_every_backend(device):
    """Negative sums, exact halves and both ends of int8."""
    total = np.array([2, 2, 2, 4, 4, 255, 255, 2088960, 2088960, 3, 3], dtype=np.int32)
    acc = np.array([1, -1, -3, -2, -6, -32640, 32385, -267386880, 265297920, -1, -2], dtype=np.int32)
    got = Q.rounded_quotient(Tensor(acc, device=device), Tensor(total, device=device)).numpy()
    want = [(2 * int(a) + int(t)) // (2 * int(t)) for a, t in zip(acc, total)]
    assert got.tolist() == want == [1, 0, -1, 0, -1, -128, 127, -128, 127, 0, -1]


def test_softmax_refuses_what_it_cannot_average():
    s = Tensor(np.zeros((2, 6, 6), dtype=np.int8))
    v = Tensor(np.zeros((4, 2, 3), dtype=np.int8))
    assert st.softmax_average(s, v, FALLING).shape == (4, 2, 3)  # the values' shape
    for scores, values, kw in [
        (s, v.reshape(-1), {}),
        (s.reshape(-1), v, {}),
        (s, v[:3], {}),
        (s[:, :, :5], v, {}),
        (s[:, :5], v, {}),
        (s, v, dict(shape=(1, 5))),
        (s.cast(dtypes.int32), v, {}),
        (s, v.cast(dtypes.int32), {}),
    ]:
        with pytest.raises(Q.QuantError):
            st.softmax_average(scores, values, FALLING, **kw)
    with pytest.raises(Q.QuantError):
        st.softmax_average(s, v, FALLING.astype(np.int8))


# --------------------------------------------------------------------------
# A network with attention, end to end
# --------------------------------------------------------------------------

INPUT = (2, 4, 5)
#: The operation that is the softmax.
SOFTMAX = 5


def attention_layers(seed=41):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 6, 2, shift=8),
        "query": random_conv(rng, 6, 6, (1, 1), 7, 1, 0),
        # Keys and values at 2 x 2 positions.
        "key": random_conv(rng, 6, 6, (2, 2), 8, 2, 0),
        "value": random_conv(rng, 6, 6, (2, 2), 8, 2, 0),
        "out": random_conv(rng, 6, 6, (1, 1), 7, 1, 0),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(24, 120), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=24, dtype=np.int64).astype(np.int32),
            11,
        ),
    }


def make_attention(layers, *, weights=FALLING, shape=(4, 5)):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)  # (6, 4, 5)
        q, k, v = (st.conv2d(h, layers[name]) for name in ("query", "key", "value"))
        s = st.channel_dot(q, k, shift=7, groups=3)  # (3, 20, 4)
        a = st.conv2d(st.softmax_average(s, v, weights, shape=shape), layers["out"])
        return st.linear(st.flatten(st.add(a, h)), layers["fc"])

    return model


class Attention:
    """A small network with one block of attention in three heads and a
    residual connection around it, exported and committed, with one honest
    run on disk."""

    def __init__(self, prover, tmp_path, *, seed=41, device=None, **model):
        self.prover = prover
        self.model = make_attention(attention_layers(seed), **model)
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
        """Rewrites the witness so that the softmax's values named are as
        given, everything that follows from them in the softmax and in
        every later layer is honest, and the output that results is claimed.
        Returns whether the model's output changed."""
        arrays = load_npz(self.run_dir / "witness.npz")
        ops, shapes = self.description.ops, self.description.shapes
        op = ops[SOFTMAX]
        groups, queries, keys = shapes[op.inputs[0]]
        channels = shapes[op.inputs[1]][0]
        part = lambda name: claimed.get(name, arrays[f"{op.name}.{name}"])  # noqa: E731
        weight = part("weight").reshape(groups, queries, keys)
        total = claimed.get("total", weight.sum(-1).reshape(-1))
        v = arrays[op.inputs[1]].astype(np.int64).reshape(groups, -1, keys)
        acc = claimed.get("acc", np.einsum("gij,gkj->gki", weight, v).reshape(-1))
        divisor = 2 * np.repeat(total.reshape(groups, queries), channels // groups, 0).reshape(-1)
        pre = claimed.get("pre", (2 * acc + divisor // 2) // divisor)
        r = 2 * acc + divisor // 2 - pre * divisor
        new = dict(acc=acc, r=r, max=part("max"), arg=part("arg"), weight=weight, total=total)
        arrays.update({f"{op.name}.{key}": value.reshape(-1) for key, value in new.items()})
        arrays[f"{op.name}.pre"] = pre.astype(np.int8)
        arrays[op.output] = Q.activation_ref(pre.astype(np.int8), op.table)
        out, add, fc = ops[SOFTMAX + 1 :]
        one = export_mod.ModelDescription(ops=(out,), input_shape=shapes[op.output])
        layers = export_mod.evaluate_ref(one, arrays[op.output])
        a, b = layers[0].y, arrays[add.inputs[1]]
        layers.append(export_mod.add_values(add, a, b, Q.add_sum_ref(a, b)))
        last = export_mod.ModelDescription(ops=(fc,), input_shape=shapes[add.output])
        layers += export_mod.evaluate_ref(last, layers[-1].y)
        for later, values in zip((out, add, fc), layers):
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
def attention(prover, tmp_path):
    return Attention(prover, tmp_path)


def test_a_network_with_attention_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    s = Attention(prover, tmp_path, device=device)
    assert s.outcome() == "accepted"
    assert st.verify(s.commitment, public_input=s.x, public_output=s.y.numpy(), proof=s.proof)
    wrong = s.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(s.commitment, public_input=s.x, public_output=wrong, proof=s.proof)


def test_the_proved_tensor_is_the_weighted_average(attention):
    s = attention
    assert s.outcome() == "accepted"
    arrays = load_npz(s.run_dir / "witness.npz")
    kinds = [op.kind for op in s.description.ops]
    assert kinds == ["conv2d"] * 4 + ["channel_dot", "softmax_average", "conv2d", "add", "linear"]
    assert s.description.ops[SOFTMAX].inputs == ("t5", "t4")
    assert s.description.shapes["t6"] == (6, 4, 5)
    # In floating point, from the two proved tensors.
    scores = arrays["t5"].astype(np.int64).reshape(3, 20, 4)
    values = arrays["t4"].astype(np.int64).reshape(3, 2, 4)
    w = FALLING[scores.max(-1, keepdims=True) - scores].astype(np.float64)
    average = np.einsum("gij,gkj->gki", w / w.sum(-1, keepdims=True), values).reshape(-1)
    got = arrays["t6"].astype(np.float64)
    assert np.abs(got - average).max() <= 0.5 + 1e-9
    # Worth proving: no row is decided by one score, and the outputs vary.
    assert (np.sort(w, -1)[..., -2] > 20).mean() > 0.3
    assert len(set(arrays["t6"].tolist())) > 20 and len(set(s.y.numpy().tolist())) > 2


def test_what_setup_writes_for_a_softmax(attention):
    s = attention
    commitment = json.loads(s.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m26"
    tables = commitment["tables"]
    own = [t for t in tables if t["kind"] in ("softmax", "division", "exponential")]
    assert own == [
        {"kind": "softmax", "ops": [SOFTMAX], "log_size": 6, "cols": 4},
        {"kind": "division", "ops": [SOFTMAX], "log_size": 7, "limbs": 2},
        {"kind": "exponential", "id": 0},
    ]
    # The weighted sums are a dot check, of two channels by 20 queries.
    dots = [(t["ops"], t["a_positions"], t["b_positions"]) for t in tables if t["kind"] == "dot_check"]
    assert dots == [([4], 20, 4), ([SOFTMAX], 2, 20)]
    assert not [t for t in tables if t["kind"] == "rescale" and SOFTMAX in t["ops"]]
    info = commitment["info"][SOFTMAX]
    assert info == {"name": "op5", "kind": "softmax_average", "n_in": 240, "n_in_b": 24, "n_out": 120}
    op = json.loads((s.model_dir / "model.json").read_text())["operations"][SOFTMAX]
    assert set(op) == {"name", "type", "inputs", "output", "weights", "table"}
    assert (op["type"], op["inputs"]) == ("softmax_average", ["t5", "t4"])
    assert op["weights"] == FALLING.tolist()
    for name in ("weights.npz", "wiring.npz"):
        assert not [key for key in load_npz(s.model_dir / name) if key.startswith("op5.")]


def test_a_description_with_a_softmax_round_trips_through_its_files(attention, tmp_path):
    s = attention
    read = export_mod.ModelDescription.read(s.model_dir)
    for got, want in zip(read.ops, s.description.ops):
        assert got.kind == want.kind and got.inputs == want.inputs
    assert read.ops[SOFTMAX].params == s.description.ops[SOFTMAX].params
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (s.model_dir / name).read_bytes(), name
    values = export_mod.evaluate_ref(read, s.x)
    assert isinstance(values[SOFTMAX], export_mod.SoftmaxValues)
    for layer, ran, op in zip(values, s.witness.layers, read.ops):
        for part in ("pre", "y") + export_mod.hint_parts(op):
            assert np.array_equal(getattr(layer, part), getattr(ran, part)), (op.name, part)


@pytest.mark.parametrize("key", ["t4", "t5", "t6", "op5.pre", "op5.acc", "op5.r", "op5.max", "op5.weight", "op5.total"])
def test_an_altered_value_of_a_softmax_is_not_accepted(attention, key):
    def edit(array):
        array[5] += 1 if array[5] < 100 else -1

    rewrite_npz(attention.run_dir / "witness.npz", key, edit)
    assert attention.outcome() != "accepted"


def test_false_softmaxes_with_everything_after_them_consistent_are_not_accepted(attention):
    """The exit test's claims: a false maximum, weight, sum or quotient, with
    everything after it honest and the output that results."""
    s = attention
    honest, io = load_npz(s.run_dir / "witness.npz"), load_npz(s.io)
    scores = honest["t5"].astype(np.int64).reshape(60, 4)
    largest, weight = honest["op5.max"], honest["op5.weight"]
    ordered = np.sort(scores, -1)
    run = int(np.argmax((largest < 90) & (ordered[:, -1] - ordered[:, -2] > 3) & (ordered[:, -2] - ordered[:, 0] > 3)))
    own = slice(run * 4, run * 4 + 4)
    assert ordered[run, -1] - ordered[run, -2] > 3

    def weights_for(maximum):
        """The row's weights under another maximum: none for a score above."""
        distance = maximum - scores[run]
        claimed = weight.copy()
        claimed[own] = np.where(distance >= 0, FALLING[np.maximum(distance, 0)], 0)
        return claimed

    def replaced(array, at, value):
        array = array.copy()
        array[at] = value
        return array

    second = int(np.argsort(scores[run])[-2])
    one_weight = replaced(weight, run * 4 + second, 255)
    acc, pre = honest["op5.acc"], honest["op5.pre"].astype(np.int64)
    out = int(np.argmax(np.abs(pre) < 100))
    claims = {
        "a maximum above every score": dict(
            max=replaced(largest, run, largest[run] + 30), weight=weights_for(largest[run] + 30)
        ),
        "the second largest score as the maximum": dict(
            max=replaced(largest, run, scores[run, second]),
            arg=replaced(honest["op5.arg"], run, second),
            weight=weights_for(scores[run, second]),
        ),
        "a weight that is not the table's": dict(weight=one_weight),
        "every weight the same": dict(weight=np.full_like(weight, 255)),
        "a total that is not the weights'": dict(total=replaced(honest["op5.total"], run, 900)),
        "a sum that is not the products'": dict(acc=replaced(acc, out, acc[out] + 20_000)),
        "a quotient one too large": dict(pre=replaced(pre, out, pre[out] + 1)),
        "a quotient far too small": dict(pre=replaced(pre, out, pre[out] - 25)),
    }
    reached = {}
    for what, claim in claims.items():
        reached[what] = s.claim(**claim)
        assert s.outcome() != "accepted", what
        np.savez(s.run_dir / "witness.npz", **honest)
        np.savez(s.io, **io)
    assert sum(reached.values()) >= 7, reached
    # The helper is the spec: with nothing claimed it writes the honest
    # witness, which is accepted.
    assert not s.claim()
    again = load_npz(s.run_dir / "witness.npz")
    assert set(again) == set(honest)
    assert all(np.array_equal(again[key], honest[key]) for key in honest)
    assert s.outcome() == "accepted"


def test_other_weights_are_another_model(prover, tmp_path, attention):
    s = attention
    assert s.outcome() == "accepted"
    other = Attention(prover, tmp_path / "other", weights=st.softmax_weights(4))
    assert other.outcome() == "accepted"
    mine, theirs = (json.loads(c.read_text()) for c in (s.commitment, other.commitment))
    assert mine["tables"] == theirs["tables"]
    assert mine["preprocessed_root"] != theirs["preprocessed_root"]
    for commitment, run in ((s.commitment, other), (other.commitment, s)):
        assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_a_softmax_that_is_not_its_tensors(attention):
    path = attention.model_dir / "model.json"
    good = path.read_text()

    def setup(edit):
        model = json.loads(good)
        edit(model["operations"][SOFTMAX], model["tensors"])
        path.write_text(json.dumps(model))
        return attention.prover.setup(attention.model_dir).returncode

    assert setup(lambda op, tensors: None) == 0
    edits = {
        "exchanged inputs": lambda op, t: op.update(inputs=["t4", "t5"]),
        "values with other positions": lambda op, t: op.update(inputs=["t5", "t2"]),
        "one input": lambda op, t: op.update(inputs=["t5"]),
        "a weight too few": lambda op, t: op.update(weights=op["weights"][:-1]),
        "a weight of 256": lambda op, t: op.update(weights=[256] + op["weights"][1:]),
        "a negative weight": lambda op, t: op.update(weights=op["weights"][:-1] + [-1]),
        "no weight for the largest": lambda op, t: op.update(weights=[0] + op["weights"][1:]),
        "another output shape": lambda op, t: t[6].update(shape=[6, 4, 4]),
        "other output channels": lambda op, t: t[6].update(shape=[3, 4, 5]),
        "a shift": lambda op, t: op.update(shift=1),
    }
    for what, edit in edits.items():
        assert setup(edit) == 1, what


def test_run_refuses_another_softmax_than_the_exported_one():
    layers = attention_layers()
    description = st.export(make_attention(layers), INPUT)
    x = Tensor(random_image(np.random.default_rng(1), INPUT))
    st.run(make_attention(layers), x, description)
    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(make_attention(layers, weights=st.softmax_weights(4)), x, description)


@pytest.mark.parametrize("wrong", ["sums", "averages"])
def test_run_refuses_a_backend_that_averages_wrongly(monkeypatch, wrong):
    """A run takes the sums and averages from tinygrad and finds the rest of
    the hints itself. If the two disagree it must say so, and not write a
    witness that cannot be proved."""
    model = make_attention(attention_layers())
    description = st.export(model, INPUT)
    x = Tensor(random_image(np.random.default_rng(1), INPUT))
    sums, quotient = Q.softmax_sums, Q.rounded_quotient
    if wrong == "sums":
        # Too small a change to reach the averages.
        monkeypatch.setattr(Q, "softmax_sums", lambda *a: (sums(*a)[0] + 1, sums(*a)[1]))
    else:
        monkeypatch.setattr(Q, "rounded_quotient", lambda *a: quotient(*a) + 1)
    with pytest.raises(Q.QuantError, match="are not the spec's"):
        st.run(model, x, description)


def test_evaluate_batch_takes_a_softmax():
    model = make_attention(attention_layers())
    description = st.export(model, INPUT)
    x = random_image(np.random.default_rng(8), (5, *INPUT))
    got = st.evaluate_batch(description, x, batch=2)
    want = [export_mod.evaluate_ref(description, one)[-1].y for one in x]
    assert np.array_equal(got, np.stack(want))
    # And the description can be turned back into a model.
    from stark_tinygrad.evaluate import model_from_steps, steps_of

    again = model_from_steps(steps_of(description.ops, description.input_name))
    assert np.array_equal(again(Tensor(x[0])).numpy(), want[0])
