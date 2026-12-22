"""Milestone 18: the product of two computed tensors.

A channel dot multiplies every position of one tensor with every position of
another, over their channels: a transformer's attention scores. Neither side
is fixed by the model. These tests check the reference by hand and against
numpy's einsum, the tinygrad implementation against the reference, and that
a network with attention scores is proved end to end and a false product is
not.
"""

import json

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import export_mod, load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

DOT_CASES = [
    # (channels, groups, shape of a position grid of a, of b, shift)
    (1, 1, (1, 1), (1, 1), 1),
    (6, 1, (3, 4), (3, 4), 9),
    (6, 3, (3, 4), (1, 5), 8),
    (4, 4, (2, 3), (2, 3), 7),
    (8, 2, (1, 1), (4, 2), 8),
    (8, 2, (9, 2), (1, 1), 20),
]


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_a_channel_dots_parameters_are_checked():
    p = Q.DotParams(6, 8, 3)
    assert (p.channels, p.shift, p.groups) == (6, 8, 3)
    # Two channels to a group, both sides at their largest.
    assert p.bound.abs_acc == 2 * 128 * 128
    assert (p.bound.abs_shifted, p.bound.abs_q, p.bound.q_bits) == (32896, 129, 9)
    assert Q.DotParams(6, 8).groups == 1
    assert Q.DotParams(np.int64(6), np.int64(8), np.int64(3)) == p
    for bad in [
        (0, 8, 1),
        (6, 8, 0),
        (6, 8, 4),
        (6, 8, 12),
        (6, 0, 3),
        (6, -1, 3),
        (6.0, 8, 3),
        (6, 8.0, 3),
        (6, 8, True),
        (True, 8, 1),
    ]:
        with pytest.raises(Q.QuantError):
            Q.DotParams(*bad)
    # DeiT-Tiny's heads have 64 channels, far from the limit, which is the
    # one worst-case weights would have.
    assert Q.DotParams(192, 8, 3).bound.abs_acc == 2**20
    assert Q.DotParams(2**15 - 1, 8).bound.q_bits + 8 == Q.MAX_RESCALE_BITS
    with pytest.raises(Q.QuantError, match="cannot be proved"):
        Q.DotParams(2**15, 8)
    assert p.output_shape((6, 3, 4), (6, 1, 5)) == (3, 12, 5)
    for a, b in [((5, 3, 4), (6, 1, 5)), ((6, 3, 4), (5, 1, 5)), ((6, 12), (6, 1, 5)), ((6,), (6,))]:
        with pytest.raises(Q.QuantError):
            p.output_shape(a, b)
    with pytest.raises(Q.QuantError):
        st.DotLayer(p, np.zeros(255, dtype=np.int8))


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    a = np.array([[1, 2], [10, -20]], dtype=np.int8).reshape(2, 2, 1)
    b = np.array([[3, 4, 5], [-6, 7, 100]], dtype=np.int8).reshape(2, 1, 3)
    one = Q.DotParams(2, 2)
    # 1*3 + 10*-6, 1*4 + 10*7, 1*5 + 10*100; 2*3 + -20*-6, ...
    acc = Q.channel_dot_accumulate_ref(a, b, one)
    assert acc.tolist() == [[[-57, 74, 1005], [126, -132, -1990]]]
    # Over 4: -14.25, 18.5, 251.25, 31.5, -33, -497.5.
    assert Q.channel_dot_ref(a, b, one).tolist() == [[[-14, 19, 127], [32, -33, -128]]]
    # A group for each channel: the two products apart.
    two = Q.channel_dot_accumulate_ref(a, b, Q.DotParams(2, 2, groups=2))
    assert two.tolist() == [[[3, 4, 5], [6, 8, 10]], [[-60, 70, 1000], [120, -140, -2000]]]
    assert acc.dtype == np.int64
    for x, y in [(a.astype(np.int16), b), (a, b.astype(np.int16)), (a[:1], b), (a, b[:1])]:
        with pytest.raises(Q.QuantError):
            Q.channel_dot_ref(x, y, one)


def random_sides(case, seed=0):
    channels, groups, hw_a, hw_b, shift = case
    rng = np.random.default_rng(seed + channels)
    a, b = random_image(rng, (channels, *hw_a)), random_image(rng, (channels, *hw_b))
    # The largest product, at the first position of each.
    a[:, 0, 0] = b[:, 0, 0] = -128
    return a, b, Q.DotParams(channels, shift, groups)


@pytest.mark.parametrize("case", DOT_CASES)
def test_the_reference_is_the_einsum_of_the_groups(case):
    a, b, params = random_sides(case)
    channels, groups, *_ = case
    sides = [x.astype(np.int64).reshape(groups, channels // groups, -1) for x in (a, b)]
    want = np.einsum("gki,gkj->gij", *sides)
    got = Q.channel_dot_accumulate_ref(a, b, params)
    assert np.array_equal(got, want)
    # The bound is reached, and not passed.
    assert got[0, 0, 0] == np.abs(got).max() == params.bound.abs_acc


@pytest.mark.parametrize("case", DOT_CASES)
def test_the_form_without_loops_is_the_reference(case):
    """What the export's self-check uses, for texts of millions of scores."""
    for seed in range(3):
        a, b, params = random_sides(case, seed)
        assert np.array_equal(Q.channel_dot_sums(a, b, params), Q.channel_dot_accumulate_ref(a, b, params))
    with pytest.raises(Q.QuantError):
        Q.channel_dot_sums(a.astype(np.int16), b, params)


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", DOT_CASES)
def test_channel_dot_matches_the_reference(device, case):
    a, b, params = random_sides(case, seed=1)
    ta, tb = Tensor(a, device=device), Tensor(b, device=device)
    acc = Q.channel_dot_accumulate(ta, tb, params)
    assert np.array_equal(acc.numpy(), Q.channel_dot_accumulate_ref(a, b, params))
    want = Q.channel_dot_ref(a, b, params)
    assert np.array_equal(Q.channel_dot(ta, tb, params).numpy(), want)
    # The layer function, with nothing recording, is the same.
    got = st.channel_dot(ta, tb, shift=params.shift, groups=params.groups)
    assert np.array_equal(got.numpy(), want)


def test_channel_dot_refuses_what_it_cannot_multiply():
    a = Tensor(np.zeros((4, 2, 3), dtype=np.int8))
    for x, y in [
        (a, Tensor(np.zeros((5, 2, 3), dtype=np.int8))),
        (a, a.reshape(-1)),
        (a.reshape(-1), a),
        (a, a.cast("int32")),
        (a.cast("int32"), a),
        (np.zeros((4, 2, 3), dtype=np.int8), a),
    ]:
        with pytest.raises(Q.QuantError):
            st.channel_dot(x, y, shift=4)
    with pytest.raises(Q.QuantError):
        st.channel_dot(a, a, shift=4, groups=3)
    with pytest.raises(TypeError):
        st.channel_dot(a, a, 4)  # the shift is given by name


# --------------------------------------------------------------------------
# A network with attention scores, end to end
# --------------------------------------------------------------------------

SCORES_INPUT = (2, 4, 5)
#: The operation that is the channel dot.
DOT = 3


def scores_layers(seed=31):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 6, 2, shift=8),
        "query": random_conv(rng, 6, 6, (1, 1), 7, 1, 0),
        # Keys at a quarter of the positions: 2 x 2 of them.
        "key": random_conv(rng, 6, 6, (2, 2), 8, 2, 0),
        "after": random_conv(rng, 4, 3, shift=8),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 320), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            11,
        ),
    }


def make_scores(layers, *, groups=3, shift=6, exchange=False):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)  # (6, 4, 5)
        q, k = st.conv2d(h, layers["query"]), st.conv2d(h, layers["key"])
        if exchange:
            q, k = k, q
        s = st.activation(st.channel_dot(q, k, shift=shift, groups=groups), relu)
        h = st.conv2d(s, layers["after"])  # over the three heads' scores
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Scores:
    """A small network with attention scores in three heads, exported and
    committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=31, device=None, **model):
        self.prover = prover
        self.model = make_scores(scores_layers(seed), **model)
        self.x = random_image(np.random.default_rng(seed + 1), SCORES_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=SCORES_INPUT, device=device)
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

    def claim_scores(self, acc):
        """Rewrites the witness so that the channel dot's accumulators are
        ``acc``, with the rescale that follows from them, every later layer
        honest on the scores that result, and the output that follows
        claimed. Returns whether the model's output changed."""
        arrays = load_npz(self.run_dir / "witness.npz")
        ops, shapes = self.description.ops, self.description.shapes
        dot = ops[DOT]
        a, b = (arrays[name] for name in dot.inputs)
        layer = export_mod.dot_values(dot, a, b, acc, Q.rescale_ref(acc, dot.params.shift))
        tail = export_mod.ModelDescription(ops=ops[DOT + 1 :], input_shape=shapes[dot.output])
        after = export_mod.evaluate_ref(tail, layer.y.reshape(shapes[dot.output]))
        for op, values in zip(ops[DOT:], [layer, *after]):
            arrays[op.output], arrays[f"{op.name}.pre"] = values.y, values.pre
            for part in export_mod.hint_parts(op):
                arrays[f"{op.name}.{part}"] = getattr(values, part)
        np.savez(self.run_dir / "witness.npz", **arrays)
        last = self.description.output_name
        changed = not np.array_equal(arrays[last], load_npz(self.io)[last])
        np.savez(self.io, **{self.description.input_name: arrays["t0"], last: arrays[last]})
        return changed


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def scores(prover, tmp_path):
    return Scores(prover, tmp_path)


def test_a_network_with_attention_scores_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    s = Scores(prover, tmp_path, device=device)
    assert s.outcome() == "accepted"
    assert st.verify(s.commitment, public_input=s.x, public_output=s.y.numpy(), proof=s.proof)
    wrong = s.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(s.commitment, public_input=s.x, public_output=wrong, proof=s.proof)


def test_the_proved_tensor_is_the_attention_scores(scores):
    s = scores
    assert s.outcome() == "accepted"
    arrays = load_npz(s.run_dir / "witness.npz")
    kinds = [op.kind for op in s.description.ops]
    assert kinds == ["conv2d", "conv2d", "conv2d", "channel_dot", "conv2d", "linear"]
    assert s.description.ops[DOT].inputs == ("t2", "t3")
    assert s.description.shapes["t4"] == (3, 20, 4)
    # From the two tensors as numpy multiplies them: queries transposed,
    # times keys, a head at a time.
    q = arrays["t2"].astype(np.int64).reshape(3, 2, 20)
    k = arrays["t3"].astype(np.int64).reshape(3, 2, 4)
    acc = np.matmul(q.transpose(0, 2, 1), k).reshape(-1)
    assert np.array_equal(arrays["op3.acc"], acc)
    assert np.array_equal(arrays["t4"], np.clip((acc + 32) // 64, 0, 127))
    # Worth proving: the scores are spread out, and some saturate.
    assert (arrays["op3.q"] < 0).any() and (arrays["op3.q"] > 127).any()
    assert len(set(arrays["t4"].tolist())) > 20
    assert len(set(s.y.numpy().tolist())) > 2


def test_what_setup_writes_for_a_channel_dot(scores):
    s = scores
    commitment = json.loads(s.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m26"
    tables = commitment["tables"]
    assert [table for table in tables if table["kind"] == "dot_check"] == [
        {
            "kind": "dot_check",
            "ops": [DOT],
            "log_size": 5,
            "a_positions": 20,
            "b_positions": 4,
            "a_cols": 4,
            "b_cols": 1,
        }
    ]
    kinds = [table["kind"] for table in tables]
    assert kinds.index("matmul_check") < kinds.index("dot_check") < kinds.index("rescale")
    (rescale,) = [t for t in tables if t["kind"] == "rescale" and DOT in t["ops"]]
    assert (rescale["matmul"], rescale["shift"], rescale["q_bits"]) == ("check", 6, 11)
    info = commitment["info"][DOT]
    assert info == {
        "name": "op3",
        "kind": "channel_dot",
        "n_in": 120,
        "n_in_b": 24,
        "n_out": 240,
        "shift": 6,
        "q_bits": 11,
    }
    assert not [i for i in commitment["info"] if i["kind"] != "channel_dot" and "n_in_b" in i]
    model = json.loads((s.model_dir / "model.json").read_text())
    op = model["operations"][DOT]
    assert set(op) == {"name", "type", "inputs", "output", "shift", "groups", "table"}
    assert (op["type"], op["inputs"], op["groups"]) == ("channel_dot", ["t2", "t3"], 3)
    # No weights and no wiring.
    for name in ("weights.npz", "wiring.npz"):
        assert not [key for key in load_npz(s.model_dir / name) if key.startswith("op3.")]


def test_a_description_with_a_channel_dot_round_trips_through_its_files(scores, tmp_path):
    s = scores
    read = export_mod.ModelDescription.read(s.model_dir)
    for got, want in zip(read.ops, s.description.ops):
        assert got.kind == want.kind and got.inputs == want.inputs
    assert read.ops[DOT].params == s.description.ops[DOT].params
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (s.model_dir / name).read_bytes(), name
    values = export_mod.evaluate_ref(read, s.x)
    assert isinstance(values[DOT], export_mod.DotValues)
    for layer, ran, op in zip(values, s.witness.layers, read.ops):
        for part in ("pre", "y") + export_mod.hint_parts(op):
            assert np.array_equal(getattr(layer, part), getattr(ran, part)), (op.name, part)


@pytest.mark.parametrize("key", ["t2", "t3", "t4"] + [f"op3.{p}" for p in ("acc", "q", "r", "pre", "d")])
def test_an_altered_value_of_a_channel_dot_is_not_accepted(scores, key):
    def edit(array):
        array[5] += 1 if array[5] < 100 else -1

    rewrite_npz(scores.run_dir / "witness.npz", key, edit)
    assert scores.outcome() != "accepted"


def test_false_scores_with_everything_after_them_consistent_are_not_accepted(scores):
    """The claims a dishonest prover would make: scores that are not the
    products of the two tensors, with everything after them honest and the
    output that results."""
    s = scores
    honest, io = load_npz(s.run_dir / "witness.npz"), load_npz(s.io)
    acc = honest["op3.acc"]
    shift = s.description.ops[DOT].params.shift
    claims = {}
    # One product too large, in each head: positive and far from saturating,
    # so that it reaches the scores through the ReLU.
    for head in range(3):
        own = np.arange(head * 80, (head + 1) * 80)
        j = own[(honest["op3.q"][own] > 0) & (honest["op3.q"][own] < 90)][0]
        claims[f"head {head}"] = acc.copy()
        claims[f"head {head}"][j] += 16 << shift
    by_head = acc.reshape(3, 20, 4)
    claims["two heads exchanged"] = by_head[[1, 0, 2]].reshape(-1)
    claims["two queries exchanged"] = by_head[:, [19, *range(1, 19), 0]].reshape(-1)
    claims["two keys exchanged"] = by_head[:, :, [3, 1, 2, 0]].reshape(-1)
    claims["one head for all the channels"] = np.repeat(by_head.sum(0)[None], 3, 0).reshape(-1)
    claims["nothing"] = np.zeros_like(acc)
    reached = 0
    for what, claim in claims.items():
        limit = 1 << (s.description.ops[DOT].params.bound.q_bits - 1 + shift)
        claim = np.clip(claim, -limit // 2, limit // 2)
        reached += s.claim_scores(claim)
        assert s.outcome() != "accepted", what
        np.savez(s.run_dir / "witness.npz", **honest)
        np.savez(s.io, **io)
    assert reached >= 6
    # The helper is the spec: on the honest products it writes the honest
    # witness, which is accepted.
    assert not s.claim_scores(acc)
    again = load_npz(s.run_dir / "witness.npz")
    assert set(again) == set(honest)
    assert all(np.array_equal(again[key], honest[key]) for key in honest)
    assert s.outcome() == "accepted"


def test_the_sides_exchanged_are_another_model(prover, tmp_path, scores):
    """The same layers with the two tensors exchanged: as many scores, in
    another order. Each has its own commitment, and neither accepts the
    other's proof."""
    s = scores
    assert s.outcome() == "accepted"
    other = Scores(prover, tmp_path / "exchanged", exchange=True)
    assert other.outcome() == "accepted"
    mine, theirs = (json.loads(c.read_text()) for c in (s.commitment, other.commitment))
    assert mine["preprocessed_root"] != theirs["preprocessed_root"]
    for commitment, run in ((s.commitment, other), (other.commitment, s)):
        assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_a_channel_dot_that_is_not_its_tensors(scores):
    path = scores.model_dir / "model.json"
    good = path.read_text()

    def setup(edit):
        model = json.loads(good)
        edit(model["operations"][DOT], model["tensors"])
        path.write_text(json.dumps(model))
        return scores.prover.setup(scores.model_dir).returncode

    assert setup(lambda op, tensors: None) == 0
    edits = {
        "groups that do not divide": lambda op, t: op.update(groups=4),
        "no groups": lambda op, t: op.update(groups=0),
        "other groups than the output has": lambda op, t: op.update(groups=2),
        "exchanged inputs": lambda op, t: op.update(inputs=["t3", "t2"]),
        "one input": lambda op, t: op.update(inputs=["t2"]),
        "other channels": lambda op, t: op.update(inputs=["t2", "t0"]),
        "no shift": lambda op, t: op.update(shift=0),
        "past the bound": lambda op, t: op.update(shift=29),
        "another output shape": lambda op, t: t[4].update(shape=[3, 4, 20]),
        "an unknown field": lambda op, t: op.update(kernel=[1, 1]),
    }
    for what, edit in edits.items():
        assert setup(edit) == 1, what


def test_run_refuses_another_channel_dot_than_the_exported_one():
    layers = scores_layers()
    description = st.export(make_scores(layers), SCORES_INPUT)
    x = Tensor(random_image(np.random.default_rng(1), SCORES_INPUT))
    st.run(make_scores(layers), x, description)
    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(make_scores(layers, shift=9), x, description)


def test_a_tensors_scores_with_itself(prover, tmp_path):
    """Both sides of the product are one tensor: the model's input."""

    def model(x):
        return st.channel_dot(x, x, shift=9, groups=2)

    x = random_image(np.random.default_rng(3), (4, 3, 3))
    description = st.export(model, (4, 3, 3))
    assert description.output_shape == (2, 9, 9) and description.ops[0].inputs == ("t0", "t0")
    commitment = st.setup(description, tmp_path / "model", prover=prover)
    y, witness = st.run(model, Tensor(x), description)
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    assert st.verify(commitment, public_input=x, public_output=y.numpy(), proof=proof, prover=prover)
    # It is symmetric, and its diagonal is sums of squares.
    y = y.numpy()
    assert np.array_equal(y, y.transpose(0, 2, 1))
    assert (np.einsum("gii->gi", y) >= 0).all()


def test_evaluate_batch_takes_a_channel_dot():
    layers = scores_layers()
    model = make_scores(layers)
    description = st.export(model, SCORES_INPUT)
    x = random_image(np.random.default_rng(8), (5, *SCORES_INPUT))
    got = st.evaluate_batch(description, x, batch=2)
    want = [export_mod.evaluate_ref(description, one)[-1].y for one in x]
    assert np.array_equal(got, np.stack(want))
    # And the description can be turned back into a model.
    from stark_tinygrad.evaluate import model_from_steps, steps_of

    again = model_from_steps(steps_of(description.ops, description.input_name))
    assert np.array_equal(again(Tensor(x[0])).numpy(), want[0])
