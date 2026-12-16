"""Milestone 21: joining tensors, taking part of one, and constants.

None of the three computes anything: an output element is an element of
another tensor, or of the model. These tests check which one it is, by hand,
against numpy and in tinygrad; that a network with a class token and a
position embedding is proved end to end; and that a false copy or a false
constant is not.
"""

import json

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import export_mod, load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor, dtypes

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover
from stark_tinygrad.evaluate import evaluate_steps, model_from_steps, steps_of


def int8(values):
    return np.array(values, dtype=np.int8)


def numbered(*shape, start=0):
    return (np.arange(np.prod(shape)) + start).astype(np.int8).reshape(shape)


# --------------------------------------------------------------------------
# What they mean
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    a, b = numbered(2, 1, 2), numbered(2, 1, 1, start=50)
    by_position = st.ConcatLayer("positions")
    assert Q.concat_ref([b, a], by_position).tolist() == [[[50, 0, 1]], [[51, 2, 3]]]
    assert Q.concat_ref([a, b], by_position).tolist() == [[[0, 1, 50]], [[2, 3, 51]]]
    # Heights and widths that differ: row-major, then arranged as told.
    c = numbered(2, 2, 2, start=10)
    joined = Q.concat_ref([a, c], st.ConcatLayer("positions", (3, 2)))
    assert joined.tolist() == [[[0, 1], [10, 11], [12, 13]], [[2, 3], [14, 15], [16, 17]]]
    by_channel = st.ConcatLayer("channels")
    assert Q.concat_ref([a, a], by_channel).tolist() == [[[0, 1]], [[2, 3]]] * 2
    x = numbered(3, 2, 2)
    assert Q.take_ref(x, st.TakeLayer("channels", 1, 2)).tolist() == [[[4, 5], [6, 7]]]
    assert Q.take_ref(x, st.TakeLayer("positions", 1, 3)).tolist() == [[[1, 2]], [[5, 6]], [[9, 10]]]
    tall = st.TakeLayer("positions", 1, 3, (2, 1))
    assert Q.take_ref(x, tall).shape == (3, 2, 1)


CONCATS = [
    ("positions", None, [(4, 1, 1), (4, 3, 3)]),
    ("positions", (2, 5), [(1, 2, 2), (1, 1, 3), (1, 3, 1)]),
    ("channels", None, [(2, 3, 2), (5, 3, 2)]),
    ("channels", None, [(1, 1, 1), (1, 1, 1), (1, 1, 1)]),
]
TAKES = [
    ("positions", 0, 1, None, (6, 2, 5)),
    ("positions", 4, 10, (3, 2), (6, 2, 5)),
    ("channels", 2, 6, None, (6, 2, 5)),
    ("channels", 0, 6, None, (6, 2, 5)),
]


@pytest.mark.parametrize("case", CONCATS)
def test_joining_matches_the_reference(device, case):
    axis, shape, shapes = case
    rng = np.random.default_rng(3)
    tensors = [random_image(rng, s) for s in shapes]
    want = Q.concat_ref(tensors, st.ConcatLayer(axis, shape))
    got = st.concat([Tensor(x, device=device) for x in tensors], axis=axis, shape=shape)
    assert got.dtype == dtypes.int8 and np.array_equal(got.numpy(), want)
    # Undone by taking the parts.
    at = 0
    for x in tensors:
        size = x.shape[0] if axis == "channels" else x.shape[1] * x.shape[2]
        arranged = None if axis == "channels" else x.shape[1:]
        part = Q.take_ref(want, st.TakeLayer(axis, at, at + size, arranged))
        assert np.array_equal(part, x)
        at += size


@pytest.mark.parametrize("case", TAKES)
def test_taking_a_part_matches_the_reference(device, case):
    axis, start, stop, shape, whole = case
    x = random_image(np.random.default_rng(4), whole)
    want = Q.take_ref(x, st.TakeLayer(axis, start, stop, shape))
    got = st.take(Tensor(x, device=device), start, stop, axis=axis, shape=shape)
    assert got.dtype == dtypes.int8 and np.array_equal(got.numpy(), want)


def test_what_cannot_be_joined_taken_or_held_is_refused():
    a, b = Tensor(numbered(2, 1, 2)), Tensor(numbered(3, 1, 2))
    flat, wide = Tensor(numbered(4)), Tensor(numbered(2, 1, 2).astype(np.int32))
    for bad in [
        lambda: st.concat([a, b], axis="positions"),
        lambda: st.concat([a, a.reshape(2, 2, 1)], axis="channels"),
        lambda: st.concat([a], axis="channels"),
        lambda: st.concat([], axis="channels"),
        lambda: st.concat([a, a], axis=0),
        lambda: st.concat([a, a], axis="channels", shape=(1, 2)),
        lambda: st.concat([a, a], axis="positions", shape=(1, 3)),
        lambda: st.concat([a, a], axis="positions", shape=(0, 4)),
        lambda: st.concat([flat, flat], axis="channels"),
        lambda: st.concat([a, wide], axis="channels"),
        lambda: st.concat([a, numbered(2, 1, 2)], axis="channels"),
        lambda: st.take(a, 0, 3, axis="positions"),
        lambda: st.take(a, 1, 1, axis="positions"),
        lambda: st.take(a, 2, 1, axis="positions"),
        lambda: st.take(a, -1, 1, axis="positions"),
        lambda: st.take(a, 0, 1.0, axis="positions"),
        lambda: st.take(a, 0, 3, axis="channels"),
        lambda: st.take(a, 0, 1, axis="channels", shape=(1, 2)),
        lambda: st.take(a, 0, 2, axis="positions", shape=(2, 2)),
        lambda: st.take(flat, 0, 1, axis="channels"),
        lambda: st.take(wide, 0, 1, axis="channels"),
        lambda: st.constant(numbered(2, 2)),
        lambda: st.constant(numbered(2, 1, 2).astype(np.int32)),
        lambda: st.constant([[[1]]]),
        lambda: st.constant(np.zeros((2, 0, 1), dtype=np.int8)),
    ]:
        with pytest.raises(Q.QuantError):
            bad()


# --------------------------------------------------------------------------
# In a model
# --------------------------------------------------------------------------

#: Four channels at 2 x 2 places, from which the network makes six patches.
INPUT = (4, 2, 3)
CLASS, STEM, JOIN, EMBEDDING, ADD, WIDE, TOKEN = range(7)


def token_layers(seed=71):
    rng = np.random.default_rng(seed)
    return {
        "class": random_image(rng, (4, 1, 1)) // 2,
        "stem": random_conv(rng, 4, 4, (1, 1), 8, 1, 0),
        "embedding": random_image(rng, (4, 1, 7)) // 2,
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(9, 12), dtype=np.int64).astype(np.int8),
            rng.integers(-500, 501, size=9, dtype=np.int64).astype(np.int32),
            10,
        ),
    }


def make_tokens(layers, taken=(0, 1)):
    """A class token before the patches and a position embedding on all, as
    DeiT has them. Then every token's channels twice over, half of the second
    time left out, and a dense layer on the class token and one more."""

    def model(x):
        token = st.constant(layers["class"])
        h = st.activation(st.conv2d(x, layers["stem"]), st.relu_table())
        h = st.concat([token, h], axis="positions")
        h = st.add(h, st.constant(layers["embedding"]))
        h = st.concat([h, h], axis="channels")
        h = st.take(h, *taken, axis="positions")
        return st.linear(st.flatten(st.take(st.concat([h, h], axis="channels"), 2, 14, axis="channels")), layers["fc"])

    return model


class Tokens:
    """That network exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=71, device=None, layers=None, taken=(0, 1)):
        self.prover = prover
        self.model = make_tokens(layers or token_layers(seed), taken)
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

    def claim(self, k, y):
        """Rewrites the witness so that operation ``k`` gave ``y``, every later
        one is honest, and the output that results is claimed. Returns
        whether the model's output changed."""
        shapes, name = self.description.shapes, self.description.output_name
        arrays = load_npz(self.run_dir / "witness.npz")
        arrays[self.description.ops[k].output] = np.asarray(y, dtype=np.int8).reshape(-1)
        for op in self.description.ops[k + 1 :]:
            if op.kind == "constant":
                continue
            inputs = [arrays[t].reshape(shapes[t]) for t in op.inputs]
            if op.kind == "concat":
                arrays[op.output] = Q.concat_ref(inputs, op.layer).reshape(-1)
                continue
            if op.kind == "take":
                arrays[op.output] = Q.take_ref(inputs[0], op.layer).reshape(-1)
                continue
            if op.kind == "add":
                values = export_mod.add_values(op, *inputs, Q.add_sum_ref(*inputs))
            else:
                one = export_mod.ModelDescription(ops=(op,), input_shape=shapes[op.input])
                (values,) = export_mod.evaluate_ref(one, inputs[0])
            arrays[op.output], arrays[f"{op.name}.pre"] = values.y, values.pre
            for part in export_mod.hint_parts(op):
                arrays[f"{op.name}.{part}"] = getattr(values, part)
        np.savez(self.run_dir / "witness.npz", **arrays)
        changed = not np.array_equal(arrays[name], load_npz(self.io)[name])
        np.savez(self.io, **{self.description.input_name: arrays["t0"], name: arrays[name]})
        return changed


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def tokens(prover, tmp_path):
    return Tokens(prover, tmp_path)


def test_a_network_with_a_class_token_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    s = Tokens(prover, tmp_path, device=device)
    assert s.outcome() == "accepted"
    assert st.verify(s.commitment, public_input=s.x, public_output=s.y.numpy(), proof=s.proof)
    wrong = s.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(s.commitment, public_input=s.x, public_output=wrong, proof=s.proof)


def test_the_proved_tensors_are_the_joined_ones(tokens):
    s = tokens
    assert s.outcome() == "accepted"
    arrays, layers = load_npz(s.run_dir / "witness.npz"), token_layers()
    kinds = [op.kind for op in s.description.ops]
    assert kinds == ["constant", "conv2d", "concat", "constant", "add"] + ["concat", "take"] * 2 + ["linear"]
    # The model's input is what the first layer to read one reads, and not
    # what the first layer writes.
    assert (s.description.input_name, s.description.input_shape) == ("t0", INPUT)
    patches = arrays["t2"].reshape(4, 6)
    joined = np.concatenate([layers["class"].reshape(4, 1), patches], axis=1)
    assert np.array_equal(arrays["t3"].reshape(4, 7), joined)
    embedded = np.clip(joined.astype(int) + layers["embedding"].reshape(4, 7), -128, 127)
    assert np.array_equal(arrays["t5"].reshape(4, 7), embedded)
    assert np.array_equal(arrays["t9"], np.tile(embedded[:, 0], 4)[2:14])
    assert len(set(s.y.numpy().tolist())) > 4


def test_what_setup_writes(tokens):
    s = tokens
    commitment = json.loads(s.commitment.read_text())
    held = {kind: [t["ops"] for t in commitment["tables"] if t["kind"] == kind] for kind in ("copy", "constant")}
    assert sorted(sum(held["copy"], [])) == [2, 5, 6, 7, 8] and sum(held["constant"], []) == [0, 3]
    info = commitment["info"]
    assert info[CLASS] == {"name": "op0", "kind": "constant", "n_in": 0, "n_out": 4}
    assert info[JOIN] == {"name": "op2", "kind": "concat", "n_in": 28, "n_out": 28}
    assert info[TOKEN] == {"name": "op6", "kind": "take", "n_in": 56, "n_out": 8}
    ops = json.loads((s.model_dir / "model.json").read_text())["operations"]
    assert ops[CLASS] == {"name": "op0", "type": "constant", "output": "t1"}
    assert ops[JOIN] == {
        "name": "op2", "type": "concat", "inputs": ["t1", "t2"], "output": "t3", "axis": "positions",
    }
    assert ops[TOKEN] == {
        "name": "op6", "type": "take", "input": "t6", "output": "t7",
        "axis": "positions", "start": 0, "stop": 1,
    }
    weights = load_npz(s.model_dir / "weights.npz")
    assert np.array_equal(weights["op0.value"], token_layers()["class"])
    moved = ("op0", "op2", "op3", "op5", "op6", "op7", "op8")
    assert not [k for k in load_npz(s.model_dir / "wiring.npz") if k.split(".")[0] in moved]
    # The witness has their outputs, and nothing else of them.
    keys = {k.split(".")[0] for k in load_npz(s.run_dir / "witness.npz") if "." in k}
    assert keys == {"op1", "op4", "op9"}


def test_a_description_round_trips(tokens, tmp_path):
    s = tokens
    read = export_mod.ModelDescription.read(s.model_dir)
    for got, want in zip(read.ops, s.description.ops):
        assert (got.kind, got.inputs) == (want.kind, want.inputs)
    assert read.ops[CLASS].layer == s.description.ops[CLASS].layer
    assert read.shapes == s.description.shapes and read.input_name == "t0"
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (s.model_dir / name).read_bytes(), name
    for layer, ran in zip(export_mod.evaluate_ref(read, s.x), s.witness.layers):
        assert np.array_equal(layer.y, ran.y)


def test_how_positions_are_arranged_round_trips(tmp_path):
    """Not in the operation's own entry: it is the shape of its output."""

    def model(x):
        h = st.take(st.concat([x, x], axis="positions", shape=(3, 4)), 2, 8, axis="positions", shape=(3, 2))
        return st.max_pool2d(h, (3, 1))

    description = st.export(model, INPUT)
    description.write(tmp_path)
    read = export_mod.ModelDescription.read(tmp_path)
    assert read.shapes == description.shapes == {"t0": INPUT, "t1": (4, 3, 4), "t2": (4, 3, 2), "t3": (4, 1, 2)}
    for got, want in zip(read.ops[:2], description.ops):
        assert got.layer == want.layer and got.layer.shape is not None


@pytest.mark.parametrize("key", ["t3", "t4", "t6", "t7", "t8", "t9"])
def test_an_altered_copy_or_constant_is_not_accepted(tokens, key):
    def edit(array):
        array[3] += 1 if array[3] < 100 else -1

    rewrite_npz(tokens.run_dir / "witness.npz", key, edit)
    assert tokens.outcome() != "accepted"


def test_the_proof_takes_a_constant_from_the_model_and_not_from_the_witness(tokens):
    """The class token is read by a join alone, which supplies its own
    output. With a false token in the witness and an honest join, every
    value in the proof is still the model's, and so is the output. A join
    that went by the false token is another matter: see below."""
    s = tokens
    rewrite_npz(s.run_dir / "witness.npz", "t1", lambda array: array.__setitem__(3, 99))
    assert s.outcome() == "accepted"
    assert np.array_equal(load_npz(s.io)["t10"], export_mod.evaluate_ref(s.description, s.x)[-1].y)


def test_false_copies_with_everything_after_them_consistent_are_not_accepted(tokens):
    """Another constant, other elements, and the right ones in other places,
    each with the output that follows from it."""
    s = tokens
    honest, io = load_npz(s.run_dir / "witness.npz"), load_npz(s.io)
    joined = honest["t3"].reshape(4, 7)
    wide = honest["t6"].reshape(8, 7)

    def plus(y, at, off):
        y = y.copy()
        y.reshape(-1)[at] = np.clip(int(y.reshape(-1)[at]) + off, -128, 127)
        return y

    claims = {
        "another class token": (CLASS, plus(honest["t1"], 2, -60)),
        "another embedding": (EMBEDDING, plus(honest["t4"], 7, 60)),
        "no class token": (CLASS, np.zeros(4)),
        "an element of a join": (JOIN, plus(joined, 0, 50)),
        "the class token last": (JOIN, np.roll(joined, -1, axis=1)),
        "the class token's channels exchanged": (JOIN, joined[::-1]),
        "channels joined in another order": (WIDE, np.roll(wide, 1, axis=0)),
        "another token": (TOKEN, wide[:, 1]),
        "an element of a part": (TOKEN, plus(honest["t7"], 5, 70)),
    }
    reached = {}
    for what, (k, y) in claims.items():
        reached[what] = s.claim(k, y)
        assert s.outcome() != "accepted", what
        np.savez(s.run_dir / "witness.npz", **honest)
        np.savez(s.io, **io)
    assert all(reached.values()), reached
    # The helper is the spec: an honest claim writes the honest witness.
    assert not s.claim(CLASS, honest["t1"])
    again = load_npz(s.run_dir / "witness.npz")
    assert set(again) == set(honest)
    assert all(np.array_equal(again[key], honest[key]) for key in honest)
    assert s.outcome() == "accepted"


def test_other_constants_or_parts_are_another_model(prover, tmp_path, tokens):
    s, layers = tokens, token_layers()
    assert s.outcome() == "accepted"
    others = [
        dict(layers={**layers, "class": layers["class"] + int8(1)}),
        dict(layers={**layers, "embedding": layers["embedding"] + int8(1)}),
        dict(taken=(1, 2)),
    ]
    for k, other in enumerate(others):
        changed = Tokens(prover, tmp_path / str(k), **other)
        assert changed.outcome() == "accepted"
        for commitment, run in ((s.commitment, changed), (changed.commitment, s)):
            assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_what_is_not_the_declared_tensors(tokens):
    s = tokens
    model_path, weights_path = s.model_dir / "model.json", s.model_dir / "weights.npz"
    good, weights = model_path.read_text(), load_npz(weights_path)

    def setup(edit):
        model, arrays = json.loads(good), {k: v.copy() for k, v in weights.items()}
        edit(model["operations"], model["tensors"], arrays)
        model_path.write_text(json.dumps(model))
        np.savez(weights_path, **arrays)
        return s.prover.setup(s.model_dir).returncode

    assert setup(lambda ops, t, w: None) == 0
    # Positions may be arranged in any way that has as many of them. The
    # add's second side then has another shape, so both are changed.
    def arranged(ops, t, w):
        t[3]["shape"] = t[4]["shape"] = t[5]["shape"] = [4, 7, 1]
        t[6]["shape"] = [8, 7, 1]
        w["op3.value"] = w["op3.value"].reshape(4, 7, 1)

    assert setup(arranged) == 0
    edits = {
        "a join by no axis": lambda ops, t, w: ops[JOIN].update(axis="height"),
        "a join of one": lambda ops, t, w: ops[JOIN].update(inputs=["t2"]),
        "a join of other channels": lambda ops, t, w: ops[WIDE].update(axis="positions"),
        "a join by channels of other positions": lambda ops, t, w: ops[JOIN].update(axis="channels"),
        "a join of other positions than declared": lambda ops, t, w: t[3].update(shape=[4, 1, 8]),
        "a join of other channels than declared": lambda ops, t, w: t[6].update(shape=[7, 1, 8]),
        "a join with an activation": lambda ops, t, w: ops[JOIN].update(table=[0] * 256),
        "a part past the end": lambda ops, t, w: ops[TOKEN].update(start=6, stop=8),
        "a part of nothing": lambda ops, t, w: ops[TOKEN].update(start=1),
        "a part that ends before it starts": lambda ops, t, w: ops[TOKEN].update(start=3, stop=2),
        "a part of another size than declared": lambda ops, t, w: ops[TOKEN].update(stop=2),
        "a negative start": lambda ops, t, w: ops[TOKEN].update(start=-1),
        "a constant of another shape": lambda ops, t, w: w.update({"op0.value": w["op0.value"][:3]}),
        "a constant of one dimension": lambda ops, t, w: w.update({"op0.value": w["op0.value"].reshape(-1)}),
        "a constant of another type": lambda ops, t, w: w.update({"op0.value": w["op0.value"].astype(np.int32)}),
        "a constant of no values": lambda ops, t, w: w.pop("op0.value"),
        "a constant that reads": lambda ops, t, w: ops[CLASS].update(input="t0"),
    }
    for what, edit in edits.items():
        assert setup(edit) == 1, what


def test_setup_refuses_a_false_shape_that_nothing_after_it_would_notice(prover, tmp_path):
    """In the network above the layers that read a tensor refuse it when its
    declared shape is wrong. Here each false shape is of a tensor whose
    readers only count its elements, or that nothing reads, so only the
    operation's own check is in the way."""
    fc = st.LinearParams(numbered(3, 8), np.zeros(3, dtype=np.int32), 6)
    relu = st.relu_table()

    def declared(model, edit):
        """What setup says with one thing in the files changed, after it has
        accepted them as they were."""
        directory = tmp_path / "model"
        st.setup(st.export(model, (2, 1, 2)), directory, prover=prover)
        path, weights_path = directory / "model.json", directory / "weights.npz"
        contents, weights = json.loads(path.read_text()), load_npz(weights_path)
        edit(contents["tensors"], weights)
        path.write_text(json.dumps(contents))
        np.savez(weights_path, **weights)
        refused = prover.setup(directory)
        assert refused.returncode == 1
        return refused.stderr

    def other_heights(x):
        a = st.concat([x, x], axis="positions", shape=(2, 2))
        b = st.concat([x, x], axis="positions", shape=(2, 2))
        h = st.concat([a, b], axis="channels")
        return st.linear(st.flatten(st.take(h, 0, 2, axis="positions")), fc)

    # As many positions, arranged otherwise: what a convolution that read the
    # result would go by.
    stderr = declared(other_heights, lambda t, w: t[1].update(shape=[2, 1, 4]))
    assert "one height and width" in stderr

    def ends_with(move):
        return lambda x: move(st.activation(st.add(x, x), relu))

    for move in (
        lambda h: st.take(h, 0, 1, axis="positions"),
        lambda h: st.concat([h, h], axis="positions"),
    ):
        stderr = declared(ends_with(move), lambda t, w: t[-1].update(shape=[2, 1, 3]))
        assert "must be declared with" in stderr

    def flat_constant(t, w):
        t[1]["shape"] = [8]
        w["op0.value"] = w["op0.value"].reshape(-1)

    def after_constant(x):
        c = st.constant(numbered(4, 1, 2))
        return st.add(st.linear(st.flatten(x), square), st.linear(st.flatten(c), fc))

    square = st.LinearParams(numbered(3, 4), np.zeros(3, dtype=np.int32), 6)
    assert "a constant has shape" in declared(after_constant, flat_constant)


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------


def test_what_a_model_may_not_do_with_them():
    layers, x = token_layers(), INPUT
    conv = lambda h: st.conv2d(h, layers["stem"])  # noqa: E731
    relu = st.relu_table()
    for bad, why in [
        (lambda x: conv(st.activation(st.concat([x, x], axis="positions"), relu)), "activation"),
        (lambda x: conv(st.activation(st.take(x, 0, 4, axis="channels"), relu)), "activation"),
        (lambda x: st.add(conv(x), st.activation(st.constant(numbered(4, 2, 3)), relu)), "activation"),
        (lambda x: conv(st.concat([x, x + 1], axis="positions")), "unchanged"),
        (lambda x: conv(st.take(x + 1, 0, 1, axis="positions")), "unchanged"),
        (lambda x: [st.constant(numbered(4, 2, 3)), conv(x)][1], "nothing reads"),
        (lambda x: st.add(*[st.constant(numbered(4, 2, 3))] * 2), "nothing reads"),
        (lambda x: st.take(x, 0, 1, axis="positions"), "computes something"),
    ]:
        with pytest.raises(Q.QuantError, match=why):
            st.export(bad, x)


def test_run_refuses_another_copy_or_constant_than_the_exported_one():
    layers = token_layers()
    description = st.export(make_tokens(layers), INPUT)
    x = Tensor(random_image(np.random.default_rng(1), INPUT))
    st.run(make_tokens(layers), x, description)
    for other in [
        make_tokens({**layers, "class": layers["class"] + int8(1)}),
        make_tokens(layers, taken=(1, 2)),
    ]:
        with pytest.raises(Q.QuantError, match="ran differently"):
            st.run(other, x, description)


def test_batches_and_models_made_again():
    description = st.export(make_tokens(token_layers()), INPUT)
    x = random_image(np.random.default_rng(8), (5, *INPUT))
    got = st.evaluate_batch(description, x, batch=2)
    want = [export_mod.evaluate_ref(description, one) for one in x]
    assert np.array_equal(got, np.stack([values[-1].y for values in want]))
    steps = steps_of(description.ops, description.input_name)
    for k, (_, y) in enumerate(evaluate_steps(steps, Tensor(x))):
        assert np.array_equal(y.numpy().reshape(5, -1), np.stack([v[k].y for v in want])), k
    again = model_from_steps(steps)
    assert np.array_equal(again(Tensor(x[0])).numpy(), want[0][-1].y)


def test_a_constant_goes_where_the_input_is(device):
    """A model made from its steps, called on an input that is not on the
    default device."""
    value = numbered(2, 1, 2)
    steps = [(st.ConstantLayer(value), ()), (st.AddLayer(), (0, 1))]
    y = model_from_steps(steps)(Tensor(value, device=device))
    assert y.device == Tensor(value, device=device).device
    assert np.array_equal(y.numpy(), 2 * value)
