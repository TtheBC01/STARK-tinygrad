"""Milestone 14: an add at two scales.

An add may shift each input left by its own shift and rescale the sum, so
that two tensors at different scales can be added, or the output put at
another scale. These tests check the reference by hand and against exact
arithmetic, that the result means the sum of the real values, the tinygrad
implementation against the reference, and that a model with such adds is
proved end to end and a false sum is not.
"""

import json
from fractions import Fraction

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import export_mod, load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import ptq
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

SHIFT_CASES = [
    # (input shifts, shift)
    ((0, 0), 0),
    ((0, 0), 1),
    ((0, 2), 2),
    ((2, 0), 2),
    ((1, 3), 2),
    ((3, 0), 1),
    ((0, 5), 7),
    ((4, 4), 9),
    ((0, 21), 20),
]


def saturating(value):
    return min(max(value, -128), 127)


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_an_adds_shifts_are_checked():
    plain = Q.AddParams()
    assert (plain.input_shifts, plain.shift, plain.scaled, plain.bound) == ((0, 0), 0, False, None)
    assert Q.AddParams((0, 0), 0) == plain
    p = Q.AddParams((1, 3), 2)
    assert p.scaled and p.input_shifts == (1, 3) and p.shift == 2
    # The bound is a layer's, for two inputs of size up to 128.
    assert p.bound.abs_acc == 128 * (2 + 8)
    assert (p.bound.abs_shifted, p.bound.abs_q, p.bound.q_bits) == (1282, 321, 10)
    assert Q.AddParams([0, 2], np.int64(3)).input_shifts == (0, 2)
    bad = [
        ((1, 0), 0),  # shifts an input and does not rescale
        ((0, 3), 0),
        ((-1, 0), 1),
        ((0, 0), -1),
        ((0, 0, 0), 1),
        ((0,), 1),
        (0, 1),
        ((0.0, 1), 1),
        ((True, 0), 1),
        ((0, 0), 1.0),
        ((0, 0), True),
        ((22, 0), 5),
        ((0, 22), 5),
        ((21, 21), 5),  # past the accumulator bound
        ((0, 0), 29),
    ]
    for input_shifts, shift in bad:
        with pytest.raises(Q.QuantError):
            Q.AddParams(input_shifts, shift)
    assert Q.MAX_INPUT_SHIFT == 21
    assert Q.AddParams((21, 0), 5).scaled and Q.AddParams((20, 20), 5).scaled
    assert Q.AddParams((0, 0), 28).scaled
    # A layer carries them and checks them the same way.
    layer = st.AddLayer(input_shifts=[1, 3], shift=2)
    assert layer.params == p and layer.input_shifts == (1, 3)
    with pytest.raises(Q.QuantError):
        st.AddLayer(input_shifts=(1, 0))


def test_the_shifts_three_scales_call_for():
    # One scale: the add as it always was.
    assert ptq.add_shifts(5, 5, 5) == ((0, 0), 0)
    # One scale in, half of it out.
    assert ptq.add_shifts(5, 5, 4) == ((0, 0), 1)
    # The second input two bits coarser, the output at its scale.
    assert ptq.add_shifts(5, 3, 3) == ((0, 2), 2)
    assert ptq.add_shifts(3, 5, 2) == ((2, 0), 3)
    # An output as fine as the finer input: one bit more, to rescale by.
    assert ptq.add_shifts(5, 3, 5) == ((1, 3), 1)
    # An output finer than either input.
    assert ptq.add_shifts(2, 2, 4) == ((3, 3), 1)
    for f_a in range(8):
        for f_b in range(8):
            for f_y in range(8):
                (s_a, s_b), shift = ptq.add_shifts(f_a, f_b, f_y)
                # Both inputs reach one scale, and the output is `shift`
                # below it.
                assert f_a + s_a == f_b + s_b == f_y + shift
                assert (shift >= 1) != (f_a == f_b == f_y)
                # No more shifting than that takes: the finer input is
                # shifted only as far as the output's extra bit asks.
                if shift:
                    assert min(s_a, s_b) == max(0, f_y + 1 - max(f_a, f_b))
                Q.AddParams((s_a, s_b), shift)
    for bad in [(-1, 0, 0), (0, 1.5, 0), (0, 0, True)]:
        with pytest.raises(Q.QuantError):
            ptq.add_shifts(*bad)


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    a = np.array([10, -7, 127, -128], dtype=np.int8)
    b = np.array([3, 5, 127, -128], dtype=np.int8)
    # a + 4 b is 22, 13, 635, -640; an eighth of it is 2.75, 1.625, 79.375, -80.
    assert Q.add_sum_ref(a, b, (0, 2)).tolist() == [22, 13, 635, -640]
    assert Q.add_ref(a, b, (0, 2), 3).tolist() == [3, 2, 79, -80]
    # A half rounds up, for either sign: 20 / 8 and -20 / 8.
    halves = np.array([20, -20, 0, 0], dtype=np.int8), np.array([0, 0, 5, -5], dtype=np.int8)
    assert Q.add_ref(*halves, (0, 2), 3).tolist() == [3, -2, 3, -2]
    # 8 a + b, halved, saturates: 571.5 and -576.
    assert Q.add_ref(a[2:], b[2:], (3, 0), 1).tolist() == [127, -128]
    # Two tensors at one scale, and the output at half of it: a mean,
    # rounded half up.
    assert Q.add_ref(a, b, (0, 0), 1).tolist() == [7, -1, 127, -128]
    # No shifts: the add as it always was.
    assert Q.add_ref(a, b).tolist() == [13, -2, 127, -128]
    assert np.array_equal(Q.add_ref(a, b), Q.add_ref(a, b, (0, 0), 0))
    assert Q.add_ref(a, b).dtype == np.int8 and Q.add_sum_ref(a, b).dtype == np.int64
    with pytest.raises(Q.QuantError):
        Q.add_ref(a, b[:3], (0, 2), 3)
    with pytest.raises(Q.QuantError):
        Q.add_ref(a, b, (1, 0), 0)
    with pytest.raises(Q.QuantError):
        Q.add_ref(a.astype(np.int16), b, (0, 2), 3)


@pytest.mark.parametrize("input_shifts, shift", SHIFT_CASES)
def test_the_reference_is_the_exact_rounded_sum(input_shifts, shift):
    """Against arithmetic with no machine integers in it: the sum of the
    shifted inputs over 2**shift as a fraction, rounded half up."""
    rng = np.random.default_rng(shift * 31 + input_shifts[1])
    a, b = random_image(rng, (300,)), random_image(rng, (300,))
    a[:4], b[:4] = [127, -128, 127, -128], [127, -128, -128, 127]
    got = Q.add_ref(a, b, input_shifts, shift)
    s_a, s_b = input_shifts
    for j in range(300):
        exact = Fraction(int(a[j]) * 2**s_a + int(b[j]) * 2**s_b, 2**shift)
        rounded = (exact + Fraction(1, 2)).__floor__()
        assert got[j] == saturating(rounded), j
    # The sum stays inside the bound the shifts were accepted for.
    params = Q.AddParams(input_shifts, shift)
    if params.scaled:
        assert np.abs(Q.add_sum_ref(a, b, input_shifts)).max() <= params.bound.abs_acc


def test_a_scaled_add_is_the_sum_of_the_real_values():
    """What the shifts are for. Two tensors at different scales, each an
    integer times its own power of two: the add's output, at the output's
    scale, is the sum of the real values to within half a step."""
    rng = np.random.default_rng(14)
    for f_a, f_b, f_y in [(5, 3, 3), (3, 5, 2), (6, 6, 5), (4, 7, 4), (5, 3, 5), (2, 2, 4), (4, 4, 4)]:
        input_shifts, shift = ptq.add_shifts(f_a, f_b, f_y)
        a, b = random_image(rng, (400,)), random_image(rng, (400,))
        real = ptq.dequantize(a, f_a) + ptq.dequantize(b, f_b)
        got = ptq.dequantize(Q.add_ref(a, b, input_shifts, shift), f_y)
        inside = np.abs(real) < 127 * 2.0**-f_y
        assert inside.sum() > 50
        assert np.abs(got - real)[inside].max() <= 2.0 ** -(f_y + 1)
        # Outside, it saturates towards the real sum.
        assert (np.sign(got[~inside]) == np.sign(real[~inside])).all()
    # Added as if they were at one scale, the same tensors give another
    # answer: the shifts are not a formality.
    a, b = random_image(rng, (400,)), random_image(rng, (400,))
    assert not np.array_equal(Q.add_ref(a, b, (0, 2), 2), Q.add_ref(a, b, (0, 0), 1))


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("input_shifts, shift", SHIFT_CASES)
def test_scaled_add_matches_the_reference(device, input_shifts, shift):
    rng = np.random.default_rng(shift + 5 * input_shifts[0])
    shape = (2, 5, 4)
    a, b = random_image(rng, shape), random_image(rng, shape)
    a.reshape(-1)[:4], b.reshape(-1)[:4] = [127, -128, 127, -128], [127, -128, -128, 127]
    ta, tb = Tensor(a, device=device), Tensor(b, device=device)
    total = Q.add_sum(ta, tb, input_shifts)
    assert np.array_equal(total.numpy(), Q.add_sum_ref(a, b, input_shifts))
    want = Q.add_ref(a, b, input_shifts, shift)
    assert np.array_equal(Q.add(ta, tb, input_shifts, shift).numpy(), want)
    # The layer function, with nothing recording, is the same.
    assert np.array_equal(st.add(ta, tb, input_shifts=input_shifts, shift=shift).numpy(), want)


def test_scaled_add_refuses_what_it_cannot_add():
    a = Tensor(np.zeros((2, 3), dtype=np.int8))
    with pytest.raises(Q.QuantError):
        st.add(a, a, input_shifts=(1, 0))
    with pytest.raises(Q.QuantError):
        st.add(a, a, input_shifts=(0, 22), shift=3)
    with pytest.raises(Q.QuantError):
        st.add(a, Tensor(np.zeros((3, 2), dtype=np.int8)), shift=1)
    with pytest.raises(Q.QuantError):
        st.add(a, a.cast("int32"), shift=1)
    with pytest.raises(TypeError):
        st.add(a, a, (0, 2), 2)  # the shifts are given by name


# --------------------------------------------------------------------------
# A model with adds at two scales, end to end
# --------------------------------------------------------------------------

SCALED_INPUT = (2, 6, 6)


def scaled_layers(seed=21):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 4, 2, shift=8),
        "body": random_conv(rng, 4, 4, shift=6),
        "next": random_conv(rng, 4, 4, shift=9),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 144), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            11,
        ),
    }


def make_scaled(layers, *, first=((0, 2), 2)):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        # The body's output is two bits finer than the stem's: its shift is
        # two less. The residual add brings the stem's output up to it.
        r = st.conv2d(h, layers["body"])
        a1 = st.activation(st.add(r, h, input_shifts=first[0], shift=first[1]), relu)
        c = st.conv2d(a1, layers["next"])
        # One scale in, half of it out.
        a2 = st.add(c, a1, shift=1)
        # One scale throughout: the add with no shifts.
        a3 = st.add(a2, a1)
        return st.linear(st.flatten(a3), layers["fc"])

    return model


class Scaled:
    """A small network with two adds that shift and one that does not,
    exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=21, device=None, first=((0, 2), 2)):
        self.prover = prover
        self.layers = scaled_layers(seed)
        self.model = make_scaled(self.layers, first=first)
        self.x = random_image(np.random.default_rng(seed + 1), SCALED_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=SCALED_INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"
        self.shapes = {name: tuple(shape) for name, shape in self.description.shapes.items()}

    def outcome(self):
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"

    def claim_a_false_sum(self, op, j):
        """Rewrites the witness so that the sum of add ``op`` at element
        ``j`` is sixteen units of its output scale too large, with the
        rescale that follows, everything after it honest on the tensor that
        results, and the output that follows claimed. Returns whether the
        model's output changed."""
        arrays = load_npz(self.run_dir / "witness.npz")
        ops = self.description.ops
        name, out, shift = ops[op].name, ops[op].output, ops[op].layer.shift
        arrays[f"{name}.acc"][j] += 16 << shift
        arrays[f"{name}.q"][j] += 16
        pre, b_lo, b_hi, d = Q.saturate_hints_ref(arrays[f"{name}.q"])
        arrays[f"{name}.pre"], arrays[f"{name}.b_lo"] = pre, b_lo
        arrays[f"{name}.b_hi"], arrays[f"{name}.d"] = b_hi, d
        arrays[out] = Q.activation_ref(pre, ops[op].table)
        # Everything after the add, evaluated from the description on the
        # tensors as claimed. A later operation may read a tensor from
        # before the add, so the whole model is evaluated and the layers
        # from the add on are replaced.
        tensors = {self.description.input_name: arrays["t0"]}
        for k, described in enumerate(ops):
            if k <= op:
                tensors[described.output] = arrays[described.output]
                continue
            if described.kind == "add":
                a, b = (tensors[name] for name in described.inputs)
                params = described.layer.params
                total = Q.add_sum_ref(a, b, params.input_shifts)
                if params.scaled:
                    layer = export_mod.scaled_add_values(
                        described, a, b, total, Q.rescale_ref(total, params.shift)
                    )
                else:
                    layer = export_mod.add_values(described, a, b, total)
            else:
                # A layer that reads one tensor, as a model of its own.
                shape = self.shapes[described.inputs[0]]
                one = export_mod.ModelDescription(ops=(described,), input_shape=shape)
                (layer,) = export_mod.evaluate_ref(one, tensors[described.inputs[0]].reshape(shape))
            tensors[described.output] = layer.y
            arrays[described.output] = layer.y
            arrays[f"{described.name}.pre"] = layer.pre
            for part in export_mod.hint_parts(described):
                arrays[f"{described.name}.{part}"] = getattr(layer, part)
        np.savez(self.run_dir / "witness.npz", **arrays)
        last = self.description.output_name
        changed = not np.array_equal(arrays[last], load_npz(self.io)[last])
        np.savez(self.io, **{self.description.input_name: arrays["t0"], last: arrays[last]})
        return changed


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def scaled(prover, tmp_path):
    return Scaled(prover, tmp_path)


def test_a_model_with_scaled_adds_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    s = Scaled(prover, tmp_path, device=device)
    assert s.outcome() == "accepted"
    assert st.verify(s.commitment, public_input=s.x, public_output=s.y.numpy(), proof=s.proof)
    wrong = s.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(s.commitment, public_input=s.x, public_output=wrong, proof=s.proof)


def test_the_proved_tensors_are_the_scaled_sums(scaled):
    s = scaled
    assert s.outcome() == "accepted"
    arrays = load_npz(s.run_dir / "witness.npz")
    t = lambda k: arrays[f"t{k}"]  # noqa: E731
    kinds = [op.kind for op in s.description.ops]
    assert kinds == ["conv2d", "conv2d", "add", "conv2d", "add", "add", "linear"]
    # t3 = relu(round((t2 + 4 t1) / 4)), t5 = round((t4 + t3) / 2), and
    # t6 = saturate(t5 + t3): from the reference, and the first also from
    # plain integers.
    assert np.array_equal(t(3), np.maximum(Q.add_ref(t(2), t(1), (0, 2), 2), 0))
    by_hand = [
        max(saturating((int(r) + 4 * int(h) + 2) // 4), 0) for r, h in zip(t(2), t(1))
    ]
    assert t(3).tolist() == by_hand
    assert np.array_equal(t(5), Q.add_ref(t(4), t(3), (0, 0), 1))
    assert np.array_equal(t(6), Q.add_ref(t(5), t(3)))
    # Worth proving: some sums saturate, some are negative and zeroed by
    # the ReLU, many are neither, and the output depends on them. The
    # second input is a ReLU's output, so no sum here is below -128.
    q = arrays["op2.q"]
    assert (q > 127).any() and (q < 0).any() and ((q > 1) & (q < 100)).sum() > 20
    assert len(set(s.y.numpy().tolist())) > 2
    # An add that shifts has an accumulator and a rescale, as a layer has.
    # The add that does not has neither.
    for op in (2, 4):
        assert arrays[f"op{op}.acc"].dtype == np.int64
        shift = s.description.ops[op].layer.shift
        acc, quotient, r = (arrays[f"op{op}.{part}"] for part in ("acc", "q", "r"))
        assert np.array_equal(acc + (1 << (shift - 1)), quotient * (1 << shift) + r)
        assert (r >= 0).all() and (r < (1 << shift)).all()
    assert np.array_equal(arrays["op2.acc"], t(2).astype(np.int64) + 4 * t(1).astype(np.int64))
    assert not {"op5.acc", "op5.q", "op5.r"} & set(arrays)
    assert {"op5.b_lo", "op5.b_hi", "op5.d"} <= set(arrays)


def test_what_setup_writes_for_scaled_adds(scaled):
    s = scaled
    commitment = json.loads(s.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m19"
    tables = commitment["tables"]
    scaled_tables = [table for table in tables if table["kind"] == "scaled_add"]
    assert scaled_tables == [
        {"kind": "scaled_add", "ops": [2], "log_size": 8, "shift_a": 0, "shift_b": 2},
        {"kind": "scaled_add", "ops": [4], "log_size": 8, "shift_a": 0, "shift_b": 0},
    ]
    # Each has a rescale table that takes its sums over the bus.
    by_rows = {
        tuple(table["ops"]): table["shift"]
        for table in tables
        if table["kind"] == "rescale" and table["matmul"] == "rows"
    }
    assert by_rows == {(2,): 2, (4,): 1}
    # The add that does not shift is in an add table, as before.
    assert [table["ops"] for table in tables if table["kind"] == "add"] == [[5]]
    kinds = [table["kind"] for table in tables]
    assert kinds.index("scaled_add") > kinds.index("matmul_check")
    assert kinds.index("scaled_add") < kinds.index("rescale") < kinds.index("add")
    info = commitment["info"]
    assert [i["kind"] for i in info] == ["conv2d", "conv2d", "add", "conv2d", "add", "add", "linear"]
    assert (info[2]["shift"], info[4]["shift"]) == (2, 1) and "shift" not in info[5]
    assert "q_bits" in info[2] and "q_bits" not in info[5]
    # The description: every add states its shifts.
    model = json.loads((s.model_dir / "model.json").read_text())
    adds = [op for op in model["operations"] if op["type"] == "add"]
    assert [(op["input_shifts"], op["shift"]) for op in adds] == [
        ([0, 2], 2),
        ([0, 0], 1),
        ([0, 0], 0),
    ]
    assert set(adds[0]) == {"name", "type", "inputs", "output", "input_shifts", "shift", "table"}
    # No weights and no wiring, as for any add.
    assert not [key for key in load_npz(s.model_dir / "weights.npz") if key.startswith("op2.")]
    assert not [key for key in load_npz(s.model_dir / "wiring.npz") if key.startswith("op2.")]


def test_a_scaled_description_round_trips_through_its_files(scaled, tmp_path):
    s = scaled
    read = export_mod.ModelDescription.read(s.model_dir)
    for got, want in zip(read.ops, s.description.ops):
        assert got.kind == want.kind and got.inputs == want.inputs
        if got.kind == "add":
            assert got.layer.params == want.layer.params
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (s.model_dir / name).read_bytes(), name
    values = export_mod.evaluate_ref(read, s.x)
    for layer, ran, op in zip(values, s.witness.layers, read.ops):
        for part in ("pre", "y") + export_mod.hint_parts(op):
            assert np.array_equal(getattr(layer, part), getattr(ran, part)), (op.name, part)
    assert isinstance(s.witness.layers[2], export_mod.ScaledAddValues)
    assert isinstance(s.witness.layers[5], export_mod.AddValues)
    assert export_mod.hint_parts(read.ops[2]) == export_mod.HINT_PARTS
    assert export_mod.hint_parts(read.ops[5]) == export_mod.ADD_HINT_PARTS


@pytest.mark.parametrize(
    "key",
    ["t3", "t5", "op2.acc", "op2.q", "op2.r", "op2.pre", "op2.d", "op4.acc", "op4.q", "op4.pre"],
)
def test_an_altered_value_of_a_scaled_add_is_not_accepted(scaled, key):
    def edit(array):
        array[5] += 1 if array[5] < 100 else -1

    rewrite_npz(scaled.run_dir / "witness.npz", key, edit)
    assert scaled.outcome() != "accepted"


@pytest.mark.parametrize("op", [2, 4])
def test_a_false_sum_with_everything_after_it_consistent_is_not_accepted(scaled, op):
    """The claim a dishonest prover would make: one sum that is not the sum
    of its shifted inputs, the rescale that follows from it, every later
    layer computed honestly, and the output that results."""
    s = scaled
    honest = load_npz(s.run_dir / "witness.npz")
    io = load_npz(s.io)
    reached = tried = 0
    for j in range(honest[f"op{op}.q"].size):
        # Positive and far from saturating, so that the larger quotient
        # reaches the tensor through the ReLU.
        if not 0 < honest[f"op{op}.q"][j] < 100:
            continue
        changed = s.claim_a_false_sum(op, j)
        assert s.outcome() != "accepted", j
        reached += changed
        tried += 1
        np.savez(s.run_dir / "witness.npz", **honest)
        np.savez(s.io, **io)
        if tried == 3:
            break
    assert tried == 3 and reached >= 1
    assert s.outcome() == "accepted"


def test_the_claim_helper_rewrites_an_honest_witness_to_itself(scaled):
    """The helper the test above rests on recomputes everything after an
    add. With nothing altered it must reproduce the honest witness."""
    s = scaled
    honest = load_npz(s.run_dir / "witness.npz")
    for op in (2, 4):
        arrays = load_npz(s.run_dir / "witness.npz")
        shift = s.description.ops[op].layer.shift
        # Undo in advance what the helper adds.
        arrays[f"op{op}.acc"][7] -= 16 << shift
        arrays[f"op{op}.q"][7] -= 16
        np.savez(s.run_dir / "witness.npz", **arrays)
        assert not s.claim_a_false_sum(op, 7)
        again = load_npz(s.run_dir / "witness.npz")
        assert set(again) == set(honest)
        for key in honest:
            assert np.array_equal(again[key], honest[key]), key
            assert again[key].dtype == honest[key].dtype, key
    assert s.outcome() == "accepted"


def test_other_shifts_are_another_model(prover, tmp_path, scaled):
    """The same layers with the first add's input shifts the other way
    round: another table list, so another commitment, and neither accepts
    the other's proof. The preprocessed columns are the same; the shifts
    are in the table list."""
    s = scaled
    assert s.outcome() == "accepted"
    other = Scaled(prover, tmp_path / "other", first=((2, 0), 2))
    assert other.outcome() == "accepted"
    assert not np.array_equal(other.y.numpy(), s.y.numpy())
    mine, theirs = (json.loads(c.read_text()) for c in (s.commitment, other.commitment))
    assert mine["tables"] != theirs["tables"]
    assert mine["preprocessed_root"] == theirs["preprocessed_root"]
    for commitment, run in ((s.commitment, other), (other.commitment, s)):
        assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED
    # A proof of the other model's run cannot be made against this model.
    result = prover.prove(s.model_dir, other.run_dir)
    assert result.returncode == 0
    assert prover.verify(s.commitment, other.io, other.proof).returncode == NOT_ACCEPTED


def test_run_refuses_other_shifts_than_the_exported_ones():
    layers = scaled_layers()
    description = st.export(make_scaled(layers), SCALED_INPUT)
    x = Tensor(random_image(np.random.default_rng(1), SCALED_INPUT))
    st.run(make_scaled(layers), x, description)
    for first in [((2, 0), 2), ((0, 2), 3), ((0, 0), 1), ((0, 0), 0)]:
        with pytest.raises(Q.QuantError, match="ran differently"):
            st.run(make_scaled(layers, first=first), x, description)


def test_export_describes_the_adds_shifts():
    description = st.export(make_scaled(scaled_layers()), SCALED_INPUT)
    adds = [op for op in description.ops if op.kind == "add"]
    assert [(op.layer.input_shifts, op.layer.shift) for op in adds] == [
        ((0, 2), 2),
        ((0, 0), 1),
        ((0, 0), 0),
    ]
    assert np.array_equal(adds[0].table, st.relu_table())
    assert adds[1].layer.table is None and adds[0].inputs == ("t2", "t1")
    # An activation after a scaled add belongs to it, as after any layer.
    relu = st.relu_table()

    def twice(x):
        return st.activation(st.activation(st.add(x, x, shift=1), relu), relu)

    with pytest.raises(Q.QuantError):
        st.export(twice, SCALED_INPUT)
    single = st.export(lambda x: st.add(x, x, input_shifts=(1, 3), shift=2), SCALED_INPUT)
    assert single.output_shape == SCALED_INPUT
