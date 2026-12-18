"""Milestone 12: convolution with groups.

A convolution with groups is a convolution whose output channels each read
only the input channels of their own group. These tests check the reference
against the convolution without groups whose weights are zero outside the
groups, the tinygrad implementation against the reference and against
tinygrad's own grouped convolution, and that a model with grouped and
depthwise convolutions is proved end to end and a false product in any group
is not.
"""

import json
import shutil

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import (
    export_mod,
    load_npz,
    random_conv,
    random_image,
    rewrite_npz,
    unfold_index_by_definition,
)
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

GROUP_CASES = [
    # (input shape, c_out, groups, kernel, stride, padding)
    ((4, 5, 5), 4, 4, (3, 3), (1, 1), (1, 1)),  # depthwise
    ((3, 6, 6), 6, 3, (3, 3), (2, 2), (1, 1)),  # depthwise, two outputs a channel
    ((4, 6, 5), 6, 2, (2, 3), (1, 2), (0, 1)),
    ((6, 4, 4), 3, 3, (1, 1), (1, 1), (0, 0)),
    ((5, 4, 4), 5, 5, (4, 4), (1, 1), (0, 0)),  # one position: a pooled head
    ((2, 5, 5), 3, 1, (3, 3), (1, 1), (1, 1)),  # one group
]


def grouped_conv(rng, c_out, c_in, groups, kernel, shift=8, stride=1, padding=1):
    weight = rng.integers(-128, 128, size=(c_out, c_in // groups, *kernel), dtype=np.int64)
    bias = rng.integers(-1000, 1001, size=c_out, dtype=np.int64).astype(np.int32)
    return st.ConvParams(
        weight=weight.astype(np.int8),
        bias=bias,
        shift=shift,
        stride=stride,
        padding=padding,
        groups=groups,
    )


def without_groups(params):
    """The same convolution with one group: the whole weight, with zeros
    where an output channel would read a channel of another group."""
    groups, c_out = params.groups, params.c_out
    reads, writes = params.c_in // groups, c_out // groups
    whole = np.zeros((c_out, params.c_in, *params.kernel), dtype=np.int8)
    for out in range(c_out):
        group = out // writes
        whole[out, group * reads : (group + 1) * reads] = params.weight[out]
    return st.ConvParams(whole, params.bias, params.shift, params.stride, params.padding)


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_a_convolutions_groups_are_checked():
    weight = np.zeros((6, 2, 3, 3), dtype=np.int8)
    bias = np.zeros(6, dtype=np.int32)
    params = st.ConvParams(weight, bias, 5, groups=3)
    assert (params.c_in, params.c_out, params.groups) == (6, 6, 3)
    assert params.matrix.shape == (6, 18)
    assert params.output_shape((6, 8, 8)) == (6, 6, 6)
    # One group unless said otherwise.
    assert st.ConvParams(weight, bias, 5).groups == 1
    assert st.ConvParams(weight, bias, 5).c_in == 2
    for bad in (0, -1, 2.0, True, "2", 4, 5, 12):
        with pytest.raises(Q.QuantError):
            st.ConvParams(weight, bias, 5, groups=bad)
    # The input must have the channels the groups read between them.
    for shape in [(2, 8, 8), (4, 8, 8), (3, 8, 8), (12, 8, 8)]:
        with pytest.raises(Q.QuantError):
            params.output_shape(shape)


def test_the_bound_of_a_grouped_convolution_is_over_its_own_window():
    """An output reads one group's channels, so its accumulator is bounded by
    its own weights. The convolution without groups, with zeros elsewhere,
    has the same bound."""
    rng = np.random.default_rng(3)
    params = grouped_conv(rng, 6, 4, 2, (3, 3))
    assert params.bound == without_groups(params).bound
    weight = np.full((4, 1, 3, 3), -128, dtype=np.int8)
    depthwise = st.ConvParams(weight, np.zeros(4, dtype=np.int32), 10, 1, 1, groups=4)
    x = np.full((4, 5, 5), -128, dtype=np.int8)
    acc = Q.conv_accumulate_ref(x, depthwise)
    assert acc[2, 2, 2] == 9 * 128 * 128 == depthwise.bound.abs_acc


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    # Two channels, a 1 x 1 kernel, two groups: each output channel is its
    # own input channel times its own weight.
    x = np.array([[[1, 2]], [[7, -8]]], dtype=np.int8)
    weight = np.array([3, -5], dtype=np.int8).reshape(2, 1, 1, 1)
    params = st.ConvParams(weight, np.array([10, 20], dtype=np.int32), 1, groups=2)
    assert Q.conv_accumulate_ref(x, params).tolist() == [[[13, 16]], [[-15, 60]]]
    # Four channels in two groups, a 1 x 2 kernel on a 1 x 2 image.
    x = np.array([10, 20, 30, 40, 1, 2, 3, 4], dtype=np.int8).reshape(4, 1, 2)
    weight = np.array(
        [[1, 2, 3, 4], [-1, 0, 0, 1], [5, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8
    ).reshape(4, 2, 1, 2)
    params = st.ConvParams(weight, np.array([0, 0, 0, 100], dtype=np.int32), 1, groups=2)
    assert Q.conv_accumulate_ref(x, params).reshape(-1).tolist() == [300, 30, 5, 110]


@pytest.mark.parametrize("shape, c_out, groups, kernel, stride, padding", GROUP_CASES)
def test_the_reference_is_the_convolution_with_zeros_outside_its_groups(
    shape, c_out, groups, kernel, stride, padding
):
    rng = np.random.default_rng(sum(shape) + 13 * groups)
    params = grouped_conv(rng, c_out, shape[0], groups, kernel, 8, stride, padding)
    whole = without_groups(params)
    assert whole.weight.size == params.weight.size * groups
    for _ in range(3):
        x = random_image(rng, shape)
        acc = Q.conv_accumulate_ref(x, params)
        assert acc.dtype == np.int64 and acc.shape == params.output_shape(shape)
        assert np.array_equal(acc, Q.conv_accumulate_ref(x, whole))
        assert np.array_equal(Q.conv2d_ref(x, params), Q.conv2d_ref(x, whole))
        assert np.abs(acc).max() <= params.bound.abs_acc


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, c_out, groups, kernel, stride, padding", GROUP_CASES)
def test_grouped_convolution_matches_the_reference(
    device, shape, c_out, groups, kernel, stride, padding
):
    rng = np.random.default_rng(sum(shape) * 100 + c_out)
    params = grouped_conv(rng, c_out, shape[0], groups, kernel, 8, stride, padding)
    x = random_image(rng, shape)
    acc = Q.conv_accumulate_ref(x, params)
    got = Q.conv_accumulate(Tensor(x, device=device), params)
    assert tuple(got.shape) == acc.shape
    assert np.array_equal(got.numpy(), acc)
    assert np.array_equal(Q.conv2d(Tensor(x, device=device), params).numpy(), Q.conv2d_ref(x, params))
    assert np.array_equal(st.conv2d(Tensor(x, device=device), params).numpy(), Q.conv2d_ref(x, params))


@pytest.mark.parametrize("shape, c_out, groups, kernel, stride, padding", GROUP_CASES)
def test_grouped_convolution_agrees_with_tinygrads_own(
    shape, c_out, groups, kernel, stride, padding
):
    """tinygrad's conv2d with `groups` on int32 operands is a third
    implementation, compared here and not used."""
    rng = np.random.default_rng(7 + groups)
    params = grouped_conv(rng, c_out, shape[0], groups, kernel, 8, stride, padding)
    x = random_image(rng, shape)
    own = (
        Tensor(x.astype(np.int32))
        .unsqueeze(0)
        .conv2d(
            Tensor(params.weight.astype(np.int32)),
            Tensor(params.bias),
            groups=groups,
            stride=stride,
            padding=padding,
        )
        .numpy()[0]
    )
    assert np.array_equal(own, Q.conv_accumulate_ref(x, params))


# --------------------------------------------------------------------------
# The wiring and the description
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, c_out, groups, kernel, stride, padding", GROUP_CASES)
def test_the_wiring_does_not_depend_on_the_groups(shape, c_out, groups, kernel, stride, padding):
    rng = np.random.default_rng(1)
    params = grouped_conv(rng, c_out, shape[0], groups, kernel, 8, stride, padding)
    wiring = export_mod.conv_wiring(params, shape)["unfold_index"]
    assert np.array_equal(wiring, unfold_index_by_definition(shape, kernel, stride, padding))
    assert np.array_equal(wiring, export_mod.conv_wiring(without_groups(params), shape)["unfold_index"])


@pytest.mark.parametrize("shape, c_out, groups, kernel, stride, padding", GROUP_CASES)
def test_the_reevaluation_from_the_wiring_is_the_reference(
    shape, c_out, groups, kernel, stride, padding
):
    """`evaluate_ref` computes a grouped convolution's accumulators from the
    exported wiring and weights, a group at a time. It is what an exported
    model is checked against."""
    rng = np.random.default_rng(2 * groups + c_out)
    params = grouped_conv(rng, c_out, shape[0], groups, kernel, 8, stride, padding)
    op = export_mod.OpDescription(
        name="conv",
        input="x",
        output="y",
        layer=st.ConvLayer(conv=params, table=st.relu_table()),
        wiring={"unfold_index": unfold_index_by_definition(shape, kernel, stride, padding)},
    )
    description = export_mod.ModelDescription(ops=(op,), input_shape=shape)
    x = random_image(rng, shape)
    (values,) = export_mod.evaluate_ref(description, x)
    assert np.array_equal(values.acc, Q.conv_accumulate_ref(x, params).reshape(-1))
    assert np.array_equal(values.y, np.maximum(Q.conv2d_ref(x, params), 0).reshape(-1))


# --------------------------------------------------------------------------
# A model with grouped convolutions, end to end
# --------------------------------------------------------------------------

GROUPED_INPUT = (2, 8, 8)


def grouped_layers(seed=11):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 4, 2, shift=9),
        # Depthwise, then pointwise: a separable convolution.
        "depthwise": grouped_conv(rng, 4, 4, 4, (3, 3), 7, 2, 1),
        "pointwise": random_conv(rng, 6, 4, (1, 1), 6, 1, 0),
        # Two groups of three channels.
        "grouped": grouped_conv(rng, 6, 6, 2, (3, 3), 7, 1, 1),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 6), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            6,
        ),
    }


def make_grouped(layers):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)  # (4, 8, 8)
        h = st.activation(st.conv2d(h, layers["depthwise"]), relu)  # (4, 4, 4)
        h = st.activation(st.conv2d(h, layers["pointwise"]), relu)  # (6, 4, 4)
        h = st.conv2d(h, layers["grouped"])  # (6, 4, 4)
        h = st.avg_pool2d(h, 4)  # (6, 1, 1): a group for each channel
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Grouped:
    """A small network with a depthwise, a grouped and a pooling convolution,
    exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=11, device=None, layers=None):
        self.prover = prover
        self.layers = layers or grouped_layers(seed)
        self.model = make_grouped(self.layers)
        self.x = random_image(np.random.default_rng(seed + 1), GROUPED_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=GROUPED_INPUT, device=device)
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

    def claim_a_false_product(self, op, j):
        """Rewrites the witness so that accumulator ``j`` of convolution
        ``op`` is sixteen units of its output scale too large, with the
        rescale that follows from it, everything after it honest on the tensor that
        results, and the output that follows claimed. Returns whether the
        model's output changed."""
        arrays = load_npz(self.run_dir / "witness.npz")
        ops = self.description.ops
        name, out, shift = ops[op].name, ops[op].output, ops[op].params.shift
        arrays[f"{name}.acc"][j] += 16 << shift
        arrays[f"{name}.q"][j] += 16
        q = arrays[f"{name}.q"]
        pre, b_lo, b_hi, d = Q.saturate_hints_ref(q)
        arrays[f"{name}.pre"], arrays[f"{name}.b_lo"] = pre, b_lo
        arrays[f"{name}.b_hi"], arrays[f"{name}.d"] = b_hi, d
        arrays[out] = Q.activation_ref(pre, ops[op].table)
        tail = export_mod.ModelDescription(ops=ops[op + 1 :], input_shape=self.shapes[out])
        values = export_mod.evaluate_ref(tail, arrays[out].reshape(self.shapes[out]))
        for described, layer in zip(tail.ops, values):
            arrays[described.output] = layer.y
            arrays[f"{described.name}.pre"] = layer.pre
            for part in export_mod.HINT_PARTS_BY_KIND[described.kind]:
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
def grouped(prover, tmp_path):
    return Grouped(prover, tmp_path)


def test_a_model_with_grouped_convolutions_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    g = Grouped(prover, tmp_path, device=device)
    assert g.outcome() == "accepted"
    assert st.verify(g.commitment, public_input=g.x, public_output=g.y.numpy(), proof=g.proof)
    wrong = g.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(g.commitment, public_input=g.x, public_output=wrong, proof=g.proof)


def test_the_proved_tensors_are_the_grouped_convolutions(grouped):
    g = grouped
    assert g.outcome() == "accepted"
    arrays = load_npz(g.run_dir / "witness.npz")

    def tensor(k):
        return arrays[f"t{k}"].reshape(g.shapes[f"t{k}"])

    assert [g.shapes[f"t{k}"] for k in range(7)] == [
        (2, 8, 8),
        (4, 8, 8),
        (4, 4, 4),
        (6, 4, 4),
        (6, 4, 4),
        (6, 1, 1),
        (5,),
    ]
    relu = lambda v: np.maximum(v, 0)  # noqa: E731
    depthwise, grouped_params = g.layers["depthwise"], g.layers["grouped"]
    # Against the reference, and against the convolution without groups that
    # has zeros outside the groups: a third statement of the same thing.
    assert np.array_equal(tensor(2), relu(Q.conv2d_ref(tensor(1), depthwise)))
    assert np.array_equal(tensor(2), relu(Q.conv2d_ref(tensor(1), without_groups(depthwise))))
    assert np.array_equal(tensor(4), Q.conv2d_ref(tensor(3), grouped_params))
    assert np.array_equal(tensor(4), Q.conv2d_ref(tensor(3), without_groups(grouped_params)))
    assert np.array_equal(tensor(5), Q.avg_pool2d_ref(tensor(4), 4))
    # Worth proving: the groups differ from one another and the output
    # depends on them.
    assert len(set(tensor(4).reshape(-1).tolist())) > 10
    assert not np.array_equal(tensor(4)[:3], tensor(4)[3:])
    assert len(set(g.y.numpy().tolist())) > 2


def test_what_setup_writes_for_grouped_convolutions(grouped):
    g = grouped
    commitment = json.loads(g.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m24"
    assert [info["kind"] for info in commitment["info"]] == ["conv2d"] * 5 + ["linear"]
    checks = {
        tuple(table["ops"]): (table["c_out"], table["positions"])
        for table in commitment["tables"]
        if table["kind"] == "matmul_check"
    }
    of_op = {op: shape for ops, shape in checks.items() for op in ops}
    # A table's `c_out` counts the outputs of one group: 1 for the depthwise
    # convolution and the pooling, 3 for the two groups of three.
    assert of_op[1] == (1, 16)
    assert of_op[3] == (3, 16)
    assert of_op[4] == (1, 1)
    assert of_op[0] == (4, 64) and of_op[2] == (6, 16)
    model = json.loads((g.model_dir / "model.json").read_text())
    assert model["arithmetizer"] == "stark-tinygrad-air/m24"
    assert [op.get("groups") for op in model["operations"]] == [1, 4, 1, 2, 6, None]
    weights = load_npz(g.model_dir / "weights.npz")
    assert weights["op1.weight"].shape == (4, 1, 3, 3)
    assert weights["op3.weight"].shape == (6, 3, 3, 3)
    # The pooling holds a weight for each element of each channel's window,
    # and no zeros.
    assert weights["op4.weight"].shape == (6, 1, 4, 4)
    assert (weights["op4.weight"] == 1).all()
    # The wiring is the whole input's, as without groups.
    wiring = load_npz(g.model_dir / "wiring.npz")
    assert np.array_equal(
        wiring["op3.unfold_index"], unfold_index_by_definition((6, 4, 4), (3, 3), (1, 1), (1, 1))
    )


def test_a_grouped_description_round_trips_through_its_files(grouped, tmp_path):
    g = grouped
    read = export_mod.ModelDescription.read(g.model_dir)
    for got, want in zip(read.ops, g.description.ops):
        assert got.kind == want.kind
        if got.kind == "conv2d":
            assert got.params.groups == want.params.groups
            assert got.params.weight.shape == want.params.weight.shape
            assert np.array_equal(got.params.weight, want.params.weight)
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (g.model_dir / name).read_bytes(), name
    values = export_mod.evaluate_ref(read, g.x)
    for layer, ran in zip(values, g.witness.layers):
        assert np.array_equal(layer.y, ran.y) and np.array_equal(layer.acc, ran.acc)


@pytest.mark.parametrize(
    "key", ["t2", "t4", "t5", "op1.acc", "op1.q", "op3.acc", "op3.pre", "op4.acc", "op4.r"]
)
def test_an_altered_value_of_a_grouped_convolution_is_not_accepted(grouped, key):
    def edit(array):
        array[-2] += 1 if array[-2] < 100 else -1

    rewrite_npz(grouped.run_dir / "witness.npz", key, edit)
    assert grouped.outcome() != "accepted"


@pytest.mark.parametrize("op", [1, 3, 4])
def test_a_false_product_in_any_group_is_not_accepted(grouped, op):
    """The claim a dishonest prover would make: one accumulator that is not
    the sum of its products, the rescale that follows from it, every later
    layer computed honestly, and the output that results. In the first
    group, in the last, and in one between."""
    g = grouped
    honest = load_npz(g.run_dir / "witness.npz")
    io = load_npz(g.io)
    description = g.description.ops[op]
    groups, n = description.params.groups, honest[f"op{op}.acc"].size
    per_group = n // groups
    reached = 0
    for group in sorted({0, groups // 2, groups - 1}):
        for j in range(group * per_group, (group + 1) * per_group):
            # Far from saturating, and positive where a ReLU follows, so
            # that the larger quotient reaches the tensor.
            q = honest[f"op{op}.q"][j]
            if not -100 < q < 100 or (op == 1 and q <= 0):
                continue
            changed = g.claim_a_false_product(op, j)
            assert g.outcome() != "accepted", (group, j)
            reached += changed
            np.savez(g.run_dir / "witness.npz", **honest)
            np.savez(g.io, **io)
            break
        else:
            raise AssertionError(f"group {group} has no output in range")
    # Some of the false products reached the model's output.
    assert reached >= 1
    assert g.outcome() == "accepted"


def test_the_weights_of_one_group_are_not_anothers(prover, tmp_path, grouped):
    """The same model with the two groups' weights exchanged is another
    commitment, and neither accepts the other's proof."""
    g = grouped
    assert g.outcome() == "accepted"
    layers = dict(g.layers)
    params = layers["grouped"]
    exchanged = np.concatenate([params.weight[3:], params.weight[:3]])
    assert not np.array_equal(exchanged, params.weight)
    layers["grouped"] = st.ConvParams(
        exchanged, params.bias, params.shift, params.stride, params.padding, groups=2
    )
    other = Grouped(prover, tmp_path / "other", layers=layers)
    assert other.outcome() == "accepted"
    roots = [
        json.loads(c.read_text())["preprocessed_root"] for c in (g.commitment, other.commitment)
    ]
    assert roots[0] != roots[1]
    for commitment, run in ((g.commitment, other), (other.commitment, g)):
        assert prover.verify(commitment, run.io, run.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_groups_that_are_not_the_weights(grouped):
    g = grouped

    def attempt(name, change):
        target = g.model_dir.parent / name
        shutil.copytree(g.model_dir, target)
        (target / "commitment.json").unlink()
        path = target / "model.json"
        description = json.loads(path.read_text())
        change(description["operations"])
        path.write_text(json.dumps(description))
        result = g.prover.setup(target)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name
        return result.stderr

    mismatch = "does not match the input's channels, the declared groups"
    # Op 3 has two groups of three channels: weight (6, 3, 3, 3).
    assert mismatch in attempt("one group", lambda ops: ops[3].__setitem__("groups", 1))
    assert mismatch in attempt("three groups", lambda ops: ops[3].__setitem__("groups", 3))
    assert mismatch in attempt("six groups", lambda ops: ops[3].__setitem__("groups", 6))
    attempt("no groups", lambda ops: ops[3].__setitem__("groups", 0))
    attempt("groups left out", lambda ops: ops[3].pop("groups"))
    attempt("groups of a dense layer", lambda ops: ops[5].__setitem__("groups", 1))
    # Four output channels cannot be in three groups, whatever the weight.
    def three_groups_of_four_outputs(target_ops):
        target_ops[1]["groups"] = 3

    attempt("groups that do not divide", three_groups_of_four_outputs)


def test_run_refuses_other_groups_than_the_exported_ones():
    layers = grouped_layers()
    description = st.export(make_grouped(layers), GROUPED_INPUT)
    x = Tensor(random_image(np.random.default_rng(1), GROUPED_INPUT))
    st.run(make_grouped(layers), x, description)
    # The grouped convolution replaced by the one without groups that
    # computes the same: the same tensors, and another layer.
    other = dict(layers)
    other["grouped"] = without_groups(layers["grouped"])
    y, _ = st.run(make_grouped(other), x, st.export(make_grouped(other), GROUPED_INPUT))
    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(make_grouped(other), x, description)
    # They are two commitments to the same function.
    assert np.array_equal(y.numpy(), st.run(make_grouped(layers), x, description)[0].numpy())
