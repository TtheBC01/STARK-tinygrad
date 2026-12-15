"""Milestone 6: convolution, the elementwise add, and models that are a graph
of layers. The exit test is a small CNN with a residual connection, proved
end to end with no hand-written files.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

export_mod = importlib.import_module("stark_tinygrad.export")

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_npz(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def rewrite_npz(path, key, edit):
    arrays = load_npz(path)
    edit(arrays[key])
    np.savez(path, **arrays)


def random_conv(rng, c_out, c_in, kernel=(3, 3), shift=9, stride=1, padding=1):
    weight = rng.integers(-128, 128, size=(c_out, c_in, *kernel), dtype=np.int64).astype(np.int8)
    bias = rng.integers(-1000, 1001, size=c_out, dtype=np.int64).astype(np.int32)
    return st.ConvParams(weight=weight, bias=bias, shift=shift, stride=stride, padding=padding)


def random_image(rng, shape):
    x = rng.integers(-128, 128, size=shape, dtype=np.int64)
    x[rng.random(shape) < 0.1] = -128
    x[rng.random(shape) < 0.1] = 127
    return x.astype(np.int8)


def unfold_index_by_definition(shape, kernel, stride, padding):
    """The wiring of a convolution, written out from its definition with
    plain loops. Independent of tinygrad and of the exporter."""
    c_in, h, w = shape
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
    index = []
    for c in range(c_in):
        for ky in range(kh):
            for kx in range(kw):
                for oy in range(oh):
                    for ox in range(ow):
                        y, x = oy * sh + ky - ph, ox * sw + kx - pw
                        inside = 0 <= y < h and 0 <= x < w
                        index.append(c * h * w + y * w + x if inside else -1)
    return np.array(index, dtype=np.int64)


CONV_CASES = [
    # (input shape, c_out, kernel, stride, padding)
    ((1, 5, 5), 2, (3, 3), (1, 1), (1, 1)),
    ((3, 7, 6), 4, (3, 2), (2, 1), (0, 1)),
    ((2, 8, 8), 3, (3, 3), (2, 2), (1, 1)),
    ((2, 4, 4), 1, (1, 1), (1, 1), (0, 0)),
    ((1, 3, 3), 2, (3, 3), (1, 1), (2, 2)),
    ((2, 6, 5), 3, (2, 3), (3, 2), (1, 0)),
]

# --------------------------------------------------------------------------
# The quantization spec: convolution and add
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, c_out, kernel, stride, padding", CONV_CASES)
def test_convolution_matches_the_reference(device, shape, c_out, kernel, stride, padding):
    rng = np.random.default_rng(sum(shape) * 100 + c_out)
    params = random_conv(rng, c_out, shape[0], kernel, 8, stride, padding)
    x = random_image(rng, shape)
    acc = Q.conv_accumulate_ref(x, params)
    assert acc.dtype == np.int64 and acc.shape == params.output_shape(shape)
    got = Q.conv_accumulate(Tensor(x, device=device), params)
    assert np.array_equal(got.numpy(), acc)
    assert np.array_equal(Q.conv2d(Tensor(x, device=device), params).numpy(), Q.conv2d_ref(x, params))
    # The accumulators stay inside the bound the parameters were accepted for.
    assert np.abs(acc).max() <= params.bound.abs_acc


@pytest.mark.parametrize("shape, c_out, kernel, stride, padding", CONV_CASES)
def test_convolution_agrees_with_tinygrads_own(shape, c_out, kernel, stride, padding):
    """tinygrad's conv2d on int32 operands is a third implementation. It is
    not used, because it would have to be trusted not to change; it is
    compared here."""
    rng = np.random.default_rng(7)
    params = random_conv(rng, c_out, shape[0], kernel, 8, stride, padding)
    x = random_image(rng, shape)
    own = (
        Tensor(x.astype(np.int32))
        .unsqueeze(0)
        .conv2d(
            Tensor(params.weight.astype(np.int32)),
            Tensor(params.bias),
            stride=stride,
            padding=padding,
        )
        .numpy()[0]
    )
    assert np.array_equal(own, Q.conv_accumulate_ref(x, params))


def test_convolution_reaches_its_bound():
    """Every weight -128 and every input -128, away from the border: the
    accumulator is the bound less the rounding of 128 against 127."""
    weight = np.full((1, 2, 3, 3), -128, dtype=np.int8)
    params = st.ConvParams(weight, np.array([1000], dtype=np.int32), 10, 1, 1)
    x = np.full((2, 5, 5), -128, dtype=np.int8)
    acc = Q.conv_accumulate_ref(x, params)
    assert acc[0, 2, 2] == 18 * 128 * 128 + 1000 == params.bound.abs_acc
    # At a corner padding removes terms, and the bound still holds.
    assert acc[0, 0, 0] == 8 * 128 * 128 + 1000 < params.bound.abs_acc


def test_convolution_parameters_are_checked():
    weight = np.zeros((2, 1, 3, 3), dtype=np.int8)
    bias = np.zeros(2, dtype=np.int32)
    st.ConvParams(weight, bias, 5)
    for bad in (
        dict(weight=weight.astype(np.int16)),
        dict(weight=weight[0]),
        dict(bias=bias.astype(np.int64)),
        dict(bias=np.zeros(3, dtype=np.int32)),
        dict(shift=0),
        dict(stride=0),
        dict(stride=(1, 2, 3)),
        dict(padding=-1),
        # 128 * 9 * 127 weights' worth of accumulator does not fit a shift of 1.
        dict(weight=np.full((2, 4096, 3, 3), 127, dtype=np.int8)),
    ):
        arguments = dict(weight=weight, bias=bias, shift=5) | bad
        with pytest.raises(st.QuantError):
            st.ConvParams(**arguments)
    params = st.ConvParams(weight, bias, 5, stride=2, padding=(1, 0))
    assert params.stride == (2, 2) and params.padding == (1, 0)
    assert params.output_shape((1, 5, 7)) == (2, 3, 3)
    for shape in ((2, 5, 5), (5, 5), (1, 5, 2)):
        with pytest.raises(st.QuantError):
            params.output_shape(shape)
    with pytest.raises(st.QuantError):
        Q.conv2d(Tensor(np.zeros((1, 5, 5), dtype=np.int32)), params)


def test_add_saturates_both_ways(device):
    a = np.array([100, -100, 5, 127, -128, 0, 63], dtype=np.int8)
    b = np.array([100, -100, -7, 127, -128, 0, 63], dtype=np.int8)
    want = np.array([127, -128, -2, 127, -128, 0, 126], dtype=np.int8)
    assert np.array_equal(Q.add_ref(a, b), want)
    assert np.array_equal(Q.add(Tensor(a, device=device), Tensor(b, device=device)).numpy(), want)
    total = Q.add_sum(Tensor(a, device=device), Tensor(b, device=device))
    assert np.array_equal(total.numpy(), a.astype(np.int32) + b)


# --------------------------------------------------------------------------
# Wiring from index tensors
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, c_out, kernel, stride, padding", CONV_CASES)
def test_convolution_wiring_from_index_tensors_is_the_definition(
    device, shape, c_out, kernel, stride, padding
):
    """The exporter's wiring comes from pushing element indices through
    tinygrad's pad and its private pooling helper. This pins that helper's
    behaviour at the pinned release: the result must be the convolution's
    wiring written out from the definition."""
    if device in SLOW_DEVICES and np.prod(shape) > 60:
        pytest.skip("too slow on the emulator")
    rng = np.random.default_rng(1)
    params = random_conv(rng, c_out, shape[0], kernel, 8, stride, padding)
    wiring = export_mod.conv_wiring(params, shape, device)
    assert set(wiring) == {"unfold_index"}
    index = wiring["unfold_index"]
    assert index.dtype == np.int64 and index.ndim == 1
    assert np.array_equal(index, unfold_index_by_definition(shape, kernel, stride, padding))
    if padding == (0, 0):
        assert (index >= 0).all()


def test_convolution_wiring_refuses_an_unfold_of_the_wrong_shape(monkeypatch):
    rng = np.random.default_rng(1)
    params = random_conv(rng, 2, 1)
    monkeypatch.setattr(Q, "conv_unfold", lambda t, *args: t.reshape(-1, 1))
    with pytest.raises(st.QuantError, match="unfold gave shape"):
        export_mod.conv_wiring(params, (1, 5, 5))


# --------------------------------------------------------------------------
# A small CNN with a residual connection
# --------------------------------------------------------------------------


def cnn_layers(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 3, 1, shift=8),
        "block": random_conv(rng, 3, 3, shift=10),
        "down": random_conv(rng, 4, 3, shift=10, stride=2),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 4 * 4 * 4), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            10,
        ),
    }


def make_cnn(layers, block_table=None):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        r = st.conv2d(h, layers["block"])
        if block_table is not None:
            r = st.activation(r, block_table)
        h = st.activation(st.add(r, h), relu)
        h = st.activation(st.conv2d(h, layers["down"]), relu)
        return st.linear(st.flatten(h), layers["fc"])

    return model


CNN_INPUT = (1, 8, 8)
#: The kind of each operation of the CNN, in order.
CNN_KINDS = ["conv2d", "conv2d", "add", "conv2d", "linear"]


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


class Cnn:
    """The small CNN, exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=4, device=None, matmul="check"):
        self.prover = prover
        self.layers = cnn_layers(seed)
        self.model = make_cnn(self.layers)
        self.x = random_image(np.random.default_rng(seed + 1), CNN_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=CNN_INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, matmul=matmul, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"

    def outcome(self):
        """'accepted', 'refused by prover' or 'rejected by verifier'."""
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def cnn(prover, tmp_path, matmul):
    return Cnn(prover, tmp_path, matmul=matmul)


def load_example():
    spec = importlib.util.spec_from_file_location(
        "residual_cnn", REPO_ROOT / "examples" / "residual_cnn.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_residual_cnn_is_proved_from_a_script(prover_binary, tmp_path, monkeypatch, matmul):
    """The milestone 6 exit test. The example script builds a CNN with a
    residual connection, and everything the prover reads is produced by the
    package."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    example = load_example()
    result = example.main(tmp_path, matmul=matmul)
    assert result["accepted"] is True
    assert result["multiplies"] == 8 * 9 * 256 + 8 * 72 * 256 + 16 * 72 * 64 + 10 * 1024
    description, witness = result["description"], result["witness"]
    assert [op.kind for op in description.ops] == CNN_KINDS
    assert description.shapes == {
        "t0": (1, 16, 16),
        "t1": (8, 16, 16),
        "t2": (8, 16, 16),
        "t3": (8, 16, 16),
        "t4": (16, 8, 8),
        "t5": (10,),
    }
    # The residual: the add reads the second convolution's output and the
    # first one's, which the second convolution also reads.
    assert description.ops[2].inputs == ("t2", "t1")
    assert description.ops[1].inputs == ("t1",)

    # The numpy re-evaluation of the exported description matches tinygrad.
    # It is evaluated from the files the prover read, not from memory.
    on_disk = st.ModelDescription.read(result["model_dir"])
    recomputed = st.evaluate_ref(on_disk, result["input"])
    assert len(recomputed) == len(witness.layers) == 5
    for k, (want, got) in enumerate(zip(recomputed, witness.layers)):
        parts = ("pre", "y") + export_mod.HINT_PARTS_BY_KIND[description.ops[k].kind]
        for part in parts:
            assert np.array_equal(getattr(want, part), getattr(got, part)), (k, part)
    assert np.array_equal(recomputed[-1].y, result["output"])

    # The run is worth proving: the add saturates and passes values through,
    # and ReLU zeroes some of them.
    add = witness.layers[2]
    assert add.b_hi.any() and (add.b_hi + add.b_lo == 0).any()
    assert (add.y == 0).any() and (add.y > 0).any()
    assert len(set(result["output"].tolist())) > 5

    commitment = json.loads(result["commitment"].read_text())
    tables = commitment["tables"]

    def of_kind(kind):
        return [t for t in tables if t["kind"] == kind]

    # Tables come kind by kind, and operations with the same table
    # parameters share one: the first two convolutions have one shape.
    order = ["input", "mac", "matmul_check", "rescale", "add", "activation", "range"]
    kinds = [t["kind"] for t in tables]
    assert kinds == sorted(kinds, key=order.index)
    checked = [[0, 1], [3]] + ([[4]] if matmul == "check" else [])
    assert [t["ops"] for t in of_kind("matmul_check")] == checked
    assert [t["op"] for t in of_kind("mac")] == ([4] if matmul == "rows" else [])
    assert sorted(op for t in of_kind("rescale") for op in t["ops"]) == [0, 1, 3, 4]
    assert [t["ops"] for t in of_kind("add")] == [[2]]
    # ReLU and the identity: two activation tables for five operations.
    assert [t["id"] for t in of_kind("activation")] == [0, 1]
    assert len(tables) < 2 + 3 * 4 + 2
    # Which tensors the add reads is not in the table list. It is in the
    # description, and in the commitment under the root.
    assert "a" not in of_kind("add")[0] and "input" not in of_kind("matmul_check")[0]
    assert description.ops[2].inputs == ("t2", "t1")
    assert [info["kind"] for info in commitment["info"]] == CNN_KINDS
    assert commitment["public_input"] == {"name": "t0", "len": 256}
    assert commitment["public_output"] == {"name": "t5", "len": 10}

    # A false output is not accepted.
    wrong = result["output"].copy()
    wrong[3] += 1 if wrong[3] < 100 else -1
    assert not st.verify(
        result["commitment"],
        public_input=result["input"],
        public_output=wrong,
        proof=result["proof"],
    )


def test_export_describes_the_graph():
    layers = cnn_layers()
    description = st.export(make_cnn(layers, block_table=Q.identity_table()), CNN_INPUT)
    assert [op.kind for op in description.ops] == CNN_KINDS
    assert [op.inputs for op in description.ops] == [
        ("t0",),
        ("t1",),
        ("t2", "t1"),
        ("t3",),
        ("t4",),
    ]
    assert description.shapes == {
        "t0": (1, 8, 8),
        "t1": (3, 8, 8),
        "t2": (3, 8, 8),
        "t3": (3, 8, 8),
        "t4": (4, 4, 4),
        "t5": (5,),
    }
    assert (description.n_in, description.n_out) == (64, 5)
    assert description.ops[0].params is layers["stem"]
    assert description.ops[2].params is None and description.ops[2].wiring == {}
    # A layer with no activation has the identity table; one given the
    # identity table explicitly is the same layer.
    plain = st.export(make_cnn(layers), CNN_INPUT)
    assert np.array_equal(plain.ops[1].table, description.ops[1].table)
    # The convolution's wiring has an entry per window element and position.
    assert description.ops[1].wiring["unfold_index"].shape == (27 * 64,)
    assert (description.ops[1].wiring["unfold_index"] == -1).any()


def test_cnn_description_round_trips_through_its_files(tmp_path):
    description = st.export(make_cnn(cnn_layers()), CNN_INPUT)
    description.write(tmp_path)
    read = st.ModelDescription.read(tmp_path)
    assert read.shapes == description.shapes and read.input_shape == CNN_INPUT
    for a, b in zip(description.ops, read.ops):
        assert (a.name, a.kind, a.inputs, a.output) == (b.name, b.kind, b.inputs, b.output)
        assert np.array_equal(a.table, b.table)
        assert a.wiring.keys() == b.wiring.keys()
        for part in a.wiring:
            assert np.array_equal(a.wiring[part], b.wiring[part])
        if a.params is not None:
            assert np.array_equal(a.params.weight, b.params.weight)
            assert np.array_equal(a.params.bias, b.params.bias)
            assert a.params.shift == b.params.shift
        if a.kind == "conv2d":
            assert (a.params.stride, a.params.padding) == (b.params.stride, b.params.padding)
            assert a.params.groups == b.params.groups == 1
    written = json.loads((tmp_path / "model.json").read_text())
    assert written["operations"][0] == {
        "name": "op0",
        "type": "conv2d",
        "input": "t0",
        "output": "t1",
        "shift": 8,
        "table": [int(v) for v in st.relu_table()],
        "kernel": [3, 3],
        "stride": [1, 1],
        "padding": [1, 1],
        "groups": 1,
    }
    assert written["operations"][2] == {
        "name": "op2",
        "type": "add",
        "inputs": ["t2", "t1"],
        "output": "t3",
        "input_shifts": [0, 0],
        "shift": 0,
        "table": [int(v) for v in st.relu_table()],
    }
    assert written["tensors"][1] == {"name": "t1", "shape": [3, 8, 8], "scale": 0}
    # Every array in the archives is as documented: a dense layer's weight
    # has two dimensions, a convolution's four, everything else one.
    weights, wiring = load_npz(tmp_path / "weights.npz"), load_npz(tmp_path / "wiring.npz")
    assert weights["op0.weight"].shape == (3, 1, 3, 3) and weights["op4.weight"].shape == (5, 64)
    assert sorted(wiring) == sorted(
        ["op0.unfold_index", "op1.unfold_index", "op3.unfold_index"]
        + [f"op4.{part}" for part in ("weight_index", "input_index", "reset")]
    )
    assert all(array.ndim == 1 for array in wiring.values())


def test_export_refuses_graphs_it_cannot_account_for():
    layers = cnn_layers()
    relu = st.relu_table()
    stem, block = layers["stem"], layers["block"]

    def adds_a_foreign_tensor(x):
        h = st.conv2d(x, stem)
        return st.add(h, h + 0)

    def activation_after_a_read(x):
        h = st.conv2d(x, stem)
        r = st.conv2d(h, block)
        # h has been read by the second convolution: it cannot change now.
        return st.add(r, st.activation(h, relu))

    def reads_the_value_before_its_activation(x):
        pre = st.conv2d(x, stem)
        h = st.activation(pre, relu)
        return st.add(st.conv2d(h, block), pre)

    def add_of_different_shapes(x):
        return st.add(st.conv2d(x, stem), st.conv2d(x, layers["stem_down"]))

    def linear_without_flatten(x):
        # 4 channels of 4 by 4: the 64 elements the dense layer wants, in
        # three dimensions.
        return st.linear(st.conv2d(x, layers["to_fc"]), layers["fc"])

    def convolution_of_a_flattened_tensor(x):
        return st.conv2d(st.flatten(st.conv2d(x, stem)), block)

    def wrong_channel_count(x):
        return st.conv2d(x, block)

    def leaves_a_layer_unused(x):
        st.conv2d(x, stem)
        return st.conv2d(x, stem)

    def adds_a_tensor_to_itself_flattened(x):
        # The same 192 elements under two shapes. An add's tensors must have
        # one shape, as the layers that produced them gave it.
        h = st.conv2d(x, stem)
        return st.add(st.flatten(h), h)

    layers["stem_down"] = random_conv(np.random.default_rng(9), 3, 1, stride=2)
    layers["to_fc"] = random_conv(np.random.default_rng(10), 4, 1, stride=2)
    assert layers["to_fc"].output_shape(CNN_INPUT) == (4, 4, 4)
    for model in (
        adds_a_foreign_tensor,
        activation_after_a_read,
        reads_the_value_before_its_activation,
        add_of_different_shapes,
        adds_a_tensor_to_itself_flattened,
        linear_without_flatten,
        convolution_of_a_flattened_tensor,
        wrong_channel_count,
        leaves_a_layer_unused,
    ):
        with pytest.raises(st.QuantError):
            st.export(model, input_shape=CNN_INPUT)
    # Each of these is refused where it happens, with a message that says
    # what is wrong, and not only by a later check that happens to catch it.
    for model, message in (
        (adds_a_foreign_tensor, "must read the model's input or a tensor produced"),
        (activation_after_a_read, "before anything else reads that output"),
        (reads_the_value_before_its_activation, "must read the model's input or a tensor produced"),
        (linear_without_flatten, "flatten it first"),
        (leaves_a_layer_unused, "nothing reads"),
    ):
        with pytest.raises(st.QuantError, match=message):
            st.export(model, input_shape=CNN_INPUT)
    for bad_shape in ((8, 8), (1, 8, 8, 1), (1, 0, 8)):
        with pytest.raises(st.QuantError):
            st.export(make_cnn(layers), input_shape=bad_shape)
    # Nothing is left recording after a refusal, and what is allowed still is:
    # a tensor read twice, a flatten, an add of a tensor to itself.
    st.export(make_cnn(layers), input_shape=CNN_INPUT)

    def doubles(x):
        h = st.conv2d(x, stem)
        return st.flatten(st.add(h, h))

    assert [op.inputs for op in st.export(doubles, CNN_INPUT).ops] == [("t0",), ("t1", "t1")]


def test_layer_functions_just_compute_when_nothing_is_recording(device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    layers = cnn_layers(2)
    x = random_image(np.random.default_rng(3), CNN_INPUT)
    y = make_cnn(layers)(Tensor(x, device=device)).numpy()
    description = st.export(make_cnn(layers), CNN_INPUT)
    assert np.array_equal(y, st.evaluate_ref(description, x)[-1].y)


def test_run_keeps_every_intermediate_and_matches_the_reevaluation(device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    layers = cnn_layers(6)
    model = make_cnn(layers)
    description = st.export(model, CNN_INPUT, device=device)
    x = random_image(np.random.default_rng(8), CNN_INPUT)
    y, witness = st.run(model, Tensor(x, device=device), description)
    assert tuple(y.shape) == (5,)
    want = st.evaluate_ref(description, x)
    for k, (op, got) in enumerate(zip(description.ops, witness.layers)):
        parts = ("pre", "y") + export_mod.HINT_PARTS_BY_KIND[op.kind]
        for part in parts:
            value = getattr(got, part)
            assert value.ndim == 1, (k, part)
            assert np.array_equal(value, getattr(want[k], part)), (k, part)
    # An add's addends are the tensors it read.
    assert np.array_equal(witness.layers[2].a, witness.layers[1].y)
    assert np.array_equal(witness.layers[2].b, witness.layers[0].y)


def test_run_refuses_a_graph_other_than_the_one_exported():
    layers = cnn_layers()
    description = st.export(make_cnn(layers), CNN_INPUT)
    x = Tensor(random_image(np.random.default_rng(1), CNN_INPUT))
    st.run(make_cnn(layers), x, description)  # the control
    relu = st.relu_table()

    def add_the_other_way_round(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        r = st.conv2d(h, layers["block"])
        h = st.activation(st.add(h, r), relu)
        h = st.activation(st.conv2d(h, layers["down"]), relu)
        return st.linear(st.flatten(h), layers["fc"])

    other_stride = dict(layers)
    block = layers["block"]
    other_stride["block"] = st.ConvParams(block.weight, block.bias, block.shift, 1, (1, 1))
    other_weights = dict(layers, block=random_conv(np.random.default_rng(99), 3, 3, shift=10))
    # Stride 3 with padding 2 gives the same 4 by 4 output as stride 2 with
    # padding 1, from the same weights. It is another convolution.
    down = layers["down"]
    assert (down.stride, down.padding) == ((2, 2), (1, 1))
    restrided = st.ConvParams(down.weight, down.bias, down.shift, 3, 2)
    assert restrided.output_shape((3, 8, 8)) == down.output_shape((3, 8, 8))
    for model in (
        add_the_other_way_round,
        make_cnn(other_weights),
        make_cnn(layers, block_table=relu),
        make_cnn(dict(layers, down=restrided)),
    ):
        with pytest.raises(st.QuantError, match="ran differently from the exported"):
            st.run(model, x, description)
    # The same parameters under another object are the same layer.
    st.run(make_cnn(other_stride), x, description)
    with pytest.raises(st.QuantError):
        st.run(make_cnn(layers), Tensor(np.zeros((1, 8, 9), dtype=np.int8)), description)


# --------------------------------------------------------------------------
# Proofs
# --------------------------------------------------------------------------


def test_cnn_proves_and_verifies(prover, tmp_path, device, matmul):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    c = Cnn(prover, tmp_path, device=device, matmul=matmul)
    assert c.outcome() == "accepted"


def test_verification_of_a_cnn_takes_tensors_in_their_own_shape(cnn):
    proof = st.prove(cnn.description, cnn.witness, cnn.model_dir, cnn.run_dir, prover=cnn.prover)
    y = cnn.y.numpy()
    verify = lambda x, out: st.verify(  # noqa: E731
        cnn.commitment, public_input=x, public_output=out, proof=proof, prover=cnn.prover
    )
    assert cnn.x.shape == (1, 8, 8) and verify(cnn.x, y)
    assert verify(cnn.x.reshape(-1), y)
    wrong_y = y.copy()
    wrong_y[0] += 1 if wrong_y[0] < 100 else -1
    assert not verify(cnn.x, wrong_y)
    wrong_x = cnn.x.copy()
    wrong_x[0, 3, 4] += 1 if wrong_x[0, 3, 4] < 100 else -1
    assert not verify(wrong_x, y)
    # The image transposed is another input.
    assert not verify(cnn.x.transpose(0, 2, 1), y)
    assert not verify(cnn.x.astype(np.int16), y)


CNN_PARTS = [
    (k, part)
    for k, kind in enumerate(CNN_KINDS)
    for part in ("y", "pre") + export_mod.HINT_PARTS_BY_KIND[kind]
]


@pytest.mark.parametrize("op, part", CNN_PARTS)
def test_any_altered_value_in_any_operation_is_not_accepted(cnn, op, part):
    key = f"t{op + 1}" if part == "y" else f"op{op}.{part}"

    def edit(array):
        if part in ("b_lo", "b_hi"):
            array[1] = 1 - array[1]
        else:
            array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(cnn.run_dir / "witness.npz", key, edit)
    assert cnn.outcome() != "accepted"


def test_unaltered_cnn_witness_is_accepted(cnn):
    assert cnn.outcome() == "accepted"
    # An add supplies no accumulator: its sum follows from its inputs.
    keys = set(load_npz(cnn.run_dir / "witness.npz"))
    assert {"op2.pre", "op2.b_lo", "op2.b_hi", "op2.d"} <= keys
    assert not {"op2.acc", "op2.q", "op2.r"} & keys


def test_false_sum_with_everything_after_it_consistent_is_not_accepted(prover, tmp_path, matmul):
    """An add whose output is not the sum of what it read. The saturated
    value, the output tensor and everything computed from it are those of
    the false sum, so nothing after the add is out of place."""
    c = Cnn(prover, tmp_path, matmul=matmul)
    add = c.witness.layers[2]
    j = next(i for i in range(add.q.size) if 2 <= add.q[i] < 100)
    assert add.y[j] == add.pre[j] == add.q[j]
    add.pre[j] += 1
    add.y[j] += 1
    # Recompute the rest of the model from the altered tensor.
    values = {"t3": add.y}
    for k in (3, 4):
        op = c.description.ops[k]
        tail = st.ModelDescription(ops=(op,), input_shape=c.description.shapes[op.input])
        c.witness.layers[k] = st.evaluate_ref(tail, values[op.input])[0]
        values[op.output] = c.witness.layers[k].y
    shutil.rmtree(c.run_dir)
    c.witness.write(c.run_dir, c.description)
    assert c.outcome() == "refused by prover"


def test_proof_for_an_altered_cnn_fails_against_the_original_commitment(cnn):
    original = cnn.commitment.read_bytes()

    def alter_weight(array):
        array[0, 0, 1, 1] += 1 if array[0, 0, 1, 1] < 100 else -1

    rewrite_npz(cnn.model_dir / "weights.npz", "op1.weight", alter_weight)
    altered = st.ModelDescription.read(cnn.model_dir)
    values = st.evaluate_ref(altered, cnn.x)
    shutil.rmtree(cnn.run_dir)
    st.Witness(x=cnn.x, layers=values).write(cnn.run_dir, altered)

    refused = cnn.prover.prove(cnn.model_dir, cnn.run_dir)
    assert refused.returncode == 1 and "do not match commitment.json" in refused.stderr
    forced = cnn.prover.prove(cnn.model_dir, cnn.run_dir, allow_commitment_mismatch=True)
    assert forced.returncode == 0, forced.stderr
    assert cnn.commitment.read_bytes() == original
    result = cnn.prover.verify(cnn.commitment, cnn.io, cnn.proof)
    assert result.returncode == NOT_ACCEPTED and result.stdout.startswith("REJECTED")


def test_setup_refuses_a_convolution_whose_wiring_is_not_its_own(cnn):
    """The description says conv2d and gives a kernel, stride and padding.
    Setup recomputes the wiring those imply and requires the exported array
    to be exactly that; otherwise the commitment would not mean what the
    description says."""

    def attempt(name, change):
        target = cnn.model_dir.parent / name
        shutil.copytree(cnn.model_dir, target)
        (target / "commitment.json").unlink()
        change(target)
        result = cnn.prover.setup(target)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name
        return result.stderr

    def edit_json(change):
        def apply(target):
            path = target / "model.json"
            description = json.loads(path.read_text())
            change(description)
            path.write_text(json.dumps(description))

        return apply

    def edit_wiring(key, change):
        return lambda target: rewrite_npz(target / "wiring.npz", key, change)

    ops = lambda j: j["operations"]  # noqa: E731
    not_its_own = "not the wiring of the declared convolution"
    # Two real elements exchanged: still every index in range.
    exchanged = attempt("exchanged", edit_wiring("op1.unfold_index", lambda a: a.__setitem__(
        slice(40, 42), a[40:42][::-1].copy())))
    assert not_its_own in exchanged
    assert not_its_own in attempt(
        "padding made real", edit_wiring("op0.unfold_index", lambda a: a.__setitem__(0, 0))
    )
    assert not_its_own in attempt(
        "real made padding", edit_wiring("op0.unfold_index", lambda a: a.__setitem__(10, -1))
    )
    attempt("other stride", edit_json(lambda j: ops(j)[1].__setitem__("stride", [2, 2])))
    attempt("other padding", edit_json(lambda j: ops(j)[0].__setitem__("padding", [0, 0])))
    attempt("other kernel", edit_json(lambda j: ops(j)[0].__setitem__("kernel", [3, 1])))
    attempt("a stride of zero", edit_json(lambda j: ops(j)[0].__setitem__("stride", [0, 1])))
    attempt("unknown field", edit_json(lambda j: ops(j)[0].__setitem__("dilation", [1, 1])))
    attempt("unknown type", edit_json(lambda j: ops(j)[0].__setitem__("type", "conv3d")))


def test_setup_refuses_descriptions_that_are_not_a_graph_of_layers(cnn):
    def attempt(name, change):
        target = cnn.model_dir.parent / name
        shutil.copytree(cnn.model_dir, target)
        (target / "commitment.json").unlink()
        path = target / "model.json"
        description = json.loads(path.read_text())
        change(description)
        path.write_text(json.dumps(description))
        result = cnn.prover.setup(target)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name

    ops = lambda j: j["operations"]  # noqa: E731
    tensors = lambda j: j["tensors"]  # noqa: E731
    attempt("add reads a later tensor", lambda j: ops(j)[2].__setitem__("inputs", ["t2", "t4"]))
    attempt("add reads its own output", lambda j: ops(j)[2].__setitem__("inputs", ["t2", "t3"]))
    attempt("add reads an unknown tensor", lambda j: ops(j)[2].__setitem__("inputs", ["t2", "t9"]))
    attempt("add reads one tensor", lambda j: ops(j)[2].__setitem__("inputs", ["t2"]))
    # With the add reading t1 twice, nothing reads the second convolution.
    attempt("a tensor nothing reads", lambda j: ops(j)[2].__setitem__("inputs", ["t1", "t1"]))
    attempt("add of other shapes", lambda j: ops(j)[2].__setitem__("inputs", ["t2", "t0"]))
    # Until milestone 14 an add had no shift, and one with a shift was
    # refused here. An add may now rescale; what is still refused is a set
    # of shifts the spec does not allow, and a description without them.
    attempt("add that shifts an input and does not rescale",
            lambda j: ops(j)[2].__setitem__("input_shifts", [1, 0]))
    attempt("add with an input shift of 22",
            lambda j: ops(j)[2].update(input_shifts=[22, 0], shift=3))
    attempt("add with three input shifts",
            lambda j: ops(j)[2].update(input_shifts=[0, 0, 0], shift=3))
    attempt("add with a negative shift", lambda j: ops(j)[2].__setitem__("shift", -1))
    attempt("add with a shift too large to prove", lambda j: ops(j)[2].__setitem__("shift", 29))
    attempt("add with no shift stated", lambda j: ops(j)[2].pop("shift"))
    attempt("add with no input shifts stated", lambda j: ops(j)[2].pop("input_shifts"))
    attempt("add with a groups field", lambda j: ops(j)[2].__setitem__("groups", 1))
    attempt("convolution of a flat tensor", lambda j: tensors(j)[0].__setitem__("shape", [64]))
    attempt("tensor shape", lambda j: tensors(j)[2].__setitem__("shape", [8, 8, 3]))
    attempt("output shape", lambda j: tensors(j)[3].__setitem__("shape", [192]))
    attempt("writes a tensor twice", lambda j: ops(j)[3].__setitem__("output", "t1"))
    attempt("operations out of order", lambda j: ops(j).reverse())


def test_setup_refuses_an_add_of_tensors_of_different_shapes(prover, tmp_path):
    """The model's input is declared as 1 by 8 by 8, a dense layer reads its
    64 elements, and an add is asked to add the dense layer's 64 outputs to
    that input. The element counts agree and the shapes do not."""
    rng = np.random.default_rng(5)
    dense = st.LinearParams(
        rng.integers(-128, 128, size=(64, 64), dtype=np.int64).astype(np.int8),
        np.zeros(64, dtype=np.int32),
        8,
    )
    description = st.export(lambda x: st.linear(x, dense), input_shape=(64,))

    def write(name, input_shape):
        target = tmp_path / name
        description.write(target)
        path = target / "model.json"
        written = json.loads(path.read_text())
        written["tensors"][0]["shape"] = input_shape
        written["tensors"].append({"name": "t2", "shape": [64], "scale": 0})
        written["operations"].append(
            {
                "name": "op1",
                "type": "add",
                "inputs": ["t1", "t0"],
                "output": "t2",
                "input_shifts": [0, 0],
                "shift": 0,
                "table": [int(v) for v in st.identity_table()],
            }
        )
        path.write_text(json.dumps(written))
        return prover.setup(target)

    # The control: with the input declared flat, this is a model.
    assert write("flat", [64]).returncode == 0
    refused = write("shaped", [1, 8, 8])
    assert refused.returncode == 1 and "same shape" in refused.stderr


def test_rows_are_only_for_dense_layers(prover, tmp_path):
    """Asking for a row per multiply applies to the dense layer. The
    convolutions keep the matmul check: they have no other table."""
    c = Cnn(prover, tmp_path, matmul="rows")
    tables = json.loads(c.commitment.read_text())["tables"]
    assert [t["op"] for t in tables if t["kind"] == "mac"] == [4]
    checked = sorted(op for t in tables if t["kind"] == "matmul_check" for op in t["ops"])
    assert checked == [0, 1, 3]
    by_way = {"rows": [], "check": []}
    for t in tables:
        if t["kind"] == "rescale":
            by_way[t["matmul"]] += t["ops"]
    assert by_way["rows"] == [4] and sorted(by_way["check"]) == [0, 1, 3]
    assert c.outcome() == "accepted"
