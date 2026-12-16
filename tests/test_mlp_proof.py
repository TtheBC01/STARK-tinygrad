"""Milestone 4: the exporter and the run mode, and multi-layer models proved
with no hand-written files.

The description comes from recording the model; the wiring from pushing
element indices through each layer's own unfold; the witness from running the
model with tinygrad.
"""

import importlib
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor, dtypes

import stark_tinygrad as st
from stark_tinygrad import bridge, trace
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

REPO_ROOT = Path(__file__).resolve().parent.parent

# `st.export` is the function; the module of the same name has to be fetched
# by its full name.
export_mod = importlib.import_module("stark_tinygrad.export")

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load_npz(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def rewrite_npz(path, key, edit):
    arrays = load_npz(path)
    edit(arrays[key])
    np.savez(path, **arrays)


def random_layers(seed, widths, shifts, tables):
    rng = np.random.default_rng(seed)
    table_for = {
        "relu": Q.relu_table(),
        "tanh": Q.table_from_function(math.tanh, f_in=5, f_out=7),
        "random": rng.integers(-128, 128, size=256, dtype=np.int64).astype(np.int8),
        None: None,
    }
    layers = []
    for n_in, n_out, shift, table in zip(widths, widths[1:], shifts, tables):
        weight = rng.integers(-128, 128, size=(n_out, n_in), dtype=np.int64)
        weight[rng.random(weight.shape) < 0.1] = -128
        bias = rng.integers(-3000, 3001, size=n_out, dtype=np.int64).astype(np.int32)
        layers.append(
            st.DenseLayer(st.LinearParams(weight.astype(np.int8), bias, shift), table_for[table])
        )
    return layers


def make_model(layers):
    def model(x):
        for layer in layers:
            x = st.linear(x, layer.linear)
            if layer.table is not None:
                x = st.activation(x, layer.table)
        return x

    return model


def random_input(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, size=n, dtype=np.int64)
    x[rng.random(n) < 0.1] = -128
    return x.astype(np.int8)


SMALL = dict(widths=(12, 10, 10, 5), shifts=(8, 7, 6), tables=("relu", "random", None))


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


class Mlp:
    """A small three-layer model, exported and committed, with one honest
    run written to disk."""

    def __init__(self, prover, tmp_path, *, seed=3, device=None, matmul="check", **shape):
        shape = shape or SMALL
        self.prover = prover
        self.matmul = matmul
        self.layers = random_layers(seed, **shape)
        self.model = make_model(self.layers)
        self.x = random_input(seed + 1, shape["widths"][0])
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=(len(self.x),), device=device)
        self.commitment = st.setup(
            self.description, self.model_dir, matmul=matmul, prover=prover
        )
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"

    def outcome(self):
        """'accepted', 'refused by prover' or 'rejected by verifier'."""
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def mlp(prover, tmp_path, matmul):
    return Mlp(prover, tmp_path, matmul=matmul)


# --------------------------------------------------------------------------
# The exit test
# --------------------------------------------------------------------------


def load_example():
    spec = importlib.util.spec_from_file_location(
        "mnist_scale_mlp", REPO_ROOT / "examples" / "mnist_scale_mlp.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mnist_scale_mlp_is_proved_from_a_script(prover_binary, tmp_path, monkeypatch, matmul):
    """The milestone 4 exit test. The example script builds a 784-128-64-10
    model, and everything the prover reads is produced by the package. Since
    milestone 5 it is proved both ways."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    example = load_example()
    result = example.main(tmp_path, matmul=matmul)
    assert result["matmul"] == matmul

    assert result["accepted"] is True
    assert result["multiplies"] == 784 * 128 + 128 * 64 + 64 * 10
    description, witness = result["description"], result["witness"]

    # The numpy re-evaluation of the exported description matches tinygrad.
    # It is evaluated from the files the prover read, not from memory.
    on_disk = st.ModelDescription.read(result["model_dir"])
    recomputed = st.evaluate_ref(on_disk, result["input"])
    assert len(recomputed) == len(witness.layers) == 3
    for k, (want, got) in enumerate(zip(recomputed, witness.layers)):
        for part in export_mod.TENSOR_PARTS + export_mod.HINT_PARTS:
            assert np.array_equal(getattr(want, part), getattr(got, part)), (k, part)
    assert np.array_equal(recomputed[-1].y, result["output"])

    # The run is worth proving: the layers saturate both ways and ReLU zeroes things.
    first = witness.layers[0]
    assert first.b_hi.any() and first.b_lo.any() and (first.b_hi + first.b_lo == 0).any()
    assert (first.y == 0).any() and (first.y > 0).any()
    assert len(set(result["output"].tolist())) > 5

    # The tables are as large as the model says.
    commitment = json.loads(result["commitment"].read_text())
    # By rows a layer's first table has a row per multiply; with the check
    # it has a row per input element and a weight column per output.
    first_table, heights = {
        "rows": ("mac", [17, 13, 10]),
        "check": ("matmul_check", [10, 7, 6]),
    }[matmul]
    # Tables come kind by kind. The three layers have three shapes, so each
    # has its own first table.
    order = ["input", "mac", "matmul_check", "rescale", "add", "activation", "range"]
    kinds = [t["kind"] for t in commitment["tables"]]
    assert kinds == sorted(kinds, key=order.index)
    assert set(kinds) == {"input", first_table, "rescale", "activation", "range"}
    first_tables = [t for t in commitment["tables"] if t["kind"] == first_table]
    assert [t["log_size"] for t in first_tables] == heights
    if matmul == "check":
        assert [t["c_out"] for t in first_tables] == [128, 64, 10]
        # A dense layer of up to 256 outputs has a row per input element.
        assert all(t["w_cols"] == t["c_out"] and t["positions"] == 1 for t in first_tables)
        assert [t["ops"] for t in first_tables] == [[0], [1], [2]]
    else:
        # A multiply table is one layer's own, and names the tensor it reads.
        assert [(t["op"], t["input"]) for t in first_tables] == [(0, 0), (1, 1), (2, 2)]
    rescales = [t for t in commitment["tables"] if t["kind"] == "rescale"]
    assert all(t["matmul"] == matmul for t in rescales)
    assert sorted(op for t in rescales for op in t["ops"]) == [0, 1, 2]
    # ReLU twice and the identity: two activation tables for three layers.
    assert [t["id"] for t in commitment["tables"] if t["kind"] == "activation"] == [0, 1]
    assert commitment["public_input"] == {"name": "t0", "len": 784}
    assert commitment["public_output"] == {"name": "t3", "len": 10}
    assert description.n_in == 784 and description.n_out == 10

    # A false output is not accepted.
    wrong = result["output"].copy()
    wrong[3] += 1 if wrong[3] < 100 else -1
    assert not st.verify(
        result["commitment"],
        public_input=result["input"],
        public_output=wrong,
        proof=result["proof"],
    )


# --------------------------------------------------------------------------
# The exporter
# --------------------------------------------------------------------------


def test_export_describes_the_recorded_layers():
    layers = random_layers(1, **SMALL)
    description = st.export(make_model(layers), input_shape=(12,))
    assert [op.name for op in description.ops] == ["op0", "op1", "op2"]
    assert [(op.input, op.output) for op in description.ops] == [
        ("t0", "t1"),
        ("t1", "t2"),
        ("t2", "t3"),
    ]
    assert (description.input_name, description.output_name) == ("t0", "t3")
    assert (description.n_in, description.n_out) == (12, 5)
    for op, layer in zip(description.ops, layers):
        assert op.layer.linear is layer.linear
    assert np.array_equal(description.ops[0].table, Q.relu_table())
    # The last layer had no activation: it is described with the identity table.
    assert description.ops[2].layer.table is None
    assert np.array_equal(description.ops[2].table, Q.identity_table())
    # An int is accepted for a 1-D shape.
    assert st.export(make_model(layers), input_shape=12).n_in == 12


@pytest.mark.parametrize("n_in, n_out", [(1, 1), (7, 5), (1, 9), (9, 1), (64, 33)])
def test_wiring_from_index_tensors_is_the_dense_layers_wiring(device, n_in, n_out):
    """The wiring comes out of tinygrad's movement operations applied to
    element indices. For a dense layer the answer is known in closed form."""
    if device in SLOW_DEVICES and n_in * n_out > 100:
        pytest.skip("too slow on the emulator")
    wiring = export_mod.dense_wiring(n_in, n_out, device)
    rows = np.arange(n_in * n_out)
    assert wiring["weight_index"].dtype == np.int64 and wiring["reset"].dtype == np.uint8
    assert np.array_equal(wiring["weight_index"], rows)
    assert np.array_equal(wiring["input_index"], rows % n_in)
    assert np.array_equal(wiring["reset"], (rows % n_in == 0).astype(np.uint8))


def test_description_round_trips_through_its_files(tmp_path):
    description = st.export(make_model(random_layers(2, **SMALL)), input_shape=(12,))
    description.write(tmp_path)
    restored = st.ModelDescription.read(tmp_path)
    assert len(restored.ops) == 3
    for a, b in zip(description.ops, restored.ops):
        assert (a.name, a.input, a.output) == (b.name, b.input, b.output)
        assert np.array_equal(a.layer.linear.weight, b.layer.linear.weight)
        assert np.array_equal(a.layer.linear.bias, b.layer.linear.bias)
        assert a.layer.linear.shift == b.layer.linear.shift
        assert np.array_equal(a.table, b.table)
        for part in export_mod.WIRING_PARTS:
            assert np.array_equal(a.wiring[part], b.wiring[part])
    written = json.loads((tmp_path / "model.json").read_text())
    assert written["arithmetizer"] == "stark-tinygrad-air/m18"
    assert [t["name"] for t in written["tensors"]] == ["t0", "t1", "t2", "t3"]
    assert [t["shape"] for t in written["tensors"]] == [[12], [10], [10], [5]]


def test_reevaluation_from_the_wiring_matches_the_reference():
    """evaluate_ref gathers through the exported wiring and knows nothing
    about dense layers. quant.mlp_forward_ref is the spec's reference. They
    must agree on every intermediate."""
    for seed in range(5):
        layers = random_layers(seed, widths=(20, 16, 9, 4), shifts=(9, 8, 7), tables=("tanh", "relu", "random"))
        description = st.export(make_model(layers), input_shape=(20,))
        x = random_input(100 + seed, 20)
        y_ref, traces = Q.mlp_forward_ref(layers, x)
        values = st.evaluate_ref(description, x)
        assert np.array_equal(values[-1].y, y_ref)
        for layer, got, want in zip(layers, values, traces):
            assert np.array_equal(got.acc, want.acc)
            assert np.array_equal(got.q, want.q)
            assert np.array_equal(got.pre, want.pre_activation)
            assert np.array_equal(got.y, want.output)
            # The hints satisfy what the constraints will ask of them.
            shift = layer.linear.shift
            assert np.array_equal(got.acc + (1 << (shift - 1)), got.q * (1 << shift) + got.r)
            assert got.r.min() >= 0 and got.r.max() < (1 << shift)


def test_export_refuses_wiring_that_disagrees_with_tinygrad(monkeypatch):
    """The exporter evaluates its own description and compares it with what
    tinygrad computed. Wiring that is wrong in one row must stop the export."""
    real = export_mod.dense_wiring

    def corrupted(n_in, n_out, device=None):
        wiring = real(n_in, n_out, device)
        if n_in > 1:
            wiring["input_index"][[0, 1]] = wiring["input_index"][[1, 0]]
        return wiring

    layers = random_layers(4, **SMALL)
    st.export(make_model(layers), input_shape=(12,))  # the control
    monkeypatch.setattr(export_mod, "dense_wiring", corrupted)
    with pytest.raises(st.QuantError, match="self-check failed"):
        st.export(make_model(layers), input_shape=(12,))


def test_export_refuses_models_it_cannot_account_for():
    a, b, c = random_layers(5, **SMALL)

    def no_layers(x):
        return x

    def tinygrad_op_between(x):
        x = st.linear(x, a.linear)
        return st.linear(x + 0, b.linear)

    def computes_a_tensor_nothing_reads(x):
        # Reading a tensor twice is allowed; leaving a layer's output unused
        # is not.
        first = st.linear(x, a.linear)
        st.linear(first, b.linear)
        return st.linear(first, b.linear)

    def activation_first(x):
        return st.activation(x, Q.relu_table())

    def activation_twice(x):
        x = st.activation(st.linear(x, a.linear), Q.relu_table())
        return st.activation(x, Q.relu_table())

    def returns_something_else(x):
        return st.linear(x, a.linear) + 0

    def returns_an_earlier_tensor(x):
        first = st.linear(x, a.linear)
        st.linear(first, b.linear)
        return first

    def width_mismatch(x):
        # The first layer has 10 outputs; it is applied again, wanting 12 inputs.
        return st.linear(st.linear(x, a.linear), a.linear)

    with pytest.raises(st.QuantError, match="must read the model's input or a tensor produced"):
        st.export(tinygrad_op_between, input_shape=(12,))
    for model in (
        no_layers,
        tinygrad_op_between,
        computes_a_tensor_nothing_reads,
        activation_first,
        activation_twice,
        returns_something_else,
        returns_an_earlier_tensor,
        width_mismatch,
    ):
        with pytest.raises(st.QuantError):
            st.export(model, input_shape=(12,))
    for bad_shape in ((2, 6), (), (0,)):
        with pytest.raises(st.QuantError):
            st.export(make_model([a, b, c]), input_shape=bad_shape)
    # Nothing is left recording after a refusal.
    st.export(make_model([a, b, c]), input_shape=(12,))


def test_layer_functions_just_compute_when_nothing_is_recording(device):
    layer = random_layers(6, widths=(9, 4), shifts=(7,), tables=("tanh",))[0]
    x = random_input(7, 9)
    xt = Tensor(x, device=device)
    assert trace._active.get() is None
    pre = st.linear(xt, layer.linear)
    assert np.array_equal(pre.numpy(), Q.linear_ref(x, layer.linear))
    y = st.activation(pre, layer.table)
    assert y.dtype == dtypes.int8
    assert np.array_equal(y.numpy(), Q.activation_ref(Q.linear_ref(x, layer.linear), layer.table))


# --------------------------------------------------------------------------
# The run mode
# --------------------------------------------------------------------------


def test_run_keeps_every_intermediate_and_matches_the_reevaluation(device):
    """The exit test's second clause, on every backend: what tinygrad computed
    at each layer equals the numpy re-evaluation of the description."""
    shape = SMALL if device in SLOW_DEVICES else dict(
        widths=(200, 48, 24, 10), shifts=(10, 9, 8), tables=("relu", "tanh", None)
    )
    layers = random_layers(8, **shape)
    model = make_model(layers)
    n_in = shape["widths"][0]
    description = st.export(model, input_shape=(n_in,), device=device)
    x = random_input(9, n_in)
    y, witness = st.run(model, Tensor(x, device=device), description)
    assert y.dtype == dtypes.int8
    expected = st.evaluate_ref(description, x)
    assert np.array_equal(y.numpy(), expected[-1].y)
    assert np.array_equal(witness.x, x) and np.array_equal(witness.output, y.numpy())
    for k, (got, want) in enumerate(zip(witness.layers, expected)):
        for part in export_mod.TENSOR_PARTS + export_mod.HINT_PARTS:
            assert np.array_equal(getattr(got, part), getattr(want, part)), (k, part)
            wanted_dtype = np.int64 if part in export_mod.HINT_PARTS else np.int8
            assert getattr(got, part).dtype == wanted_dtype, (k, part)


def test_run_refuses_a_model_other_than_the_one_exported():
    layers = random_layers(10, **SMALL)
    description = st.export(make_model(layers), input_shape=(12,))
    x = Tensor(random_input(11, 12))
    st.run(make_model(layers), x, description)  # the control

    fewer = make_model(layers[:2])
    with pytest.raises(st.QuantError):
        st.run(fewer, x, description)

    other = random_layers(12, **SMALL)
    with pytest.raises(st.QuantError, match="ran differently from the exported"):
        st.run(make_model(other), x, description)

    retabled = [layers[0], st.DenseLayer(layers[1].linear, Q.relu_table()), layers[2]]
    with pytest.raises(st.QuantError, match="ran differently from the exported"):
        st.run(make_model(retabled), x, description)

    with pytest.raises(st.QuantError):
        st.run(make_model(layers), Tensor(np.zeros(12, dtype=np.int32)), description)


# --------------------------------------------------------------------------
# Multi-layer proofs
# --------------------------------------------------------------------------


def test_three_layer_model_proves_and_verifies(prover, tmp_path, device, matmul):
    m = Mlp(prover, tmp_path, device=device, matmul=matmul)
    proof = st.prove(m.description, m.witness, m.model_dir, m.run_dir, prover=prover)
    assert proof == m.proof and proof.exists()
    assert st.verify(m.commitment, public_input=m.x, public_output=m.y.numpy(), proof=proof, prover=prover)


@pytest.mark.parametrize(
    "widths, shifts, tables",
    [
        ((40, 3), (9,), ("relu",)),
        ((6, 6, 6, 6, 6, 6), (7, 6, 6, 6, 6), ("relu", "tanh", None, "random", "relu")),
        ((1, 17, 1), (3, 9), (None, None)),
        ((64, 32, 16), (9, 8), ("tanh", "tanh")),
    ],
)
def test_models_of_other_shapes_prove_and_verify(
    prover, tmp_path, matmul, widths, shifts, tables
):
    m = Mlp(
        prover,
        tmp_path,
        seed=len(widths),
        matmul=matmul,
        widths=widths,
        shifts=shifts,
        tables=tables,
    )
    assert m.outcome() == "accepted"


def test_verification_needs_only_three_files(mlp, tmp_path):
    assert mlp.outcome() == "accepted"
    bare = tmp_path / "verifier"
    bare.mkdir()
    for path in (mlp.commitment, mlp.io, mlp.proof):
        shutil.copy(path, bare / path.name)
    shutil.rmtree(mlp.model_dir)
    shutil.rmtree(mlp.run_dir)
    result = mlp.prover.verify(bare / "commitment.json", bare / "io.npz", bare / "proof.bin")
    assert result.returncode == ACCEPTED


def test_false_statements_about_a_multi_layer_model_are_not_accepted(mlp, prover):
    proof = st.prove(mlp.description, mlp.witness, mlp.model_dir, mlp.run_dir, prover=prover)
    y = mlp.y.numpy()
    verify = lambda x, out: st.verify(  # noqa: E731
        mlp.commitment, public_input=x, public_output=out, proof=proof, prover=prover
    )
    assert verify(mlp.x, y)
    wrong_y = y.copy()
    wrong_y[0] += 1 if wrong_y[0] < 100 else -1
    assert not verify(mlp.x, wrong_y)
    wrong_x = mlp.x.copy()
    wrong_x[5] += 1 if wrong_x[5] < 100 else -1
    assert not verify(wrong_x, y)
    # An intermediate tensor is not the output, even where it has the right type.
    assert not verify(mlp.x, mlp.witness.layers[0].y[:5].copy())
    # Public values that are not int8 are not accepted.
    assert not verify(mlp.x.astype(np.int16), y)
    assert not verify(mlp.x, y.astype(np.int64))


@pytest.mark.parametrize("layer", [0, 1, 2])
@pytest.mark.parametrize("part", ["y", "pre", "acc", "q", "r", "b_lo", "b_hi", "d"])
def test_any_altered_value_in_any_layer_is_not_accepted(mlp, layer, part):
    key = f"t{layer + 1}" if part == "y" else f"op{layer}.{part}"

    def edit(array):
        if part in ("b_lo", "b_hi"):
            array[1] = 1 - array[1]
        else:
            array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(mlp.run_dir / "witness.npz", key, edit)
    assert mlp.outcome() != "accepted"


def test_unaltered_multi_layer_witness_is_accepted(mlp):
    """The control for the test above."""
    assert mlp.outcome() == "accepted"


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_proof_for_an_altered_layer_fails_against_the_original_commitment(mlp, layer):
    original = mlp.commitment.read_bytes()

    def bump(array):
        array[0, 0] += 1 if array[0, 0] < 127 else -1

    rewrite_npz(mlp.model_dir / "weights.npz", f"op{layer}.weight", bump)
    # An honest run of the altered model.
    altered = st.ModelDescription.read(mlp.model_dir)
    values = st.evaluate_ref(altered, mlp.x)
    shutil.rmtree(mlp.run_dir)
    st.Witness(x=mlp.x, layers=values).write(mlp.run_dir, altered)

    refused = mlp.prover.prove(mlp.model_dir, mlp.run_dir)
    assert refused.returncode == 1 and "do not match commitment.json" in refused.stderr
    forced = mlp.prover.prove(mlp.model_dir, mlp.run_dir, allow_commitment_mismatch=True)
    assert forced.returncode == 0, forced.stderr
    assert mlp.commitment.read_bytes() == original
    assert mlp.prover.verify(mlp.commitment, mlp.io, mlp.proof).returncode == NOT_ACCEPTED


def test_setup_refuses_descriptions_that_are_not_a_chain(mlp):
    def attempt(name, change):
        target = mlp.model_dir.parent / name
        shutil.copytree(mlp.model_dir, target)
        (target / "commitment.json").unlink()
        path = target / "model.json"
        description = json.loads(path.read_text())
        change(description)
        path.write_text(json.dumps(description))
        result = mlp.prover.setup(target)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name

    ops = lambda j: j["operations"]  # noqa: E731
    attempt("reads the wrong tensor", lambda j: ops(j)[1].__setitem__("input", "t0"))
    attempt("writes a tensor twice", lambda j: ops(j)[2].__setitem__("output", "t1"))
    attempt("repeated operation name", lambda j: ops(j)[2].__setitem__("name", "op0"))
    attempt("operations out of order", lambda j: ops(j).reverse())
    attempt("operation dropped", lambda j: ops(j).pop())
    attempt("undeclared tensor", lambda j: j["tensors"].pop())
    attempt("extra tensor", lambda j: j["tensors"].append({"name": "t9", "shape": [1], "scale": 0}))
    attempt("tensor shape", lambda j: j["tensors"][2].__setitem__("shape", [11]))


def test_setup_takes_the_way_products_are_proved(tmp_path, prover):
    m = Mlp(prover, tmp_path / "a")
    paths = {
        matmul: st.setup(m.description, tmp_path / matmul, matmul=matmul, prover=prover)
        for matmul in (st.MATMUL_ROWS, st.MATMUL_CHECK)
    }
    tables = {matmul: json.loads(path.read_text())["tables"] for matmul, path in paths.items()}
    assert {t["kind"] for t in tables["rows"]} == {"input", "mac", "rescale", "activation", "range"}
    assert {t["kind"] for t in tables["check"]} == {
        "input",
        "matmul_check",
        "rescale",
        "activation",
        "range",
    }
    # The check is the default.
    assert st.setup(m.description, tmp_path / "default", prover=prover).read_bytes() == paths[
        "check"
    ].read_bytes()
    # The choice is not part of the description: model.json is the same.
    assert (tmp_path / "rows" / "model.json").read_bytes() == (
        tmp_path / "check" / "model.json"
    ).read_bytes()
    with pytest.raises(ValueError, match="matmul must be one of"):
        st.setup(m.description, tmp_path / "bad", matmul="sideways", prover=prover)
    # The binary itself treats an unknown choice as a usage error.
    assert prover.setup(tmp_path / "rows", matmul="sideways").returncode == 2


def test_workflow_functions_report_prover_failures(mlp, tmp_path, prover):
    with pytest.raises(st.ProverError, match="setup failed"):
        st.setup(mlp.description, tmp_path / "other", parameters="production", prover=prover)
    # A witness that does not satisfy the constraints cannot be proved.
    mlp.witness.layers[1].q[0] += 1
    with pytest.raises(st.ProverError, match="prove failed"):
        st.prove(mlp.description, mlp.witness, mlp.model_dir, tmp_path / "run2", prover=prover)
    # A witness for the wrong number of layers is refused before the prover runs.
    with pytest.raises(st.QuantError):
        st.Witness(x=mlp.x, layers=mlp.witness.layers[:2]).write(tmp_path / "run3", mlp.description)


def test_bridge_keeps_the_one_layer_helpers_consistent_with_the_exporter():
    layer = random_layers(13, widths=(9, 4), shifts=(7,), tables=("relu",))[0]
    x = random_input(14, 9)
    description = st.export(make_model([layer]), input_shape=(9,))
    via_export = st.evaluate_ref(description, x)[0]
    via_bridge = bridge.dense_witness_ref(layer, x)
    for part in export_mod.TENSOR_PARTS + export_mod.HINT_PARTS:
        assert np.array_equal(getattr(via_export, part), getattr(via_bridge, part)), part
