"""Milestone 11: max pooling.

Max pooling is an operation of its own: each output element is the largest
element of one window of its channel, and what falls on padding does not
count. These tests check the reference against a second formulation and
against tinygrad's own max pooling, the tinygrad implementation against the
reference on every backend, the exported wiring against the definition, and
that a model with max pooling is proved end to end and a false maximum is
not.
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
from tinygrad import Tensor, dtypes

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

POOL_CASES = [
    # (input shape, kernel, stride, padding)
    ((1, 4, 4), (2, 2), (2, 2), (0, 0)),
    ((3, 7, 6), (3, 2), (2, 1), (1, 1)),
    ((2, 8, 8), (3, 3), (2, 2), (1, 1)),
    ((2, 5, 5), (3, 3), (1, 1), (2, 2)),
    ((2, 4, 4), (1, 1), (2, 2), (0, 0)),
    ((1, 3, 9), (2, 4), (1, 3), (1, 3)),
    ((4, 6, 6), (6, 6), (1, 1), (0, 0)),
    ((1, 1, 1), (2, 2), (1, 1), (1, 1)),
]


def params_of(kernel, stride, padding):
    return Q.MaxPoolParams(kernel, stride, padding)


def max_pool_another_way(x, kernel, stride, padding):
    """Max pooling with no loop over windows and no clipping of them: the
    input is surrounded by a value below every int8, and numpy slides a
    window over that. A second formulation to hold the reference against."""
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    padded = np.pad(
        x.astype(np.int64), ((0, 0), (ph, ph), (pw, pw)), constant_values=-1000
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(1, 2))
    return windows[:, ::sh, ::sw].max(axis=(-1, -2))


# --------------------------------------------------------------------------
# The parameters
# --------------------------------------------------------------------------


def test_max_pooling_parameters_default_to_windows_that_do_not_overlap():
    p = Q.MaxPoolParams(2)
    assert (p.kernel, p.stride, p.padding, p.window) == ((2, 2), (2, 2), (0, 0), 4)
    p = Q.MaxPoolParams((3, 2), padding=1)
    assert (p.kernel, p.stride, p.padding, p.window) == ((3, 2), (3, 2), (1, 1), 6)
    p = Q.MaxPoolParams((3, 3), 2, (1, 2))
    assert (p.kernel, p.stride, p.padding) == ((3, 3), (2, 2), (1, 2))
    assert p == Q.MaxPoolParams(3, (2, 2), (1, 2))
    assert p.output_shape((5, 8, 8)) == (5, 4, 5)
    # A window of one element is a pooling: with a stride it keeps every
    # second element.
    assert Q.MaxPoolParams(1, 2).output_shape((2, 4, 4)) == (2, 2, 2)


def test_max_pooling_parameters_are_checked():
    bad = [
        dict(kernel=0),
        dict(kernel=(2, 0)),
        dict(kernel=(2, 2, 2)),
        dict(kernel=2.0),
        dict(kernel=True),
        dict(kernel=2, stride=0),
        dict(kernel=2, padding=-1),
        # A window could lie wholly on padding.
        dict(kernel=2, padding=2),
        dict(kernel=(3, 2), padding=(1, 2)),
        dict(kernel=(1, 1), padding=(1, 0)),
        # More elements than the prover's table has columns for.
        dict(kernel=(16, 17)),
    ]
    for arguments in bad:
        with pytest.raises(Q.QuantError):
            Q.MaxPoolParams(**arguments)
    assert Q.MaxPoolParams((16, 16)).window == Q.MAX_POOL_WINDOW == 256
    p = Q.MaxPoolParams(3)
    for shape in [(8,), (2, 8), (1, 2, 8, 8), (2, 2, 8), (2, 8, 2)]:
        with pytest.raises(Q.QuantError):
            p.output_shape(shape)
    # With padding the kernel fits where it would not.
    assert Q.MaxPoolParams(3, padding=1).output_shape((2, 2, 8)) == (2, 1, 3)


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def test_the_reference_by_hand():
    x = np.array([[[1, -3, 5], [-8, -2, -9], [4, 0, -128]]], dtype=np.int8)
    assert Q.max_pool2d_ref(x, params_of(2, 1, 0)).tolist() == [[[1, 5], [4, 0]]]
    # With padding of one and a stride of two the windows hold one element,
    # two, two and four: 1; -3, 5; -8, 4; -2, -9, 0, -128.
    assert Q.max_pool2d_ref(x, params_of(2, 2, 1)).tolist() == [[[1, 5], [4, 0]]]
    assert Q.max_pool2d_ref(x, params_of(3, 3, 0)).tolist() == [[[5]]]
    assert Q.max_pool2d_ref(x, params_of(1, 2, 0)).tolist() == [[[1, 5], [4, -128]]]


def test_padding_does_not_count_towards_a_maximum():
    """A window of negative elements beside padding has a negative maximum.
    Padding is not a zero here, as it is for a convolution."""
    x = np.full((2, 3, 3), -5, dtype=np.int8)
    x[1] = -128
    out = Q.max_pool2d_ref(x, params_of(3, 1, 2))
    assert out.shape == (2, 5, 5)
    assert (out[0] == -5).all() and (out[1] == -128).all()
    assert out.dtype == np.int8


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_the_reference_agrees_with_a_second_formulation(shape, kernel, stride, padding):
    rng = np.random.default_rng(hash((shape, kernel)) % 2**32)
    for _ in range(5):
        x = random_image(rng, shape)
        got = Q.max_pool2d_ref(x, params_of(kernel, stride, padding))
        assert got.dtype == np.int8
        assert np.array_equal(got, max_pool_another_way(x, kernel, stride, padding))
    # An all-negative input, where a zero from padding would show.
    x = (-1 - np.abs(random_image(rng, shape).astype(np.int64))).clip(-128, -1).astype(np.int8)
    got = Q.max_pool2d_ref(x, params_of(kernel, stride, padding))
    assert (got < 0).all()
    assert np.array_equal(got, max_pool_another_way(x, kernel, stride, padding))


def test_the_reference_checks_its_input():
    p = Q.MaxPoolParams(2)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d_ref(np.zeros((1, 4, 4), dtype=np.int32), p)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d_ref(np.zeros((4, 4), dtype=np.int8), p)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d_ref(np.zeros((1, 1, 4), dtype=np.int8), p)


# --------------------------------------------------------------------------
# tinygrad
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_max_pooling_matches_the_reference(device, shape, kernel, stride, padding):
    if device in SLOW_DEVICES and int(np.prod(shape)) > 150:
        pytest.skip("too slow on the emulator")
    rng = np.random.default_rng(len(shape) + kernel[0] * 7 + padding[1])
    params = params_of(kernel, stride, padding)
    inputs = [random_image(rng, shape), np.full(shape, -128, dtype=np.int8)]
    inputs.append((-1 - np.abs(inputs[0].astype(np.int64))).clip(-128, -1).astype(np.int8))
    for x in inputs:
        want = Q.max_pool2d_ref(x, params)
        got = Q.max_pool2d(Tensor(x, device=device), params)
        assert got.dtype == dtypes.int8 and tuple(got.shape) == want.shape
        assert np.array_equal(got.numpy(), want)
        # The layer function, with nothing recording, is the same.
        layer = st.max_pool2d(Tensor(x, device=device), kernel, stride, padding)
        assert np.array_equal(layer.numpy(), want)


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_max_pooling_agrees_with_tinygrads_own(shape, kernel, stride, padding):
    """What is called max pooling here is what tinygrad calls max pooling:
    its float `max_pool2d`, which pads with minus infinity, gives the same
    values."""
    rng = np.random.default_rng(kernel[1] * 31 + stride[0])
    x = random_image(rng, shape)
    theirs = Tensor(x.astype(np.float32)).max_pool2d(
        kernel_size=kernel, stride=stride, padding=(padding[1], padding[1], padding[0], padding[0])
    )
    ours = Q.max_pool2d_ref(x, params_of(kernel, stride, padding))
    assert np.array_equal(theirs.numpy(), ours.astype(np.float32))


def test_max_pooling_refuses_what_it_cannot_read():
    p = Q.MaxPoolParams(2)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d(Tensor(np.zeros((1, 4, 4), dtype=np.int32)), p)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d(Tensor(np.zeros((16,), dtype=np.int8)), p)
    with pytest.raises(Q.QuantError):
        Q.max_pool2d(np.zeros((1, 4, 4), dtype=np.int8), p)
    with pytest.raises(Q.QuantError):
        st.max_pool2d(Tensor(np.zeros((1, 4, 4), dtype=np.int8)), 2, padding=2)


# --------------------------------------------------------------------------
# The wiring
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_max_pooling_wiring_from_index_tensors_is_the_definition(
    device, shape, kernel, stride, padding
):
    if device in SLOW_DEVICES and int(np.prod(shape)) > 150:
        pytest.skip("too slow on the emulator")
    params = params_of(kernel, stride, padding)
    wiring = export_mod.max_pool_wiring(params, shape, device)
    assert set(wiring) == {"unfold_index"}
    index = wiring["unfold_index"]
    assert index.dtype == np.int64
    assert np.array_equal(index, unfold_index_by_definition(shape, kernel, stride, padding))
    # A channel's windows hold that channel's elements and nothing else,
    # and every window has an element off the padding.
    c, oh, ow = params.output_shape(shape)
    by_channel = index.reshape(c, params.window, oh * ow)
    size = shape[1] * shape[2]
    for channel in range(c):
        real = by_channel[channel][by_channel[channel] >= 0]
        assert ((real >= channel * size) & (real < (channel + 1) * size)).all()
    assert (by_channel.max(axis=1) >= 0).all()


def test_max_pooling_wiring_refuses_an_unfold_of_the_wrong_shape(monkeypatch):
    # The right number of elements, in a grid of another shape.
    monkeypatch.setattr(Q, "conv_unfold", lambda t, *args: t.reshape(2, 8))
    with pytest.raises(Q.QuantError, match="the unfold gave shape"):
        export_mod.max_pool_wiring(Q.MaxPoolParams(2), (1, 4, 4))


def test_the_values_from_the_wiring_are_the_reference():
    """`pool_values` gathers each window through the exported wiring. It is
    what an exported model is checked against and where a run's selection
    comes from, so it is held against the reference here."""
    rng = np.random.default_rng(8)
    for shape, kernel, stride, padding in POOL_CASES:
        params = params_of(kernel, stride, padding)
        table = st.relu_table()
        op = export_mod.OpDescription(
            name="pool",
            input="x",
            output="y",
            layer=st.MaxPoolLayer(pool=params, table=table),
            wiring={"unfold_index": unfold_index_by_definition(shape, kernel, stride, padding)},
        )
        c, oh, ow = params.output_shape(shape)
        index = op.wiring["unfold_index"].reshape(c, params.window, oh * ow)
        # A random tensor, and one of the lowest value there is: where a
        # window is beside padding, the padding must still not be named.
        for x in (random_image(rng, shape), np.full(shape, -128, dtype=np.int8)):
            values = export_mod.pool_values(op, x, shape)
            want = Q.max_pool2d_ref(x, params).reshape(-1)
            assert values.pre.dtype == np.int8 and values.arg.dtype == np.int64
            assert np.array_equal(values.pre, want)
            assert np.array_equal(values.q, want.astype(np.int64))
            assert np.array_equal(values.y, np.maximum(want, 0))
            # The element named holds the maximum, is not padding, and no
            # earlier element of the window holds it.
            flat = x.reshape(-1)
            for j, (arg, top) in enumerate(zip(values.arg, want)):
                channel, position = divmod(j, oh * ow)
                window = index[channel, :, position]
                assert window[arg] >= 0 and flat[window[arg]] == top
                assert all(window[t] < 0 or flat[window[t]] < top for t in range(arg))


def test_a_wiring_with_a_window_wholly_on_padding_is_refused():
    shape, params = (1, 4, 4), Q.MaxPoolParams(2)
    wiring = unfold_index_by_definition(shape, (2, 2), (2, 2), (0, 0))
    wiring.reshape(1, 4, 4)[0, :, 2] = -1
    op = export_mod.OpDescription(
        name="pool", input="x", output="y", layer=st.MaxPoolLayer(pool=params),
        wiring={"unfold_index": wiring},
    )
    with pytest.raises(Q.QuantError, match="no element off the padding"):
        export_mod.pool_values(op, np.zeros(shape, dtype=np.int8), shape)


# --------------------------------------------------------------------------
# A model with max pooling, end to end
# --------------------------------------------------------------------------

MAXPOOLED_INPUT = (1, 12, 12)


def maxpooled_layers(seed=5):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 4, 1, shift=8),
        "body": random_conv(rng, 4, 4, shift=10),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 16), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            9,
        ),
    }


def make_maxpooled(layers, *, first=(2, None, 0)):
    relu = st.relu_table()

    def model(x):
        h = st.conv2d(x, layers["stem"])  # (4, 12, 12), with negative values
        h = st.max_pool2d(h, *first)  # (4, 6, 6): windows of four
        h = st.conv2d(h, layers["body"])  # (4, 6, 6)
        # Windows of nine over padding, then an activation.
        h = st.activation(st.max_pool2d(h, 3, 2, 1), relu)  # (4, 3, 3)
        h = st.max_pool2d(h, 2, 1)  # (4, 2, 2): windows of four again
        return st.linear(st.flatten(h), layers["fc"])

    return model


class MaxPooled:
    """A small CNN with three max poolings, exported and committed, with one
    honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=5, device=None, first=(2, None, 0)):
        self.prover = prover
        self.layers = maxpooled_layers(seed)
        self.model = make_maxpooled(self.layers, first=first)
        self.x = random_image(np.random.default_rng(seed + 1), MAXPOOLED_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=MAXPOOLED_INPUT, device=device)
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

    def tensors(self):
        arrays = load_npz(self.run_dir / "witness.npz")
        return arrays, lambda k: arrays[f"t{k}"].reshape(self.shapes[f"t{k}"])

    def window(self, op, j):
        """The input elements output element ``j`` of pooling ``op`` reads,
        by element of its window; -1 where one is on padding."""
        description = self.description.ops[op]
        c, oh, ow = self.shapes[description.output]
        index = description.wiring["unfold_index"].reshape(c, -1, oh * ow)
        return index[j // (oh * ow), :, j % (oh * ow)]

    def claim(self, op, j, value, arg=None):
        """Rewrites the witness so that output element ``j`` of pooling
        ``op`` is ``value``, with everything after it honest on the tensor
        that results, and the output that follows claimed."""
        arrays, _ = self.tensors()
        ops = self.description.ops
        name, out = ops[op].name, ops[op].output
        arrays[f"{name}.pre"][j] = value
        arrays[out][j] = Q.activation_ref(np.array([value], dtype=np.int8), ops[op].table)[0]
        if arg is not None:
            arrays[f"{name}.arg"][j] = arg
        # Everything after the pooling, evaluated from the description on
        # the tensor as claimed. The tail reads only tensors from here on.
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
def maxpooled(prover, tmp_path):
    return MaxPooled(prover, tmp_path)


def test_a_model_with_max_pooling_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    p = MaxPooled(prover, tmp_path, device=device)
    assert p.outcome() == "accepted"
    assert st.verify(
        p.commitment, public_input=p.x, public_output=p.y.numpy(), proof=p.proof
    )
    wrong = p.y.numpy().copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(p.commitment, public_input=p.x, public_output=wrong, proof=p.proof)


def test_the_proved_tensors_are_the_maxima(maxpooled):
    """The tensors the proof is about, read back from the witness file, are
    what the reference gives."""
    p = maxpooled
    assert p.outcome() == "accepted"
    arrays, tensor = p.tensors()
    assert [p.shapes[f"t{k}"] for k in range(7)] == [
        (1, 12, 12),
        (4, 12, 12),
        (4, 6, 6),
        (4, 6, 6),
        (4, 3, 3),
        (4, 2, 2),
        (5,),
    ]
    assert np.array_equal(tensor(2), Q.max_pool2d_ref(tensor(1), Q.MaxPoolParams(2)))
    before_relu = Q.max_pool2d_ref(tensor(3), Q.MaxPoolParams(3, 2, 1))
    assert np.array_equal(arrays["op3.pre"].reshape(4, 3, 3), before_relu)
    assert np.array_equal(tensor(4), np.maximum(before_relu, 0))
    assert np.array_equal(tensor(5), Q.max_pool2d_ref(tensor(4), Q.MaxPoolParams(2, 1)))
    # The poolings are worth proving: negative maxima, maxima that the
    # activation changes, windows on padding, and a varied output.
    assert (tensor(2) < 0).any() and (tensor(2) > 0).any()
    assert (before_relu < 0).any()
    assert (p.description.ops[3].wiring["unfold_index"] < 0).any()
    assert len(set(p.y.numpy().tolist())) > 2
    # Each selection names an element of its window that holds the maximum.
    for op in (1, 3, 4):
        source = arrays[p.description.ops[op].input]
        args, pre = arrays[f"op{op}.arg"], arrays[f"op{op}.pre"]
        assert args.dtype == np.int64 and args.shape == pre.shape
        for j in range(pre.size):
            window = p.window(op, j)
            assert window[args[j]] >= 0 and source[window[args[j]]] == pre[j]
            assert all(source[i] <= pre[j] for i in window if i >= 0)
    # A pooling has no accumulator, no rescale and nothing to saturate.
    assert not {f"op1.{part}" for part in ("acc", "q", "r", "b_lo", "b_hi", "d")} & set(arrays)


def test_what_setup_writes_for_a_max_pooling(maxpooled):
    p = maxpooled
    commitment = json.loads(p.commitment.read_text())
    assert commitment["arithmetizer"] == "stark-tinygrad-air/m25"
    assert [info["kind"] for info in commitment["info"]] == [
        "conv2d",
        "max_pool2d",
        "conv2d",
        "max_pool2d",
        "max_pool2d",
        "linear",
    ]
    assert commitment["info"][1] == {"name": "op1", "kind": "max_pool2d", "n_in": 576, "n_out": 144}
    pools = [table for table in commitment["tables"] if table["kind"] == "max_pool"]
    # The two poolings with windows of four share a table.
    assert pools == [
        {"kind": "max_pool", "ops": [1, 4], "log_size": 8, "window": 4},
        {"kind": "max_pool", "ops": [3], "log_size": 6, "window": 9},
    ]
    kinds = [table["kind"] for table in commitment["tables"]]
    assert kinds.index("max_pool") > max(i for i, k in enumerate(kinds) if k == "rescale")
    assert kinds.index("max_pool") < kinds.index("activation")
    # The description: a type of its own, with its shape and no shift.
    model = json.loads((p.model_dir / "model.json").read_text())
    assert model["arithmetizer"] == "stark-tinygrad-air/m25"
    described = model["operations"][3]
    assert described == {
        "name": "op3",
        "type": "max_pool2d",
        "input": "t3",
        "output": "t4",
        "table": [int(v) for v in st.relu_table()],
        "kernel": [3, 3],
        "stride": [2, 2],
        "padding": [1, 1],
    }
    assert model["operations"][1]["table"] == [int(v) for v in st.identity_table()]
    # Wiring and no weights.
    wiring = load_npz(p.model_dir / "wiring.npz")
    weights = load_npz(p.model_dir / "weights.npz")
    assert {"op1.unfold_index", "op3.unfold_index", "op4.unfold_index"} <= set(wiring)
    assert wiring["op3.unfold_index"].shape == (4 * 9 * 9,)
    assert not [key for key in weights if key.startswith(("op1.", "op3.", "op4."))]


def test_a_max_pooling_description_round_trips_through_its_files(maxpooled, tmp_path):
    p = maxpooled
    read = export_mod.ModelDescription.read(p.model_dir)
    assert [op.kind for op in read.ops] == [op.kind for op in p.description.ops]
    assert read.shapes == p.description.shapes
    for got, want in zip(read.ops, p.description.ops):
        assert got.inputs == want.inputs and got.output == want.output
        assert np.array_equal(got.table, want.table)
        if got.kind == "max_pool2d":
            assert got.layer.pool == want.layer.pool
            assert np.array_equal(got.wiring["unfold_index"], want.wiring["unfold_index"])
    # Written again, the files are the same bytes.
    again = tmp_path / "again"
    read.write(again)
    for name in ("model.json", "wiring.npz", "weights.npz"):
        assert (again / name).read_bytes() == (p.model_dir / name).read_bytes(), name
    # The re-evaluation from the files gives the run's tensors.
    values = export_mod.evaluate_ref(read, p.x)
    for layer, ran in zip(values, p.witness.layers):
        assert np.array_equal(layer.y, ran.y) and np.array_equal(layer.pre, ran.pre)
    assert np.array_equal(values[3].arg, p.witness.layers[3].arg)


@pytest.mark.parametrize("key", ["t2", "t4", "t5", "op1.pre", "op3.pre", "op4.pre"])
def test_an_altered_value_of_a_max_pooling_is_not_accepted(maxpooled, key):
    def edit(array):
        array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(maxpooled.run_dir / "witness.npz", key, edit)
    assert maxpooled.outcome() != "accepted"


@pytest.mark.parametrize("op", [1, 3, 4])
def test_a_selection_of_another_element_is_not_accepted(maxpooled, op):
    p = maxpooled
    arrays, _ = p.tensors()
    source, pre = arrays[p.description.ops[op].input], arrays[f"op{op}.pre"]
    # An output element whose window has an element below its maximum, and
    # for the pooling over padding, one with an element on padding.
    smaller = padded = None
    for j in range(pre.size):
        window = p.window(op, j)
        for t, i in enumerate(window):
            if i >= 0 and source[i] < pre[j] and smaller is None:
                smaller = (j, t)
            if i < 0 and padded is None:
                padded = (j, t)
    assert smaller is not None
    assert (padded is not None) == (op == 3)
    for j, t in filter(None, [smaller, padded]):
        rewrite_npz(p.run_dir / "witness.npz", f"op{op}.arg", lambda a: a.__setitem__(j, t))
        assert p.outcome() == "refused by prover", (j, t)
        np.savez(p.run_dir / "witness.npz", **arrays)
    # A selection that names no element of the window is no witness.
    for bad in (-1, 9 if op == 3 else 4):
        rewrite_npz(p.run_dir / "witness.npz", f"op{op}.arg", lambda a: a.__setitem__(0, bad))
        assert p.outcome() == "refused by prover", bad
    np.savez(p.run_dir / "witness.npz", **arrays)
    assert p.outcome() == "accepted"


@pytest.mark.parametrize("op", [1, 3, 4])
def test_a_false_maximum_with_everything_after_it_consistent_is_not_accepted(maxpooled, op):
    """The claim a dishonest prover would make: one pooled value that is not
    the maximum of its window, every later layer computed honestly from it,
    and the output that results. Larger than every element, and smaller
    than one."""
    p = maxpooled
    honest, _ = p.tensors()
    source, pre = honest[p.description.ops[op].input], honest[f"op{op}.pre"]
    attempts = 0
    for j in range(pre.size):
        window = p.window(op, j)
        below = [(t, int(source[i])) for t, i in enumerate(window) if i >= 0 and source[i] < pre[j]]
        claims = [(int(pre[j]) + 1, None)] if pre[j] < 127 else []
        # The element just below the maximum, selected and claimed.
        claims += [(value, t) for t, value in sorted(below, key=lambda e: -e[1])[:1]]
        for value, arg in claims:
            changed = p.claim(op, j, value, arg)
            outcome = p.outcome()
            assert outcome != "accepted", (j, value, arg)
            attempts += changed
            np.savez(p.run_dir / "witness.npz", **honest)
        if attempts >= 4:
            break
    # Some of the false maxima reached the model's output: what was refused
    # was a false statement, not only an inconsistent witness.
    assert attempts >= 2


def test_the_claim_helper_rewrites_an_honest_witness_to_itself(maxpooled):
    """The helper the test above rests on recomputes everything after a
    pooling. Given the true maximum it must reproduce the honest witness,
    and the result must be accepted."""
    p = maxpooled
    honest, _ = p.tensors()
    io = load_npz(p.io)
    for op in (1, 3, 4):
        assert not p.claim(op, 2, int(honest[f"op{op}.pre"][2]))
        again, _ = p.tensors()
        assert set(again) == set(honest)
        for key in honest:
            assert np.array_equal(again[key], honest[key]), key
            assert again[key].dtype == honest[key].dtype, key
    assert all(np.array_equal(load_npz(p.io)[key], io[key]) for key in io)
    assert p.outcome() == "accepted"


def test_a_proof_for_another_pooling_fails_against_the_commitment(prover, tmp_path, maxpooled):
    """A pooling's windows are under the root: the same model with other
    windows of the same size, giving tensors of the same shape, is another
    commitment."""
    p = maxpooled
    assert p.outcome() == "accepted"
    # On 12 x 12, a kernel of 2 with a stride of 2 gives 6 x 6. So does a
    # kernel of 3 with a stride of 2 and padding of 1.
    other = MaxPooled(prover, tmp_path / "other", first=(3, 2, 1))
    assert other.shapes == p.shapes
    assert other.outcome() == "accepted"
    roots = [
        json.loads(c.read_text())["preprocessed_root"] for c in (p.commitment, other.commitment)
    ]
    assert roots[0] != roots[1]
    for commitment, run in ((p.commitment, other), (other.commitment, p)):
        result = prover.verify(commitment, run.io, run.proof)
        assert result.returncode == NOT_ACCEPTED
    # The same pooling written another way is the same commitment.
    same = MaxPooled(prover, tmp_path / "same", first=((2, 2), (2, 2), (0, 0)))
    assert json.loads(same.commitment.read_text())["preprocessed_root"] == roots[0]


def test_setup_refuses_a_max_pooling_whose_wiring_is_not_its_own(maxpooled):
    """As for a convolution: setup recomputes the wiring the declared
    kernel, stride and padding imply and requires the exported array to be
    exactly that."""
    p = maxpooled

    def attempt(name, change):
        target = p.model_dir.parent / name
        shutil.copytree(p.model_dir, target)
        (target / "commitment.json").unlink()
        change(target)
        result = p.prover.setup(target)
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

    def drop(archive, key):
        def apply(target):
            arrays = load_npz(target / archive)
            del arrays[key]
            np.savez(target / archive, **arrays)

        return apply

    def add_weights(target):
        arrays = load_npz(target / "weights.npz")
        arrays["op1.weight"] = np.zeros((4, 4, 2, 2), dtype=np.int8)
        arrays["op1.bias"] = np.zeros(4, dtype=np.int32)
        np.savez(target / "weights.npz", **arrays)

    ops = lambda j: j["operations"]  # noqa: E731
    not_its_own = "not the wiring of the declared max pooling"
    exchanged = attempt(
        "exchanged",
        edit_wiring("op1.unfold_index", lambda a: a.__setitem__(slice(40, 42), a[40:42][::-1].copy())),
    )
    assert not_its_own in exchanged
    # Op 3 pools over padding: its first window element at the first
    # position is on padding.
    assert load_npz(p.model_dir / "wiring.npz")["op3.unfold_index"][0] == -1
    assert not_its_own in attempt(
        "padding made real", edit_wiring("op3.unfold_index", lambda a: a.__setitem__(0, 0))
    )
    assert not_its_own in attempt(
        "real made padding", edit_wiring("op1.unfold_index", lambda a: a.__setitem__(10, -1))
    )
    assert not_its_own in attempt(
        "other stride", edit_json(lambda j: ops(j)[4].__setitem__("stride", [2, 2]))
    )
    attempt("other kernel", edit_json(lambda j: ops(j)[1].__setitem__("kernel", [1, 2])))
    padding = attempt(
        "padding as large as the kernel",
        edit_json(lambda j: ops(j)[1].__setitem__("padding", [2, 2])),
    )
    assert "padding must be smaller than its kernel" in padding
    attempt("a stride of zero", edit_json(lambda j: ops(j)[1].__setitem__("stride", [0, 2])))
    attempt("a shift", edit_json(lambda j: ops(j)[1].__setitem__("shift", 3)))
    attempt("unknown type", edit_json(lambda j: ops(j)[1].__setitem__("type", "max_pool3d")))
    attempt("a table of 255", edit_json(lambda j: ops(j)[1]["table"].pop()))
    attempt("no wiring", drop("wiring.npz", "op1.unfold_index"))
    attempt("weights for a pooling", add_weights)
    # Declared as a pooling, a convolution's tensors no longer fit.
    attempt("a pooling of a flat tensor", edit_json(lambda j: j["tensors"][1].__setitem__("shape", [576])))


def test_the_prover_refuses_a_witness_of_the_wrong_arrays(maxpooled):
    p = maxpooled
    honest = load_npz(p.run_dir / "witness.npz")

    def attempt(change):
        arrays = dict(honest)
        change(arrays)
        np.savez(p.run_dir / "witness.npz", **arrays)
        result = p.prover.prove(p.model_dir, p.run_dir)
        assert result.returncode == 1 and "panicked" not in result.stderr
        return result.stderr

    attempt(lambda a: a.pop("op1.arg"))
    attempt(lambda a: a.__setitem__("op1.arg", a["op1.arg"].astype(np.int8)))
    attempt(lambda a: a.__setitem__("op1.arg", a["op1.arg"][:-1]))
    attempt(lambda a: a.__setitem__("op1.d", np.zeros(144, dtype=np.int64)))
    attempt(lambda a: a.__setitem__("op0.arg", np.zeros(576, dtype=np.int64)))
    np.savez(p.run_dir / "witness.npz", **honest)
    assert p.outcome() == "accepted"


# --------------------------------------------------------------------------
# Recording, export and run
# --------------------------------------------------------------------------


def test_export_describes_a_max_pooling():
    layers = maxpooled_layers()
    description = st.export(make_maxpooled(layers), MAXPOOLED_INPUT)
    kinds = [op.kind for op in description.ops]
    assert kinds == ["conv2d", "max_pool2d", "conv2d", "max_pool2d", "max_pool2d", "linear"]
    pool = description.ops[3]
    assert isinstance(pool.layer, st.MaxPoolLayer)
    assert pool.params == st.MaxPoolParams(3, 2, 1) and pool.inputs == ("t3",)
    assert np.array_equal(pool.table, st.relu_table())
    # No activation was applied to the first pooling: the identity table.
    assert description.ops[1].layer.table is None
    assert np.array_equal(description.ops[1].table, st.identity_table())
    assert np.array_equal(
        pool.wiring["unfold_index"],
        unfold_index_by_definition((4, 6, 6), (3, 3), (2, 2), (1, 1)),
    )


def test_export_refuses_poolings_it_cannot_account_for():
    layers = maxpooled_layers()

    def flat(x):
        return st.max_pool2d(st.flatten(st.conv2d(x, layers["stem"])), 2)

    def foreign(x):
        return st.max_pool2d(st.conv2d(x, layers["stem"]) + 0, 2)

    def twice(x):
        relu = st.relu_table()
        return st.activation(st.activation(st.max_pool2d(x, 2), relu), relu)

    def too_large(x):
        return st.max_pool2d(x, 13)

    def unread(x):
        st.max_pool2d(x, 2)
        return st.max_pool2d(x, 3)

    for model in (flat, foreign, twice, too_large, unread):
        with pytest.raises(Q.QuantError):
            st.export(model, MAXPOOLED_INPUT)
    # A pooling may be a model's first layer and its last, and may read a
    # tensor something else reads too.
    def both(x):
        return st.add(st.max_pool2d(x, 3, 1, 1), x)

    description = st.export(both, (2, 4, 4))
    assert [op.kind for op in description.ops] == ["max_pool2d", "add"]
    assert description.ops[1].inputs == ("t1", "t0")
    assert st.export(lambda x: st.max_pool2d(x, 2), (2, 4, 4)).output_shape == (2, 2, 2)


def test_run_keeps_a_poolings_values_and_matches_the_reevaluation(device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    layers = maxpooled_layers()
    model = make_maxpooled(layers)
    description = st.export(model, MAXPOOLED_INPUT, device=device)
    x = random_image(np.random.default_rng(77), MAXPOOLED_INPUT)
    y, witness = st.run(model, Tensor(x, device=device), description)
    values = export_mod.evaluate_ref(description, x)
    assert np.array_equal(y.numpy(), values[-1].y)
    for ran, want, op in zip(witness.layers, values, description.ops):
        parts = ("pre", "y") + export_mod.HINT_PARTS_BY_KIND[op.kind]
        for part in parts:
            assert np.array_equal(getattr(ran, part), getattr(want, part)), (op.name, part)
    assert isinstance(witness.layers[1], export_mod.PoolValues)


def test_maxima_that_are_not_the_wirings_are_caught_at_export_and_at_run(monkeypatch):
    """The maximum is tinygrad's; the windows are the exported wiring's. If
    the two ever disagree, export refuses the description and a run refuses
    to make a witness."""
    layers = maxpooled_layers()
    model = make_maxpooled(layers)
    description = st.export(model, MAXPOOLED_INPUT)
    x = Tensor(random_image(np.random.default_rng(3), MAXPOOLED_INPUT))
    true_max = Q.max_pool_max
    # A pooling that takes one window element too few.
    monkeypatch.setattr(
        Q, "max_pool_max", lambda t, params: (true_max(t, params) - 1).maximum(-128)
    )
    with pytest.raises(Q.QuantError, match="tinygrad's maxima are not the wiring's"):
        st.run(model, x, description)
    with pytest.raises(Q.QuantError, match="export self-check failed"):
        st.export(model, MAXPOOLED_INPUT)


def test_run_refuses_a_pooling_other_than_the_one_exported():
    layers = maxpooled_layers()
    description = st.export(make_maxpooled(layers), MAXPOOLED_INPUT)
    x = Tensor(random_image(np.random.default_rng(1), MAXPOOLED_INPUT))
    st.run(make_maxpooled(layers, first=((2, 2), (2, 2), 0)), x, description)
    # Other windows of the same size, giving the same shapes.
    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(make_maxpooled(layers, first=(3, 2, 1)), x, description)

    def with_relu(x):
        relu = st.relu_table()
        h = st.conv2d(x, layers["stem"])
        h = st.activation(st.max_pool2d(h, 2), relu)
        h = st.conv2d(h, layers["body"])
        h = st.activation(st.max_pool2d(h, 3, 2, 1), relu)
        h = st.max_pool2d(h, 2, 1)
        return st.linear(st.flatten(h), layers["fc"])

    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(with_relu, x, description)

    def averaged(x):
        relu = st.relu_table()
        h = st.conv2d(x, layers["stem"])
        h = st.avg_pool2d(h, 2)
        h = st.conv2d(h, layers["body"])
        h = st.activation(st.max_pool2d(h, 3, 2, 1), relu)
        h = st.max_pool2d(h, 2, 1)
        return st.linear(st.flatten(h), layers["fc"])

    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(averaged, x, description)


# --------------------------------------------------------------------------
# The exit test: the layers of LeNet-5, from a script
# --------------------------------------------------------------------------


def load_lenet5():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "lenet5.py"
    spec = importlib.util.spec_from_file_location("lenet5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_layers_of_lenet5_are_proved_from_a_script(
    prover_binary, tmp_path, monkeypatch, parameters
):
    """The milestone 11 exit test: the layers of LeNet-5, with its two max
    poolings, on a 1 x 32 x 32 image, with nothing hand-written. It runs on
    tinygrad's default backend, as the other example scripts do."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    result = load_lenet5().main(tmp_path, parameters=parameters)
    assert result["accepted"] is True
    description = result["description"]
    assert [op.kind for op in description.ops] == [
        "conv2d",
        "max_pool2d",
        "conv2d",
        "max_pool2d",
        "linear",
        "linear",
        "linear",
    ]
    assert list(description.shapes.values()) == [
        (1, 32, 32),
        (6, 28, 28),
        (6, 14, 14),
        (16, 10, 10),
        (16, 5, 5),
        (120,),
        (84,),
        (10,),
    ]
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters
    # The two poolings have windows of one size and share a table.
    pools = [table for table in commitment["tables"] if table["kind"] == "max_pool"]
    assert pools == [{"kind": "max_pool", "ops": [1, 3], "log_size": 11, "window": 4}]
    # The pooled tensors in the proof are the maxima: the tensors the proof
    # is about, read back from disk, against the reference.
    tensors = load_npz(result["run_dir"] / "witness.npz")
    shapes = description.shapes
    for before, after in (("t1", "t2"), ("t3", "t4")):
        want = Q.max_pool2d_ref(tensors[before].reshape(shapes[before]), Q.MaxPoolParams(2))
        assert np.array_equal(tensors[after].reshape(shapes[after]), want)
        assert len(set(tensors[after].tolist())) > 10
    assert len(set(result["output"].tolist())) > 2
    # A false output is not accepted.
    wrong = result["output"].copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(
        result["commitment"],
        public_input=result["input"],
        public_output=wrong,
        proof=result["proof"],
    )
