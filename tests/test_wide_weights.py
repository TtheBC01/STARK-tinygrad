"""Quantization spec v2: weights of 9 to 16 bits, at one scale for a layer.

A weight's width changes no arithmetic: a wider weight is a larger integer
in the same sums and in the same bound. So what is held here is each int
function against its numpy reference with wide weights, the bound, what is
refused, the files, the quantizer's choice of a width for each layer, and
the prover's proofs of them: see docs/LANGUAGE_MODEL_ACCURACY.md.
"""

import json

import numpy as np
import pytest
from tinygrad import Tensor, nn

import tinystark as st
from tinystark import ptq, quantizer, real
from tinystark import quant as Q
from tinystark.real import RealOp


def weights(rng, bits, shape):
    """Integers of ``bits`` bits, with both ends of the range among them."""
    low, high = Q.int_range(bits)
    w = rng.integers(low, high + 1, size=shape)
    w.reshape(-1)[:2] = (low, high)
    return w.astype(Q.numpy_dtype(bits))


def inputs(rng, bits, shape):
    low, high = Q.int_range(bits)
    return rng.integers(low, high + 1, size=shape).astype(Q.numpy_dtype(bits))


# --------------------------------------------------------------------------
# The spec
# --------------------------------------------------------------------------


@pytest.mark.parametrize("weight_bits, input_bits, bits", [(9, 8, 8), (12, 8, 8), (16, 8, 16), (12, 12, 16), (10, 13, 8)])
def test_a_dense_layer_and_a_convolution_of_wide_weights(weight_bits, input_bits, bits):
    rng = np.random.default_rng(weight_bits * 100 + input_bits)
    widths = dict(input_bits=input_bits, bits=bits, weight_bits=weight_bits)
    weight = weights(rng, weight_bits, (5, 12))
    bias = rng.integers(-3000, 3000, size=5).astype(np.int32)
    linear = Q.LinearParams(weight, bias, 13, **widths)
    x = inputs(rng, input_bits, 12)
    want = Q.linear_ref(x, linear)
    assert want.dtype == Q.numpy_dtype(bits)
    assert np.array_equal(Q.linear(Tensor(x), linear).numpy(), want)
    # The bound is the int8 one, with the weights as large as they are.
    rows = np.abs(weight.astype(np.int64)).sum(axis=1) * Q.abs_max(input_bits) + np.abs(bias.astype(np.int64))
    assert linear.bound.abs_acc == int(rows.max())
    assert np.abs(Q.linear_accumulate_ref(x, linear)).max() <= linear.bound.abs_acc

    conv = Q.ConvParams(weights(rng, weight_bits, (4, 3, 2, 2)), bias[:4], 14, (1, 2), (1, 0), groups=2, **widths)
    x = inputs(rng, input_bits, (6, 5, 6))
    want = Q.conv2d_ref(x, conv)
    assert want.dtype == Q.numpy_dtype(bits)
    assert np.array_equal(Q.conv2d(Tensor(x), conv).numpy(), want)


def test_weights_are_held_in_their_width_and_within_it():
    bias = np.zeros(2, np.int32)
    wide = np.array([[2047, -2048, 5], [0, 1, -1]], dtype=np.int16)
    Q.LinearParams(wide, bias, 12, weight_bits=12)
    Q.ConvParams(wide.reshape(2, 3, 1, 1), bias, 12, weight_bits=12)
    # One past either end of 12 bits, which int16 holds.
    for value in (2048, -2049):
        past = wide.copy()
        past[1, 1] = value
        with pytest.raises(Q.QuantError, match="outside its width of 12 bits"):
            Q.LinearParams(past, bias, 12, weight_bits=12)
        with pytest.raises(Q.QuantError, match="outside its width of 12 bits"):
            Q.ConvParams(past.reshape(2, 3, 1, 1), bias, 12, weight_bits=12)
    # An array is of the type its width is held in: neither says the other.
    with pytest.raises(Q.QuantError, match="int16"):
        Q.LinearParams(wide.astype(np.int8), bias, 12, weight_bits=12)
    with pytest.raises(Q.QuantError, match="int8"):
        Q.LinearParams(wide, bias, 12)
    with pytest.raises(Q.QuantError, match="convolution's weight of 12 bits must be a 4-D int16"):
        Q.ConvParams(wide.astype(np.int8).reshape(2, 3, 1, 1), bias, 12, weight_bits=12)
    with pytest.raises(Q.QuantError, match="convolution's weight of 8 bits must be a 4-D int8"):
        Q.ConvParams(wide.reshape(2, 3, 1, 1), bias, 12)
    # The bound, asked by itself, holds weights to their width as a layer does.
    with pytest.raises(Q.QuantError, match="outside its width of 12 bits"):
        Q.accumulator_bound(np.array([[2048]], np.int16), np.zeros(1, np.int32), 12, weight_bits=12)
    with pytest.raises(Q.QuantError, match="weight's width"):
        Q.accumulator_bound(np.array([[1]], np.int16), np.zeros(1, np.int32), 12, weight_bits=17)
    for bits in (7, 17, "12", True, 12.0):
        with pytest.raises(Q.QuantError, match="weight's width"):
            Q.LinearParams(wide, bias, 12, weight_bits=bits)
        with pytest.raises(Q.QuantError, match="weight's width"):
            Q.ConvParams(wide.reshape(2, 3, 1, 1), bias, 12, weight_bits=bits)


def test_wide_weights_past_a_layers_bound_are_refused():
    """The bound has one budget for the weights and the input."""
    bias = np.zeros(1, np.int32)
    # 32 weights of 2,047 and an input of 16 bits: 2**31.
    wide = np.full((1, 32), 2047, dtype=np.int16)
    Q.LinearParams(wide, bias, 20, weight_bits=12)
    with pytest.raises(Q.QuantError, match="30"):
        Q.LinearParams(wide, bias, 20, weight_bits=12, input_bits=16)
    # The same layer in int8 has room for that input: 2**27.
    Q.LinearParams(np.full((1, 32), 127, dtype=np.int8), bias, 20, input_bits=16)
    # And a bias counts as before.
    with pytest.raises(Q.QuantError, match="30"):
        Q.LinearParams(wide, np.array([2**29], np.int32), 20, weight_bits=12)


def test_the_batch_evaluation_and_the_witness_take_wide_weights():
    rng = np.random.default_rng(3)
    conv = Q.ConvParams(weights(rng, 12, (4, 3, 3, 3)), np.zeros(4, np.int32), 14, padding=(1, 1), weight_bits=12)
    linear = Q.LinearParams(weights(rng, 11, (5, 64)), np.zeros(5, np.int32), 15, weight_bits=11)

    def model(x):
        return st.linear(st.flatten(st.conv2d(x, conv)), linear)

    description = st.export(model, (3, 4, 4))
    x = inputs(rng, 8, (6, 3, 4, 4))
    want = np.stack([Q.linear_ref(Q.conv2d_ref(s, conv).reshape(-1), linear) for s in x])
    assert np.array_equal(st.evaluate_batch(description, x, batch=4), want)
    y, _ = st.run(model, Tensor(x[0]), description)
    assert np.array_equal(y.numpy(), want[0])


# --------------------------------------------------------------------------
# The files
# --------------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    """A convolution of 12-bit weights, a pooling that changes nothing, and
    a dense layer of int8 weights."""
    rng = np.random.default_rng(4)
    conv = Q.ConvParams(weights(rng, 12, (2, 2, 1, 1)), np.zeros(2, np.int32), 12, weight_bits=12)
    linear = Q.LinearParams(weights(rng, 8, (3, 8)), np.zeros(3, np.int32), 8)

    def model(x):
        return st.linear(st.flatten(st.max_pool2d(st.conv2d(x, conv), 1)), linear)

    description = st.export(model, (2, 2, 2))
    description.write(tmp_path / "m")
    return description, tmp_path / "m"


def test_a_model_with_wide_weights_is_of_v2_and_says_their_width(written):
    description, directory = written
    assert description.spec_id == "tinystark-quant-v2"
    contents = json.loads((directory / "model.json").read_text())
    assert contents["quantization"] == "tinystark-quant-v2"
    # Only the layer whose weights are wide says a width.
    assert [op.get("weight_bits") for op in contents["operations"]] == [12, None, None]
    with np.load(directory / "weights.npz") as arrays:
        assert arrays["op0.weight"].dtype == np.int16 and arrays["op2.weight"].dtype == np.int8
        assert arrays["op0.bias"].dtype == np.int32
    read = st.ModelDescription.read(directory)
    assert read.spec_id == description.spec_id
    assert [op.params.weight_bits for op in read.ops if op.kind != "max_pool2d"] == [12, 8]
    assert np.array_equal(read.ops[0].params.weight, description.ops[0].params.weight)


def test_a_model_without_wide_weights_is_described_as_it_was(tmp_path):
    rng = np.random.default_rng(5)
    narrow = Q.ConvParams(weights(rng, 8, (2, 2, 1, 1)), np.zeros(2, np.int32), 8)
    wide_output = Q.ConvParams(weights(rng, 8, (2, 2, 1, 1)), np.zeros(2, np.int32), 1, bits=12)
    norm = Q.LayerNormParams.wide_of(np.array([40, -40], np.int32), 2, 12)
    for model, spec in [
        (lambda x: st.conv2d(x, narrow), "tinystark-quant-v0"),
        (lambda x: st.layer_norm(st.conv2d(x, wide_output), norm), "tinystark-quant-v1"),
    ]:
        description = st.export(model, (2, 2, 2))
        description.write(tmp_path / spec)
        contents = json.loads((tmp_path / spec / "model.json").read_text())
        assert description.spec_id == contents["quantization"] == spec
        assert not any("weight_bits" in op for op in contents["operations"])


def _rewrite(directory, change):
    path = directory / "model.json"
    contents = json.loads(path.read_text())
    with np.load(directory / "weights.npz") as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    change(contents, arrays)
    path.write_text(json.dumps(contents))
    np.savez(directory / "weights.npz", **arrays)


def _beyond(c, w):
    w["op0.weight"] = w["op0.weight"].copy()
    w["op0.weight"].reshape(-1)[0] = 2048


def _all_int8(c, w):
    c["operations"][0].pop("weight_bits")
    w["op0.weight"] = (w["op0.weight"] // 16).astype(np.int8)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c, w: c["operations"][0].update(weight_bits=8), "weight_bits"),
        (lambda c, w: c["operations"][0].update(weight_bits=17), "weight_bits"),
        (lambda c, w: c["operations"][0].update(weight_bits="12"), "weight_bits"),
        (lambda c, w: c["operations"][0].update(weight_bits=True), "weight_bits"),
        # An int16 array with no width stated, and an int8 one with a width.
        (lambda c, w: c["operations"][0].pop("weight_bits"), "int8"),
        (lambda c, w: c["operations"][2].update(weight_bits=12), "int16"),
        # A narrower width than the weights have: int16 does not say which.
        (lambda c, w: c["operations"][0].update(weight_bits=11), "outside its width of 11 bits"),
        (_beyond, "outside its width of 12 bits"),
        (lambda c, w: c["operations"][1].update(weight_bits=12), "only a dense layer, a convolution or an argmax"),
        (lambda c, w: c.update(quantization="tinystark-quant-v1"), "tinystark-quant-v2"),
        (lambda c, w: c.update(quantization="tinystark-quant-v0"), "tinystark-quant-v2"),
        (lambda c, w: c.update(quantization="tinystark-quant-v3"), "quantization"),
        (_all_int8, "has a weight wider than 8 bits"),
    ],
)
def test_a_files_weights_must_be_of_the_width_it_states(written, change, message):
    _, directory = written
    _rewrite(directory, change)
    with pytest.raises(Q.QuantError, match=message):
        st.ModelDescription.read(directory)


def test_the_unchanged_file_reads(written):
    """So that the refusals above are of the change, and not of the rewriting."""
    _, directory = written
    _rewrite(directory, lambda c, w: None)
    st.ModelDescription.read(directory)


# --------------------------------------------------------------------------
# Choosing a width
# --------------------------------------------------------------------------


def test_a_layer_quantized_to_wide_weights():
    rng = np.random.default_rng(6)
    weight = rng.standard_t(2, size=(4, 30)) * 0.05
    bias = rng.normal(size=4)
    narrow = ptq.quantize_layer(weight, bias, 5, 3.0)
    wide = ptq.quantize_layer(weight, bias, 5, 3.0, weight_bits=12)
    assert narrow.weight.dtype == np.int8 and narrow.weight_bits == 8
    assert wide.weight.dtype == np.int16 and wide.weight_bits == 12
    # Four bits more of weight: four more of scale, and of shift.
    assert (wide.f_w, wide.shift, wide.f_y) == (narrow.f_w + 4, narrow.shift + 4, narrow.f_y)
    assert np.abs(wide.weight).max() <= 2047 < 2 * np.abs(wide.weight).max()
    # Rounded to nearest at its scale, and the bias at the accumulator's.
    assert np.abs(wide.weight * 2.0**-wide.f_w - weight).max() <= 2.0 ** -(wide.f_w + 1)
    assert np.array_equal(wide.bias, np.rint(bias * 2.0 ** (wide.f_w + 5)).astype(np.int32))
    with pytest.raises(Q.QuantError, match="width"):
        ptq.quantize_layer(weight, bias, 5, 3.0, weight_bits=17)


def _op(kind, inputs, **rest):
    return RealOp(kind=kind, inputs=inputs, shape=(4, 1, 1), **rest)


def test_a_layers_weights_are_as_wide_as_its_bound_has_room_for(monkeypatch):
    # Rows of 128 weights of 1.0, which 12 bits hold as 1,024 each: 2**17.
    # One weight is not a power of two, so that int8 does not hold them all.
    large = np.full((4, 128, 1, 1), 1.0)
    large[0, 0] = 0.3
    op = _op("conv2d", (0,), weight=large, bias=np.zeros(4))
    # Reading int8 there is room for all 12 bits. Reading a wide tensor the
    # bound is shared: 12 bits of input leave 11 of weight, and 14 leave 9.
    assert quantizer._weight_bits(op, 8, 12, {}) == 12
    assert quantizer._weight_bits(op, 12, 12, {}) == 11
    assert quantizer._weight_bits(op, 14, 12, {}) == 9
    assert quantizer._weight_bits(op, 16, 12, {}) == 8
    assert quantizer._weight_bits(op, 16, 8, {}) == 8
    # What it reads is narrowed for the weights' sake, but not below 12 bits.
    assert quantizer._reader_bits(op, 16) == 15
    assert quantizer._reader_bits(op, 16, weight_bits=12) == 12
    assert quantizer._reader_bits(op, 11, weight_bits=12) == 11
    monkeypatch.setattr(quantizer, "WIDE_WEIGHT_INPUT_BITS", 10)
    assert quantizer._reader_bits(op, 16, weight_bits=12) == 11
    monkeypatch.setattr(quantizer, "WIDE_WEIGHT_INPUT_BITS", 16)
    assert quantizer._reader_bits(op, 16, weight_bits=12) == 15


def test_weights_int8_holds_exactly_stay_int8():
    """A convolution that multiplies by a power of two, as the one that
    negates a tensor for an RMS normalization."""
    twice = _op("conv2d", (0,), weight=np.full((4, 1, 1, 1), -2.0), bias=np.zeros(4))
    assert quantizer._weight_bits(twice, 8, 12, {}) == 8
    assert quantizer._reader_bits(twice, 16, weight_bits=12) == quantizer._reader_bits(twice, 16)
    nearly = _op("conv2d", (0,), weight=np.full((4, 1, 1, 1), -2.001), bias=np.zeros(4))
    assert quantizer._weight_bits(nearly, 8, 12, {}) == 12


class HeavyTailed:
    """A small network whose dense layer has a few weights far larger than
    the rest, as a language model's have, and a convolution by a power of
    two."""

    def __init__(self):
        rng = np.random.default_rng(7)

        def heavy(*shape):
            return Tensor((rng.standard_t(2, size=shape) * 0.05).astype(np.float32)).realize()

        # Every number is from the one seeded generator: tinygrad's own
        # start-up weights depend on what ran before.
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.stem.weight, self.stem.bias = heavy(8, 3, 3, 3), heavy(8)
        self.double = nn.Conv2d(8, 8, 1, groups=8, bias=False)
        self.double.weight = Tensor.full((8, 1, 1, 1), 2.0).contiguous().realize()
        self.hidden, self.last = nn.Linear(8 * 16, 12), nn.Linear(12, 5)
        self.hidden.weight, self.hidden.bias = heavy(12, 128), heavy(12)
        self.last.weight, self.last.bias = heavy(5, 12), heavy(5)

    def __call__(self, x):
        h = real.conv2d(real.relu(real.conv2d(x, self.stem)), self.double)
        return real.linear(real.relu(real.linear(real.flatten(h), self.hidden)), self.last)


@pytest.fixture(scope="module")
def heavy():
    net = HeavyTailed()
    samples = np.random.default_rng(8).normal(size=(64, 3, 4, 4)).astype(np.float32)
    return net, samples


def test_a_model_quantized_with_wide_weights(heavy, tmp_path):
    net, samples = heavy
    narrow = st.quantize(net, samples)
    wide = st.quantize(net, samples, weight_bits=12)
    layers = [op for op in wide.description.ops if op.kind in ("conv2d", "linear")]
    # The doubling stays int8; the others have 12 bits.
    assert [op.params.weight_bits for op in layers] == [12, 8, 12, 12]
    assert [t.weight_bits for t in wide.report.tensors if t.kind in ("conv2d", "linear")] == [12, 8, 12, 12]
    assert wide.description.spec_id == "tinystark-quant-v2"
    assert narrow.description.spec_id == "tinystark-quant-v0"
    assert all(op.params.weight_bits == 8 for op in narrow.description.ops if op.kind in ("conv2d", "linear"))
    # It follows the real model more closely.
    want = net(Tensor(samples)).numpy()

    def error(quantized):
        got = quantized.to_real(quantized.evaluate(quantized.to_input(samples)))
        return float(np.sqrt(np.square(got - want).mean()))

    assert error(wide) < 0.5 * error(narrow), (error(wide), error(narrow))
    wide.save(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "quantized.json").read_text())
    assert [t.get("weight_bits") for t in saved["report"]["tensors"] if t["kind"] in ("conv2d", "linear")] == [12, None, 12, 12]
    again = st.load_quantized(tmp_path / "saved")
    assert again.scales == wide.scales and again.description.spec_id == "tinystark-quant-v2"
    assert [t.weight_bits for t in again.report.tensors] == [t.weight_bits for t in wide.report.tensors]
    x = wide.to_input(samples)
    assert np.array_equal(again.evaluate(x), wide.evaluate(x))


def test_asking_for_int8_weights_changes_nothing(heavy):
    net, samples = heavy
    plain, asked = st.quantize(net, samples), st.quantize(net, samples, weight_bits=8)
    assert plain.scales == asked.scales
    for a, b in zip(plain.description.ops, asked.description.ops):
        if a.kind in ("conv2d", "linear"):
            assert a.params.weight.dtype == b.params.weight.dtype == np.int8
            assert np.array_equal(a.params.weight, b.params.weight)
            assert np.array_equal(a.params.bias, b.params.bias)
            assert (a.params.shift, a.params.weight_bits) == (b.params.shift, b.params.weight_bits)


def test_a_weight_width_is_8_to_16_bits(heavy):
    net, samples = heavy
    for bits in (7, 17, "12"):
        with pytest.raises(Q.QuantError, match="weight_bits"):
            st.quantize(net, samples, weight_bits=bits)


def test_a_layer_the_spec_refuses_at_one_width_gets_the_next_down():
    """The quantizer's estimate of the bound leaves out the bias. A layer
    whose bias fills the bound at 12 bits is given narrower weights, not
    refused."""
    rng = np.random.default_rng(9)
    layer = nn.Linear(6, 3)
    layer.weight = Tensor((rng.uniform(-1, 1, size=(3, 6))).astype(np.float32))
    layer.bias = Tensor(np.array([12000.0, -5.0, 3.0], dtype=np.float32))
    samples = rng.uniform(-1, 1, size=(32, 6)).astype(np.float32)
    quantized = st.quantize(lambda x: real.linear(x, layer), samples, weight_bits=12)
    params = quantized.description.ops[0].params
    assert 8 < params.weight_bits < 12
    assert params.weight.dtype == np.int16 and np.abs(params.weight).max() < 2 ** (params.weight_bits - 1)


# --------------------------------------------------------------------------
# The prover
# --------------------------------------------------------------------------


def _proved(model, shape, x, tmp_path, prover):
    description = st.export(model, shape)
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    y, witness = st.run(model, Tensor(x), description)
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    return description, commitment, y.numpy().reshape(-1), proof


def wide_weight_model(seed=10):
    """A convolution of 12-bit weights in two groups, a pooling, a dense
    layer of 16-bit weights and one of int8 weights."""
    rng = np.random.default_rng(seed)
    conv = Q.ConvParams(weights(rng, 12, (4, 1, 3, 3)), np.array([5, -9, 0, 2000], np.int32), 13, padding=(1, 1), groups=2, weight_bits=12)
    hidden = Q.LinearParams(weights(rng, 16, (6, 16)), np.zeros(6, np.int32), 17, weight_bits=16)
    last = Q.LinearParams(weights(rng, 8, (3, 6)), np.array([1, 2, 3], np.int32), 6)

    def model(x):
        h = st.max_pool2d(st.conv2d(x, conv), 2)
        return st.linear(st.linear(st.flatten(h), hidden), last)

    return model, (2, 4, 4)


def test_the_prover_proves_a_model_with_wide_weights(prover_binary, tmp_path):
    from test_independent_reader import evaluate

    model, shape = wide_weight_model()
    prover = st.Prover(prover_binary)
    x = inputs(np.random.default_rng(11), 8, shape)
    description, commitment, want, proof = _proved(model, shape, x, tmp_path, prover)
    assert description.spec_id == "tinystark-quant-v2"
    assert json.loads(commitment.read_text())["quantization"] == "tinystark-quant-v2"
    # What the files say, to a reader that shares no code with the package.
    assert evaluate(tmp_path / "model", x.reshape(-1).tolist()) == want.tolist()
    for output, accepted in [(want, True), (want ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted
    other = x.copy()
    other[0, 0, 0] ^= 1
    assert not st.verify(commitment, public_input=other, public_output=want, proof=proof, prover=prover)
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)


def test_a_proof_of_other_weights_of_the_same_width_is_refused(prover_binary, tmp_path):
    """Two models that differ in one 12-bit weight have two commitments, and
    a proof under one is none under the other."""
    prover = st.Prover(prover_binary)
    rng = np.random.default_rng(12)
    weight = weights(rng, 12, (3, 8))
    x = inputs(rng, 8, 8)
    made = []
    for k, change in enumerate([0, 1]):
        other = weight.copy()
        other[1, 4] = 100 + change
        params = Q.LinearParams(other, np.zeros(3, np.int32), 12, weight_bits=12)
        made.append(_proved(lambda h, params=params: st.linear(h, params), (8,), x, tmp_path / str(k), prover))
    (_, first, y0, proof0), (_, second, y1, proof1) = made
    roots = [json.loads(c.read_text())["preprocessed_root"] for c in (first, second)]
    assert roots[0] != roots[1]
    assert st.verify(first, public_input=x, public_output=y0, proof=proof0, prover=prover)
    assert st.verify(second, public_input=x, public_output=y1, proof=proof1, prover=prover)
    for output in (y0, y1):
        assert not st.verify(first, public_input=x, public_output=output, proof=proof1, prover=prover)
        assert not st.verify(second, public_input=x, public_output=output, proof=proof0, prover=prover)
    # Each commitment is its own model's and not the other's.
    assert st.check_commitment(first, tmp_path / "0" / "model", prover=prover)
    assert not st.check_commitment(first, tmp_path / "1" / "model", prover=prover)


def _wider(c, w):
    """Every weight of the 12-bit convolution made a weight of 13 bits."""
    w["op0.weight"] = w["op0.weight"].copy()
    w["op0.weight"].reshape(-1)[0] = 4095
    c["operations"][0]["weight_bits"] = 13


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c, w: c["operations"][0].update(weight_bits=8), "weight_bits is 9 to 16, not 8"),
        (lambda c, w: c["operations"][0].update(weight_bits=17), "weight_bits is 9 to 16, not 17"),
        (lambda c, w: c["operations"][0].update(weight_bits="12"), "invalid type"),
        (lambda c, w: c["operations"][0].update(weight_bits=-12), "invalid value"),
        # An int16 array with no width stated, and an int8 one with a width.
        (lambda c, w: c["operations"][0].pop("weight_bits"), "has element type I16, expected I8"),
        (lambda c, w: c["operations"][2].update(weight_bits=12), "has element type I8, expected I16"),
        # A narrower width than the weights have: int16 does not say which.
        (lambda c, w: c["operations"][0].update(weight_bits=11), "is outside its width of 11 bits"),
        (_beyond, "the weight 2048 is outside its width of 12 bits"),
        (lambda c, w: c["operations"][1].update(weight_bits=12), "unknown field `weight_bits`"),
        (lambda c, w: c.update(quantization="tinystark-quant-v1"), "weights wider than 8 bits are of"),
        (lambda c, w: c.update(quantization="tinystark-quant-v0"), "weights wider than 8 bits are of"),
        (lambda c, w: c.update(quantization="tinystark-quant-v3"), "this prover reads"),
        (_all_int8, "without a weight wider than 8 bits is of \"tinystark-quant-v0\""),
    ],
)
def test_the_prover_refuses_files_whose_weights_are_not_of_the_width_stated(change, message, written, prover_binary):
    _, directory = written
    _rewrite(directory, change)
    result = st.Prover(prover_binary).setup(directory)
    assert result.returncode != 0 and message in result.stderr, result.stderr


def test_the_prover_takes_the_unchanged_file_and_a_width_changed_with_its_weights(written, prover_binary):
    """So that the refusals above are of the change, and not of the
    rewriting; and a width the weights fit is the model's, whichever it is."""
    _, directory = written
    _rewrite(directory, lambda c, w: None)
    assert st.Prover(prover_binary).setup(directory).returncode == 0
    first = json.loads((directory / "commitment.json").read_text())
    _rewrite(directory, _wider)
    result = st.Prover(prover_binary).setup(directory)
    assert result.returncode == 0, result.stderr
    second = json.loads((directory / "commitment.json").read_text())
    assert second["quantization"] == "tinystark-quant-v2"
    assert second["preprocessed_root"] != first["preprocessed_root"]


def test_a_quantized_model_with_wide_weights_is_proved(heavy, prover_binary, tmp_path):
    net, samples = heavy
    prover = st.Prover(prover_binary)
    quantized = st.quantize(net, samples, weight_bits=12)
    description = quantized.description
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    assert json.loads(commitment.read_text())["quantization"] == "tinystark-quant-v2"
    x = quantized.to_input(samples[:1])[0]
    y, witness = st.run(quantized.model, Tensor(x), description)
    assert np.array_equal(y.numpy(), quantized.evaluate(x[None])[0])
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    want = y.numpy().reshape(-1)
    for output, accepted in [(want, True), (want ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted


def test_a_chain_with_wide_weights_is_set_up_proved_and_verified(prover_binary, tmp_path):
    """Cut after the pooling: the first segment has the 12-bit convolution
    and the second the 16-bit dense layer. Each is of v2, and so is the
    chain."""
    model, shape = wide_weight_model(13)
    prover = st.Prover(prover_binary)
    description = st.export(model, shape)
    chain = st.segment(description, cuts=[st.cuts(description)[1]])
    assert len(chain.segments) == 2
    assert [part.spec_id for part in chain.segments] == ["tinystark-quant-v2"] * 2
    commitment = st.setup(chain, tmp_path / "model", parameters="insecure-test", prover=prover)
    assert json.loads(commitment.read_text())["quantization"] == "tinystark-quant-v2"
    x = inputs(np.random.default_rng(14), 8, shape)
    y = st.run_chain(chain, x, tmp_path / "run").numpy().reshape(-1)
    whole, _ = st.run(model, Tensor(x), description)
    assert np.array_equal(y, whole.numpy().reshape(-1))
    proof = st.prove_chain(tmp_path / "model", tmp_path / "run", prover=prover)
    for output, accepted in [(y, True), (y ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)
