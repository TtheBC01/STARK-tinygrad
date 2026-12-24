"""The argmax: a model's last layer, where its output is a choice.

In a model of real numbers, `real.argmax(real.conv2d(x, layer), axis=1)`, as
tinygrad writes it. In the integer model the two are one layer: a dense layer
at each position, with no rescale, and for each position the index of the
largest of its sums, the lowest among equals. For a language model, the token
it picks (`docs/LANGUAGE_MODELS.md`, step 3). Here the int function against
its reference and against tinygrad's own argmax, the rule for equals, what is
refused, the files, the batch evaluation, a chain, and the quantizer. The
prover does not take it yet.
"""

import json
import shutil

import numpy as np
import pytest
from tinygrad import Tensor, nn

import tinystark as st
from tinystark import quant as Q
from tinystark import quantizer, real


def params_of(rng, choices=9, channels=6, weight_bits=8, input_bits=8, ties=True):
    """An argmax with two rows alike, of weights larger than the others',
    so that every position has a tie between two indices and at many it is
    for the largest."""
    low, high = Q.int_range(weight_bits)
    weight = rng.integers(low // 8, high // 8 + 1, size=(choices, channels))
    bias = rng.integers(-500, 500, size=choices).astype(np.int32)
    if ties:
        weight[1] = rng.integers(low, high + 1, size=channels)
        weight[choices - 2], bias[choices - 2] = weight[1], bias[1]
    weight = weight.astype(Q.numpy_dtype(weight_bits))
    return Q.ArgmaxParams(weight, bias, input_bits=input_bits, weight_bits=weight_bits)


def values(rng, bits, shape):
    low, high = Q.int_range(bits)
    return rng.integers(low, high + 1, size=shape).astype(Q.numpy_dtype(bits))


def by_hand(x, params):
    """The definition, a place and an output at a time, in Python's own
    integers: an output takes the place of the best so far only by being
    strictly larger, so of equals the first stays."""
    channels, places = x.shape[0], x.shape[1] * x.shape[2]
    flat = x.reshape(channels, places).tolist()
    weight, bias = params.weight.tolist(), params.bias.tolist()
    out = []
    for p in range(places):
        best, best_sum = None, None
        for o, row in enumerate(weight):
            total = bias[o] + sum(w * flat[c][p] for c, w in enumerate(row))
            if best is None or total > best_sum:
                best, best_sum = o, total
        out.append(best)
    return out


# --------------------------------------------------------------------------
# The spec
# --------------------------------------------------------------------------


@pytest.mark.parametrize("weight_bits, input_bits", [(8, 8), (12, 8), (8, 12), (16, 9)])
def test_an_argmax_is_the_lowest_index_among_the_largest_sums(device, weight_bits, input_bits):
    rng = np.random.default_rng(weight_bits * 100 + input_bits)
    params = params_of(rng, weight_bits=weight_bits, input_bits=input_bits)
    x = values(rng, input_bits, (6, 3, 4))
    want = by_hand(x, params)
    got = Q.argmax_ref(x, params)
    # One id for each place, in the shape tinygrad's argmax gives.
    assert got.dtype == np.int32 and got.shape == (3, 4) and got.reshape(-1).tolist() == want
    # The two rows alike make ties, and some are at the top: there the lower
    # index is the one chosen.
    acc = Q.argmax_accumulate_ref(x, params)
    tied = (acc == acc.max(axis=0)).sum(axis=0) > 1
    assert tied.any() and set(got.reshape(-1)[tied].tolist()) == {1}
    ours = Q.argmax(Tensor(x, device=device), params)
    assert ours.shape == (3, 4) and str(ours.dtype) == "dtypes.int"
    assert ours.numpy().reshape(-1).tolist() == want
    sums = Q.argmax_accumulate(Tensor(x, device=device), params)
    assert np.array_equal(sums.numpy(), acc)
    # It is tinygrad's argmax of the sums, ties and shape and type.
    theirs = sums.reshape(-1, 3, 4).argmax(axis=0)
    assert theirs.shape == ours.shape and theirs.dtype == ours.dtype
    assert np.array_equal(theirs.numpy(), ours.numpy())
    assert np.abs(acc).max() <= params.abs_acc


def test_every_score_equal_gives_the_first(device):
    params = Q.ArgmaxParams(np.zeros((5, 3), np.int8), np.full(5, 7, np.int32))
    x = values(np.random.default_rng(0), 8, (3, 1, 4))
    assert Q.argmax_ref(x, params).tolist() == [[0, 0, 0, 0]]
    assert Q.argmax(Tensor(x, device=device), params).numpy().tolist() == [[0, 0, 0, 0]]


def test_the_bound_is_the_accumulators_alone():
    """Below 2**29, with no rescale's rounding to leave room for."""
    bias = np.zeros(2, np.int32)
    # 128 * 127 * 33026 is 2**29 less 256.
    fits = Q.ArgmaxParams(np.full((2, 33026), 127, np.int8), bias)
    assert fits.abs_acc == 128 * 127 * 33026 < 2**29
    assert fits.difference_bits == 30
    with pytest.raises(Q.QuantError, match="2\\*\\*29"):
        Q.ArgmaxParams(np.full((2, 33027), 127, np.int8), bias)
    # The bias counts, and so do the input's and the weights' widths.
    with pytest.raises(Q.QuantError, match="2\\*\\*29"):
        Q.ArgmaxParams(np.ones((2, 4), np.int8), np.array([2**29, 0], np.int32))
    with pytest.raises(Q.QuantError, match="2\\*\\*29"):
        Q.ArgmaxParams(np.full((2, 600), 127, np.int8), bias, input_bits=16)
    wide = np.full((2, 4096), 2047, np.int16)
    with pytest.raises(Q.QuantError, match="2\\*\\*29"):
        Q.ArgmaxParams(wide, bias, weight_bits=12)
    small = Q.ArgmaxParams(np.array([[3, -4], [1, 2]], np.int8), np.array([10, -50], np.int32))
    assert small.abs_acc == 128 * 7 + 10 and small.difference_bits == (2 * 906).bit_length()


def test_what_an_argmax_is_made_of_is_checked():
    bias = np.zeros(3, np.int32)
    weight = np.ones((3, 4), np.int8)
    for bad, message in [
        (dict(weight=weight[:1], bias=bias[:1]), "two outputs or more"),
        (dict(weight=weight.astype(np.int16), bias=bias), "int8"),
        (dict(weight=weight, bias=bias, weight_bits=12), "int16"),
        (dict(weight=np.full((3, 4), 2048, np.int16), bias=bias, weight_bits=12), "outside its width"),
        (dict(weight=weight, bias=bias.astype(np.int64)), "bias"),
        (dict(weight=weight, bias=bias, input_bits=7), "input's width"),
        (dict(weight=weight, bias=bias, weight_bits=17), "weight's width"),
    ]:
        with pytest.raises(Q.QuantError, match=message):
            Q.ArgmaxParams(**bad)
    params = Q.ArgmaxParams(weight, bias)
    assert (params.choices, params.channels) == (3, 4)
    assert params.output_shape((4, 2, 5)) == (2, 5)
    with pytest.raises(Q.QuantError, match="cannot read"):
        params.output_shape((5, 2, 5))
    with pytest.raises(Q.QuantError, match="cannot read"):
        params.output_shape((4, 10))
    # As many scores as a table has rows, and no more.
    assert params.output_shape((4, 1, (1 << 26) // 3)) == (1, (1 << 26) // 3)
    with pytest.raises(Q.QuantError, match="scores"):
        params.output_shape((4, 1, (1 << 26) // 3 + 1))


# --------------------------------------------------------------------------
# In a model
# --------------------------------------------------------------------------


def a_model(seed=1, weight_bits=8):
    rng = np.random.default_rng(seed)
    conv = Q.ConvParams(values(rng, 8, (6, 4, 1, 1)), np.zeros(6, np.int32), 7)
    choice = params_of(rng, weight_bits=weight_bits)

    def model(x):
        return st.argmax(st.conv2d(x, conv), choice)

    return model, (4, 1, 5), conv, choice


def test_a_model_that_ends_in_an_argmax_is_exported():
    model, shape, conv, choice = a_model()
    description = st.export(model, shape)
    assert [op.kind for op in description.ops] == ["conv2d", "argmax"]
    assert description.choices == 9 and description.output_shape == (1, 5)
    assert description.spec_id == "tinystark-quant-v0"
    assert st.export(a_model(weight_bits=12)[0], shape).spec_id == "tinystark-quant-v2"
    # A model that does not end in one has none.
    assert st.export(lambda x: st.conv2d(x, conv), shape).choices is None


def test_an_argmax_is_a_models_last_layer():
    model, shape, conv, choice = a_model()
    back = Q.ConvParams(np.ones((2, 6, 1, 1), np.int8), np.zeros(2, np.int32), 4)
    for after, message in [
        # Its ids are not a tensor any layer reads.
        (lambda x, h, ids: st.flatten(ids), "cannot follow an argmax"),
        (lambda x, h, ids: st.activation(ids, Q.relu_table()), "cannot follow an argmax"),
        # And no layer comes after it, whatever that layer reads.
        (lambda x, h, ids: st.conv2d(h, back), "cannot follow an argmax"),
        (lambda x, h, ids: st.concat([h, h], axis="channels"), "cannot follow an argmax"),
        (lambda x, h, ids: st.argmax(h, choice), "cannot follow an argmax"),
    ]:
        def longer(x, after=after):
            h = st.conv2d(x, conv)
            return after(x, h, st.argmax(h, choice))

        with pytest.raises(Q.QuantError, match=message):
            st.export(longer, shape)
    # What it reads is of the width it was made for, and of its channels.
    with pytest.raises(Q.QuantError, match="bits"):
        st.export(lambda x: st.argmax(st.conv2d(x, conv), params_of(np.random.default_rng(0), input_bits=12)), shape)
    with pytest.raises(Q.QuantError, match="cannot read"):
        st.export(lambda x: st.argmax(x, choice), shape)
    # A description cannot have one anywhere but last: here both read the
    # model's input, so nothing else is wrong with it.
    from tinystark.export import OpDescription

    choosing = OpDescription(name="op0", input="t0", output="t1", layer=Q.ArgmaxLayer(choice))
    reads_input = Q.ConvParams(np.ones((2, 6, 1, 1), np.int8), np.zeros(2, np.int32), 4)
    after = OpDescription(name="op1", input="t0", output="t2", layer=Q.ConvLayer(reads_input))
    st.ModelDescription(ops=(after, choosing), input_shape=(6, 1, 5))
    with pytest.raises(Q.QuantError, match="last operation"):
        st.ModelDescription(ops=(choosing, after), input_shape=(6, 1, 5))


def test_the_batch_evaluation_and_a_run_give_the_references_ids(device):
    model, shape, conv, choice = a_model(seed=3, weight_bits=12)
    description = st.export(model, shape, device=device)
    x = values(np.random.default_rng(4), 8, (5, *shape))
    want = np.stack([Q.argmax_ref(Q.conv2d_ref(sample, conv), choice) for sample in x])
    for batch in (1, 2, 5):
        got = st.evaluate_batch(description, x, batch=batch, device=device)
        assert got.dtype == np.int32 and np.array_equal(got, want)
    y, witness = st.run(model, Tensor(x[0], device=device), description)
    assert np.array_equal(y.numpy(), want[0])
    assert np.array_equal(witness.output, want[0].reshape(-1))
    # Its accumulators are the reference's, an output at a time.
    acc = Q.argmax_accumulate_ref(Q.conv2d_ref(x[0], conv), choice)
    assert np.array_equal(witness.layers[-1].acc, acc.reshape(-1))


def test_a_run_whose_ids_are_not_the_references_is_refused(monkeypatch):
    """The witness's ids are tinygrad's, and its accumulators too. The
    reference must find those ids in those accumulators."""
    model, shape, conv, choice = a_model()
    description = st.export(model, shape)
    x = Tensor(values(np.random.default_rng(11), 8, shape))
    st.run(model, x, description)
    monkeypatch.setattr(Q, "argmax_of_ref", lambda acc: np.zeros(acc.shape[1], np.int32) + 8)
    with pytest.raises(Q.QuantError, match="not the spec's"):
        st.run(model, x, description)


def test_a_model_must_give_int8_or_an_argmaxs_ids():
    """`export` takes a model whose last tensor is int8, or ids from a top
    choice, and no other."""
    model, shape, conv, choice = a_model()
    wide = Q.ConvParams(conv.weight, conv.bias, 1, bits=12)
    with pytest.raises(Q.QuantError, match="int8, or the ids"):
        st.export(lambda x: st.conv2d(x, wide), shape)
    st.export(model, shape)


def test_a_run_of_another_argmax_is_refused():
    model, shape, conv, choice = a_model()
    description = st.export(model, shape)
    other = Q.ArgmaxParams(choice.weight, choice.bias + 1)
    with pytest.raises(Q.QuantError, match="ran differently"):
        st.run(lambda x: st.argmax(st.conv2d(x, conv), other), Tensor(np.zeros(shape, np.int8)), description)


# --------------------------------------------------------------------------
# The files
# --------------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    model, shape, conv, choice = a_model(seed=5, weight_bits=12)
    description = st.export(model, shape)
    description.write(tmp_path / "m")
    return description, tmp_path / "m", model, shape


def test_the_files_of_an_argmax(written, tmp_path):
    from test_independent_reader import evaluate

    description, directory, model, shape = written
    contents = json.loads((directory / "model.json").read_text())
    assert contents["operations"][1] == {
        "name": "op1", "type": "argmax", "input": "t1", "output": "t2", "weight_bits": 12,
    }  # fmt: skip
    # What it writes says how many it chose among, and has no scale or width.
    assert contents["tensors"][2] == {"name": "t2", "shape": [1, 5], "choices": 9}
    assert "choices" not in contents["tensors"][0] and "choices" not in contents["tensors"][1]
    with np.load(directory / "weights.npz") as arrays:
        assert arrays["op1.weight"].dtype == np.int16 and arrays["op1.weight"].shape == (9, 6)
        assert arrays["op1.bias"].dtype == np.int32
    read = st.ModelDescription.read(directory)
    assert read.choices == 9 and read.ops[1].params == description.ops[1].params
    # A reader that shares no code with the package finds the same ids.
    x = values(np.random.default_rng(6), 8, shape)
    y, witness = st.run(model, Tensor(x), read)
    assert evaluate(directory, x.reshape(-1).tolist()) == y.numpy().reshape(-1).tolist()
    # The run's files: ids as int32, the accumulators, and no saturated value.
    witness.write(tmp_path / "run", read)
    with np.load(tmp_path / "run" / "witness.npz") as arrays:
        assert arrays["t2"].dtype == np.int32 and arrays["t2"].tolist() == y.numpy().reshape(-1).tolist()
        assert arrays["op1.acc"].dtype == np.int64 and arrays["op1.acc"].shape == (9 * 5,)
        assert not any(name.startswith("op1.") and name != "op1.acc" for name in arrays.files)
    with np.load(tmp_path / "run" / "io.npz") as arrays:
        assert arrays["t2"].dtype == np.int32 and arrays["t2"].tolist() == y.numpy().reshape(-1).tolist()


def test_a_model_without_an_argmax_is_written_as_it_was(tmp_path):
    model, shape, conv, choice = a_model()
    st.export(lambda x: st.conv2d(x, conv), shape).write(tmp_path)
    contents = json.loads((tmp_path / "model.json").read_text())
    assert not any("choices" in tensor for tensor in contents["tensors"])
    assert all("scale" in tensor for tensor in contents["tensors"])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: c["tensors"][2].update(choices=8), "says so"),
        (lambda c: c["tensors"][2].update(choices="9"), "an integer"),
        (lambda c: c["tensors"][2].update(choices=True), "an integer"),
        (lambda c: c["tensors"][2].update(scale=0), "no scale or width"),
        (lambda c: c["tensors"][2].update(bits=12), "no scale or width"),
        (lambda c: (c["tensors"][2].pop("choices"), c["tensors"][2].update(scale=0)), "says so"),
        (lambda c: c["tensors"][1].update(choices=9), "no scale or width"),
        (lambda c: (c["tensors"][1].pop("scale"), c["tensors"][1].update(choices=9)), "only the tensor an argmax writes"),
        (lambda c: c["operations"][1].update(shift=3), "no shift and no table"),
        (lambda c: c["operations"][1].update(table=list(range(-128, 128))), "no shift and no table"),
        (lambda c: c["operations"][1].update(weight_bits=8), "weight_bits"),
        (lambda c: c["operations"][1].pop("weight_bits"), "int8"),
        (lambda c: c.update(quantization="tinystark-quant-v1"), "tinystark-quant-v2"),
    ],
)
def test_a_files_argmax_must_be_what_the_spec_has(written, change, message):
    _, directory, _, _ = written
    path = directory / "model.json"
    contents = json.loads(path.read_text())
    change(contents)
    path.write_text(json.dumps(contents))
    with pytest.raises(Q.QuantError, match=message):
        st.ModelDescription.read(directory)


def test_only_an_argmax_writes_choices(tmp_path):
    model, shape, conv, choice = a_model()
    st.export(lambda x: st.conv2d(x, conv), shape).write(tmp_path)
    path = tmp_path / "model.json"
    contents = json.loads(path.read_text())
    contents["tensors"][1] = {"name": "t1", "shape": contents["tensors"][1]["shape"], "choices": 6}
    path.write_text(json.dumps(contents))
    with pytest.raises(Q.QuantError, match="only the tensor an argmax writes"):
        st.ModelDescription.read(tmp_path)


# --------------------------------------------------------------------------
# A chain
# --------------------------------------------------------------------------


def test_a_chain_ends_in_the_argmax(tmp_path):
    model, shape, conv, choice = a_model(seed=7)
    description = st.export(model, shape)
    chain = st.segment(description, cuts=st.cuts(description)[:1])
    assert [[op.kind for op in part.ops] for part in chain.segments] == [["conv2d"], ["argmax"]]
    assert chain.segments[0].choices is None and chain.segments[1].choices == 9
    x = values(np.random.default_rng(8), 8, shape)
    y = st.run_chain(chain, x, tmp_path / "run")
    whole, _ = st.run(model, Tensor(x), description)
    assert y.numpy().tolist() == whole.numpy().tolist()
    with np.load(tmp_path / "run" / "io.npz") as arrays:
        assert arrays["t2"].dtype == np.int32 and arrays["t2"].tolist() == whole.numpy().reshape(-1).tolist()


def test_a_chain_is_cut_by_the_sums_an_argmax_compares():
    """An argmax writes one id for each position, and its cost is the sums
    it compares: nine at each of five positions. Cutting by elements counts
    those, so that an argmax among many is not packed in with what is
    before it."""
    model, shape, conv, choice = a_model(seed=7)
    description = st.export(model, shape)
    # Its input's 20 elements, the convolution's 30, and 45 sums.
    assert st.segment(description, cuts=[]).elements == (20 + 30 + 45,)
    whole = st.segment(description, max_elements=95)
    assert len(whole.segments) == 1
    cut = st.segment(description, max_elements=94)
    assert [[op.kind for op in part.ops] for part in cut.segments] == [["conv2d"], ["argmax"]]
    assert cut.elements == (20 + 30, 30 + 45)
    # A model with no argmax is counted as it was.
    plain = st.export(lambda x: st.conv2d(x, conv), shape)
    assert st.segment(plain, cuts=[]).elements == (20 + 30,)


# --------------------------------------------------------------------------
# From a model of real numbers
# --------------------------------------------------------------------------


class Chooser:
    """A convolution, and the argmax of another's eleven scores. Every number
    is from a seeded generator."""

    def __init__(self, seed=9):
        rng = np.random.default_rng(seed)

        def heavy(*shape):
            return Tensor((rng.standard_t(3, size=shape) * 0.2).astype(np.float32)).realize()

        self.first, self.head = nn.Conv2d(3, 8, 1), nn.Conv2d(8, 11, 1, bias=False)
        self.first.weight, self.first.bias, self.head.weight = heavy(8, 3, 1, 1), heavy(8), heavy(11, 8, 1, 1)

    def __call__(self, x):
        return real.argmax(real.conv2d(real.relu(real.conv2d(x, self.first)), self.head), axis=1)


@pytest.fixture(scope="module")
def chooser():
    samples = np.random.default_rng(10).normal(size=(64, 3, 2, 3)).astype(np.float32)
    return Chooser(), samples


def test_the_real_argmax_is_tinygrads(chooser):
    """Written as tinygrad writes it, it gives what tinygrad gives: the same
    ids, of the same shape and type."""
    net, samples = chooser
    ids = net(Tensor(samples))
    theirs = net.head(net.first(Tensor(samples)).relu()).argmax(axis=1)
    assert ids.shape == theirs.shape == (64, 2, 3) and ids.dtype == theirs.dtype
    assert np.array_equal(ids.numpy(), theirs.numpy()) and ids.numpy().dtype == np.int32
    # The channels may be named from the end.
    scores = net.head(net.first(Tensor(samples)).relu())
    assert np.array_equal(real.argmax(scores, axis=-3).numpy(), theirs.numpy())


def test_what_the_real_argmax_is_of_is_checked(chooser):
    net, samples = chooser
    # Along the channels, and no other way.
    scores = net.head(net.first(Tensor(samples)).relu())
    for axis in (None, 0, 2, 3, -1):
        with pytest.raises(Q.QuantError, match="along the channels"):
            real.argmax(scores, axis=axis)
    with pytest.raises(Q.QuantError, match="two outputs or more"):
        real.argmax(scores[:, :1], axis=1)

    def ending(last):
        def model(x):
            return last(real.relu(real.conv2d(x, net.first)))

        return model

    # Of a convolution of one by one that it directly follows.
    for layer in (nn.Conv2d(8, 11, 3, padding=1), nn.Conv2d(8, 11, 1, stride=2), nn.Conv2d(8, 12, 1, groups=4)):
        with pytest.raises(Q.QuantError, match="1 x 1"):
            st.quantize(ending(lambda h, layer=layer: real.argmax(real.conv2d(h, layer), axis=1)), samples)
    with pytest.raises(Q.QuantError, match="1 x 1"):
        st.quantize(ending(lambda h: real.argmax(real.add(h, h), axis=1)), samples)
    with pytest.raises(Q.QuantError, match="no activation between"):
        st.quantize(ending(lambda h: real.argmax(real.relu(real.conv2d(h, net.head)), axis=1)), samples)

    def read_twice(h):
        scores = real.conv2d(h, net.head)
        real.conv2d(scores, nn.Conv2d(11, 2, 1))
        return real.argmax(scores, axis=1)

    with pytest.raises(Q.QuantError, match="directly follow"):
        st.quantize(ending(read_twice), samples)
    # And nothing follows it.
    with pytest.raises(Q.QuantError):
        st.quantize(lambda x: real.conv2d(net(x), nn.Conv2d(11, 2, 1)), samples)


def test_a_model_that_ends_in_an_argmax_is_quantized(chooser, tmp_path):
    net, samples = chooser
    want = net(Tensor(samples)).numpy()
    quantized = st.quantize(net, samples, weight_bits=12)
    description = quantized.description
    assert [op.kind for op in description.ops] == ["conv2d", "argmax"]
    assert description.choices == 11 and description.spec_id == "tinystark-quant-v2"
    assert description.ops[1].params.weight_bits == 12
    got = quantized.evaluate(quantized.to_input(samples))
    assert got.dtype == np.int32 and got.shape == want.shape
    # It mostly chooses what the real model does, and the report says how
    # often it does not: the share of places, as the layer's error.
    unlike = float((got != want).mean())
    assert unlike < 0.05
    last = quantized.report.tensors[-1]
    assert (last.kind, last.weight_bits, last.scale, last.shift) == ("argmax", 12, 0, 0)
    assert last.error == pytest.approx(unlike) and last.magnitude == 1.0
    # Ids stand for themselves.
    with pytest.raises(Q.QuantError, match="ids"):
        quantized.to_real(got)
    quantized.save(tmp_path / "saved")
    again = st.load_quantized(tmp_path / "saved")
    assert again.description.choices == 11
    assert np.array_equal(again.evaluate(quantized.to_input(samples)), got)


def test_the_record_must_choose_what_the_model_chose():
    scores = np.array([[[1.0, 5.0], [2.0, 5.0], [3.0, 1.0]]])  # (1, 3 choices, 2 places)
    quantizer._check_argmax_record(scores, np.array([[2, 0]]))
    # The lower index of two equal scores, as the integer model has it.
    assert quantizer._real_argmax(scores).tolist() == [[2, 0]]
    with pytest.raises(Q.QuantError, match="do not choose"):
        quantizer._check_argmax_record(scores, np.array([[2, 1]]))
    with pytest.raises(Q.QuantError, match="not finite"):
        quantizer._check_argmax_record(scores * np.inf, np.array([[2, 0]]))


# --------------------------------------------------------------------------
# Proved
# --------------------------------------------------------------------------


def _proved(model, shape, x, where, prover):
    description = st.export(model, shape)
    commitment = st.setup(description, where / "model", parameters="insecure-test", prover=prover)
    y, witness = st.run(model, Tensor(x), description)
    proof = st.prove(description, witness, where / "model", where / "run", prover=prover)
    return description, commitment, y.numpy(), proof


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_the_prover_proves_which_output_a_model_picks(prover_binary, tmp_path):
    model, shape, conv, choice = a_model(seed=12, weight_bits=12)
    prover = st.Prover(prover_binary)
    x = values(np.random.default_rng(13), 8, shape)
    description, commitment, ids, proof = _proved(model, shape, x, tmp_path, prover)
    assert np.array_equal(ids, Q.argmax_ref(Q.conv2d_ref(x, conv), choice))
    stated = json.loads(commitment.read_text())
    # The statement is ids: one for each position, below the number chosen
    # among. The scores are not in it.
    assert stated["arithmetizer"] == "tinystark-air/m27"
    assert stated["public_output"] == {"name": "t2", "len": 5, "vocab": 9}
    assert [table["kind"] for table in stated["tables"]].count("argmax") == 1
    check = [table for table in stated["tables"] if table["kind"] == "matmul_check"]
    assert [table.get("by_position", False) for table in check] == [False, True]

    def accepted(output, x=x):
        return st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)

    assert accepted(ids) and accepted(ids.reshape(-1)) and accepted(ids.astype(np.int64))
    # Any other id at any position, and an id that is none of the nine.
    for place in range(ids.size):
        for other in range(9):
            claimed = ids.copy().reshape(-1)
            if claimed[place] != other:
                claimed[place] = other
                assert not accepted(claimed), (place, other)
    for none in (9, -1, 2**31 - 1, 2**40):
        claimed = ids.astype(np.int64).reshape(-1)
        claimed[2] = none
        assert not accepted(claimed), none
    # The prover's own reading of the public values says which id it is.
    np.savez(tmp_path / "io.npz", t0=x.reshape(-1), t2=np.array([4, 9, 1, 6, 1], np.int32))
    refused = prover.verify(commitment, tmp_path / "io.npz", proof)
    assert refused.returncode != 0 and "id 9 is not one of the 9 an argmax chooses among" in refused.stdout
    # Ids of another length, and another input.
    assert not accepted(ids.reshape(-1)[:4])
    other = x.copy()
    other[0, 0, 0] ^= 1
    assert not accepted(ids, other)
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)


def test_a_run_that_claims_another_pick_is_not_proved(prover_binary, tmp_path):
    """The witness's ids rewritten, and the statement with them: the prover
    finishes or does not, and no proof of the claim is accepted."""
    model, shape, conv, choice = a_model(seed=14)
    prover = st.Prover(prover_binary)
    x = values(np.random.default_rng(15), 8, shape)
    description, commitment, ids, _ = _proved(model, shape, x, tmp_path, prover)
    acc = Q.argmax_accumulate_ref(Q.conv2d_ref(x, conv), choice)
    # At a place with a tie for the largest, the higher of the two; and at
    # every place an output that is not among the largest.
    tied = int(np.flatnonzero((acc == acc.max(axis=0)).sum(axis=0) > 1)[0])
    claims = [(tied, int(np.flatnonzero(acc[:, tied] == acc[:, tied].max())[1]))]
    claims += [(place, int(acc[:, place].argmin())) for place in range(ids.size)]
    for k, (place, claimed) in enumerate(claims):
        run = tmp_path / f"claim{k}"
        shutil.copytree(tmp_path / "run", run, ignore=shutil.ignore_patterns("proof.bin"))
        wrong = ids.reshape(-1).copy()
        assert wrong[place] != claimed
        wrong[place] = claimed
        for name in ("witness.npz", "io.npz"):
            with np.load(run / name) as arrays:
                held = dict(arrays)
            held["t2"] = wrong.astype(np.int32)
            np.savez(run / name, **held)
        result = prover.prove(tmp_path / "model", run)
        made = (run / "proof.bin").exists() and result.returncode == 0
        if made:
            verdict = prover.verify(commitment, run / "io.npz", run / "proof.bin")
            assert verdict.returncode != 0, (place, claimed)


def _rewrite(directory, change):
    path = directory / "model.json"
    contents = json.loads(path.read_text())
    with np.load(directory / "weights.npz") as arrays:
        weights = dict(arrays)
    change(contents, weights)
    path.write_text(json.dumps(contents))
    np.savez(directory / "weights.npz", **weights)


def _another_after(c, w):
    """An add after the argmax, of what the argmax reads with itself."""
    c["tensors"].append({"name": "t3", "shape": [6, 1, 5], "scale": 0})
    c["operations"].append({
        "name": "op2", "type": "add", "inputs": ["t1", "t1"], "output": "t3",
        "input_shifts": [0, 0], "shift": 0, "table": list(range(-128, 128)),
    })  # fmt: skip


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c, w: c["tensors"][2].update(choices=8), "must declare choices of Some(9)"),
        (lambda c, w: c["tensors"][2].pop("choices"), "has no scale"),
        (lambda c, w: (c["tensors"][2].pop("choices"), c["tensors"][2].update(scale=0)), "must declare choices of Some(9)"),
        (lambda c, w: c["tensors"][2].update(scale=0), "no scale or width"),
        (lambda c, w: c["tensors"][2].update(bits=12), "no scale or width"),
        (lambda c, w: (c["tensors"][1].pop("scale"), c["tensors"][1].update(choices=6)), "must declare choices of None"),
        (lambda c, w: c["tensors"][1].pop("scale"), "has no scale"),
        (lambda c, w: c["tensors"][2].update(shape=[5]), "must have shape [1, 5]"),
        (lambda c, w: c["operations"][1].update(shift=3), "unknown field"),
        (lambda c, w: c["operations"][1].update(table=list(range(-128, 128))), "unknown field"),
        (lambda c, w: c["operations"][1].update(weight_bits=17), "weight_bits is 9 to 16"),
        (lambda c, w: c["operations"][1].pop("weight_bits"), "expected I8"),
        (lambda c, w: w.update({"op1.weight": w["op1.weight"][:1], "op1.bias": w["op1.bias"][:1]}), "two outputs or more"),
        (lambda c, w: w.update({"op1.weight": w["op1.weight"][:, :5]}), "does not match the input's channels"),
        (lambda c, w: w.update({"op1.bias": w["op1.bias"][:8]}), "bias must have shape"),
        (lambda c, w: w.update({"op1.bias": np.full(9, 2**29, np.int32)}), "must stay below 2^29"),
        (_another_after, "which is a model's last operation"),
    ],
)
def test_the_prover_refuses_files_whose_argmax_is_not_the_specs(change, message, written, prover_binary):
    _, directory, _, _ = written
    _rewrite(directory, change)
    result = st.Prover(prover_binary).setup(directory)
    assert result.returncode != 0 and message in result.stderr, result.stderr


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_chain_that_ends_in_an_argmax_is_proved(prover_binary, tmp_path):
    """The last segment is the argmax alone: it has no activation table."""
    model, shape, conv, choice = a_model(seed=16)
    prover = st.Prover(prover_binary)
    description = st.export(model, shape)
    chain = st.segment(description, cuts=st.cuts(description)[:1])
    commitment = st.setup(chain, tmp_path / "model", parameters="insecure-test", prover=prover)
    segments = json.loads(commitment.read_text())["segments"]
    assert [[table["kind"] for table in segment["tables"]] for segment in segments][1] == [
        "input", "matmul_check", "argmax", "range",
    ]  # fmt: skip
    assert segments[1]["public_output"] == {"name": "t2", "len": 5, "vocab": 9}
    x = values(np.random.default_rng(17), 8, shape)
    ids = st.run_chain(chain, x, tmp_path / "run").numpy()
    whole, _ = st.run(model, Tensor(x), description)
    assert np.array_equal(ids, whole.numpy())
    proof = st.prove_chain(tmp_path / "model", tmp_path / "run", prover=prover)
    assert st.verify(commitment, public_input=x, public_output=ids, proof=proof, prover=prover)
    other = ids.copy()
    other[0, 3] = (other[0, 3] + 1) % 9
    assert not st.verify(commitment, public_input=x, public_output=other, proof=proof, prover=prover)
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_quantized_model_that_ends_in_an_argmax_is_proved(chooser, prover_binary, tmp_path):
    """From a model of real numbers, written as tinygrad writes it, to a
    proof of which output it picks."""
    net, samples = chooser
    prover = st.Prover(prover_binary)
    quantized = st.quantize(net, samples, weight_bits=12)
    x = quantized.to_input(samples[:1])[0]
    ids = quantized.evaluate(x[None])[0]
    description = quantized.description
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    y, witness = st.run(quantized.model, Tensor(x), description)
    assert np.array_equal(y.numpy(), ids)
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    assert st.verify(commitment, public_input=x, public_output=ids, proof=proof, prover=prover)
    assert json.loads(commitment.read_text())["public_output"]["vocab"] == 11
