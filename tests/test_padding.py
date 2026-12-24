"""Padding, step 1 of the plan in docs/PADDING.md: the spec and the Python.

A padded model of text has a padding token. A text is its ids, then the
padding token to the end, and every softmax leaves out the keys at or after
the text's length but each query's own. Nothing else mixes positions, so the
outputs at the text's positions are what the model gives for the text alone.
The prover proves one since step 3, and a chain of one since step 4.
"""

import dataclasses
import json
import warnings

import numpy as np
import pytest
from test_independent_reader import evaluate
from test_laya import REFERENCE, small
from tinygrad import Tensor

import tinystark as st
from tinystark import quant
from tinystark.chain import part_dir
from tinystark.evaluate import model_from_steps, steps_of
from tinystark.export import OpDescription
from tinystark.quant import (
    ConstantLayer,
    ConvParams,
    EmbeddingLayer,
    RotaryLayer,
    RotaryParams,
    SoftmaxLayer,
    SoftmaxParams,
)

TOKENS, PAD = 12, 0


@pytest.fixture(scope="module")
def reference():
    with np.load(REFERENCE) as z:
        return {k: z[k] for k in z.files}


def padded_ids(rng, lengths, tokens=TOKENS):
    ids = rng.integers(3, 50, (len(lengths), tokens)).astype(np.int32)
    for row, n in zip(ids, lengths):
        row[n:] = PAD
    return ids


@pytest.fixture(scope="module")
def quantized(reference):
    rng = np.random.default_rng(26)
    samples = padded_ids(rng, rng.integers(1, TOKENS + 1, 40))
    return st.quantize(
        small(reference, pad=PAD), samples, percentile="least error", max_bits=16, batch=8
    )


# --------------------------------------------------------------------------
# The spec
# --------------------------------------------------------------------------


def test_a_texts_length_is_where_its_padding_begins():
    assert quant.text_length(np.array([5, 6, 7, 0, 0]), 0) == 3
    assert quant.text_length(np.array([5, 6, 7]), 0) == 3
    assert quant.text_lengths(np.array([[5, 0, 0], [5, 6, 0]]), 0).tolist() == [1, 2]
    for ids in ([0, 0, 0], [5, 0, 6], [0, 5, 5]):
        with pytest.raises(st.QuantError):
            quant.text_length(np.array(ids), 0)


def test_a_padded_softmax_keeps_the_keys_before_the_length_and_its_own():
    weights = quant.softmax_weights(0)
    got = SoftmaxParams(weights, (1, 5), padded=True).keep(5, 5, 3).astype(int)
    assert got.tolist() == [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 0, 1],
    ]
    window = st.real.window_mask(5, 1)
    got = SoftmaxParams(weights, (1, 5), window, padded=True).keep(5, 5, 3)
    assert np.array_equal(got, window & SoftmaxParams(weights, (1, 5), padded=True).keep(5, 5, 3))
    assert np.array_equal(SoftmaxParams(weights, (1, 5), padded=True).keep(5, 5, 5), np.ones((5, 5), bool))


def test_a_padded_softmax_is_refused_without_its_length_and_another_with_one():
    weights = quant.softmax_weights(0)
    padded, plain = SoftmaxParams(weights, (1, 5), padded=True), SoftmaxParams(weights, (1, 5))
    for length in (None, 0, 6, True, 2.0):
        with pytest.raises(st.QuantError):
            padded.keep(5, 5, length)
    with pytest.raises(st.QuantError):
        plain.keep(5, 5, 3)
    scores = np.zeros((1, 5, 5), dtype=np.int8)
    values = np.zeros((2, 1, 5), dtype=np.int8)
    with pytest.raises(st.QuantError):
        quant.softmax_average_ref(scores, values, padded)
    with pytest.raises(st.QuantError):
        quant.softmax_average(Tensor(scores), Tensor(values), padded)
    # Its mask must keep each query's own key, and it is of a text to itself.
    others = np.ones((5, 5), np.uint8) - np.eye(5, dtype=np.uint8)
    no_own = SoftmaxParams(weights, (1, 5), others, padded=True)
    with pytest.raises(st.QuantError):
        no_own.output_shape((1, 5, 5), (2, 1, 5))
    with pytest.raises(st.QuantError):
        SoftmaxParams(weights, (1, 4), padded=True).output_shape((1, 4, 5), (2, 1, 5))


@pytest.mark.parametrize("length", [1, 3, 7, 8])
def test_the_padded_softmaxs_references_agree_and_give_the_text_alone(length):
    rng = np.random.default_rng(length)
    keys, groups, channels = 8, 2, 4
    scores = rng.integers(-128, 128, (groups, keys, keys)).astype(np.int8)
    values = rng.integers(-128, 128, (channels, 1, keys)).astype(np.int8)
    window = st.real.window_mask(keys, 2).astype(np.uint8)
    weights = quant.softmax_weights(2)
    params = SoftmaxParams(weights, (1, keys), window, padded=True)
    want = quant.softmax_hints_ref(scores, values, params, length)
    fast = quant.softmax_hints(scores, values, params, length)
    for part in ("max", "arg", "total", "weight", "acc", "y", "r"):
        assert np.array_equal(getattr(want, part), getattr(fast, part)), part
    got = quant.softmax_average(Tensor(scores), Tensor(values), params, length).numpy()
    assert np.array_equal(got, want.y)
    # The text's queries give what the text alone gives.
    alone = SoftmaxParams(weights, (1, length), window[:length, :length])
    text = quant.softmax_average_ref(scores[:, :length, :length], values[:, :, :length], alone)
    assert np.array_equal(want.y[:, :, :length], text)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_a_padded_laya_in_real_numbers_gives_what_it_gives_for_the_text_alone(reference):
    lengths = [12, 9, 5, 1]
    ids = padded_ids(np.random.default_rng(1), lengths)
    got = small(reference, pad=PAD)(Tensor(ids)).numpy().reshape(len(ids), -1)
    for row, ids_of, n in zip(got, ids, lengths):
        alone = small(reference, tokens=n)(Tensor(ids_of[None, :n])).numpy().reshape(-1)
        assert np.abs(row[:n] - alone).max() < 1e-5


def truncated(description, n):
    """The same integer model for texts of exactly ``n`` tokens, unpadded:
    every number of a position cut to the first ``n``."""
    steps = []
    for layer, inputs in steps_of(description.ops, description.input_name):
        if isinstance(layer, EmbeddingLayer):
            layer = EmbeddingLayer(layer.rows)
        elif isinstance(layer, SoftmaxLayer):
            p = layer.softmax
            mask = None if p.mask is None else p.mask[:n, :n]
            layer = SoftmaxLayer(SoftmaxParams(p.weights, (1, n), mask), layer.table)
        elif isinstance(layer, RotaryLayer):
            r = layer.rotary
            params = RotaryParams(r.cos[..., :n], r.sin[..., :n], r.shift, r.half)
            layer = RotaryLayer(params, layer.table)
        elif isinstance(layer, ConstantLayer):
            layer = ConstantLayer(np.ascontiguousarray(layer.value[..., :n]))
        steps.append((layer, inputs))
    return st.export(model_from_steps(steps), n, vocab=description.vocab)


@pytest.mark.slow
def test_a_padded_integer_model_gives_exactly_what_it_gives_for_the_text_alone(quantized):
    description = quantized.description
    assert description.pad == PAD
    lengths = [12, 10, 6, 2, 1]
    ids = padded_ids(np.random.default_rng(2), lengths)
    got = quantized.evaluate(ids, batch=4).reshape(len(ids), -1)
    for row, ids_of, n in zip(got, ids, lengths):
        alone = st.evaluate_batch(truncated(description, n), ids_of[None, :n]).reshape(-1)
        assert np.array_equal(row[:n], alone), n


@pytest.mark.slow
def test_the_ways_of_evaluating_a_padded_model_agree(quantized, tmp_path):
    description = quantized.description
    ids = padded_ids(np.random.default_rng(3), [12, 7, 1])
    batch = quantized.evaluate(ids, batch=2)
    description.write(tmp_path)
    for row, ids_of in zip(batch, ids):
        assert np.array_equal(row.reshape(-1), st.evaluate_ref(description, ids_of)[-1].y)
        out, witness = st.run(quantized.model, Tensor(ids_of), description)
        assert np.array_equal(out.numpy(), row)
        assert evaluate(tmp_path, ids_of.tolist()) == row.reshape(-1).tolist()


@pytest.mark.slow
def test_a_padded_model_is_written_and_read_back(quantized, tmp_path):
    quantized.description.write(tmp_path)
    model = json.loads((tmp_path / "model.json").read_text())
    ops = model["operations"]
    assert ops[0]["pad"] == PAD
    softmaxes = [op for op in ops if op["type"] == "softmax_average"]
    assert softmaxes and all(op["padded"] is True for op in softmaxes)
    again = st.ModelDescription.read(tmp_path)
    assert again.pad == PAD
    assert [op.params.padded for op in again.ops if op.kind == "softmax_average"] == [True] * len(softmaxes)
    quantized.save(tmp_path / "saved")
    loaded = st.load_quantized(tmp_path / "saved")
    ids = padded_ids(np.random.default_rng(7), [12, 5, 1])
    want = quantized.evaluate(ids)
    assert np.array_equal(st.evaluate_batch(again, ids), want)
    assert np.array_equal(loaded.evaluate(ids), want)


@pytest.mark.slow
def test_calibration_reads_the_texts_positions_alone(reference):
    """The padding token's row changes the values at padded positions and at
    nothing else, so it must not change a scale."""
    rng = np.random.default_rng(4)
    samples = padded_ids(rng, rng.integers(1, TOKENS, 24))
    model = small(reference, pad=PAD)
    first = st.quantize(model, samples, percentile="least error", max_bits=16, batch=8)
    model.table = model.table.copy()
    # Other values, of the same sizes: the embedding's scale is of its whole
    # table.
    model.table[PAD] = -model.table[PAD][::-1]
    second = st.quantize(model, samples, percentile="least error", max_bits=16, batch=8)
    assert first.scales == second.scales
    out = [q.evaluate(samples).reshape(len(samples), -1) for q in (first, second)]
    assert not np.array_equal(*out)
    for a, b, n in zip(*out, quant.text_lengths(samples, PAD)):
        assert np.array_equal(a[:n], b[:n])
    # The ids may not hold the padding token but at their end.
    with pytest.raises(st.QuantError):
        st.quantize(model, np.where(samples == PAD, 5, PAD).astype(np.int32), max_bits=16)


# --------------------------------------------------------------------------
# What a padded model may not be
# --------------------------------------------------------------------------


def text_model(conv=None, pool=False, softmax_padded=True, pad=PAD):
    """A small model of text, by hand: an embedding, the queries and keys,
    their scores and a softmax; with one more layer as asked."""
    rng = np.random.default_rng(5)
    rows = rng.integers(-128, 128, (20, 4)).astype(np.int8)
    one = ConvParams(rng.integers(-20, 20, (4, 4, 1, 1)).astype(np.int8), np.zeros(4, np.int32), 7)

    def model(ids):
        h = st.embedding(ids, rows, pad=pad)
        if conv is not None:
            h = st.conv2d(h, conv)
        if pool:
            h = st.max_pool2d(h, (1, 3), (1, 1), (0, 1))
        q = st.conv2d(h, one)
        scores = st.channel_dot(q, q, shift=6, groups=2)
        return st.softmax_average(scores, h, quant.softmax_weights(2), padded=softmax_padded)

    return model


def test_a_padded_model_of_one_position_at_a_time_is_exported():
    description = st.export(text_model(), 6, vocab=20, pad=PAD)
    assert description.pad == PAD


@pytest.mark.parametrize(
    "change",
    [
        dict(conv=ConvParams(np.ones((4, 4, 1, 3), np.int8), np.zeros(4, np.int32), 5, padding=(0, 1))),
        dict(pool=True),
        dict(softmax_padded=False),
    ],
    ids=["a wider convolution", "a pooling", "a softmax that is not padded"],
)
def test_a_padded_model_that_mixes_positions_otherwise_is_refused(change):
    with pytest.raises(st.QuantError):
        st.export(text_model(**change), 6, vocab=20, pad=PAD)


def test_a_padded_softmax_is_refused_in_a_model_without_a_padding_token():
    with pytest.raises(st.QuantError):
        st.export(text_model(pad=None), 6, vocab=20)


def test_export_is_told_the_padding_token_the_model_has():
    with pytest.raises(st.QuantError):
        st.export(text_model(), 6, vocab=20)
    with pytest.raises(st.QuantError):
        st.export(text_model(), 6, vocab=20, pad=1)


def test_a_described_softmax_that_is_not_padded_is_refused_in_a_padded_model():
    description = st.export(text_model(), 6, vocab=20, pad=PAD)
    ops = list(description.ops)
    k = next(i for i, op in enumerate(ops) if op.kind == "softmax_average")
    p = ops[k].layer.softmax
    ops[k] = OpDescription(
        layer=SoftmaxLayer(SoftmaxParams(p.weights, p.shape, p.mask), ops[k].layer.table),
        wiring={}, name=ops[k].name, inputs=ops[k].inputs, output=ops[k].output,
    )  # fmt: skip
    with pytest.raises(st.QuantError):
        st.ModelDescription(ops=tuple(ops), input_shape=(6,), vocab=20)


def test_a_padded_real_model_gives_every_softmax_its_input_lengths(reference):
    model = small(reference, pad=PAD)
    ids = padded_ids(np.random.default_rng(6), [12, 4])
    layer = model.layers[1]
    # One layer's attention is not given the lengths.
    model.layers[1] = lambda x, lengths: layer(x, None)
    with pytest.raises(st.QuantError, match="lengths"):
        st.quantize(model, ids, max_bits=16)
    # Nor given lengths of other texts than the input's.
    model.layers[1] = lambda x, lengths: layer(x, Tensor(np.full(len(ids), 12, np.int32)))
    with pytest.raises(st.QuantError, match="lengths"):
        st.quantize(model, ids, max_bits=16)


@pytest.mark.slow
def test_a_padded_model_is_proved_as_a_chain(quantized, prover_binary, tmp_path):
    """Step 4: the segments after the first that have a padded softmax are
    given the text's length, which the chain's verifier finds from its ids."""
    prover = st.Prover(prover_binary)
    description = quantized.description
    places = st.cuts(description)
    cuts = [places[1], places[len(places) // 2], places[-2]]
    chain = st.segment(description, cuts=cuts)
    flags = [part.padded for part in chain.segments]
    assert flags[0] is False and chain.segments[0].pad == PAD and any(flags[1:])
    model_dir = tmp_path / "model"
    commitment = st.setup(chain, model_dir, parameters="insecure-test", prover=prover)
    held = json.loads(commitment.read_text())
    tokens = [segment["public_input"].get("tokens") for segment in held["segments"]]
    assert tokens == [TOKENS if flag else None for flag in flags]
    for n in (7, 1):
        (ids,) = padded_ids(np.random.default_rng(n), [n])
        run = tmp_path / f"run{n}"
        y = st.run_chain(chain, ids, run).numpy()
        assert np.array_equal(y.reshape(-1), quantized.evaluate(ids[None])[0].reshape(-1))
        for index, flag in enumerate(flags):
            with np.load(part_dir(run, index, len(flags)) / "io.npz") as io:
                assert ("length" in io.files) == flag
                if flag:
                    assert io["length"].tolist() == [n]
        proof = st.prove_chain(model_dir, run, prover=prover)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", st.InsecureParametersWarning)
            assert st.verify(commitment, public_input=ids, public_output=y, proof=proof, prover=prover)
            longer = ids.copy()
            longer[n] = 7
            broken = ids.copy()
            broken[-1] = 7
            for other in (longer, broken):
                assert not st.verify(commitment, public_input=other, public_output=y, proof=proof, prover=prover)
            wrong = y.copy()
            wrong.flat[0] = wrong.flat[0] ^ 1
            assert not st.verify(commitment, public_input=ids, public_output=wrong, proof=proof, prover=prover)


@pytest.mark.slow
def test_a_segment_of_a_padded_text_is_written_read_and_given_its_length(quantized, tmp_path):
    description = quantized.description
    chain = st.segment(description, cuts=[st.cuts(description)[1]])
    second = chain.segments[1]
    assert second.padded and second.pad is None
    second.write(tmp_path)
    assert json.loads((tmp_path / "model.json").read_text())["tensors"][0]["padded"] is True
    assert st.ModelDescription.read(tmp_path).padded
    x = np.zeros(second.input_shape, dtype=np.int8)
    model = model_from_steps(steps_of(second.ops, second.input_name))
    with pytest.raises(st.QuantError):
        st.run(model, Tensor(x), second)
    with pytest.raises(st.QuantError):
        st.evaluate_ref(second, x)
    out, witness = st.run(model, Tensor(x), second, 3)
    assert witness.length == 3
    assert np.array_equal(out.numpy().reshape(-1), st.evaluate_ref(second, x, 3)[-1].y)
    # A segment that reads the ids, or has no padded softmax, is not given one.
    with pytest.raises(st.QuantError):
        dataclasses.replace(chain.segments[0], padded=True)
@pytest.mark.slow
def test_a_padded_model_is_proved_and_verified(quantized, prover_binary, tmp_path):
    """Step 3: the prover proves a padded model, and the verifier finds the
    text's length from the ids."""
    prover = st.Prover(prover_binary)
    description = quantized.description
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    held = json.loads(commitment.read_text())
    assert held["public_input"]["pad"] == PAD
    assert held["tables"][1] == {"kind": "length", "log_size": 4}
    for n in (5, TOKENS, 1):
        (ids,) = padded_ids(np.random.default_rng(n), [n])
        y, witness = st.run(quantized.model, Tensor(ids), description)
        y = y.numpy()
        assert np.array_equal(y, quantized.evaluate(ids[None])[0])
        proof = st.prove(description, witness, tmp_path / "model", tmp_path / f"run{n}", prover=prover)
        assert st.verify(commitment, public_input=ids, public_output=y, proof=proof, prover=prover)
        wrong = y.copy()
        wrong.flat[0] = wrong.flat[0] ^ 1
        assert not st.verify(commitment, public_input=ids, public_output=wrong, proof=proof, prover=prover)
        others = []
        if n < TOKENS:
            longer = ids.copy()
            longer[n] = 7
            others.append(longer)
            broken = ids.copy()
            broken[-1] = 7
            others.append(broken)
        if n > 1:
            shorter = ids.copy()
            shorter[n - 1] = PAD
            others.append(shorter)
        for other in others:
            assert not st.verify(commitment, public_input=other, public_output=y, proof=proof, prover=prover)
