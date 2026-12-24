"""Milestone 24, step 1: Laya's decision model, written with the package.

`examples/laya.py` writes Laya in real numbers with `tinystark.real`.
Here a small one, with random weights, is held to its reference
implementation, ModernBERT as Hugging Face `transformers` has it and Laya's
head as Laya's code has it, whose outputs `tools/laya_reference.py` stored in
`tests/data/laya_reference.npz`. That checks the pairing of the rotary, the
window, the gated layer and the head, and the second head's act probability
(`docs/SECOND_HEAD.md`). Then the same model is quantized and
goes through everything but the prover, which does not have these
operations yet.
"""

import json

import numpy as np
import pytest
from conftest import REPO_ROOT
from test_trained_mobilenet import load_example
from tinygrad import Tensor

import tinystark as st

laya = load_example("laya")
REFERENCE = REPO_ROOT / "tests" / "data" / "laya_reference.npz"
#: How far the example may be from the reference: float32 rounding, which is
#: below 1e-7 here. A mistake must show at five times as much.
TOLERANCE = 1e-5
#: The reference's configuration, as `tools/laya_reference.py` makes it.
SMALL = dict(
    channels=32, heads=2, layers=4, intermediate=16, vocab=50, reach=2, head_layers=2,
    head_hidden=128, tokens=12, act_scale=2.0**-4,
)  # fmt: skip


@pytest.fixture(scope="module")
def reference():
    with np.load(REFERENCE) as z:
        return {k: z[k] for k in z.files}


def small(reference, **change):
    config = laya.Config(**(SMALL | change))
    model = laya.Laya(config, laya.QUESTION_TYPES[int(reference["question_type"])])
    laya.load_weights(model, {k[7:]: v for k, v in reference.items() if k.startswith("weight/")})
    return model


def scores_of(model, ids) -> np.ndarray:
    return laya.split(model(Tensor(ids)).numpy(), model.config)[0].reshape(-1)


def with_head(reference, **change):
    return small(reference, second_head=True, **change)


def act_of(reference, model) -> float:
    """The act probability of a small Laya on the reference's input."""
    scores, first = laya.split(model(Tensor(reference["ids"])).numpy(), model.config)
    head = laya.ActHead.from_arrays(weights(reference), model.config.channels)
    return laya.act(scores[0], first[0], reference["markers"].tolist(), head)


def weights(reference) -> dict:
    return {k[7:]: v for k, v in reference.items() if k.startswith("weight/")}


def test_the_example_is_the_reference(reference):
    """The reference was made with the versions it records."""
    got = scores_of(small(reference), reference["ids"])
    want = reference["scores"].reshape(-1)
    assert np.abs(got - want).max() < TOLERANCE, reference["versions"]


def test_the_second_head_is_the_reference(reference):
    model = with_head(reference)
    scores, first = laya.split(model(Tensor(reference["ids"])).numpy(), model.config)
    head = laya.ActHead.from_arrays(weights(reference), model.config.channels)
    logits = laya.act_logits(scores[0], first[0], reference["markers"].tolist(), head)
    assert np.abs(logits - reference["act_logits"][0]).max() < TOLERANCE, reference["versions"]
    assert abs(act_of(reference, model) - float(reference["act"][0])) < TOLERANCE


def test_without_the_second_head_the_output_is_the_scores(reference):
    model = small(reference)
    out = model(Tensor(reference["ids"])).numpy()
    assert out.shape == (1, 1, 1, 12)
    assert np.abs(out.reshape(-1) - reference["scores"].reshape(-1)).max() < TOLERANCE
    assert laya.split(out, model.config)[1] is None
    assert with_head(reference)(Tensor(reference["ids"])).numpy().shape == (1, 257, 1, 12)


@pytest.mark.parametrize(
    "change",
    [
        dict(reach=3),
        dict(reach=1),
        dict(global_every=2),
        dict(local_base=160000.0),
        dict(global_base=10000.0),
    ],
    ids=["wider window", "narrower window", "other global layers", "local base", "global base"],
)
def test_the_comparison_would_see_a_mistake(reference, change):
    got = scores_of(small(reference, **change), reference["ids"])
    assert np.abs(got - reference["scores"].reshape(-1)).max() > 5 * TOLERANCE


def test_the_act_comparison_would_see_a_mistake(reference, monkeypatch):
    """Each is a way to read Laya's code wrongly, or the output: the second
    output, the hidden state at another token, the stated layer not divided
    back by its factor, the statistics in another order, the decision's
    temperature on the scores, and the entropy not divided by the logarithm
    of the number of options."""
    want = float(reference["act"][0])
    model = with_head(reference)
    out = model(Tensor(reference["ids"])).numpy()
    scores, first = laya.split(out, model.config)
    head = laya.ActHead.from_arrays(weights(reference), model.config.channels)
    markers = reference["markers"].tolist()
    statistics = laya.statistics
    wrong = {
        "second output": 1 - laya.act(scores[0], first[0], markers, head),
        "token 1": laya.act(scores[0], out[0, 1:, 0, 1] / model.config.act_scale, markers, head),
        "not divided back": laya.act(scores[0], first[0] * model.config.act_scale, markers, head),
        "order": laya.act(scores[0], first[0], markers, laya.ActHead(head.statistics[:, ::-1], head.weight, head.bias)),
        "temperature": laya.act(scores[0] / 1.6, first[0], markers, head),
    }
    monkeypatch.setattr(laya, "statistics", lambda s, m: statistics(s, m) * [1, 1, np.log(max(len(m), 2)), 1])
    wrong["entropy"] = laya.act(scores[0], first[0], markers, head)
    for name, got in wrong.items():
        assert abs(got - want) > 5 * TOLERANCE, name


def test_the_statistics_for_one_option_are_layas():
    """Fewer than two options count as two, and the second largest is 0,
    as with Laya's padded marker slots."""
    got = laya.statistics(np.array([0.0, 3.0]), [1])
    assert np.allclose(got, [1.0, 1.0, 0.0, 2 / 255])


def test_the_comparison_would_see_another_pairing(reference, monkeypatch):
    """Interleaved pairs, (0, 1), (2, 3), ..., in place of halves."""
    real = laya.real

    def interleaved(channels, positions, *, head, base):
        i = np.arange(channels) % head // 2
        angle = np.arange(positions)[None, :] * base ** (-2.0 * i / head)[:, None]
        first = (np.arange(channels) % 2 == 0)[:, None]
        cos, sin = np.cos(angle), np.where(first, -np.sin(angle), np.sin(angle))
        return cos.reshape(channels, 1, positions), sin.reshape(channels, 1, positions)

    monkeypatch.setattr(real, "rotary_numbers", interleaved)
    model = small(reference)
    # And the pairs themselves: each channel with its neighbour.
    for layer in model.layers:
        layer.cos, layer.sin = interleaved(32, 12, head=16, base=10000.0)
    got = scores_of(model, reference["ids"])
    assert np.abs(got - reference["scores"].reshape(-1)).max() > 5 * TOLERANCE


def test_a_confidence_is_one_minus_the_normalized_entropy():
    """As Laya's `confidence_from_probs`: 0 for an even decision, 1 for a
    certain one or a single option."""
    assert laya.confidence([0.25] * 4) == pytest.approx(0.0, abs=1e-12)
    assert laya.confidence([1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert laya.confidence([1.0]) == 1.0
    p = np.array([0.7, 0.2, 0.1])
    want = 1 + (p * np.log(p)).sum() / np.log(3)
    assert laya.confidence(p) == pytest.approx(want)
    # Not divided by the logarithm of the number of options, it would differ.
    assert laya.confidence(p) != pytest.approx(1 + (p * np.log(p)).sum(), abs=0.01)


def test_a_decision_is_the_softmax_of_the_markers_scores():
    scores = np.array([0.0, 2.0, -1.0, 1.0, 5.0])
    p = laya.decide(scores, [1, 3], 2.0)
    assert np.allclose(p, np.exp([1.0, 0.5]) / np.exp([1.0, 0.5]).sum())


@pytest.mark.slow
def test_a_small_laya_is_quantized_and_runs_as_int8(reference, tmp_path):
    """With the second head, whose output is joined to the scores."""
    model = with_head(reference)
    rng = np.random.default_rng(8)
    samples = rng.integers(3, 50, (48, 12))
    quantized = st.quantize(model, samples, percentile="least error", channel_numbers=4, batch=24)
    description = quantized.description
    assert description.vocab == 50
    kinds = [op.kind for op in description.ops]
    assert kinds[0] == "embedding" and {"rotary", "product", "softmax_average"} <= set(kinds)
    masks = [op.params.mask for op in description.ops if op.kind == "softmax_average"]
    # Layers 1 and 2 of the encoder attend to tokens at most 2 away.
    assert sum(m is not None for m in masks) == 2

    ids = quantized.to_input(samples[:16])
    ints = quantized.evaluate(ids)
    reals, real_first = laya.split(model(Tensor(samples[:16].astype(np.int32))).numpy(), model.config)
    got, first = laya.split(quantized.to_real(ints), model.config)
    # That the int8 model follows the real one, not how well: random weights
    # with attention made sharp, and a dozen close scores. 13 of 16 agreed
    # when this was written. Accuracy is measured on Laya's own weights.
    assert np.corrcoef(got.ravel(), reals.ravel())[0, 1] > 0.98
    assert np.corrcoef(first.ravel(), real_first.ravel())[0, 1] > 0.98
    assert (got.argmax(axis=1) == reals.argmax(axis=1)).mean() >= 0.6

    # The run a proof would take, the files and a chain all agree.
    y, witness = st.run(quantized.model, Tensor(ids[0]), description)
    assert np.array_equal(y.numpy().reshape(-1), ints[0].reshape(-1))
    quantized.save(tmp_path / "saved")
    assert json.loads((tmp_path / "saved" / "model.json").read_text())["tensors"][0]["vocab"] == 50
    again = st.load_quantized(tmp_path / "saved")
    assert np.array_equal(again.evaluate(ids[:4]), ints[:4])
    chain = st.segment(description, max_elements=sum(int(np.prod(s)) for s in description.shapes.values()) // 3)
    assert len(chain.segments) >= 3 and chain.segments[0].vocab == 50
    out = st.run_chain(chain, Tensor(ids[1]), tmp_path / "run")
    assert np.array_equal(out.numpy().reshape(-1), ints[1].reshape(-1))


@pytest.mark.slow
def test_a_small_laya_is_quantized_with_a_wide_stream(reference):
    """Spec v1: the stream, what writes into it and the gates at 16 bits."""
    model = small(reference)
    rng = np.random.default_rng(8)
    samples = rng.integers(3, 50, (48, 12))
    quantized = st.quantize(model, samples[:24], percentile=100.0, max_bits=16, batch=24)
    description = quantized.description
    assert description.spec_id == "tinystark-quant-v1"
    wide = [(op.kind, description.bits[op.output]) for op in description.ops if description.bits[op.output] > 8]
    # Four layers of the encoder and two of the head: an add after attention
    # and one after the feed-forward layer in each, and what writes into them.
    kinds = [kind for kind, _ in wide]
    assert kinds.count("add") == 13 and kinds.count("product") == 4 and kinds.count("conv2d") == 12
    read_wide = {op.kind for op in description.ops if any(description.bits[t] > 8 for t in op.inputs)}
    assert read_wide == {"add", "conv2d", "layer_norm"}
    assert all(t.bits == description.bits[t.tensor] for t in quantized.report.tensors)

    ids = quantized.to_input(samples[:16])
    ints = quantized.evaluate(ids)
    reals = model(Tensor(samples[:16].astype(np.int32))).numpy().reshape(16, -1)
    got = quantized.to_real(ints).reshape(16, -1)
    # 14 of 16 agreed when this was written.
    assert np.corrcoef(got.ravel(), reals.ravel())[0, 1] > 0.99
    assert (got.argmax(axis=1) == reals.argmax(axis=1)).mean() >= 0.75

    # The run a proof would take. Saving, loading and chains of wide
    # tensors are in test_wide_tensors.py, on smaller models.
    y, _ = st.run(quantized.model, Tensor(ids[0]), description)
    assert np.array_equal(y.numpy().reshape(-1), ints[0].reshape(-1))


@pytest.mark.slow
def test_the_encoders_stream_begins_at_a_layer_normalization(reference):
    """The embedding is normalized, and that is the first tensor of the
    residual stream. A layer normalization writing into a stream has its gains
    divided by the channels' numbers."""
    model = small(reference)
    ops, _ = laya.real.record_real(model, Tensor(reference["ids"]))
    streams = laya.real.streams(ops)
    first = min(streams, key=min)
    writer = ops[min(first) - 1]
    assert writer.kind == "layer_norm" and ops[writer.inputs[0] - 1].kind == "embedding"
    numbers = np.arange(1, 33, dtype=np.float64) % 4 + 1
    held = laya.real.hold_channels(ops, first, numbers)
    assert np.allclose(held[min(first) - 1].gain, writer.gain / numbers)
    x = Tensor(reference["ids"])
    same = laya.real.run_ops(held, x)[-1][1].numpy()
    assert np.allclose(same, laya.real.run_ops(ops, x)[-1][1].numpy(), atol=1e-5)


def test_a_layer_normalization_whose_gains_tinygrad_ignores_is_refused():
    norm = laya.nn.LayerNorm(4)
    norm.bias = None
    x = Tensor(np.ones((1, 4, 1, 3), dtype=np.float32))
    with pytest.raises(st.QuantError, match="tinygrad then uses neither"):
        st.real.layer_norm(x, norm)


def test_the_real_embedding_is_the_first_layer():
    real = laya.real
    table = np.random.default_rng(9).normal(size=(10, 4)).astype(np.float32)

    def late(ids):
        h = real.embedding(ids, table)
        return real.add(h, real.embedding(ids, table))

    with pytest.raises(st.QuantError, match="is its first layer"):
        real.record_real(late, Tensor(np.zeros((2, 3), dtype=np.int32)))


def test_an_embeddings_scale_holds_its_whole_table():
    """A row the samples never read may be the largest. Its scale is from
    the whole table, so that row is not cut."""
    from tinystark import quantizer

    table = np.random.default_rng(10).normal(size=(20, 4)).astype(np.float32)
    table[0] = 8.0
    op = laya.real.RealOp(kind="embedding", inputs=(0,), value=table, shape=(4, 1, 3))
    conversion = quantizer._Conversion([op], (3,), 0)
    # What the samples showed: rows of about 1.
    quantizer._convert(conversion, op, 1.0, 1.0)
    rows = conversion.steps[0][0].rows
    scale = conversion.scales[1]
    assert np.allclose(rows[0] * 2.0**-scale, 8.0)


def test_an_embedding_read_by_normalizations_fills_each_row():
    """Laya's special tokens have rows 50 times the others'. One scale for
    the table would leave the other rows at a step or two; read by a layer
    normalization alone, each row fills the int8 range by itself."""
    rng = np.random.default_rng(11)
    table = (0.04 * rng.normal(size=(30, 16))).astype(np.float32)
    table[0] = 2.0
    norm = laya.nn.LayerNorm(16)
    norm.weight = Tensor(rng.uniform(0.5, 1.5, 16).astype(np.float32))
    norm.bias = Tensor(rng.normal(0, 0.1, 16).astype(np.float32))

    def model(ids):
        return laya.real.layer_norm(laya.real.embedding(ids, table), norm)

    samples = np.concatenate([np.zeros((8, 1)), rng.integers(1, 30, (8, 5))], axis=1).astype(np.int32)
    quantized = st.quantize(model, samples, batch=8)
    rows = quantized.description.ops[0].layer.rows
    assert (np.abs(rows.astype(np.int16)).max(axis=1) == 127).all()
    got = quantized.to_real(quantized.evaluate(quantized.to_input(samples)))
    want = model(Tensor(samples)).numpy().reshape(got.shape)
    assert np.sqrt(np.mean((got - want) ** 2) / np.mean(want**2)) < 0.05
