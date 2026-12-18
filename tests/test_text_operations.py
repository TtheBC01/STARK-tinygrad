"""Milestone 24, step 1: the operations of a text encoder, in Python.

The product of two tensors, rotary position encoding, attention to the keys a
mask keeps, and an embedding read by token ids. Each against the spec's
numpy reference, its checks, and models of text against the reader that
shares no code with the package. Each is proved in a test of its own:
test_product_proof.py, test_mask_proof.py, test_rotary_proof.py and
test_embedding_proof.py.
"""

import numpy as np
import pytest
from test_independent_reader import evaluate
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant


def int8(rng, *shape):
    x = rng.integers(-128, 128, size=shape).astype(np.int8)
    x.flat[: min(x.size, 4)] = [-128, 127, -128, 127][: min(x.size, 4)]
    return x


# ----------------------------------------------------------------- product


def test_a_product_is_its_reference():
    rng = np.random.default_rng(1)
    for shape in [(5,), (3, 2, 4), (8, 1, 7)]:
        for shift in (1, 7, 14, 15):
            a, b = int8(rng, *shape), int8(rng, *shape)
            params = st.ProductParams(shift)
            want = quant.product_ref(a, b, params)
            assert np.array_equal(quant.product(Tensor(a), Tensor(b), params).numpy(), want)
            # The definition, element by element.
            acc = a.astype(np.int64) * b.astype(np.int64)
            assert np.array_equal(want, np.clip((acc + (1 << shift - 1)) >> shift, -128, 127))


def test_a_product_is_refused_where_it_cannot_be():
    with pytest.raises(st.QuantError, match="shift"):
        st.ProductParams(0)
    with pytest.raises(st.QuantError, match="one shape"):
        st.ProductParams(4).output_shape((2, 3), (3, 2))
    # The largest product is 2**14, so a rescale by 16 leaves q of 0 or 1
    # and by 17 still fits; by 30 it does not.
    with pytest.raises(st.QuantError, match="cannot be proved"):
        st.ProductParams(30)


# ------------------------------------------------------------------ rotary


def rotary_params(rng, channels=8, places=(1, 5), half=2, shift=14):
    shape = (channels, *places)
    cos = rng.integers(-quant.ROTARY_MAX, quant.ROTARY_MAX + 1, size=shape).astype(np.int32)
    sin = rng.integers(-quant.ROTARY_MAX, quant.ROTARY_MAX + 1, size=shape).astype(np.int32)
    return st.RotaryParams(cos, sin, shift, half)


def test_a_rotary_is_its_reference():
    rng = np.random.default_rng(2)
    for channels, half in [(8, 2), (8, 4), (12, 3), (4, 1)]:
        params = rotary_params(rng, channels, (2, 3), half)
        x = int8(rng, channels, 2, 3)
        want = quant.rotary_ref(x, params)
        assert np.array_equal(quant.rotary(Tensor(x), params).numpy(), want)
        # A batch, as evaluation has it.
        both = np.stack([x, x[::-1].copy()])
        partner = quant.rotary_partner(Tensor(both.astype(np.int32)), half).numpy()
        for k in range(2):
            assert np.array_equal(partner[k], both[k][quant.rotary_partners(channels, half)])


def test_rotary_pairs_each_half_of_a_run_with_the_other():
    assert quant.rotary_partners(8, 2).tolist() == [2, 3, 0, 1, 6, 7, 4, 5]
    assert quant.rotary_partners(4, 2).tolist() == [2, 3, 0, 1]
    with pytest.raises(st.QuantError, match="runs of 6"):
        quant.rotary_partners(8, 3)


def test_a_rotary_is_refused_where_it_cannot_be():
    rng = np.random.default_rng(3)
    good = rotary_params(rng)
    cos, sin = good.cos, good.sin
    for change, message in [
        (dict(cos=cos.astype(np.int64)), "int32"),
        (dict(cos=cos[:, 0]), "int32"),
        (dict(sin=sin[:, :, :3]), "one shape"),
        (dict(cos=np.where(cos == cos.max(), quant.ROTARY_MAX + 1, cos).astype(np.int32)), "at most"),
        (dict(half=3), "runs of 6"),
        (dict(half=0), "runs of 0"),
        (dict(shift=0), "shift"),
    ]:
        args = dict(cos=cos, sin=sin, shift=14, half=2) | change
        with pytest.raises(st.QuantError, match=message):
            st.RotaryParams(**args)
    with pytest.raises(st.QuantError, match="cannot read one of shape"):
        good.output_shape((8, 1, 4))
    # The bound is from the largest |cos| + |sin| of the model's own.
    small = st.RotaryParams(np.ones((4, 1, 2), np.int32), np.ones((4, 1, 2), np.int32), 1, 1)
    assert small.bound.abs_acc == 2 * 128


# --------------------------------------------------------------- embedding


def test_an_embedding_reads_the_rows_its_ids_name():
    rng = np.random.default_rng(4)
    rows = int8(rng, 30, 6)
    layer = st.EmbeddingLayer(rows)
    ids = np.array([0, 29, 5, 5, 17])
    want = quant.embedding_ref(ids, layer)
    assert want.shape == (6, 1, 5)
    for t, i in enumerate(ids):
        assert np.array_equal(want[:, 0, t], rows[i])
    assert np.array_equal(quant.embedding(Tensor(ids.astype(np.int32)), layer).numpy(), want)
    batch = np.stack([ids, ids[::-1]]).astype(np.int32)
    got = quant.embedding(Tensor(batch), layer).numpy()
    assert np.array_equal(got[1], quant.embedding_ref(ids[::-1], layer))


def test_an_embedding_is_refused_where_it_cannot_be():
    rows = np.zeros((10, 4), dtype=np.int8)
    layer = st.EmbeddingLayer(rows)
    for ids, message in [(np.array([10]), "from 0 to 9"), (np.array([-1]), "from 0 to 9"),
                         (np.array([0.5]), "integer")]:  # fmt: skip
        with pytest.raises(st.QuantError, match=message):
            quant.embedding_ref(ids, layer)
    with pytest.raises(st.QuantError, match="int8"):
        st.EmbeddingLayer(rows.astype(np.int16))
    with pytest.raises(st.QuantError, match="vocabulary, channels"):
        st.EmbeddingLayer(rows[0])
    with pytest.raises(st.QuantError, match="1 to"):
        st.EmbeddingLayer(np.zeros((0, 4), dtype=np.int8))
    with pytest.raises(st.QuantError, match="ids must be a dtypes.int Tensor"):
        quant.embedding(Tensor(np.array([1], dtype=np.int8)), layer)


# ------------------------------------------------------------------- masks


def window(queries, keys, reach):
    return (np.abs(np.arange(queries)[:, None] - np.arange(keys)[None]) <= reach).astype(np.uint8)


def test_a_masked_softmax_is_its_reference():
    rng = np.random.default_rng(5)
    weights = st.softmax_weights(4)
    for trial in range(12):
        groups, queries, keys, channels = 2, 5, 7, 4
        scores = int8(rng, groups, queries, keys)
        values = int8(rng, channels, 1, keys)
        mask = (rng.random((queries, keys)) < 0.4).astype(np.uint8)
        mask[np.arange(queries), rng.integers(0, keys, queries)] = 1
        params = st.SoftmaxParams(weights, (1, queries), mask)
        want = quant.softmax_hints_ref(scores, values, params)
        fast = quant.softmax_hints(scores, values, params)
        for part in ("max", "arg", "total", "weight", "acc", "y", "r"):
            assert np.array_equal(getattr(fast, part), getattr(want, part)), (trial, part)
        got = quant.softmax_average(Tensor(scores), Tensor(values), params).numpy()
        assert np.array_equal(got, quant.softmax_average_ref(scores, values, params))
        # A key the mask drops has no weight, and is never the largest.
        assert not want.weight[:, mask == 0].any()
        assert mask[np.arange(queries)[None], want.arg].all()


def test_what_a_mask_drops_does_not_matter():
    rng = np.random.default_rng(6)
    scores, values = int8(rng, 1, 6, 6), int8(rng, 4, 1, 6)
    mask = window(6, 6, 1)
    params = st.SoftmaxParams(st.softmax_weights(3), (1, 6), mask)
    before = quant.softmax_average_ref(scores, values, params)
    changed = scores.copy()
    changed[0][mask == 0] = 127
    assert np.array_equal(quant.softmax_average_ref(changed, values, params), before)
    # A mask that keeps every key is no mask.
    every = st.SoftmaxParams(st.softmax_weights(3), (1, 6), np.ones((6, 6), np.uint8))
    plain = st.SoftmaxParams(st.softmax_weights(3), (1, 6))
    assert np.array_equal(
        quant.softmax_average_ref(scores, values, every),
        quant.softmax_average_ref(scores, values, plain),
    )
    # A query that keeps one key is that key's value.
    one = st.SoftmaxParams(st.softmax_weights(3), (1, 6), np.eye(6, dtype=np.uint8))
    assert np.array_equal(quant.softmax_average_ref(scores, values, one), values)


def test_a_mask_is_refused_where_it_cannot_be():
    weights = st.softmax_weights(3)
    for mask, message in [
        (np.ones((6, 6), np.int32), "uint8"),
        (np.ones(6, np.uint8), "uint8"),
        (np.full((6, 6), 2, np.uint8), "only 0 and 1"),
        (np.zeros((6, 6), np.uint8), "at least one key"),
    ]:
        with pytest.raises(st.QuantError, match=message):
            st.SoftmaxParams(weights, (1, 6), mask)
    params = st.SoftmaxParams(weights, (1, 6), window(6, 5, 1))
    with pytest.raises(st.QuantError, match="mask has shape"):
        params.output_shape((1, 6, 6), (4, 1, 6))
    # Booleans are taken as 0 and 1.
    assert st.SoftmaxParams(weights, (1, 6), window(6, 6, 1).astype(bool)).mask.dtype == np.uint8


# ------------------------------------------------------------ text models


def random_text_model(rng):
    """A random model of text: an embedding, then attention with rotary and
    a mask or none, a gated product and adds, then a dense layer. As a
    function, its number of tokens and its vocabulary."""
    vocab, channels, tokens, heads = int(rng.integers(5, 40)), 8, int(rng.integers(3, 8)), 2
    half = channels // heads // 2

    def weight(*shape):
        return rng.integers(-128, 128, size=shape).astype(np.int8)

    def conv(c_out, c_in):
        bias = rng.integers(-3000, 3000, size=c_out).astype(np.int32)
        return st.ConvParams(weight(c_out, c_in, 1, 1), bias, int(rng.integers(6, 10)))

    def numbers():
        return rng.integers(-(2**14), 2**14, (channels, 1, tokens)).astype(np.int32)

    def table():
        return weight(256) if rng.random() < 0.4 else None

    rows = weight(vocab, channels)
    blocks = []
    for _ in range(int(rng.integers(1, 3))):
        mask = None
        if rng.random() < 0.6:
            mask = window(tokens, tokens, int(rng.integers(0, tokens)))
        blocks.append(dict(
            q=conv(channels, channels), k=conv(channels, channels), v=conv(channels, channels),
            out=conv(channels, channels), up=conv(channels, channels), gate=conv(channels, channels),
            down=conv(channels, channels), cos=numbers(), sin=numbers(), mask=mask,
            up_table=table(), product_table=table(), product_shift=int(rng.integers(6, 10)),
        ))  # fmt: skip
    head = st.LinearParams(weight(3, channels * tokens), np.zeros(3, np.int32), 10)

    def model(ids):
        h = st.embedding(ids, rows)
        for b in blocks:
            q = st.rotary(st.conv2d(h, b["q"]), b["cos"], b["sin"], shift=14, half=half)
            k = st.rotary(st.conv2d(h, b["k"]), b["cos"], b["sin"], shift=14, half=half)
            scores = st.channel_dot(q, k, shift=7, groups=heads)
            a = st.softmax_average(scores, st.conv2d(h, b["v"]), st.softmax_weights(3), mask=b["mask"])
            h = st.add(h, st.conv2d(a, b["out"]))
            up = st.conv2d(h, b["up"])
            if b["up_table"] is not None:
                up = st.activation(up, b["up_table"])
            g = st.product(up, st.conv2d(h, b["gate"]), shift=b["product_shift"])
            if b["product_table"] is not None:
                g = st.activation(g, b["product_table"])
            h = st.add(h, st.conv2d(g, b["down"]))
        return st.linear(st.flatten(h), head)

    return model, tokens, vocab


@pytest.mark.parametrize("seed", range(3))
def test_the_files_of_a_text_model_say_what_it_computes(seed, tmp_path):
    rng = np.random.default_rng(100 + seed)
    for k in range(4):
        model, tokens, vocab = random_text_model(rng)
        description = st.export(model, (tokens,), vocab=vocab)
        assert description.vocab == vocab and description.ops[0].kind == "embedding"
        directory = tmp_path / str(k)
        description.write(directory)
        ids = rng.integers(0, vocab, tokens).astype(np.int32)
        ids[0], ids[-1] = 0, vocab - 1
        want = evaluate(directory, ids.tolist())
        read = st.ModelDescription.read(directory)
        assert read.vocab == vocab
        y, witness = st.run(model, Tensor(ids), read if k % 2 else description)
        assert y.numpy().tolist() == want, (seed, k)
        assert st.evaluate_batch(description, ids[None])[0].tolist() == want
        assert st.evaluate_ref(description, ids)[-1].y.tolist() == want
        witness.write(tmp_path / "run", description)
        with np.load(tmp_path / "run" / "io.npz") as io:
            assert io[description.input_name].dtype == np.int32
            assert io[description.input_name].tolist() == ids.tolist()


def test_token_ids_are_read_by_the_first_layer_alone():
    rng = np.random.default_rng(7)
    rows = int8(rng, 20, 4)
    conv = st.ConvParams(int8(rng, 4, 4, 1, 1), np.zeros(4, np.int32), 8)
    head = st.LinearParams(int8(rng, 2, 12), np.zeros(2, np.int32), 9)

    def fine(ids):
        return st.linear(st.flatten(st.conv2d(st.embedding(ids, rows), conv)), head)

    description = st.export(fine, (3,), vocab=20)
    assert [op.kind for op in description.ops] == ["embedding", "conv2d", "linear"]
    with pytest.raises(st.QuantError, match="cannot read token ids"):
        st.export(lambda ids: st.linear(ids, head), (12,), vocab=20)
    offset = int8(rng, 4, 1, 3)

    def late(ids):
        c = st.constant(offset)
        return st.linear(st.flatten(st.add(st.embedding(ids, rows), c)), head)

    with pytest.raises(st.QuantError, match="is the model's first layer"):
        st.export(late, (3,), vocab=20)
    # And a description that says otherwise is refused as well.
    ops = description.ops
    swapped = (st.export(lambda x: st.linear(x, head), (12,)).ops[0],)
    with pytest.raises(st.QuantError, match="first layer, an embedding, alone"):
        st.ModelDescription(ops=swapped, input_shape=(12,), vocab=20)
    assert ops[0].kind == "embedding"
    # The vocabulary is the embedding's rows.
    with pytest.raises(st.QuantError, match="token ids are from 0 to 19"):
        st.export(fine, (3,), vocab=21)
    with pytest.raises(st.QuantError, match="20 rows, and the vocabulary 21"):
        st.ModelDescription(ops=description.ops, input_shape=(3,), vocab=21)
    # An embedding reads ids, so a model of int8 input cannot have one.
    with pytest.raises(st.QuantError, match="token ids"):
        st.export(fine, (3,))
    with pytest.raises(st.QuantError, match="this model's input is not ids"):
        st.ModelDescription(ops=description.ops, input_shape=(3,))
    with pytest.raises(st.QuantError, match="one dimension"):
        st.export(fine, (3, 1, 1), vocab=20)
    # Ids beyond the vocabulary, wherever they are given.
    with pytest.raises(st.QuantError, match="from 0 to 19"):
        st.evaluate_batch(description, np.array([[0, 20, 1]]))
    with pytest.raises(st.QuantError, match="from 0 to 19"):
        st.evaluate_ref(description, np.array([0, 20, 1]))
    with pytest.raises(st.QuantError, match="from 0 to 19"):
        st.run(fine, Tensor(np.array([0, 20, 1], np.int32)), description)
