"""Wider attention, step 1: a rotary, a product, a softmax's values and an
activation table that read tensors of 9 to 16 bits (`docs/WIDER_ATTENTION.md`).

Each int function against its numpy reference at those widths, their bounds,
what is refused, the files and the independent reader, and the quantizer's
choice of what to widen with ``wide_reads``. The prover does not take these
yet; the last test holds it to refusing them until it does.
"""

import json

import numpy as np
import pytest
from test_independent_reader import evaluate as read_files
from test_laya import REFERENCE, small
from test_wide_tensors import values
from tinygrad import Tensor

import tinystark as st
from tinystark import quant as Q

READS = [9, 12, 13]


def exact(x):
    return x.astype(np.int64)


# --------------------------------------------------------------------------
# Each function at the new widths
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bits", READS)
@pytest.mark.parametrize("other", [8, "same"])
def test_a_product_of_wide_inputs(bits, other):
    other = bits if other == "same" else other
    rng = np.random.default_rng(bits * 100 + other)
    a, b = values(rng, bits, (3, 4, 5)), values(rng, other, (3, 4, 5))
    params = Q.ProductParams(bits + other - 12, 12, (bits, other))
    want = Q.product_ref(a, b, params)
    q = Q.rescale_ref(exact(a) * exact(b), params.shift)
    assert np.array_equal(want, Q.saturate_ref(q, 12))
    assert np.array_equal(Q.product(Tensor(a), Tensor(b), params).numpy(), want)


@pytest.mark.parametrize("bits", READS)
def test_a_rotary_of_a_wide_input(bits):
    rng = np.random.default_rng(bits)
    x = values(rng, bits, (4, 1, 6))
    cos, sin = (rng.integers(-(2**14), 2**14, size=(4, 1, 6)).astype(np.int32) for _ in range(2))
    params = Q.RotaryParams(cos, sin, bits + 6, 2, bits)
    want = Q.rotary_ref(x, params)
    assert want.dtype == np.int8
    partner = np.concatenate([x[2:], x[:2]])
    q = Q.rescale_ref(exact(cos) * exact(x) + exact(sin) * exact(partner), params.shift)
    assert np.array_equal(want, Q.saturate_ref(q))
    assert np.array_equal(Q.rotary(Tensor(x), params).numpy(), want)


@pytest.mark.parametrize("bits", READS)
@pytest.mark.parametrize("padded", [False, True])
def test_a_softmax_of_wide_values(bits, padded):
    rng = np.random.default_rng(bits + padded)
    scores = values(rng, 8, (2, 6, 6))
    v = values(rng, bits, (4, 1, 6))
    params = Q.SoftmaxParams(Q.softmax_weights(3), (1, 6), padded=padded, bits=bits)
    length = 4 if padded else None
    hints = Q.softmax_hints_ref(scores, v, params, length)
    want = Q.softmax_average_ref(scores, v, params, length)
    assert want.dtype == np.int16 and np.array_equal(want, hints.y)
    # The rounded average lies between the smallest value and the largest.
    assert v.min() <= want.min() and want.max() <= v.max()
    fast = Q.softmax_hints(scores, v, params, length)
    assert all(np.array_equal(getattr(fast, k), getattr(hints, k)) for k in ("acc", "y", "r", "total"))
    assert np.array_equal(Q.softmax_average(Tensor(scores), Tensor(v), params, length).numpy(), want)


@pytest.mark.parametrize("bits", READS)
def test_an_activation_of_a_wide_tensor(bits):
    rng = np.random.default_rng(bits)
    table = values(rng, bits, (1 << bits,))
    x = values(rng, bits, (3, 2, 5))
    want = Q.activation_ref(x, table)
    assert np.array_equal(want, table[exact(x) + (1 << (bits - 1))])
    assert np.array_equal(Q.activation(Tensor(x), table).numpy(), want)


def test_a_wide_table_from_a_function_covers_its_range():
    table = Q.table_from_function(lambda v: max(v, 0.0), 2, 2, 12)
    assert table.dtype == np.int16 and len(table) == 4096
    assert np.array_equal(table, np.maximum(np.arange(-2048, 2048), 0))
    # Saturated to its width, not to int8's.
    big = Q.table_from_function(lambda v: 2 * v, 0, 0, 12)
    assert big.min() == -2048 and big.max() == 2047 and big[2048 + 300] == 600


# --------------------------------------------------------------------------
# The bounds
# --------------------------------------------------------------------------


def test_a_products_bound_is_from_its_input_widths():
    assert Q.ProductParams(1).bound.abs_acc == 128 * 128
    assert Q.ProductParams(1, 8, (12, 9)).bound.abs_acc == 2048 * 256
    Q.ProductParams(1, 16, (15, 15))
    with pytest.raises(Q.QuantError, match="product cannot be proved"):
        Q.ProductParams(1, 16, (16, 16))
    for bad in ((8,), (8, 17), (8, 7), 8):
        with pytest.raises(Q.QuantError):
            Q.ProductParams(1, 8, bad)


def test_a_rotarys_bound_is_from_its_input_width():
    top = np.full((2, 1, 1), Q.ROTARY_MAX, np.int32)
    assert Q.RotaryParams(top, top, 1, 1, 12).bound.abs_acc == 2048 * 2 * Q.ROTARY_MAX
    with pytest.raises(Q.QuantError, match="rotary cannot be proved"):
        Q.RotaryParams(top, top, 1, 1, 16)
    assert Q.RotaryParams(top, top, 1, 1) != Q.RotaryParams(top, top, 1, 1, 12)


def test_a_softmax_of_wider_values_has_fewer_keys():
    assert [Q.max_softmax_keys(b) for b in (8, 9, 12, 16)] == [8192, 4096, 512, 32]
    weights = Q.softmax_weights(3)
    Q.SoftmaxParams(weights, (1, 512), bits=12).output_shape((1, 512, 512), (2, 1, 512))
    with pytest.raises(Q.QuantError, match="at most 512 scores"):
        Q.SoftmaxParams(weights, (1, 513), bits=12).output_shape((1, 513, 513), (2, 1, 513))
    # The weighted sums stay below 2**28 at every width.
    for bits in range(8, 17):
        assert 255 * Q.max_softmax_keys(bits) * Q.abs_max(bits) <= 255 * 2**20


# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------


def test_a_wide_table_must_be_of_its_width():
    Q.validate_table(np.zeros(4096, np.int16), 12)
    for bad, bits in [
        (np.zeros(4096, np.int8), 12),
        (np.zeros(2048, np.int16), 12),
        (np.full(4096, 2048, np.int16), 12),
        (np.zeros(256, np.int16), 8),
        (np.zeros(4096, np.int16), 8),
    ]:
        with pytest.raises(Q.QuantError):
            Q.validate_table(bad, bits)
    for bad in (np.zeros(255, np.int8), np.zeros(4095, np.int16), np.zeros(1 << 17, np.int16)):
        with pytest.raises(Q.QuantError):
            Q.table_bits(bad)


def test_an_activation_of_a_wide_tensor_follows_a_dense_layer_or_a_convolution():
    wide = np.arange(-2048, 2048, dtype=np.int16)
    conv = Q.ConvParams(np.ones((2, 2, 1, 1), np.int8), np.zeros(2, np.int32), 1, bits=12)
    Q.ConvLayer(conv, wide)
    Q.DenseLayer(Q.LinearParams(np.ones((2, 2), np.int8), np.zeros(2, np.int32), 1, bits=12), wide)
    with pytest.raises(Q.QuantError):
        Q.ConvLayer(conv, np.arange(-4096, 4096, dtype=np.int16))  # of 13 bits
    weights = Q.softmax_weights(3)
    for layer in (
        lambda: Q.ProductLayer(Q.ProductParams(1, 12), wide),
        lambda: Q.AddLayer(wide, bits=12),
        lambda: Q.SoftmaxLayer(Q.SoftmaxParams(weights, (1, 2), bits=12), wide),
    ):
        with pytest.raises(Q.QuantError):
            layer()

    def after_a_product(x):
        h = st.conv2d(x, conv)
        return st.activation(st.product(h, h, shift=8, bits=12, input_bits=(12, 12)), wide)

    with pytest.raises(Q.QuantError, match="follows a dense layer or a convolution"):
        st.export(after_a_product, (2, 2, 2))


def _conv(c_in, c_out, bits=8, input_bits=8, shift=4, seed=0):
    rng = np.random.default_rng(seed)
    weight = rng.integers(-20, 21, size=(c_out, c_in, 1, 1)).astype(np.int8)
    bias = rng.integers(-50, 51, size=c_out).astype(np.int32)
    return Q.ConvParams(weight, bias, shift, input_bits=input_bits, bits=bits)


@pytest.mark.parametrize(
    "reader",
    [
        lambda h: st.rotary(h, *(np.ones((4, 1, 6), np.int32),) * 2, shift=4, half=1),
        lambda h: st.rotary(h, *(np.ones((4, 1, 6), np.int32),) * 2, shift=4, half=1, input_bits=13),
        lambda h: st.product(h, h, shift=8, input_bits=(12, 8)),
        lambda h: st.softmax_average(st.channel_dot(h, h, shift=4), h, Q.softmax_weights(3)),
        lambda h: st.softmax_average(h.reshape(1, 4, 6), h, Q.softmax_weights(3), shape=(1, 4), bits=12),
    ],
    ids=["rotary for int8", "rotary for 13 bits", "product for 12 and 8", "softmax for int8", "wide scores"],
)
def test_a_reader_must_be_made_for_the_width_it_reads(reader):
    def model(x):
        return reader(st.conv2d(x, _conv(4, 4, bits=12)))

    with pytest.raises(Q.QuantError):
        st.export(model, (4, 1, 6))


# --------------------------------------------------------------------------
# A model with every new wide read, its files and the independent reader
# --------------------------------------------------------------------------

#: A GELU-like table of 12 bits, as a quantized feed-forward layer has.
GELU = Q.table_from_function(lambda v: 0.5 * v * (1 + np.tanh(0.8 * v)), 6, 6, 12)


def wide_model():
    rng = np.random.default_rng(5)
    cos, sin = (rng.integers(-(2**13), 2**13, size=(4, 1, 6)).astype(np.int32) for _ in range(2))
    query, key, value, up, gate = (_conv(4, 4, bits=12, seed=s) for s in range(5))
    out = _conv(4, 4, input_bits=12, shift=10, seed=6)

    def model(x):
        q = st.rotary(st.conv2d(x, query), cos, sin, shift=14, half=1, input_bits=12)
        k = st.rotary(st.conv2d(x, key), cos, sin, shift=14, half=1, input_bits=12)
        scores = st.channel_dot(q, k, shift=5, groups=2)
        average = st.softmax_average(scores, st.conv2d(x, value), Q.softmax_weights(2), bits=12)
        gated = st.product(
            st.activation(st.conv2d(x, up), GELU), st.conv2d(x, gate), shift=12, input_bits=(12, 12)
        )
        return st.add(st.conv2d(average, out), gated)

    return model


@pytest.fixture
def wide_files(tmp_path):
    description = st.export(wide_model(), (4, 1, 6))
    description.write(tmp_path / "m")
    return description, tmp_path / "m"


def test_the_files_of_a_model_with_wide_reads_say_what_it_computes(wide_files):
    description, directory = wide_files
    reads = {(op.kind, tuple(description.bits[i] for i in op.inputs), description.bits[op.output]) for op in description.ops}
    assert {("rotary", (12,), 8), ("softmax_average", (8, 12), 12), ("product", (12, 12), 8)} <= reads
    gelu = [op for op in description.ops if op.layer.table is not None and len(op.layer.table) == 4096]
    assert len(gelu) == 1 and description.bits[gelu[0].output] == 12
    read = st.ModelDescription.read(directory)
    assert read.bits == description.bits
    rng = np.random.default_rng(9)
    outputs = set()
    for k in range(6):
        x = rng.integers(-128, 128, size=(4, 1, 6)).astype(np.int8)
        if k == 0:
            x[:] = rng.choice([-128, 127], size=x.shape)
        want = read_files(directory, x.reshape(-1).tolist())
        y, _ = st.run(wide_model(), Tensor(x), read if k % 2 else description)
        assert y.numpy().reshape(-1).tolist() == want, k
        assert st.evaluate_batch(description, x[None])[0].reshape(-1).tolist() == want, k
        outputs.add(tuple(want))
    assert len(outputs) == 6


def test_the_reference_evaluates_a_model_with_wide_reads(wide_files):
    import importlib

    export = importlib.import_module("tinystark.export")
    description, _ = wide_files
    x = np.random.default_rng(3).integers(-128, 128, size=(4, 1, 6)).astype(np.int8)
    got = export.evaluate_ref(description, x)
    assert got[-1].y.reshape(-1).tolist() == st.evaluate_batch(description, x[None])[0].reshape(-1).tolist()
    softmax = next(v for v, op in zip(got, description.ops) if op.kind == "softmax_average")
    assert softmax.y.dtype == np.int16


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c, gelu, soft: c["operations"][gelu]["table"].__setitem__(5, 2048), "does not fit|outside 12 bits"),
        (lambda c, gelu, soft: c["operations"][gelu].update(table=list(range(-128, 128))), "table"),
        (lambda c, gelu, soft: c["operations"][soft].update(table=list(range(-2048, 2048))), "table"),
        (
            lambda c, gelu, soft: (c["tensors"][soft + 1].pop("bits"), c["operations"][soft].update(table=list(range(-128, 128)))),
            "writes a wide tensor",
        ),
    ],
    ids=["entry past 12 bits", "int8 table", "table on a softmax", "average int8"],
)
def test_a_files_wide_reads_must_be_what_its_operations_read(wide_files, change, message):
    description, directory = wide_files
    path = directory / "model.json"
    contents = json.loads(path.read_text())
    names = [op["type"] for op in contents["operations"]]
    gelu = next(k for k, op in enumerate(contents["operations"]) if len(op.get("table", [])) == 4096)
    soft = names.index("softmax_average")
    change(contents, gelu, soft)
    path.write_text(json.dumps(contents))
    with pytest.raises(Q.QuantError, match=message):
        st.ModelDescription.read(directory)


def test_the_prover_does_not_yet_take_wide_reads(wide_files, prover_binary):
    """Until steps 2 and 3 of the plan, setup refuses such a model."""
    _, directory = wide_files
    result = st.Prover(prover_binary).setup(directory)
    assert result.returncode != 0


# --------------------------------------------------------------------------
# The quantizer
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    with np.load(REFERENCE) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.slow
def test_a_small_laya_is_quantized_with_wide_reads(reference):
    model = small(reference)
    samples = np.random.default_rng(8).integers(3, 50, (48, 12))
    quantized = st.quantize(model, samples[:24], percentile=100.0, max_bits=16, wide_reads=12, batch=24)
    description = quantized.description
    kinds = {}
    for op in description.ops:
        key = (op.kind, tuple(description.bits[i] for i in op.inputs), description.bits[op.output])
        if op.layer.table is not None and len(op.layer.table) > 256:
            key += ("wide table",)
        kinds[key] = kinds.get(key, 0) + 1
    # Four blocks of the encoder: the queries, keys, values and gate, and the
    # GELU half with its table; and the values of the head's two layers.
    assert kinds[("conv2d", (8,), 12)] == 4 * 4 + 2
    assert kinds[("conv2d", (8,), 12, "wide table")] == 4
    assert kinds[("rotary", (12,), 8)] == 8
    assert kinds[("product", (12, 12), 16)] == 4
    assert kinds[("softmax_average", (8, 12), 12)] == 6
    assert kinds[("conv2d", (12,), 16)] == 6
    # The scores stay int8.
    assert all(k[1] == (8, 8) for k in kinds if k[0] == "channel_dot")

    ids = quantized.to_input(samples[:16])
    ints = quantized.evaluate(ids)
    reals = model(Tensor(samples[:16].astype(np.int32))).numpy().reshape(16, -1)
    got = quantized.to_real(ints).reshape(16, -1)
    # 15 of 16 agreed when this was written, and 14 without wide reads.
    assert np.corrcoef(got.ravel(), reals.ravel())[0, 1] > 0.99
    assert (got.argmax(axis=1) == reals.argmax(axis=1)).mean() >= 0.75
    y, _ = st.run(quantized.model, Tensor(ids[0]), description)
    assert np.array_equal(y.numpy().reshape(-1), ints[0].reshape(-1))


@pytest.mark.slow
def test_wide_reads_are_for_a_model_of_wide_tensors(reference):
    model = small(reference)
    samples = np.random.default_rng(8).integers(3, 50, (4, 12))
    with pytest.raises(Q.QuantError, match="give max_bits"):
        st.quantize(model, samples, wide_reads=12)
    with pytest.raises(Q.QuantError):
        st.quantize(model, samples, max_bits=16, wide_reads=17)
    # Without them nothing reads wide but what did before.
    description = st.quantize(model, samples, percentile=100.0, max_bits=16, batch=4).description
    assert all(
        description.bits[i] == 8
        for op in description.ops
        if op.kind in ("rotary", "softmax_average", "channel_dot")
        for i in op.inputs
    )
