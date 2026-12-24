"""Quantization spec v1: tensors of 9 to 16 bits, and scales below zero.

Each int function against its numpy reference at every width, the bounds a
wide input changes, what is refused, the files, and the quantizer's choice of
which tensors are wide. The prover's proofs of them are in
`test_independent_reader.py` and the prover's own tests; see
docs/WIDER_NUMBERS.md.
"""

import json

import numpy as np
import pytest
from tinygrad import Tensor

import tinystark as st
from tinystark import ptq, quantizer
from tinystark import quant as Q
from tinystark.real import RealOp

WIDTHS = [8, 9, 12, 13, 15, 16]


def values(rng, bits, shape):
    """Integers of ``bits`` bits, with both ends of the range among them."""
    low, high = Q.int_range(bits)
    x = rng.integers(low, high + 1, size=shape)
    x.reshape(-1)[:2] = (low, high)
    return x.astype(Q.numpy_dtype(bits))


def ints(a):
    return a.astype(np.int64)


# --------------------------------------------------------------------------
# Widths
# --------------------------------------------------------------------------


def test_a_width_is_8_to_16_bits_held_as_int8_or_int16():
    assert [Q.int_range(b) for b in (8, 9, 16)] == [(-128, 127), (-256, 255), (-32768, 32767)]
    assert [Q.abs_max(b) for b in (8, 16)] == [128, 32768]
    assert Q.numpy_dtype(8) == np.int8 and Q.numpy_dtype(9) == Q.numpy_dtype(16) == np.int16
    for bad in (7, 17, 0, 8.0, True, "8"):
        with pytest.raises(Q.QuantError):
            Q.check_bits(bad)


def test_an_int16_array_must_hold_values_of_its_width():
    x = np.array([255, -256], dtype=np.int16)
    Q._check_int_array(x, 9, "x")
    for bad in (np.array([256], dtype=np.int16), np.array([-257], dtype=np.int16)):
        with pytest.raises(Q.QuantError, match="x"):
            Q._check_int_array(bad, 9, "x")
    with pytest.raises(Q.QuantError):
        Q._check_int_array(np.array([1], dtype=np.int8), 9, "x")


@pytest.mark.parametrize("bits", WIDTHS)
def test_saturation_is_at_the_widths_bounds(bits):
    low, high = Q.int_range(bits)
    q = np.array([low - 1, low, -1, 0, high, high + 1, 2**40, -(2**40)], dtype=np.int64)
    want = np.array([low, low, -1, 0, high, high, high, low])
    assert np.array_equal(ints(Q.saturate_ref(q, bits)), want)
    got = Q.saturate(Tensor(q.clip(-(2**31), 2**31 - 1).astype(np.int32)), bits).numpy()
    assert got.dtype == Q.numpy_dtype(bits) and np.array_equal(ints(got), want)
    pre, b_lo, b_hi, d = Q.saturate_hints_ref(q, bits)
    assert np.array_equal(pre, Q.saturate_ref(q, bits))
    # The two selectors, and the distance past the bound each says.
    assert b_lo.tolist() == [1, 0, 0, 0, 0, 0, 0, 1] and b_hi.tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert d[0] == low - 1 - q[0] + 0 and d[5] == q[5] - high - 1


# --------------------------------------------------------------------------
# Each operation that reads or writes a wide tensor, against its reference
# --------------------------------------------------------------------------


@pytest.mark.parametrize("input_bits, bits", [(8, 16), (16, 8), (13, 13), (16, 16), (9, 12)])
def test_a_dense_layer_and_a_convolution_of_any_widths(input_bits, bits):
    rng = np.random.default_rng(input_bits * 100 + bits)
    weight = rng.integers(-128, 128, size=(5, 12)).astype(np.int8)
    bias = rng.integers(-3000, 3000, size=5).astype(np.int32)
    linear = Q.LinearParams(weight, bias, 9, input_bits=input_bits, bits=bits)
    x = values(rng, input_bits, 12)
    want = Q.linear_ref(x, linear)
    assert want.dtype == Q.numpy_dtype(bits)
    assert np.array_equal(Q.linear(Tensor(x), linear).numpy(), want)
    # The bound takes each input at up to 2**(b - 1).
    top = int(np.abs(ints(weight)).sum(axis=1).max(initial=0))
    assert linear.bound.abs_acc <= Q.abs_max(input_bits) * top + 3000
    assert np.abs(Q.linear_accumulate_ref(x, linear)).max() <= linear.bound.abs_acc

    conv = Q.ConvParams(
        rng.integers(-128, 128, size=(4, 3, 3, 3)).astype(np.int8),
        rng.integers(-3000, 3000, size=4).astype(np.int32),
        11, (1, 2), (1, 0), input_bits=input_bits, bits=bits,
    )  # fmt: skip
    x = values(rng, input_bits, (3, 5, 6))
    want = Q.conv2d_ref(x, conv)
    assert want.dtype == Q.numpy_dtype(bits)
    assert np.array_equal(Q.conv2d(Tensor(x), conv).numpy(), want)


@pytest.mark.parametrize("widths", [((16, 16), 16), ((8, 16), 16), ((16, 13), 8), ((9, 8), 12)])
def test_an_add_of_any_widths(widths):
    (wa, wb), bits = widths
    rng = np.random.default_rng(wa + 10 * wb + 100 * bits)
    a, b = values(rng, wa, (3, 4, 5)), values(rng, wb, (3, 4, 5))
    for shifts, shift in (((0, 0), 0), ((2, 0), 3), ((0, 5), 1)):
        want = Q.add_ref(a, b, shifts, shift, (wa, wb), bits)
        assert want.dtype == Q.numpy_dtype(bits)
        got = Q.add(Tensor(a), Tensor(b), shifts, shift, (wa, wb), bits).numpy()
        assert np.array_equal(got, want)
        total = ints(a) * (1 << shifts[0]) + ints(b) * (1 << shifts[1])
        if shift:
            total = (total + (1 << (shift - 1))) >> shift
        assert np.array_equal(ints(want), np.clip(total, *Q.int_range(bits)))


@pytest.mark.parametrize("bits", [8, 13, 15, 16])
def test_a_product_written_wide(bits):
    rng = np.random.default_rng(bits)
    a, b = values(rng, 8, (2, 3, 7)), values(rng, 8, (2, 3, 7))
    params = Q.ProductParams(1, bits)
    want = Q.product_ref(a, b, params)
    assert want.dtype == Q.numpy_dtype(bits)
    assert np.array_equal(Q.product(Tensor(a), Tensor(b), params).numpy(), want)
    assert np.array_equal(ints(want), np.clip((ints(a) * ints(b) + 1) >> 1, *Q.int_range(bits)))


def test_a_join_and_a_part_copy_a_wide_tensor_as_it_is():
    rng = np.random.default_rng(5)
    a, b = values(rng, 16, (2, 3, 4)), values(rng, 16, (2, 3, 4))
    join = Q.ConcatLayer("channels", None)
    assert np.array_equal(Q.concat_ref([a, b], join), np.concatenate([a, b]))
    assert np.array_equal(Q.concat([Tensor(a), Tensor(b)], join).numpy(), np.concatenate([a, b]))
    part = Q.TakeLayer("channels", 1, 2, None)
    assert np.array_equal(Q.take(Tensor(a), part).numpy(), a[1:2])
    with pytest.raises(Q.QuantError):
        Q.concat_ref([a, values(rng, 8, (2, 3, 4))], join)


# --------------------------------------------------------------------------
# Layer normalization of a wide tensor
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, positions, bits, gain_max", [(1024, 5, 16, 1500), (64, 9, 13, 3000), (7, 5, 9, 4000), (2047, 5, 16, 900)]
)
def test_a_layer_normalization_of_a_wide_tensor(n, positions, bits, gain_max):
    rng = np.random.default_rng(n + bits)
    params = Q.LayerNormParams.wide_of(rng.integers(-gain_max, gain_max, n).astype(np.int32), 4, bits)
    assert params.wide and params.input_bits == bits and params.scale.tolist() == [1] * n
    low, high = Q.int_range(bits)
    x = values(rng, bits, (n, 1, positions))
    x[:, 0, 0] = high
    x[0, 0, 1] = low
    x[:, 0, 2] = 5  # every channel alike: zeros
    x[:, 0, 3] = rng.integers(-2, 3, n)
    x[3 % n, 0, 3] = high  # one very large channel among small ones
    hints = Q.layer_norm_hints_ref(x, params)
    got = Q.layer_norm_quotient(Tensor(x), params).numpy().astype(np.int64)
    assert np.array_equal(got.reshape(n, -1), hints.q.reshape(n, -1))
    q = hints.q.reshape(n, -1)
    assert not q[:, 2].any()
    assert np.array_equal(Q.layer_norm(Tensor(x), params).numpy(), Q.layer_norm_ref(x, params))
    # By its definition, in Python's integers, for one position.
    column = [int(v) for v in x[:, 0, 4]]
    m, squares = sum(column), sum(v * v for v in column)
    sigma = int(np.floor(np.sqrt(float(n * squares - m * m)))) + 1
    sigma = next(s for s in range(sigma - 3, sigma + 4) if (s - 1) ** 2 <= n * squares - m * m < s * s)
    t = max(0, sigma.bit_length() - Q.WIDE_NORM_DIVISOR_BITS)
    d = (sigma >> t) << params.shift
    want = [(2 * ((n * v - m + (1 << t >> 1)) >> t) * int(g) + d) // (2 * d) for v, g in zip(column, params.gain)]
    assert q[:, 4].tolist() == want
    assert Q.wide_position_shift(hints.root[4]) == t


def test_with_no_shift_it_is_the_int8_layer_normalization_with_every_scale_1():
    rng = np.random.default_rng(6)
    gain = rng.integers(-60, 60, 32).astype(np.int32)
    x = values(rng, 8, (32, 1, 20))
    wide = Q.layer_norm_hints_ref(x.astype(np.int16), Q.LayerNormParams.wide_of(gain, 3, 9))
    narrow = Q.layer_norm_hints_ref(x, Q.LayerNormParams(np.ones(32, np.int32), gain, 3))
    assert all(Q.wide_position_shift(r) == 0 for r in wide.root)
    assert np.array_equal(wide.q, narrow.q) and np.array_equal(wide.root, narrow.root)


def test_the_bounds_of_a_wide_layer_normalization():
    gain = np.full(2047, 900, dtype=np.int32)
    Q.LayerNormParams.wide_of(gain, 4, 16)
    # n * Q - m**2 reaches 2**52 with 2,048 channels of 16 bits.
    with pytest.raises(Q.QuantError, match="variance"):
        Q.LayerNormParams.wide_of(np.full(2048, 10, dtype=np.int32), 0, 16)
    Q.LayerNormParams.wide_of(np.full(2048, 10, dtype=np.int32), 0, 15)
    # The division: gains of up to about 4,093 at a shift of 0 for 1,024
    # channels, nearly 12 bits.
    Q.LayerNormParams.wide_of(np.full(1024, 4000, dtype=np.int32), 0, 16)
    with pytest.raises(Q.QuantError, match="division"):
        Q.LayerNormParams.wide_of(np.full(1024, 4200, dtype=np.int32), 0, 16)
    # A wide tensor's channels have no scales.
    with pytest.raises(Q.QuantError):
        Q.LayerNormParams(np.array([1, 2], np.int32), np.array([5, 5], np.int32), 0, 16)


# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------


def test_a_wide_tensor_has_no_activation_but_one_of_its_width_after_a_layer():
    """Since wider attention (`test_wide_reads.py`), a dense layer or a
    convolution may give a wide tensor an activation by a table of its own
    width; an int8 table, and an activation after anything else, are still
    refused."""
    conv = Q.ConvParams(np.ones((2, 2, 1, 1), np.int8), np.zeros(2, np.int32), 1, bits=12)
    with pytest.raises(Q.QuantError):
        Q.ConvLayer(conv, Q.relu_table())
    with pytest.raises(Q.QuantError):
        Q.AddLayer(Q.identity_table(), bits=16)
    with pytest.raises(Q.QuantError):
        Q.ProductLayer(Q.ProductParams(1, 13), Q.relu_table())

    def model(x):
        return st.activation(st.conv2d(x, conv), Q.relu_table())

    with pytest.raises(Q.QuantError):
        st.export(model, (2, 2, 2))


def test_a_wide_input_past_a_layers_bound_is_refused():
    weight = np.full((1, 2**14), 127, dtype=np.int8)
    Q.LinearParams(weight, np.zeros(1, np.int32), 20)
    with pytest.raises(Q.QuantError, match="30"):
        Q.LinearParams(weight, np.zeros(1, np.int32), 20, input_bits=16)


def _widen(bits):
    return Q.ConvParams(np.ones((2, 2, 1, 1), np.int8), np.zeros(2, np.int32), 1, bits=bits)


def _narrow(input_bits):
    return Q.ConvParams(np.ones((2, 2, 1, 1), np.int8), np.zeros(2, np.int32), 6, input_bits=input_bits)


@pytest.mark.parametrize(
    "reader",
    [
        lambda h: st.conv2d(h, _narrow(8)),  # made for int8
        lambda h: st.conv2d(h, _narrow(13)),  # made for another width
        lambda h: st.max_pool2d(h, 1),
        lambda h: st.channel_dot(h, h, shift=4),
        lambda h: st.product(h, h, shift=4),
        lambda h: st.layer_norm(h, Q.LayerNormParams(np.ones(2, np.int32), np.ones(2, np.int32), 0)),
        lambda h: st.add(h, h),
        lambda h: st.concat([h, st.conv2d(h, _narrow(12))], axis="channels"),
    ],
)
def test_a_layer_must_be_made_for_the_width_it_reads(reader):
    def model(x):
        return st.conv2d(reader(st.conv2d(x, _widen(12))), _narrow(8))

    with pytest.raises(Q.QuantError):
        st.export(model, (2, 2, 2))


def test_what_reads_a_wide_tensor_may_be_given_it():
    norm = Q.LayerNormParams.wide_of(np.array([40, -40], np.int32), 0, 12)

    def model(x):
        h = st.conv2d(x, _widen(12))
        h = st.add(h, h, input_bits=(12, 12), bits=12)
        h = st.concat([h, st.take(h, 0, 1, axis="channels")], axis="channels")
        h = st.take(h, 0, 2, axis="channels")
        return st.layer_norm(h, norm)

    description = st.export(model, (2, 2, 2))
    assert [description.bits[op.output] for op in description.ops] == [12, 12, 12, 12, 12, 8]


# --------------------------------------------------------------------------
# The files
# --------------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    norm = Q.LayerNormParams.wide_of(np.array([40, -40], np.int32), 2, 12)

    def model(x):
        return st.layer_norm(st.conv2d(x, _widen(12)), norm)

    description = st.export(model, (2, 2, 2))
    description.write(tmp_path / "m")
    return description, tmp_path / "m"


def test_a_model_with_a_wide_tensor_is_of_v1_and_says_its_widths(written):
    description, directory = written
    contents = json.loads((directory / "model.json").read_text())
    assert contents["quantization"] == "tinystark-quant-v1"
    assert [t.get("bits") for t in contents["tensors"]] == [None, 12, None]
    conv, norm = contents["operations"]
    assert "table" not in conv and "table" in norm
    with np.load(directory / "weights.npz") as weights:
        assert "op1.gain" in weights.files and "op1.scale" not in weights.files
    read = st.ModelDescription.read(directory)
    assert read.bits == description.bits and read.ops[1].params == description.ops[1].params
    x = np.arange(-4, 4, dtype=np.int8).reshape(2, 2, 2)

    def model(h):
        return st.layer_norm(st.conv2d(h, _widen(12)), read.ops[1].params)

    _, witness = st.run(model, Tensor(x), read)
    witness.write(directory / "run", read)
    with np.load(directory / "run" / "witness.npz") as arrays:
        assert arrays["t1"].dtype == np.int16 and arrays["op0.pre"].dtype == np.int16
        assert arrays["t2"].dtype == np.int8


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda c: c["tensors"][1].update(bits=8), "width"),
        (lambda c: c["tensors"][1].update(bits=17), "width"),
        (lambda c: c["tensors"][1].update(bits="12"), "width"),
        # The conv's output int8, with no table; a normalization's wide.
        (lambda c: c["tensors"][1].pop("bits"), "table"),
        (lambda c: c["tensors"][2].update(bits=12), "table"),
        (lambda c: c["operations"][0].update(table=[0] * 256), "table"),
        (lambda c: c["operations"][1].pop("table"), "table"),
        (lambda c: c.update(quantization="tinystark-quant-v0"), "v0"),
        # A name that is no spec's, and v2, which is of wide weights.
        (lambda c: c.update(quantization="tinystark-quant-v3"), "quantization"),
        (lambda c: c.update(quantization="tinystark-quant-v2"), "wider than 8 bits"),
    ],
)
def test_a_files_widths_must_be_what_its_operations_read(written, change, message):
    _, directory = written
    path = directory / "model.json"
    contents = json.loads(path.read_text())
    change(contents)
    path.write_text(json.dumps(contents))
    with pytest.raises(Q.QuantError, match=message):
        st.ModelDescription.read(directory)


# --------------------------------------------------------------------------
# Choosing scales and widths
# --------------------------------------------------------------------------


def test_a_scale_for_a_width_and_below_zero():
    assert ptq.scale_for(1.0) == 6 and ptq.scale_for(1.0, 16) == 14
    assert ptq.scale_for(31903.0) == 0 and ptq.scale_for(31903.0, 16) == 0
    assert ptq.scale_for(5000.0, 8, -24) == -6 and ptq.scale_for(5000.0, 8) == 0
    assert ptq.scale_for(2.0**40, 8, -24) == -24
    assert ptq.largest_held(-6) == 127 * 64 and ptq.scale_for(ptq.largest_held(-6), 8, -24) == -6
    for bad in (1, -25, 0.5):
        with pytest.raises(Q.QuantError):
            ptq.scale_for(1.0, 8, bad)
    held = ptq.quantize_values(np.array([-1e9, 1.5, 1e9]), 2, 13)
    assert held.dtype == np.int16 and held.tolist() == [-4096, 6, 4095]
    assert ptq.quantize_values(np.array([5000.0]), -6).tolist() == [78]


def test_a_layer_quantized_to_a_wide_output_or_a_scale_below_zero():
    weight, bias = np.array([[0.5, -0.25]]), np.array([0.0])
    wide = ptq.quantize_layer(weight, bias, 4, 900.0, bits=16)
    assert wide.f_y == min(ptq.scale_for(900.0, 16), wide.f_w + 4 - 1)
    low = ptq.quantize_layer(weight * 200, bias, -3, 90000.0, bits=8, lowest=-24)
    assert low.f_y < 0 and low.shift == low.f_w - 3 - low.f_y >= 1
    with pytest.raises(Q.QuantError):
        ptq.quantize_layer(weight, bias, -3, 1.0)
    assert ptq.add_shifts(-2, 3, -1, lowest=-24) == ((5, 0), 4)
    with pytest.raises(Q.QuantError):
        ptq.add_shifts(-2, 3, -1)
    norm = ptq.quantize_layer_norm(np.full(1024, 1.3), 5, input_bits=16)
    assert norm.wide and norm.shift == ptq.NORM_GAIN_BITS
    with pytest.raises(Q.QuantError, match="scales"):
        ptq.quantize_layer_norm(np.full(4, 1.3), 5, np.ones(4, np.int32), input_bits=16)


def _op(kind, inputs, activation=None, **rest):
    return RealOp(kind=kind, inputs=inputs, shape=(4, 1, 1), activation=activation, **rest)


def test_the_tensors_made_wide_are_a_streams_and_a_gate():
    small = np.full((4, 4, 1, 1), 0.1)
    # Rows of 128 weights of 64 each, once in int8: 2**13.
    huge = np.full((4, 128, 1, 1), 1.0)
    ops = [
        _op("layer_norm", (0,), gain=np.ones(4)),  # 1: the stream's first tensor stays int8
        _op("conv2d", (1,), weight=small, bias=np.zeros(4)),  # 2: writes into the stream
        _op("add", (1, 2)),  # 3
        _op("conv2d", (3,), weight=small, bias=np.zeros(4), activation=np.tanh),  # 4: an activation
        _op("product", (4, 4)),  # 5: a gate
        _op("conv2d", (5,), weight=small, bias=np.zeros(4)),  # 6
        _op("add", (3, 6)),  # 7
        _op("layer_norm", (7,), gain=np.ones(4)),  # 8
        _op("conv2d", (8,), weight=small, bias=np.zeros(4)),  # 9: the output
    ]
    assert quantizer._widths(ops, 8) == [8] * 10
    assert quantizer._widths(ops, 16) == [8, 8, 16, 16, 8, 16, 16, 16, 8, 8]
    # A reader whose bound a wide input would break narrows what it reads.
    assert quantizer._reader_bits(_op("conv2d", (0,), weight=huge, bias=np.zeros(4)), 16) == 15
    assert quantizer._reader_bits(_op("max_pool2d", (0,)), 16) == 8


def test_wide_tensors_are_asked_for_one_way():
    def model(x):
        return x

    samples = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(Q.QuantError, match="one"):
        st.quantize(model, samples, channel_numbers=4, max_bits=16)
    with pytest.raises(Q.QuantError, match="max_bits"):
        st.quantize(model, samples, max_bits=17)


@pytest.mark.slow
def test_a_transformer_quantized_with_a_wide_stream_is_saved_and_cut(tmp_path):
    from test_quantize_transformers import Tokens, normal

    from tinystark.chain import part_dir

    net, samples = Tokens(class_size=40.0), normal(5, 32, 3, 8, 8)
    quantized = st.quantize(net, samples, percentile=100, max_bits=16, batch=32)
    description = quantized.description
    bits = [description.bits[op.output] for op in description.ops]
    kinds = [op.kind for op in description.ops]
    # The class token is a constant and the patches a convolution with
    # nothing after it: one width, the constant's. The adds after them, and
    # what writes into those, are wide; nothing else is.
    assert {k for k, b in zip(kinds, bits) if b > 8} == {"add", "conv2d"}
    assert [b for k, b in zip(kinds, bits) if k == "add"] == [16, 16, 16]
    assert bits[kinds.index("concat")] == 8
    quantized.save(tmp_path / "saved")
    again = st.load_quantized(tmp_path / "saved")
    assert again.description.bits == description.bits and again.scales == quantized.scales
    x = quantized.to_input(samples[:6])
    ints = quantized.evaluate(x)
    assert np.array_equal(again.evaluate(x), ints)
    # Cut at each wide tensor that can be cut at: a segment begins and ends
    # at one, and the chain still computes the model.
    wide = [name for name in st.cuts(description) if description.bits[name] > 8]
    assert wide
    chain = st.segment(description, cuts=wide[:2])
    assert [part.input_bits for part in chain.segments[1:]] == [16] * len(chain.segments[1:])
    out = st.run_chain(chain, Tensor(x[0]), tmp_path / "run")
    assert np.array_equal(out.numpy().reshape(-1), ints[0].reshape(-1))
    with np.load(part_dir(tmp_path / "run", 1, len(chain.segments)) / "io.npz") as io:
        assert io[chain.segments[1].input_name].dtype == np.int16
