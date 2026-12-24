"""Milestone 16: the quantizer.

A model written once in real numbers, with `tinystark.real`, becomes an
int8 model that can be proved. These tests check that the functions refuse
what the int8 model could not follow, that the record is the model, that the
quantizer gives exactly what the two hand-written conversions gave, that the
batch evaluation is the spec's arithmetic for every kind of operation, that a
saved model is read back, and that what comes out is proved.
"""

import json
import math

import hand_conversion as hand
import numpy as np
import pytest
from conftest import REPO_ROOT, SLOW_DEVICES
from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context

import tinystark as st
from tinystark import ptq, quantizer, real
from tinystark import quant as Q
from tinystark.quant import QuantError


def normal(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def set_bn(bn, seed):
    """Statistics and an affine part that are not the identity."""
    rng = np.random.default_rng(seed)
    n = bn.running_mean.shape[0]
    for tensor, values in [
        (bn.running_mean, rng.normal(0, 1, n)),
        (bn.running_var, rng.uniform(0.3, 3, n)),
        (bn.weight, rng.normal(1, 0.3, n)),
        (bn.bias, rng.normal(0, 1, n)),
    ]:
        tensor.assign(Tensor(values.astype(np.float32))).realize()


class SmallNet:
    """Every function of `real` once at least, on (n, 3, 8, 8)."""

    def __init__(self, seed=0):
        Tensor.manual_seed(seed)
        self.stem = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm(8)
        self.depthwise = nn.Conv2d(8, 8, 3, padding=1, groups=8)
        self.side = nn.Conv2d(8, 8, 1)
        self.down = nn.Conv2d(8, 12, (3, 2), stride=(2, 1), padding=(1, 0), groups=4)
        self.hidden = nn.Linear(12 * 2 * 1, 16, bias=False)
        self.hidden_bn = nn.BatchNorm(16)
        self.last = nn.Linear(16, 5)
        set_bn(self.stem_bn, seed + 1)
        set_bn(self.hidden_bn, seed + 2)
        # Large values ahead of the sigmoid, so that its input and its output
        # are at different scales.
        self.depthwise.weight.assign(self.depthwise.weight * 12).realize()

    def __call__(self, x):
        h = real.relu(real.batch_norm(real.conv2d(x, self.stem), self.stem_bn))
        h = real.max_pool2d(h, 3, 1, 1)
        r = real.activation(real.conv2d(h, self.depthwise), Tensor.sigmoid)
        h = real.activation(real.add(r, real.conv2d(h, self.side)), Tensor.relu6)
        h = real.conv2d(h, self.down)  # 12 x 4 x 7
        h = real.avg_pool2d(h, (2, 5))  # 12 x 2 x 1
        h = real.batch_norm(real.linear(real.flatten(h), self.hidden), self.hidden_bn)
        return real.linear(real.relu(h), self.last)


@pytest.fixture(scope="module")
def small():
    net = SmallNet()
    samples = normal(1, 48, 3, 8, 8)
    return net, samples, st.quantize(net, samples)


def steps_of_mlp(*layers):
    def model(x):
        for layer in layers[:-1]:
            x = real.relu(real.linear(x, layer))
        return real.linear(x, layers[-1])

    return model


# --------------------------------------------------------------------------
# What the real functions refuse
# --------------------------------------------------------------------------


def test_outside_of_quantizing_the_functions_are_tinygrads():
    """So that a model written with them can be trained: each gives what the
    tinygrad layer gives, in training mode too, and gradients flow."""
    x = Tensor(normal(2, 4, 3, 8, 8))
    conv, bn, fc = nn.Conv2d(3, 5, 3), nn.BatchNorm(5), nn.Linear(5 * 9, 2)
    plain = bn(conv(x)).relu().max_pool2d(2).flatten(1).linear(fc.weight.transpose(), fc.bias)
    h = real.max_pool2d(real.relu(real.batch_norm(real.conv2d(x, conv), bn)), 2)
    assert np.array_equal(real.linear(real.flatten(h), fc).numpy(), plain.numpy())
    pooled = real.avg_pool2d(x, (2, 3), 2, 1)
    assert np.allclose(pooled.numpy(), x.avg_pool2d((2, 3), 2, padding=1).numpy())
    before = bn.running_mean.numpy().copy()
    with Context(TRAINING=1):
        loss = real.batch_norm(real.conv2d(x, conv), bn).square().mean()
        grad = loss.gradient(conv.weight)[0].numpy()
    assert np.abs(grad).max() > 0
    assert not np.array_equal(bn.running_mean.numpy(), before)


def refused(model, message, shape=(4, 3, 8, 8)):
    with pytest.raises(QuantError, match=message):
        st.quantize(model, normal(3, *shape))


def test_a_tensor_that_went_through_anything_else_is_refused():
    conv, other = nn.Conv2d(3, 3, 3, padding=1), nn.Conv2d(3, 3, 3, padding=1)
    unchanged = "unchanged"
    refused(lambda x: real.conv2d(real.conv2d(x, conv).relu(), other), unchanged)
    refused(lambda x: real.conv2d(x * 2, conv), unchanged)
    refused(lambda x: real.conv2d(x, conv) + 1, unchanged)
    refused(lambda x: real.add(real.conv2d(x, conv), x + 1), unchanged)
    refused(lambda x: real.flatten(x - x.mean()), unchanged)
    refused(lambda x: real.max_pool2d(real.conv2d(x, conv)[:, :, :4], 2), unchanged)
    refused(lambda x: real.avg_pool2d(real.conv2d(x, conv).contiguous(), 2), unchanged)

    def unread(x):
        real.conv2d(x, other)
        return real.conv2d(x, conv)

    refused(unread, "nothing reads")

    def an_earlier_one(x):
        h = real.conv2d(x, conv)
        real.conv2d(h, other)
        return h

    refused(an_earlier_one, "last layer")
    refused(lambda x: x, "no tinystark.real layer")


def test_an_activation_directly_follows_a_layer():
    """It is folded into the layer before it. The value before it is then not
    a tensor of the int8 model, so nothing else may read it."""
    conv, other, bn = nn.Conv2d(3, 3, 3, padding=1), nn.Conv2d(3, 3, 1), nn.BatchNorm(3)

    def read_first(x):
        h = real.conv2d(x, conv)
        r = real.conv2d(h, other)
        return real.add(real.relu(h), r)

    def read_after(x):
        h = real.conv2d(x, conv)
        return real.add(real.relu(h), h)

    follow = "directly follow"
    refused(read_first, follow)
    refused(read_after, "unchanged")
    refused(lambda x: real.conv2d(real.relu(x), conv), follow)
    refused(lambda x: real.relu(real.flatten(real.conv2d(x, conv))), follow)
    refused(lambda x: real.relu(real.relu(real.conv2d(x, conv))), "one activation")
    nothing = "compute nothing"
    refused(lambda x: real.conv2d(real.relu(real.take(x, 0, 4, axis="positions")), conv), nothing)
    refused(lambda x: real.relu(real.concat([x, x], axis="channels")), nothing)
    refused(lambda x: real.add(x, real.relu(real.constant(x[0], x))), nothing)
    forgetful = nn.BatchNorm(3, track_running_stats=False)
    refused(lambda x: real.batch_norm(real.conv2d(x, conv), forgetful), "running statistics")
    # A normalization has no such rule: see tests/test_quantize_transformers.py.
    quantized = st.quantize(lambda x: real.relu(real.batch_norm(read_after_add(x, conv), bn)), normal(0, 8, 3, 8, 8))
    assert [op.kind for op in quantized.description.ops] == ["conv2d", "add", "conv2d"]


def read_after_add(x, conv):
    return real.add(real.conv2d(x, conv), x)


def test_layers_the_int8_model_has_no_counterpart_for_are_refused():
    x = Tensor(normal(4, 2, 4, 9, 9))

    def no(message, fn):
        with pytest.raises(QuantError, match=message):
            fn()

    # Refused when first called, whether or not it is being quantized.
    no("dilation", lambda: real.conv2d(x, nn.Conv2d(4, 4, 3, dilation=2)))
    no("both sides alike", lambda: real.conv2d(x, nn.Conv2d(4, 4, 2, padding="same")))
    no("both sides alike", lambda: real.conv2d(x, nn.Conv2d(4, 4, 3, padding=(0, 1, 0, 0))))
    no("nn.Conv2d", lambda: real.conv2d(x, nn.ConvTranspose2d(4, 4, 3)))
    no("nn.Conv2d", lambda: real.conv2d(x, nn.Linear(9, 9)))
    no("nn.Conv2d", lambda: real.conv2d(x, lambda t: t))
    no("two dimensions", lambda: real.conv2d(x, nn.Conv1d(4, 4, 3)))
    no("nn.Linear", lambda: real.linear(x.flatten(1), nn.Conv2d(4, 4, 3)))
    no("nn.BatchNorm", lambda: real.batch_norm(x, nn.GroupNorm(2, 4)))
    no("features", lambda: real.linear(x, nn.Linear(9, 9)))
    no("channels, height, width", lambda: real.conv2d(x[0], nn.Conv2d(4, 4, 3)))
    no("real numbers", lambda: real.conv2d(x.cast(dtypes.int8), nn.Conv2d(4, 4, 3)))
    no("same shape", lambda: real.add(x, x[:, :1]))
    no("padding", lambda: real.max_pool2d(x, 2, 2, 2))
    no("shape it was given", lambda: real.activation(x, lambda t: t.sum(axis=1)))

    class Doubled(nn.Linear):
        def __call__(self, x):
            return super().__call__(x) * 2

    no("nn.Linear", lambda: real.linear(x.flatten(1), Doubled(324, 3)))
    # tinygrad's "same" padding, where it is alike on both sides.
    assert real.conv2d(x, nn.Conv2d(4, 4, (3, 5), padding="same")).shape == x.shape


def test_what_quantize_is_given_is_checked():
    fc = nn.Linear(6, 3)
    good = normal(5, 10, 6)

    def model(x):
        return real.linear(x, fc)

    def no(message, samples=good, **options):
        with pytest.raises(QuantError, match=message):
            st.quantize(model, samples, **options)

    no("real numbers", np.zeros((4, 6), dtype=np.int8))
    no("a batch", good[0])
    no("a batch", good[:0])
    for bad in (np.nan, np.inf):
        samples = good.copy()
        samples[3, 2] = bad
        no("finite", samples)
    for percentile in (0, 101, -1, math.nan, "high", (), (99, 99)):
        no("percentile", percentile=percentile)
    no("give a score", percentile=(100, 99))
    no("not a number", percentile=(100, 99), score=lambda q: math.nan)
    for input_scale in (-1, 25, 1.5):
        no("input_scale", input_scale=input_scale)
    no("batch", batch=0)
    with Context(TRAINING=1):
        no("training mode")
    # A network that blows up on the samples.
    huge = nn.Linear(6, 3)
    huge.weight.assign(Tensor(np.full((3, 6), 3e38, np.float32))).realize()
    with pytest.raises(QuantError, match="not finite on the samples"):
        st.quantize(lambda x: real.linear(x, huge), np.abs(good) + 1)


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_record_with_normalizations_folded_is_the_model(small):
    net, samples, _ = small
    x = Tensor(samples)
    ops, output = real.record_real(net, x)
    kinds = ["conv2d", "max_pool2d", "conv2d", "conv2d", "add", "conv2d", "avg_pool2d"]
    assert [op.kind for op in ops] == kinds + ["linear", "linear"]
    assert [op.inputs for op in ops] == [(0,), (1,), (2,), (2,), (3, 4), (5,), (6,), (7,), (8,)]
    assert [op.normalized for op in ops] == [True] + [False] * 6 + [True, False]
    got = real.run_ops(ops, x)[-1][1].numpy()
    assert np.abs(got - output.numpy()).max() < 1e-5 * np.abs(output.numpy()).max()
    # Folding did something.
    assert np.abs(ops[0].weight - net.stem.weight.numpy()).max() > 0.01
    assert np.abs(ops[0].bias).max() > 0.01


def test_a_folded_normalization_is_the_hand_written_one():
    class Part:
        conv, bn = nn.Conv2d(4, 6, 3, bias=False), nn.BatchNorm(6)

    set_bn(Part.bn, 7)
    x = Tensor(normal(8, 2, 4, 5, 5))
    ops, _ = real.record_real(lambda x: real.batch_norm(real.conv2d(x, Part.conv), Part.bn), x)
    weight, bias = hand.folded(Part)
    assert np.allclose(ops[0].weight, weight, rtol=1e-12) and np.allclose(ops[0].bias, bias, rtol=1e-12)
    # A layer with a bias of its own: the normalization scales that too.
    both, fc, bn = nn.Conv2d(4, 6, 3), nn.Linear(100, 6), nn.BatchNorm(6)
    set_bn(bn, 8)
    for model in (
        lambda x: real.batch_norm(real.conv2d(x, both), bn),
        lambda x: real.batch_norm(real.linear(real.flatten(x), fc), bn),
    ):
        ops, output = real.record_real(model, x)
        assert np.allclose(real.run_ops(ops, x)[-1][1].numpy(), output.numpy(), atol=1e-4)
    # Without an affine part the normalization only centres and scales.
    Part.bn.weight = Part.bn.bias = None
    ops, output = real.record_real(
        lambda x: real.batch_norm(real.conv2d(x, Part.conv), Part.bn), x
    )
    assert np.allclose(real.run_ops(ops, x)[-1][1].numpy(), output.numpy(), atol=1e-4)


def test_padding_is_recorded_height_first():
    """tinygrad gives "same" padding as (left, right, top, bottom)."""
    x = Tensor(normal(14, 2, 4, 9, 7))
    for padding in ("same", (1, 2), (2, 2, 1, 1)):
        conv = nn.Conv2d(4, 3, (3, 5), padding=padding)
        (op,), output = real.record_real(lambda x: real.conv2d(x, conv), x)
        assert op.padding == (1, 2) and op.kernel == (3, 5)
        got = real.run_ops([op], x)[-1][1].numpy()
        assert got.shape == (2, 3, 9, 7) and np.allclose(got, output.numpy(), atol=1e-5)


def test_a_layer_nothing_reads_is_refused_when_recorded():
    """Export would refuse it as well, but not by the model's own layers."""
    conv = nn.Conv2d(3, 3, 1)

    def model(x):
        real.conv2d(x, conv)
        return real.conv2d(x, conv)

    with pytest.raises(QuantError, match="nothing reads"):
        real.record_real(model, Tensor(normal(15, 2, 3, 4, 4)))


def test_a_record_that_is_not_the_model_is_caught(monkeypatch):
    """The quantizer runs what it recorded against the model before it goes
    on. Here the recorder is broken in ways a mistake in it could be."""
    net, samples = SmallNet(3), normal(9, 6, 3, 8, 8)
    record = real.record_real

    def broken(change):
        def wrong(model, x):
            ops, output = record(model, x)
            change(ops)
            return ops, output

        monkeypatch.setattr(real, "record_real", wrong)
        with pytest.raises(QuantError, match="do not give the model's outputs"):
            st.quantize(net, samples)

    def forget_a_bias(ops):
        ops[0].bias = ops[0].bias * 0

    def swap_wiring(ops):
        ops[4].inputs = (4, 4)

    def lose_an_activation(ops):
        ops[7].activation = None

    def not_a_number(ops):
        ops[8].bias = ops[8].bias * np.nan

    for change in (forget_a_bias, swap_wiring, lose_an_activation, not_a_number):
        broken(change)


@pytest.mark.slow
def test_a_model_that_is_not_one_function_of_its_input_is_caught():
    """The layers are noted on the first batch. What the model does to the
    other samples is compared with them too."""
    net, other, samples = SmallNet(3), nn.Linear(16, 5), normal(9, 12, 3, 8, 8)
    last = net.last
    samples[6:] += 1

    def branches(x):
        net.last = other if float(x.numpy().mean()) > 0.5 else last
        return net(x)

    st.quantize(net, samples, batch=6)
    with pytest.raises(QuantError, match="do not give the model's outputs"):
        st.quantize(branches, samples, batch=6)
    # The last batch alone, and it is of one sample.
    samples[6:-1] -= 1
    with pytest.raises(QuantError, match="do not give the model's outputs"):
        st.quantize(branches, samples, batch=11)


def test_an_offset_on_every_output_does_not_hide_a_difference():
    """`h += 1` changes the tensor and leaves it the same object, so the
    recorder cannot see it. The comparison does, however large the outputs."""
    Tensor.manual_seed(5)
    conv, last, samples = nn.Conv2d(3, 4, 3), nn.Linear(4 * 36, 5), normal(9, 12, 3, 8, 8)
    last.bias = Tensor([3000.0, -3000.0, 0.0, 10.0, 2000.0])

    def model(x, step):
        h = real.conv2d(x, conv)
        if step:
            h += step
        return real.linear(real.flatten(h), last)

    st.quantize(lambda x: model(x, 0), samples)
    x = Tensor(samples)
    off = np.abs(model(x, 1).numpy() - model(x, 0).numpy()).max()
    # Under a thousandth of the largest output, and far more than that of how
    # much the outputs vary.
    assert 0.1 < off < 3
    with pytest.raises(QuantError, match="do not give the model's outputs"):
        st.quantize(lambda x: model(x, 1), samples)


# --------------------------------------------------------------------------
# Sizes and scales
# --------------------------------------------------------------------------


def test_percentiles_of_a_stream_are_exact():
    rng = np.random.default_rng(10)
    for total, part in [(1000, 70), (997, 997), (5, 2), (1, 1)]:
        values = rng.normal(size=total).astype(np.float32)
        values[: total // 3] = 0  # many alike, as after a ReLU
        rng.shuffle(values)
        for lowest in (100, 99.9, 90, 50, 1):
            largest = quantizer._Largest(total, lowest)
            for k in range(0, total, part):
                largest.add(values[k : k + part])
            for p in (lowest, (lowest + 100) / 2, 100):
                want = np.percentile(np.abs(values).astype(np.float64), p)
                assert largest.percentile(p) == pytest.approx(want, rel=1e-12, abs=1e-12)
    # It does not hold them all.
    assert len(quantizer._Largest(100_000, 99.9).values) == 0
    largest = quantizer._Largest(100_000, 99.9)
    largest.add(rng.normal(size=100_000).astype(np.float32))
    assert len(largest.values) <= 102


@pytest.mark.slow
def test_the_batch_size_changes_nothing(small):
    net, samples, quantized = small
    for batch in (7, 48, 1000):
        other = st.quantize(net, samples, batch=batch)
        assert other.scales == quantized.scales
        for a, b in zip(other.description.ops, quantized.description.ops):
            assert np.array_equal(a.table, b.table)
            if a.kind in ("conv2d", "linear"):
                assert np.array_equal(a.params.weight, b.params.weight)
                assert np.array_equal(a.params.bias, b.params.bias)


@pytest.mark.parametrize("count", [1, 3, 64, 65, 150])
def test_rows_stacked_in_groups_are_the_rows_stacked(count):
    """Up to a group, one group and one more, and groups with a short last."""
    rows = np.arange(count * 5, dtype=np.float32).reshape(count, 5)
    got = quantizer._stacked([Tensor(row) * 2 for row in rows])
    assert got.shape == (count, 5)
    assert np.array_equal(got.numpy(), rows * 2)


@pytest.mark.slow
def test_stacking_in_groups_changes_no_scale(small, monkeypatch):
    """The scales of least error, with every tensor's row in a group of two
    and with all in one."""
    net, samples, _ = small
    whole = st.quantize(net, samples, percentile="least error")
    monkeypatch.setattr(quantizer, "STACK_ROWS", 2)
    grouped = st.quantize(net, samples, percentile="least error")
    assert grouped.scales == whole.scales
    assert [t.size for t in grouped.report.tensors] == [t.size for t in whole.report.tensors]


def test_the_scale_of_an_input_is_the_largest_that_holds_the_samples():
    scale = quantizer._input_scale
    # Bytes less 128, over 128: -128 is an int8 though 128 is not.
    assert scale(np.array([-1, 127 / 128])) == 7
    assert scale(np.array([-1, 1.0])) == 6
    assert scale(np.array([0, 127 / 128])) == 7
    assert scale(np.array([-200.0, 3.0])) == 0
    assert scale(np.array([0.0, 0.0])) == ptq.MAX_SCALE
    fc = nn.Linear(6, 3)
    samples = normal(11, 10, 6)
    chosen = st.quantize(lambda x: real.linear(x, fc), samples)
    assert chosen.input_scale == scale(samples)
    assert st.quantize(lambda x: real.linear(x, fc), samples, input_scale=3).input_scale == 3


def test_each_scale_follows_from_how_large_its_tensor_gets(small):
    net, samples, quantized = small
    values = real.run_ops(real.record_real(net, Tensor(samples))[0], Tensor(samples))
    f = quantized.scales
    previous = {"t0": quantized.input_scale}
    for (pre, post), t, op in zip(values, quantized.report.tensors, quantized.description.ops):
        size = np.percentile(np.abs(pre.numpy()), 99.9)
        assert t.size == pytest.approx(size, rel=1e-4)
        if t.weight_scale is not None:
            f_x = previous[op.input]
            assert t.shift == op.params.shift == t.weight_scale + f_x - t.pre_scale >= 1
            assert t.pre_scale == min(ptq.scale_for(size), t.weight_scale + f_x - 1)
        elif t.kind == "add":
            wanted = ptq.add_shifts(previous[op.inputs[0]], previous[op.inputs[1]], t.pre_scale)
            assert (op.layer.input_shifts, op.layer.shift) == wanted
            assert t.pre_scale == ptq.scale_for(size)
        else:
            assert t.pre_scale == previous[op.input]
        assert t.scale == f[t.tensor]
        previous[t.tensor] = t.scale
    # A sigmoid and a ReLU6 give tensors at scales of their own.
    tensors = quantized.report.tensors
    assert tensors[2].pre_scale < tensors[2].scale
    assert tensors[2].scale == ptq.scale_for(np.percentile(values[2][1].numpy(), 99.9))
    assert tensors[4].scale == ptq.scale_for(np.percentile(values[4][1].numpy(), 99.9))


def test_an_activation_becomes_the_table_the_spec_describes(small):
    _, _, quantized = small
    ops, tensors = quantized.description.ops, quantized.report.tensors
    assert np.array_equal(ops[0].table, st.relu_table())
    assert np.array_equal(ops[8].table, st.identity_table())

    def sigmoid(v):
        return 1 / (1 + math.exp(-v))

    for k, fn in [(2, sigmoid), (4, lambda v: min(max(v, 0.0), 6.0))]:
        want = st.table_from_function(fn, tensors[k].pre_scale, tensors[k].scale).astype(int)
        # tinygrad computes the function in float32, so a value that lands on
        # a half may go either way.
        assert np.abs(ops[k].table.astype(int) - want).max() <= 1
        assert (ops[k].table != want).sum() <= 2


def test_an_activation_that_looks_at_its_neighbours_is_refused():
    fc = nn.Linear(6, 8)
    for fn in (
        lambda t: t.softmax(),
        lambda t: t - t.mean(),
        lambda t: t / t.abs().max(),
        lambda t: t - t.mean(axis=0, keepdim=True),
        lambda t: t.flatten().cumsum().reshape(t.shape),
    ):
        refused(lambda x: real.activation(real.linear(x, fc), fn), "one value at a time", (9, 6))
    refused(
        lambda x: real.activation(real.linear(x, fc), lambda t: (t.abs() + 1) / (t.abs() > 0)),
        "not finite everywhere",
        (9, 6),
    )


def test_a_layer_outside_the_specs_bounds_is_refused_by_name():
    """Weights so small that their scale leaves a shift the prover's field
    has no room for."""
    first, tiny = nn.Linear(6, 8), nn.Linear(8, 3)
    tiny.weight.assign(tiny.weight * 1e-6).realize()
    tiny.bias.assign(Tensor(np.array([50.0, -60.0, 70.0], np.float32))).realize()
    refused(steps_of_mlp(first, tiny), r"layer 1 \(linear\) cannot be quantized", (9, 6))


# --------------------------------------------------------------------------
# The answer is the hand-written one
# --------------------------------------------------------------------------


def same_layer(a, b):
    if isinstance(a, st.AddParams):
        return a == b
    same = np.array_equal(a.weight, b.weight) and np.array_equal(a.bias, b.bias)
    same = same and a.shift == b.shift and type(a) is type(b)
    if isinstance(a, st.ConvParams):
        same = same and (a.stride, a.padding, a.groups) == (b.stride, b.padding, b.groups)
    return same


@pytest.mark.slow
def test_lenet5_comes_out_as_the_hand_written_conversion_has_it():
    import train_lenet5_mnist as trainer

    Tensor.manual_seed(1)
    net = trainer.FloatLeNet()
    images = np.random.default_rng(1).integers(0, 256, (40, 1, 28, 28)).astype(np.uint8)
    want, want_scales = hand.lenet_quantize(net, images)
    quantized = st.quantize(net, trainer.real_input(images), percentile=100, input_scale=7)
    got, scales = trainer.named_layers(quantized)
    assert set(got) == set(want) and all(same_layer(got[name], want[name]) for name in want)
    assert scales == want_scales
    x = hand.lenet.preprocess(images)
    assert np.array_equal(quantized.evaluate(x), hand.lenet_forward_batch(want, x))


@pytest.mark.slow
@pytest.mark.parametrize("percentile", [100.0, 99.9])
def test_resnet20_comes_out_as_the_hand_written_conversion_has_it(percentile):
    import train_resnet20_cifar10 as trainer

    Tensor.manual_seed(2)
    net = trainer.FloatResNet()
    parts = [net.stem] + [part for block in net.blocks for part in block.values()]
    for k, part in enumerate(parts):
        set_bn(part.bn, 100 + k)
    images = np.random.default_rng(2).integers(0, 256, (20, 3, 32, 32)).astype(np.uint8)
    want, want_scales = hand.resnet_quantize(net, hand.resnet_magnitudes(net, images, percentile))
    quantized = st.quantize(net, trainer.real_input(images), percentile=percentile, input_scale=7)
    got, scales = trainer.named_layers(quantized)
    assert len(want) == 31 and set(got) == set(want)
    assert [name for name in want if not same_layer(got[name], want[name])] == []
    assert scales == want_scales
    assert any(got[f"block{k}.add"].scaled for k in range(9))
    x = hand.resnet.preprocess(images)
    assert np.array_equal(quantized.evaluate(x), hand.resnet_forward_batch(want, x))


# --------------------------------------------------------------------------
# Evaluating a batch
# --------------------------------------------------------------------------


def loud_model(seed):
    """Every kind of int8 layer, with random weights and shifts so small
    that values saturate, and tables that are nobody's activation."""
    rng = np.random.default_rng(seed)

    def ints(*shape):
        return rng.integers(-128, 128, size=shape, dtype=np.int64).astype(np.int8)

    def bias(n):
        return rng.integers(-3000, 3001, size=n, dtype=np.int64).astype(np.int32)

    table = rng.permutation(256).astype(np.uint8).astype(np.int8)
    a = st.ConvParams(ints(6, 4, 3, 2), bias(6), 8, stride=(1, 2), padding=(2, 1))
    b = st.ConvParams(ints(6, 2, 3, 3), bias(6), 7, padding=1, groups=3)
    c = st.ConvParams(ints(12, 1, 2, 2), bias(12), 6, stride=2, groups=6)
    n = 12 * 2 * 1
    d, e = st.LinearParams(ints(9, n), bias(9), 9), st.LinearParams(ints(7, 9), bias(7), 8)

    def model(x):  # 4 x 7 x 6
        h = st.conv2d(x, a)  # 6 x 9 x 4
        r = st.activation(st.conv2d(h, b), table)
        h = st.activation(st.add(h, r), st.relu_table())
        h = st.add(h, r, input_shifts=(2, 0), shift=2)
        h = st.activation(st.max_pool2d(h, (3, 2), (2, 1), (1, 1)), table)  # 6 x 5 x 5
        h = st.avg_pool2d(h, 3, 1, 1)
        h = st.conv2d(h, c)  # 12 x 2 x 2
        h = st.max_pool2d(h, (1, 2))  # 12 x 2 x 1
        return st.linear(st.activation(st.linear(st.flatten(h), d), table), e)

    return model, (4, 7, 6)


@pytest.mark.slow
def test_the_batch_evaluation_is_the_spec(device):
    """Each kind of operation, held to the numpy reference, which reads the
    exported wiring and knows nothing of batches."""
    for seed in (20, 21):
        model, shape = loud_model(seed)
        description = st.export(model, shape, device=device)
        rng = np.random.default_rng(seed)
        x = rng.integers(-128, 128, size=(5, *shape), dtype=np.int64).astype(np.int8)
        x[0], x[1] = -128, 127
        steps = quantizer.steps_of(description.ops, description.input_name)
        layers = quantizer.evaluate_steps(steps, Tensor(x, device=device).realize())
        cut = 0
        for k in range(len(x)):
            want = st.evaluate_ref(description, x[k])
            for (q, y), values in zip(layers, want):
                assert np.array_equal(q.numpy()[k].reshape(-1), values.q)
                assert np.array_equal(y.numpy()[k].reshape(-1), values.y)
                cut += int((np.abs(values.q) > 128).sum())
        assert cut > 100
        # Through the compiled path and the odd batch at the end.
        outputs = st.evaluate_batch(description, x, batch=2, device=device)
        assert outputs.dtype == np.int8
        assert np.array_equal(outputs, layers[-1][1].numpy())


@pytest.mark.slow
def test_the_batch_evaluation_compiles_once_and_stays_right():
    """tinygrad compiles a function on its second call and replays it from
    the third, so a mistake there shows only over several batches."""
    model, shape = loud_model(22)
    description = st.export(model, shape)
    x = np.random.default_rng(22).integers(-128, 128, (23, *shape)).astype(np.int8)
    want = np.stack([st.evaluate_ref(description, row)[-1].y for row in x])
    for batch in (1, 4, 23, 50):
        assert np.array_equal(st.evaluate_batch(description, x, batch=batch), want)


def test_the_batch_evaluation_refuses_what_is_not_a_batch(small):
    _, samples, quantized = small
    x = quantized.to_input(samples)
    for wrong in (samples, x.astype(np.int16), x[0], x[:0], x[:, :, :4], x.tolist()):
        with pytest.raises(QuantError):
            quantized.evaluate(wrong)
    with pytest.raises(QuantError):
        quantized.evaluate(x, batch=0)


# --------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_int8_model_follows_the_real_one(small):
    net, samples, quantized = small
    fresh = normal(12, 64, 3, 8, 8)
    want = net(Tensor(fresh)).numpy()
    got = quantized.to_real(quantized.evaluate(quantized.to_input(fresh)))
    assert got.shape == want.shape
    spread = want.std()
    assert np.sqrt(np.mean((got - want) ** 2)) < 0.25 * spread
    # And the model run one at a time is the batch evaluation.
    x = quantized.to_input(fresh[0])
    assert np.array_equal(quantized.model(Tensor(x)).numpy(), quantized.evaluate(x[None])[0])


def test_real_numbers_to_int8_and_back(small):
    _, _, quantized = small
    f = quantized.input_scale
    x = np.array([0.0, 1.0, -1.0, 1e9, -1e9]) * 2.0**-f
    assert quantized.to_input(x).tolist() == [0, 1, -1, 127, -128]
    assert np.array_equal(quantized.to_input(Tensor(x.astype(np.float32))), quantized.to_input(x))
    y = np.array([-128, 0, 127], dtype=np.int8)
    assert np.array_equal(quantized.to_real(y), y * 2.0**-quantized.output_scale)
    with pytest.raises(QuantError):
        quantized.to_input(y)
    with pytest.raises(QuantError):
        quantized.to_real(x)


def check_report(net, samples, quantized):
    """The report against the spec's reference and the real model."""
    ops, _ = real.record_real(net, Tensor(samples))
    reals = real.run_ops(ops, Tensor(samples))
    values = [st.evaluate_ref(quantized.description, row) for row in quantized.to_input(samples)]
    low = high = 0
    for k, t in enumerate(quantized.report.tensors):
        q = np.stack([v[k].q for v in values])
        low, high = low + int((q < -128).sum()), high + int((q > 127).sum())
        assert t.saturated == np.mean((q < -128) | (q > 127))
        got = np.stack([v[k].y for v in values]) * 2.0**-t.scale
        want = reals[k][1].numpy().reshape(got.shape).astype(np.float64)
        assert t.error == pytest.approx(np.sqrt(np.mean((got - want) ** 2)), rel=1e-3)
        assert t.magnitude == pytest.approx(np.sqrt(np.mean(want**2)), rel=1e-3)
    return low, high


def test_the_report_counts_what_saturates_and_how_far_off_each_tensor_is(small):
    net, samples, quantized = small
    report = quantized.report
    assert (report.samples, report.percentile, report.scores) == (48, 99.9, {})
    assert [t.tensor for t in report.tensors] == list(quantized.scales)[1:]
    check_report(net, samples, quantized)
    # A lower percentile cuts more off, at both ends.
    rough = st.quantize(net, samples, percentile=80)
    low, high = check_report(net, samples, rough)
    assert low > 100 and high > 100
    cut = [sum(t.saturated for t in r.tensors) for r in (rough.report, report)]
    assert cut[0] > cut[1]
    text = str(report)
    assert "percentile 99.9" in text and all(t.kind in text for t in report.tensors)


def test_the_percentile_with_the_best_score_is_kept(small):
    net, samples, _ = small
    seen = []

    def score(candidate):
        seen.append(candidate.report.percentile)
        return {100: 1.0, 99: 3.0, 95: 3.0, 90: 2.0}[candidate.report.percentile]

    quantized = st.quantize(net, samples, percentile=(100, 99, 95, 90), score=score)
    assert seen == [100, 99, 95, 90]
    assert quantized.report.percentile == 99  # the first of two alike
    assert quantized.report.scores == {100: 1.0, 99: 3.0, 95: 3.0, 90: 2.0}
    alone = st.quantize(net, samples, percentile=99)
    assert alone.scales == quantized.scales and alone.report.tensors == quantized.report.tensors
    assert "chosen" in str(quantized.report)


# --------------------------------------------------------------------------
# Saved and read back
# --------------------------------------------------------------------------


def test_a_saved_model_is_read_back(small, tmp_path):
    net, samples, _ = small
    quantized = st.quantize(net, samples, percentile=(99.9, 99), score=lambda q: 0.5)
    quantized.save(tmp_path / "saved")
    # The wiring is derived again, not stored.
    files = sorted(path.name for path in (tmp_path / "saved").iterdir())
    assert files == ["model.json", "quantized.json", "weights.npz"]
    loaded = st.load_quantized(tmp_path / "saved")
    assert loaded.scales == quantized.scales and loaded.report == quantized.report
    x = quantized.to_input(samples)
    assert np.array_equal(loaded.evaluate(x), quantized.evaluate(x))
    # The same model to the prover, byte for byte.
    quantized.description.write(tmp_path / "a")
    loaded.description.write(tmp_path / "b")
    for name in ("model.json", "weights.npz", "wiring.npz"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    # And what `st.setup` writes is still read as it was.
    again = st.ModelDescription.read(tmp_path / "a")
    assert np.array_equal(st.evaluate_ref(again, x[0])[-1].y, quantized.evaluate(x[:1])[0])


def test_a_file_that_is_not_a_quantized_model_is_refused(small, tmp_path):
    _, _, quantized = small

    def attempt(change, message):
        directory = tmp_path / "m"
        quantized.save(directory)
        contents = json.loads((directory / "quantized.json").read_text())
        model = json.loads((directory / "model.json").read_text())
        change(contents, model)
        (directory / "quantized.json").write_text(json.dumps(contents))
        (directory / "model.json").write_text(json.dumps(model))
        with pytest.raises(QuantError, match=message):
            st.load_quantized(directory)

    attempt(lambda c, m: c.update(schema_version=2), "version")
    attempt(lambda c, m: c["scales"].pop("t3"), "one scale for each tensor")
    attempt(lambda c, m: c["scales"].update(t3=-1), "non-negative")
    attempt(lambda c, m: c["scales"].update(t3=2.5), "non-negative")
    attempt(lambda c, m: m["operations"][2].update(input="t9"), "does not hold a model")
    attempt(lambda c, m: m["operations"][2].update(output="t7"), "does not hold a model")
    attempt(lambda c, m: m["operations"][0].update(shift=0), "shift")
    attempt(lambda c, m: m["operations"][0].update(type="softmax"), "unknown operation")


# --------------------------------------------------------------------------
# Proved
# --------------------------------------------------------------------------


@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_a_quantized_model_is_proved(prover_binary, tmp_path, monkeypatch, small, parameters):
    """The model with every kind of layer, from real numbers to a proof."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    _, samples, quantized = small
    commitment = st.setup(quantized.description, tmp_path / "model", parameters=parameters)
    x = quantized.to_input(samples[0])
    y, witness = st.run(quantized.model, Tensor(x), quantized.description)
    proof = st.prove(quantized.description, witness, tmp_path / "model", tmp_path / "run")
    y = y.numpy()
    assert np.array_equal(y, quantized.evaluate(x[None])[0])
    assert st.verify(commitment, public_input=x, public_output=y, proof=proof)
    wrong = y.copy()
    wrong[0] ^= 1
    assert not st.verify(commitment, public_input=x, public_output=wrong, proof=proof)
    other = quantized.to_input(samples[1])
    assert not st.verify(commitment, public_input=other, public_output=y, proof=proof)


def test_a_dense_network_is_quantized_and_proved(prover_binary, tmp_path, monkeypatch, device):
    """Inputs of one dimension, on each backend."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    if device in SLOW_DEVICES:
        n, hidden = 6, 8
    else:
        n, hidden = 40, 32
    layers = [nn.Linear(n, hidden), nn.Linear(hidden, 4, bias=False)]
    for layer in layers:
        layer.weight = layer.weight.to(device).realize()
        if layer.bias is not None:
            layer.bias = layer.bias.to(device).realize()
    samples = normal(13, 12, n)
    quantized = st.quantize(steps_of_mlp(*layers), samples, device=device)
    x = quantized.to_input(samples[0])
    commitment = st.setup(quantized.description, tmp_path / "model")
    y, witness = st.run(quantized.model, Tensor(x, device=device), quantized.description)
    proof = st.prove(quantized.description, witness, tmp_path / "model", tmp_path / "run")
    assert st.verify(commitment, public_input=x, public_output=y.numpy(), proof=proof)


def test_the_quantizer_makes_models_of_v0_unless_asked(small, tmp_path):
    """Without max_bits the quantizer makes models of the spec there was,
    and writes them as of v0: spec v1 is asked for."""
    assert (Q.SPEC_ID_V0, Q.SPEC_ID) == ("tinystark-quant-v0", "tinystark-quant-v1")
    assert st.export.__module__ == "tinystark.export"
    _, _, quantized = small
    description = quantized.description
    assert description.spec_id == Q.SPEC_ID_V0 and set(description.bits.values()) == {8}
    assert min(quantized.scales.values()) >= 0
    description.write_layers(tmp_path)
    written = json.loads((tmp_path / "model.json").read_text())
    assert written["quantization"] == Q.SPEC_ID_V0
    assert not any("bits" in tensor for tensor in written["tensors"])
    quantized.save(tmp_path / "saved")
    report = json.loads((tmp_path / "saved" / "quantized.json").read_text())["report"]
    assert not any("bits" in tensor for tensor in report["tensors"])


@pytest.mark.parametrize(
    "name", ["mobilenet_cifar10", "transformer_cifar10", "transformer_ln_cifar10", "deit_tiny"]
)
def test_a_stored_model_is_written_again_as_it_is(name, tmp_path):
    """Spec v1 changes nothing in the files of a model of v0: each stored
    model, read and written again, is the same bytes, and is of v0."""
    from tinystark.export import OpDescription, read_bits, read_layers, read_vocab

    directory = REPO_ROOT / "examples" / "models" / name
    input_shape, entries = read_layers(directory)
    ops = tuple(OpDescription(wiring={}, **entry) for entry in entries)
    description = st.ModelDescription(
        ops=ops, input_shape=input_shape, vocab=read_vocab(directory), input_bits=read_bits(directory)[0]
    )
    assert description.spec_id == Q.SPEC_ID_V0
    description.write_layers(tmp_path)
    for file in ("model.json", "weights.npz"):
        assert (tmp_path / file).read_bytes() == (directory / file).read_bytes(), file
