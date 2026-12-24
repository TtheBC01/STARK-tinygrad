"""Milestone 21: `st.quantize` takes attention and normalization, and
constants, joins and parts.

That each real layer is what tinygrad computes and what the record says;
that gains and offsets are folded where they can be without changing the
model; that the int8 layers have the parameters they should; and that the
two small transformers come out as the conversion written by hand for them
has it.
"""

import math

import numpy as np
import pytest
import transformer_conversion as hand
from test_quantizer import normal, refused, set_bn
from test_trained_mobilenet import load_example, made_up_images, resnet
from tinygrad import Tensor, nn

import tinystark as st
from tinystark import ptq, quantizer, real
from tinystark.quant import QuantError


def kinds(ops):
    return [op.kind for op in ops]


def recorded(model, x):
    """The record of a model, which must give what the model gives."""
    ops, output = real.record_real(model, Tensor(x))
    got = real.run_ops(ops, Tensor(x))[-1][1].numpy().reshape(output.shape)
    assert np.allclose(got, output.numpy(), atol=2e-4 * np.abs(output.numpy()).max())
    return ops


# --------------------------------------------------------------------------
# The functions
# --------------------------------------------------------------------------


def test_the_functions_compute_what_they_say():
    """Against numpy, written out."""
    rng = np.random.default_rng(1)
    q, k = normal(2, 2, 6, 2, 2), normal(3, 2, 6, 1, 3)
    scores = real.channel_dot(Tensor(q), Tensor(k), groups=3)
    want = np.einsum("ngci,ngcj->ngij", q.reshape(2, 3, 2, 4), k.reshape(2, 3, 2, 3))
    assert scores.shape == (2, 3, 4, 3) and np.allclose(scores.numpy(), want, atol=1e-5)

    v = normal(4, 2, 9, 3, 1)
    weight = np.exp(want / 1.5) / np.exp(want / 1.5).sum(axis=-1, keepdims=True)
    averages = np.einsum("ngij,ngcj->ngci", weight, v.reshape(2, 3, 3, 3)).reshape(2, 9, 2, 2)
    got = real.softmax_average(scores, Tensor(v), temperature=1.5, shape=(2, 2))
    assert np.allclose(got.numpy(), averages, atol=1e-5)

    x = normal(5, 2, 6, 2, 3)
    for norm in (nn.LayerNorm(6), nn.LayerNorm2d(6), nn.LayerNorm(6, elementwise_affine=False)):
        gain, offset = np.ones(6), np.zeros(6)
        if norm.weight is not None:
            gain, offset = rng.uniform(0.5, 2, 6), rng.normal(size=6)
            norm.weight.assign(Tensor(gain.astype(np.float32))).realize()
            norm.bias.assign(Tensor(offset.astype(np.float32))).realize()
        unit = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
        want = unit * gain[:, None, None] + offset[:, None, None]
        assert np.allclose(real.layer_norm(Tensor(x), norm).numpy(), want, atol=1e-5)

    a, b = Tensor(normal(6, 2, 3, 1, 2)), Tensor(normal(7, 2, 3, 2, 2))
    joined = real.concat([a, b], axis="positions", shape=(2, 3))
    assert np.array_equal(
        joined.numpy().reshape(2, 3, 6),
        np.concatenate([a.numpy().reshape(2, 3, 2), b.numpy().reshape(2, 3, 4)], axis=2),
    )
    stacked = real.concat([a, a], axis="channels")
    assert np.array_equal(stacked.numpy(), np.concatenate([a.numpy()] * 2, axis=1))
    part = real.take(b, 1, 3, axis="positions")
    assert np.array_equal(part.numpy(), b.numpy().reshape(2, 3, 1, 4)[..., 1:3])
    assert np.array_equal(real.take(b, 2, 3, axis="channels").numpy(), b.numpy()[:, 2:3])
    c = real.constant(Tensor(normal(8, 3, 1, 1)), a)
    assert np.array_equal(c.numpy(), np.stack([normal(8, 3, 1, 1)] * 2))


@pytest.mark.slow
def test_gradients_reach_what_is_trained():
    norm, token = nn.LayerNorm(4), Tensor(normal(1, 4, 1, 1)).is_param_(True)
    query = nn.Conv2d(4, 4, 1)
    x = Tensor(normal(2, 3, 4, 2, 2))
    h = real.layer_norm(real.concat([real.constant(token, x), x], axis="positions"), norm)
    h = real.softmax_average(real.channel_dot(real.conv2d(h, query), h, groups=2), h)
    real.take(h, 0, 1, axis="positions").square().sum().backward()
    for t in (token, norm.weight, norm.bias, query.weight):
        assert np.abs(t.grad.numpy()).max() > 0


def test_what_the_functions_refuse():
    x, y = Tensor(normal(0, 2, 6, 2, 2)), Tensor(normal(0, 2, 4, 2, 2))
    flat, scores = Tensor(normal(0, 2, 6)), Tensor(normal(0, 2, 3, 4, 4))
    none = nn.LayerNorm((6, 2))
    for bad in [
        lambda: real.layer_norm(x, none),
        lambda: real.layer_norm(x, nn.LayerNorm(4)),
        lambda: real.layer_norm(x, nn.GroupNorm(1, 6)),
        lambda: real.layer_norm(flat, nn.LayerNorm(6)),
        lambda: real.channel_dot(x, y),
        lambda: real.channel_dot(x, x, groups=4),
        lambda: real.channel_dot(x, x, groups=0),
        lambda: real.channel_dot(x, flat),
        lambda: real.softmax_average(scores, y),
        lambda: real.softmax_average(scores, x, temperature=0),
        lambda: real.softmax_average(scores, x, temperature=float("inf")),
        lambda: real.softmax_average(scores, x, shape=(1, 3)),
        lambda: real.softmax_average(scores[:, :, :, :3], x),
        lambda: real.concat([x, y], axis="positions"),
        lambda: real.concat([x, x[:1]], axis="positions"),
        lambda: real.concat([x], axis="positions"),
        lambda: real.take(x, 0, 5, axis="positions"),
        lambda: real.constant(x, x),
        lambda: real.constant(np.zeros((1, 1, 1)), x),
    ]:
        with pytest.raises(QuantError):
            bad()


# --------------------------------------------------------------------------
# Folding
# --------------------------------------------------------------------------


def batch_norm(channels, seed=0):
    bn = nn.BatchNorm(channels)
    set_bn(bn, seed)
    return bn


@pytest.mark.slow
def test_a_normalization_is_folded_into_whatever_can_take_it():
    conv, other, deep = nn.Conv2d(4, 4, 3, padding=1), nn.Conv2d(4, 4, 1), nn.Conv2d(4, 8, 1, groups=2)
    fc, wide, bn = nn.Linear(4, 3), nn.Linear(4 * 36, 3), batch_norm(4)
    x = normal(1, 2, 4, 6, 6)

    def after_add(then):
        def model(x):
            return then(real.batch_norm(real.add(real.conv2d(x, conv), x), bn))

        return model

    def two_readers(h):
        return real.add(real.conv2d(h, other), real.conv2d(h, deep4))

    deep4 = nn.Conv2d(4, 4, 1, groups=2)
    add = ["conv2d", "add"]
    for then, want in [
        # Into each layer that reads it.
        (lambda h: real.conv2d(h, other), ["conv2d"]),
        (lambda h: real.conv2d(h, deep), ["conv2d"]),
        (two_readers, ["conv2d", "conv2d", "add"]),
        (lambda h: real.linear(real.flatten(h), wide), ["linear"]),
        # Past an average, and then into what reads that.
        (lambda h: real.linear(real.flatten(real.avg_pool2d(h, 6)), fc), ["avg_pool2d", "linear"]),
        (lambda h: real.conv2d(real.avg_pool2d(real.avg_pool2d(h, 2), 3), other), ["avg_pool2d", "avg_pool2d", "conv2d"]),
        # Two normalizations are one.
        (lambda h: real.conv2d(real.batch_norm(h, batch_norm(4, 5)), other), ["conv2d"]),
        # What cannot take it: a layer that pads, an average that pads, a
        # maximum, an add, an activation, and the end of the model.
        (lambda h: real.conv2d(h, conv), ["conv2d", "conv2d"]),
        (lambda h: real.avg_pool2d(h, 2, padding=1), ["conv2d", "avg_pool2d"]),
        (lambda h: real.max_pool2d(h, 2), ["conv2d", "max_pool2d"]),
        (lambda h: real.add(real.conv2d(h, other), h), ["conv2d", "conv2d", "add"]),
        (real.relu, ["conv2d"]),
        (lambda h: h, ["conv2d"]),
        (lambda h: real.relu(real.avg_pool2d(h, 2)), ["conv2d", "avg_pool2d"]),
    ]:
        ops = recorded(after_add(then), x)
        assert kinds(ops) == add + want
        assert real.AFFINE not in kinds(ops)


@pytest.mark.slow
def test_a_normalization_is_folded_back_only_where_nothing_else_reads_the_layer():
    conv, other, bn = nn.Conv2d(3, 3, 3, padding=1), nn.Conv2d(3, 3, 1), batch_norm(3)
    x = normal(2, 2, 3, 4, 4)

    def alone(x):
        return real.relu(real.batch_norm(real.conv2d(x, conv), bn))

    (op,) = recorded(alone, x)
    assert op.kind == "conv2d" and op.normalized and op.activation is not None

    # Whichever reads first, the other must see the value before it.
    def norm_first(x):
        h = real.conv2d(x, conv)
        n = real.batch_norm(h, bn)
        return real.add(real.conv2d(n, other), h)

    def norm_last(x):
        h = real.conv2d(x, conv)
        r = real.conv2d(h, other)
        return real.add(real.conv2d(real.batch_norm(h, bn), other), r)

    assert kinds(recorded(norm_first, x)) == ["conv2d", "conv2d", "add"]
    assert kinds(recorded(norm_last, x)) == ["conv2d", "conv2d", "conv2d", "add"]
    # Not into a layer with an activation already, and not one gain for each
    # element into a layer with one for each channel.
    ops = recorded(lambda x: real.batch_norm(real.relu(real.conv2d(x, conv)), bn), x)
    assert kinds(ops) == ["conv2d", "conv2d"] and ops[1].groups == 3
    flat = batch_norm(48, 3)
    ops = recorded(lambda x: real.batch_norm(real.flatten(real.conv2d(x, conv)), flat), x)
    assert kinds(ops) == ["conv2d", "linear"]
    # A normalization of the input.
    assert kinds(recorded(lambda x: real.conv2d(real.batch_norm(x, bn), other), x)) == ["conv2d"]


def layer_norm(channels, seed=0):
    norm = nn.LayerNorm(channels)
    rng = np.random.default_rng(seed)
    norm.weight.assign(Tensor(rng.uniform(0.5, 2, channels).astype(np.float32))).realize()
    norm.bias.assign(Tensor(rng.normal(size=channels).astype(np.float32))).realize()
    return norm


@pytest.mark.slow
def test_the_offset_of_a_layer_normalization_is_folded_and_its_gain_is_not():
    other, norm, x = nn.Conv2d(4, 4, 1), layer_norm(4), normal(3, 2, 4, 3, 3)

    ops = recorded(lambda x: real.conv2d(real.layer_norm(x, norm), other), x)
    assert kinds(ops) == ["layer_norm", "conv2d"]
    assert np.allclose(ops[0].gain, norm.weight.numpy()) and ops[0].eps == norm.eps
    assert np.allclose(ops[1].weight, other.weight.numpy())
    moved = other.bias.numpy() + other.weight.numpy().reshape(4, 4) @ norm.bias.numpy()
    assert np.allclose(ops[1].bias, moved, atol=1e-6)
    # Where nothing can take the offset, a layer that adds it.
    ops = recorded(lambda x: real.add(real.layer_norm(x, norm), x), x)
    assert kinds(ops) == ["layer_norm", "conv2d", "add"]
    # An activation is of the value with its offset.
    ops = recorded(lambda x: real.activation(real.layer_norm(x, norm), Tensor.sigmoid), x)
    assert kinds(ops) == ["layer_norm", "conv2d"]
    assert ops[0].activation is None and ops[1].activation is not None
    # With no gain and no offset there is nothing to fold.
    bare = nn.LayerNorm(4, elementwise_affine=False)
    (op,) = recorded(lambda x: real.relu(real.layer_norm(x, bare)), x)
    assert op.kind == "layer_norm" and (op.gain == 1).all() and op.activation is not None


# --------------------------------------------------------------------------
# The int8 layers
# --------------------------------------------------------------------------


class Tokens:
    """A class token, a position embedding and one block, as in DeiT."""

    def __init__(self, class_size=1.0):
        Tensor.manual_seed(4)
        self.patch = nn.Conv2d(3, 12, 4, stride=4)
        self.token = Tensor(class_size * normal(1, 12, 1, 1))
        self.position = Tensor(0.3 * normal(2, 12, 1, 5))
        self.norm1, self.norm2, self.last = (layer_norm(12, k) for k in range(3))
        self.q, self.k, self.v, self.out = (nn.Conv2d(12, 12, 1) for _ in range(4))
        self.up, self.down = nn.Conv2d(12, 24, 1), nn.Conv2d(24, 12, 1)
        self.head = nn.Linear(12, 5)

    def __call__(self, x):
        x = real.concat([real.constant(self.token, x), real.conv2d(x, self.patch)], axis="positions")
        x = real.add(x, real.constant(self.position, x))
        h = real.layer_norm(x, self.norm1)
        q, k, v = (real.conv2d(h, layer) for layer in (self.q, self.k, self.v))
        h = real.softmax_average(real.channel_dot(q, k, groups=3), v, temperature=2.0)
        x = real.add(x, real.conv2d(h, self.out))
        h = real.activation(real.conv2d(real.layer_norm(x, self.norm2), self.up), Tensor.gelu)
        x = real.add(x, real.conv2d(h, self.down))
        token = real.take(real.layer_norm(x, self.last), 0, 1, axis="positions")
        return real.linear(real.flatten(token), self.head)


@pytest.fixture(scope="module")
def tokens():
    net, samples = Tokens(), normal(5, 64, 3, 8, 8)
    return net, samples, st.quantize(net, samples, percentile=100)


@pytest.mark.slow
def test_a_transformer_with_a_class_token_is_quantized(tokens):
    net, samples, quantized = tokens
    ops, scales = quantized.description.ops, quantized.scales
    by_kind = {}
    for op in ops:
        by_kind.setdefault(op.kind, []).append(op)
        f = [scales[name] for name in op.inputs]
        out = scales[op.output]
        if op.kind == "concat":
            assert set(f) == {out}
        elif op.kind == "take":
            assert f == [out]
        elif op.kind == "channel_dot":
            assert op.params.shift == sum(f) - out >= 1 and op.params.groups == 3
        elif op.kind == "softmax_average":
            assert out == f[1] and np.array_equal(op.params.weights, st.softmax_weights(f[0], 2.0))
        elif op.kind == "layer_norm":
            gain = op.params.gain * 2.0 ** -(out + op.params.shift)
            norm = [net.norm1, net.norm2, net.last][len(by_kind["layer_norm"]) - 1]
            assert np.allclose(gain, norm.weight.numpy(), atol=2.0 ** -(out + op.params.shift))
        elif op.kind == "constant":
            want = [net.token, net.position][len(by_kind["constant"]) - 1].numpy()
            assert np.array_equal(op.layer.value, ptq.quantize_values(want, out))
    assert {kind: len(found) for kind, found in by_kind.items() if kind != "conv2d"} == {
        "constant": 2, "concat": 1, "add": 3, "layer_norm": 3, "channel_dot": 1,
        "softmax_average": 1, "take": 1, "linear": 1,
    }
    # On inputs it has not seen, the int8 model follows the real one.
    fresh = normal(6, 100, 3, 8, 8)
    want = net(Tensor(fresh)).numpy()
    got = quantized.to_real(quantized.evaluate(quantized.to_input(fresh)))
    assert np.sqrt(np.mean((got - want) ** 2)) < 0.25 * want.std()


@pytest.mark.slow
def test_the_report_of_a_transformer(tokens):
    net, samples, quantized = tokens
    report = quantized.report
    ops, _ = real.record_real(net, Tensor(samples))
    reals = real.run_ops(ops, Tensor(samples))
    assert kinds(report.tensors) == kinds(ops)
    values = [st.evaluate_ref(quantized.description, row) for row in quantized.to_input(samples)]
    for t, (_, want) in zip(report.tensors, reals):
        k = int(t.tensor.removeprefix("t")) - 1
        got = np.stack([v[k].y for v in values]) * 2.0**-t.scale
        want = want.numpy().reshape(got.shape)
        assert t.error == pytest.approx(np.sqrt(np.mean((got - want) ** 2)), rel=1e-3), t
        assert t.scale == quantized.scales[t.tensor]
        assert t.error < 0.3 * t.magnitude, t
    assert "softmax_average" in str(report)


@pytest.mark.slow
def test_a_quantized_transformer_is_saved_and_proved(tokens, prover_binary, tmp_path, monkeypatch):
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    net, samples, quantized = tokens
    quantized.save(tmp_path / "saved")
    again = st.load_quantized(tmp_path / "saved")
    assert again.scales == quantized.scales and again.report == quantized.report
    commitment = st.setup(again.description, tmp_path / "model")
    x = again.to_input(samples[0])
    y, witness = st.run(again.model, Tensor(x), again.description)
    proof = st.prove(again.description, witness, tmp_path / "model", tmp_path / "run")
    assert st.verify(commitment, public_input=x, public_output=y.numpy(), proof=proof)
    wrong = y.numpy().copy()
    wrong[0] ^= 1
    assert not st.verify(commitment, public_input=x, public_output=wrong, proof=proof)


@pytest.mark.slow
def test_what_is_joined_is_brought_to_one_scale():
    """A constant that only the join reads is rounded again. Anything else
    gets a layer that rescales it, and whatever else reads it sees the value
    as it was."""
    conv = nn.Conv2d(3, 3, 1)
    conv.weight.assign(conv.weight * 0.05).realize()
    samples = normal(1, 32, 3, 4, 4)

    def check(model, want, rescaled):
        quantized = st.quantize(model, samples, percentile=100)
        ops, scales = quantized.description.ops, quantized.scales
        assert kinds(ops) == want
        joins = [op for op in ops if op.kind == "concat"]
        for op in joins:
            assert len({scales[name] for name in op.inputs} | {scales[op.output]}) == 1
        ones = [op for op in ops if op.kind == "conv2d" and (op.params.weight == 1).all()]
        assert len(ones) == rescaled
        for op in ones:
            assert op.params.shift == scales[op.input] - scales[op.output] >= 1
        real_out = model(Tensor(samples)).numpy()
        got = quantized.to_real(quantized.evaluate(quantized.to_input(samples)))
        step = 2.0**-quantized.output_scale
        assert np.abs(got.reshape(real_out.shape) - real_out).max() < 4 * step
        return quantized

    small = Tensor(0.02 * normal(2, 3, 1, 2))

    def coarser(x):
        """The input is at the finer scale, and is what is rescaled."""
        large = real.activation(real.conv2d(x, conv), lambda v: v * 40)
        return real.conv2d(real.concat([x, large], axis="positions"), conv)

    check(coarser, ["conv2d", "conv2d", "concat", "conv2d"], 1)

    def constant_alone(x):
        return real.conv2d(real.concat([real.constant(small, x), x], axis="positions"), conv)

    quantized = check(constant_alone, ["constant", "concat", "conv2d"], 0)
    value = quantized.description.ops[0].layer.value
    f = quantized.input_scale
    assert np.array_equal(value, ptq.quantize_values(small.numpy(), f))
    assert quantized.report.tensors[0].scale == f

    def computed(x):
        h = real.conv2d(x, conv)
        return real.conv2d(real.add(real.take(real.concat([x, h], axis="channels"), 1, 4, axis="channels"), h), conv)

    check(computed, ["conv2d", "conv2d", "concat", "take", "add", "conv2d"], 1)

    def constant_twice(x):
        c = real.constant(small, x)
        h = real.concat([c, x], axis="positions", shape=(2, 9))
        return real.conv2d(real.add(h, real.concat([real.add(c, c), x], axis="positions", shape=(2, 9))), conv)

    quantized = check(
        constant_twice,
        ["constant", "conv2d", "concat", "add", "conv2d", "concat", "add", "conv2d"],
        2,
    )
    # The reports name the int8 tensors, past the rescales.
    assert [t.tensor for t in quantized.report.tensors] == ["t1", "t3", "t4", "t6", "t7", "t8"]
    refused(lambda x: real.concat([real.conv2d(x, conv), x + 1], axis="channels"), "unchanged")


def test_a_channel_dot_of_the_input_is_quantized():
    samples = normal(1, 16, 4, 2, 3)
    quantized = st.quantize(lambda x: real.channel_dot(x, x, groups=2), samples, percentile=100)
    (op,) = quantized.description.ops
    assert op.params.channels == 4 and op.params.shift == 2 * quantized.input_scale - quantized.output_scale
    # Scores too small to fill int8 are held as finely as a shift of one bit
    # allows, and no finer.
    small = st.quantize(
        lambda x: real.channel_dot(x, x, groups=2), 0.2 * np.sign(samples), percentile=100, input_scale=2
    )
    assert ptq.scale_for(small.report.tensors[0].size) > 3
    assert small.output_scale == 3 and small.description.ops[0].params.shift == 1
    # Both inputs at scale 0 leave nothing to shift by.
    with pytest.raises(QuantError, match="channel_dot"):
        st.quantize(lambda x: real.channel_dot(x, x), samples, input_scale=0)


# --------------------------------------------------------------------------
# Scales of least error, and whole numbers for channels
# --------------------------------------------------------------------------


def squared_error(values, f):
    return np.square(ptq.dequantize(ptq.quantize_values(values, f), f) - values).sum()


@pytest.mark.slow
def test_least_error_is_the_scale_that_costs_least():
    """Against every scale tried one by one, on tensors with and without
    values far larger than the rest."""
    net = Tokens()
    net.position = net.position * 1.0
    samples = normal(9, 50, 3, 8, 8)
    samples[3, 1, 2, 2] = 60.0
    quantized = st.quantize(net, samples, percentile="least error", batch=20)
    assert quantized.report.percentile == "least error"
    assert "sizes at least error" in str(quantized.report)
    ops, _ = real.record_real(net, Tensor(samples))
    below = 0
    for op, (pre, _), t in zip(ops, real.run_ops(ops, Tensor(samples)), quantized.report.tensors):
        values = pre.numpy()
        f = ptq.scale_for(t.size)
        largest = ptq.scale_for(np.abs(values).max())
        errors = [squared_error(values, g) for g in range(largest, largest + 8)]
        assert errors[f - largest] <= min(errors) * (1 + 1e-4), t
        below += f > largest
    # Some tensors are better off with a few values cut.
    assert 3 < below < len(ops)


@pytest.mark.slow
def test_least_error_is_one_of_the_ways_that_are_tried():
    net, samples = Tokens(), normal(10, 30, 3, 8, 8)
    seen = []

    def score(candidate):
        seen.append(candidate.report.percentile)
        return float(candidate.report.percentile == "least error")

    quantized = st.quantize(net, samples, percentile=(99.9, "least error", 100), score=score)
    assert seen == [99.9, "least error", 100.0]
    assert quantized.report.scores == {99.9: 0.0, "least error": 1.0, 100.0: 0.0}
    assert quantized.report.percentile == "least error"
    alone = st.quantize(net, samples, percentile="least error")
    assert alone.scales == quantized.scales
    for bad in ["most error", ("least error", "least error"), None, (99.9, None)]:
        with pytest.raises(QuantError, match="percentile"):
            st.quantize(net, samples, percentile=bad, score=score)


def test_a_residual_stream_is_found():
    ops, _ = real.record_real(Tokens(), Tensor(normal(5, 2, 3, 8, 8)))
    (stream,) = real.streams(ops)
    names = [kinds(ops)[t - 1] for t in stream]
    # The token, the patches, the two joined, the embedding, their sum, and
    # of the block its two branches' outputs and the two sums.
    assert names == ["constant", "conv2d", "concat", "constant", "add", "conv2d", "add", "conv2d", "add"]


def test_what_is_not_a_stream_to_hold_by_channel():
    conv, other, norm = nn.Conv2d(4, 4, 1), nn.Conv2d(4, 4, 1), layer_norm(4)
    wide = layer_norm(8)
    end = lambda h: real.conv2d(real.layer_norm(h, norm), other)  # noqa: E731

    def found(model):
        ops, _ = real.record_real(model, Tensor(normal(1, 2, 4, 3, 3)))
        return real.streams(ops)

    assert found(lambda x: end(real.conv2d(x, conv))) == [[1]]
    # Read by a layer with weights as well: those can take the numbers.
    assert found(lambda x: real.add(real.conv2d(h := real.conv2d(x, conv), other), end(h))) == [[1]]
    for model in [
        # The input itself, or added in: an int8 the caller gives.
        end,
        lambda x: end(real.add(real.conv2d(x, conv), x)),
        # After an activation, whose table is one for all channels.
        lambda x: end(real.relu(real.conv2d(x, conv))),
        lambda x: end(real.relu(real.add(real.conv2d(x, conv), real.conv2d(x, other)))),
        # Read by something that takes every channel alike.
        lambda x: real.add(real.max_pool2d(h := real.conv2d(x, conv), 1), end(h)),
        lambda x: real.add(real.conv2d(real.avg_pool2d(h := real.conv2d(x, conv), 1), other), end(h)),
        # Joined by channels, which puts other numbers beside these.
        lambda x: real.layer_norm(real.concat([real.conv2d(x, conv)] * 2, axis="channels"), wide),
        # The model's output.
        lambda x: [h := real.conv2d(x, conv), real.add(h, end(h))][1],
        # With no normalization there is nothing to gain by it.
        lambda x: real.conv2d(real.conv2d(x, conv), other),
    ]:
        assert found(model) == []


def test_holding_channels_by_a_number_changes_nothing_but_what_is_held():
    net, x = Tokens(), Tensor(normal(5, 3, 3, 8, 8))
    ops, output = real.record_real(net, x)
    (stream,) = real.streams(ops)
    numbers = np.array([1, 2, 1, 4, 1, 1, 3, 1, 1, 1, 2, 1])
    held = real.hold_channels(ops, stream, numbers)
    before, after = real.run_ops(ops, x), real.run_ops(held, x)
    for t, ((_, was), (_, now)) in enumerate(zip(before, after), start=1):
        by = numbers[None, :, None, None] if t in stream else 1
        assert np.allclose(now.numpy() * by, was.numpy(), atol=2e-4 * np.abs(was.numpy()).max()), t
    # The record it was made from is as it was.
    assert np.allclose(real.run_ops(ops, x)[-1][1].numpy(), output.numpy(), atol=1e-4)
    assert all(op.scale is None for op in ops)


def test_layers_with_weights_that_read_a_stream_take_its_numbers():
    """Beside the normalization, a convolution in groups and a dense layer."""
    conv, grouped, fc = nn.Conv2d(4, 4, 1), nn.Conv2d(4, 4, (1, 3), groups=2, padding=(0, 1)), nn.Linear(36, 5)
    out, norm = nn.Linear(36, 5), layer_norm(4)

    def model(x):
        h = real.conv2d(x, conv)
        n = real.conv2d(real.layer_norm(h, norm), conv)
        n = real.add(n, real.conv2d(h, grouped))
        return real.add(real.linear(real.flatten(n), out), real.linear(real.flatten(h), fc))

    x = Tensor(normal(3, 4, 4, 3, 3))
    ops, output = real.record_real(model, x)
    (stream,) = real.streams(ops)
    held = real.hold_channels(ops, stream, np.array([1, 3, 2, 4]))
    got = real.run_ops(held, x)[-1][1].numpy()
    assert np.allclose(got, output.numpy(), atol=1e-4 * np.abs(output.numpy()).max())


def large_channels(net, channels, factor):
    """The network with some channels of its residual stream larger, as many
    pre-trained ones have them: the layers that write them write more."""
    by = np.ones(12, dtype=np.float32)
    by[channels] = factor
    for layer in (net.patch, net.out, net.down):
        layer.weight = (layer.weight * Tensor(by.reshape(12, 1, 1, 1))).realize()
        layer.bias = (layer.bias * Tensor(by)).realize()
    net.token = (net.token * Tensor(by.reshape(12, 1, 1))).realize()
    net.position = (net.position * Tensor(by.reshape(12, 1, 1))).realize()
    return net


@pytest.mark.slow
def test_whole_numbers_keep_the_precision_a_few_large_channels_cost(prover_binary, tmp_path, monkeypatch):
    """What they are for. Two channels sixteen times the rest, and the int8
    model with numbers follows the real one more closely. It is proved."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    net = large_channels(Tokens(), [2, 9], 16)
    samples, fresh = normal(5, 64, 3, 8, 8), normal(6, 200, 3, 8, 8)
    want, error, models = net(Tensor(fresh)).numpy(), {}, {}
    for top in (1, 8):
        q = models[top] = st.quantize(net, samples, percentile=100, channel_numbers=top)
        got = q.to_real(q.evaluate(q.to_input(fresh)))
        error[top] = np.sqrt(np.mean((got - want) ** 2))
        for op in q.description.ops:
            if op.kind == "layer_norm" and op.output != q.description.ops[-4].output:
                numbers = op.params.scale
                assert (numbers[[2, 9]] >= 5).all() if top > 1 else (numbers == 1).all()
                assert numbers.max() == top and (np.delete(numbers, [2, 9]) <= 2).all()
        # The report compares what is held with what the real model, held the
        # same way, has.
        assert all(t.error < 0.5 * t.magnitude for t in q.report.tensors)
    assert error[8] < 0.75 * error[1]
    q = models[8]
    q.save(tmp_path / "saved")
    again = st.load_quantized(tmp_path / "saved")
    commitment = st.setup(again.description, tmp_path / "model")
    x = again.to_input(samples[0])
    y, witness = st.run(again.model, Tensor(x), again.description)
    proof = st.prove(again.description, witness, tmp_path / "model", tmp_path / "run")
    assert st.verify(commitment, public_input=x, public_output=y.numpy(), proof=proof)


def test_whole_numbers_are_asked_for(tokens):
    """Left out, every channel has 1, and a model without a stream is the same
    with them or not."""
    net, samples, quantized = tokens
    norms = [op.params for op in quantized.description.ops if op.kind == "layer_norm"]
    assert all((p.scale == 1).all() for p in norms)
    conv = nn.Conv2d(3, 4, 1)
    plain = [st.quantize(lambda x: real.relu(real.conv2d(x, conv)), samples, channel_numbers=n) for n in (1, 4)]
    assert plain[0].scales == plain[1].scales
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(QuantError, match="channel_numbers"):
            st.quantize(net, samples, channel_numbers=bad)


# --------------------------------------------------------------------------
# The exit test: both small transformers
# --------------------------------------------------------------------------

BATCH, LAYER = "batch normalization", "layer normalization"


@pytest.mark.slow
@pytest.mark.parametrize("normalization", [BATCH, LAYER])
@pytest.mark.parametrize("percentile", [100.0, 99.9])
def test_a_transformer_comes_out_as_the_hand_written_conversion_has_it(
    monkeypatch, normalization, percentile
):
    """Every weight, shift, table and scale. The conversion by hand is the
    one the stored models were made with."""
    trainer = load_example("train_transformer_cifar10")
    monkeypatch.setattr(trainer.transformer, "DEPTH", 2)
    Tensor.manual_seed(3)
    net = trainer.FloatTransformer(normalization)
    images = made_up_images(5, 60)
    for k, bn in enumerate(hand.batch_norms(net)):
        set_bn(bn, k)
    samples = trainer.resnet_trainer.real_input(images)
    quantized = st.quantize(
        net, samples, percentile=percentile, input_scale=resnet.INPUT_SCALE, batch=30
    )
    sizes = hand.sizes_of(net, samples, percentile)
    want = hand.convert(net, sizes)
    ops = quantized.description.ops
    assert len(ops) == len(want.steps)
    assert list(quantized.scales.values()) == want.scales
    index = {name: k for k, name in enumerate(quantized.description.shapes)}
    for op, (layer, inputs), name in zip(ops, want.steps, want.names):
        assert tuple(index[i] for i in op.inputs) == inputs, name
        assert type(op.layer) is type(layer), name
        identity = st.identity_table()
        assert np.array_equal(op.table, identity if layer.table is None else layer.table), name
        hand.check_same(op.layer, layer, name)
