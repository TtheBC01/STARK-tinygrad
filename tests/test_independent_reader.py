"""What an exported model's files say, read by a program that shares no code
with the package.

`evaluate` below takes `model.json` and `weights.npz` and an input, and works
the model out in Python integers from the prose of the spec in
docs/DESIGN.md. It imports nothing from `tinystark`: the export's own
check uses the package's numpy reference, so a mistake the two had in common
would pass it.

Random graphs of every kind of operation go through it, through `st.run`, and
some of them through the prover.
"""

import json
import math

import numpy as np
import pytest
from tinygrad import Tensor

import tinystark as st
from tinystark.chain import part_dir


def evaluate(model_dir, x):
    """The output of the model in ``model_dir`` for the flat list ``x``."""
    model = json.loads((model_dir / "model.json").read_text())
    shapes = {t["name"]: t["shape"] for t in model["tensors"]}
    # A tensor without bits is int8.
    widths = {t["name"]: t.get("bits", 8) for t in model["tensors"]}
    weights = {k: v.tolist() for k, v in np.load(model_dir / "weights.npz").items()}
    values = {model["tensors"][0]["name"]: [int(v) for v in x]}

    def cut(v, bits=8):
        top = (1 << (bits - 1)) - 1
        return min(max(v, -top - 1), top)

    def rescale(v, shift):
        # Python's shift floors, so this rounds half up.
        return (v + (1 << shift >> 1)) >> shift

    for op in model["operations"]:
        name, kind, shape = op["name"], op["type"], shapes[op["output"]]
        names = op.get("inputs", [op["input"]] if "input" in op else [])
        read = [values[n] for n in names]
        sizes = [shapes[n] for n in names]
        out = []
        if kind == "linear":
            for row, b in zip(weights[f"{name}.weight"], weights[f"{name}.bias"]):
                assert len(row) == len(read[0])
                out.append(rescale(b + sum(w * v for w, v in zip(row, read[0])), op["shift"]))
        elif kind in ("conv2d", "max_pool2d"):
            c_in, h, w = sizes[0]
            (kh, kw), (sh, sw), (ph, pw) = op["kernel"], op["stride"], op["padding"]
            c_out, oh, ow = shape
            for c in range(c_out):
                for oy in range(oh):
                    for ox in range(ow):
                        if kind == "conv2d":
                            kernel = weights[f"{name}.weight"][c]
                            first = c // (c_out // op["groups"]) * len(kernel)
                            total = weights[f"{name}.bias"][c]
                        else:
                            kernel, first, seen = [[[1] * kw] * kh], c, []
                        for k, plane in enumerate(kernel):
                            for dy in range(kh):
                                for dx in range(kw):
                                    y, z = oy * sh - ph + dy, ox * sw - pw + dx
                                    if 0 <= y < h and 0 <= z < w:
                                        v = read[0][((first + k) * h + y) * w + z]
                                        if kind == "conv2d":
                                            total += plane[dy][dx] * v
                                        else:
                                            seen.append(v)
                        out.append(rescale(total, op["shift"]) if kind == "conv2d" else max(seen))
        elif kind == "add":
            sa, sb = op["input_shifts"]
            for a, b in zip(*read, strict=True):
                total = (a << sa) + (b << sb)
                out.append(rescale(total, op["shift"]) if op["shift"] else total)
        elif kind == "channel_dot":
            channels = sizes[0][0]
            pa, pb = (len(r) // channels for r in read)
            each = channels // op["groups"]
            for g in range(op["groups"]):
                for i in range(pa):
                    for j in range(pb):
                        run = range(g * each, (g + 1) * each)
                        total = sum(read[0][k * pa + i] * read[1][k * pb + j] for k in run)
                        out.append(rescale(total, op["shift"]))
        elif kind == "softmax_average":
            (groups, queries, keys), channels = sizes[0], sizes[1][0]
            mask = weights[f"{name}.mask"] if op.get("mask") else [[1] * keys] * queries
            if op.get("padded"):
                # A padded text's keys are those before its length, and a
                # query past it keeps its own key as well.
                mask = [[m and (j < length or j == i) for j, m in enumerate(r)] for i, r in enumerate(mask)]
            for c in range(channels):
                g = c // (channels // groups)
                for i in range(queries):
                    row = read[0][(g * queries + i) * keys :][:keys]
                    # Only the keys the mask keeps take part.
                    top = max(s for s, kept in zip(row, mask[i]) if kept)
                    share = [op["weights"][top - s] if kept else 0 for s, kept in zip(row, mask[i])]
                    total = sum(share)
                    acc = sum(a * v for a, v in zip(share, read[1][c * keys :][:keys]))
                    out.append((2 * acc + total) // (2 * total))
        elif kind == "layer_norm" and widths[names[0]] > 8:
            # Of a wide tensor: no channel scales, and a shift t for each
            # position that keeps the divisor to 12 bits.
            assert f"{name}.scale" not in weights
            n = sizes[0][0]
            places = len(read[0]) // n
            out = [0] * len(read[0])
            gain = weights[f"{name}.gain"]
            for p in range(places):
                xs = [read[0][k * places + p] for k in range(n)]
                m = sum(xs)
                s = math.isqrt(n * sum(v * v for v in xs) - m * m) + 1
                t = max(0, s.bit_length() - 12)
                d = (s >> t) << op["shift"]
                for k in range(n):
                    num = ((n * xs[k] - m + (1 << t >> 1)) >> t) * gain[k]
                    out[k * places + p] = (2 * num + d) // (2 * d)
        elif kind == "layer_norm":
            n = sizes[0][0]
            places = len(read[0]) // n
            out = [0] * len(read[0])
            scale, gain = weights[f"{name}.scale"], weights[f"{name}.gain"]
            for p in range(places):
                scaled = [scale[k] * read[0][k * places + p] for k in range(n)]
                m = sum(scaled)
                d = (math.isqrt(n * sum(v * v for v in scaled) - m * m) + 1) << op["shift"]
                for k in range(n):
                    num = (n * scaled[k] - m) * gain[k]
                    out[k * places + p] = (2 * num + d) // (2 * d)
        elif kind == "concat":
            channels = shape[0] if op["axis"] == "positions" else None
            if channels is None:
                out = [v for r in read for v in r]
            else:
                for c in range(channels):
                    for r in read:
                        each = len(r) // channels
                        out += r[c * each : (c + 1) * each]
        elif kind == "take":
            channels = sizes[0][0]
            places = len(read[0]) // channels
            for c in range(channels):
                for p in range(places):
                    at = c if op["axis"] == "channels" else p
                    if op["start"] <= at < op["stop"]:
                        out.append(read[0][c * places + p])
        elif kind == "constant":
            out = [v for plane in weights[f"{name}.value"] for row in plane for v in row]
        elif kind == "product":
            out = [rescale(a * b, op["shift"]) for a, b in zip(*read, strict=True)]
        elif kind == "rotary":
            channels, half = sizes[0][0], op["half"]
            places = len(read[0]) // channels
            cos = [v for plane in weights[f"{name}.cos"] for row in plane for v in row]
            sin = [v for plane in weights[f"{name}.sin"] for row in plane for v in row]
            for c in range(channels):
                # The first half of each run of 2 * half with the second.
                partner = c + half if c % (2 * half) < half else c - half
                for p in range(places):
                    at = c * places + p
                    total = cos[at] * read[0][at] + sin[at] * read[0][partner * places + p]
                    out.append(rescale(total, op["shift"]))
        elif kind == "embedding":
            rows, ids = weights[f"{name}.rows"], read[0]
            assert model["tensors"][0]["vocab"] == len(rows)
            if "pad" in op:
                # The text is the ids before the first padding token, and
                # every id after that is one.
                length = ids.index(op["pad"]) if op["pad"] in ids else len(ids)
                assert length >= 1 and all(i == op["pad"] for i in ids[length:])
            out = [rows[i][c] for c in range(len(rows[0])) for i in ids]
        elif kind == "argmax":
            # At each place the sums of a dense layer, as they are, and the
            # first of the indices that hold the largest.
            rows, biases = weights[f"{name}.weight"], weights[f"{name}.bias"]
            channels = sizes[0][0]
            places = len(read[0]) // channels
            assert "shift" not in op and "table" not in op
            # One id for each place, in the shape of what it read less its channels.
            assert model["tensors"][-1] == {
                "name": op["output"], "shape": list(sizes[0][1:]), "choices": len(rows),
            }  # fmt: skip
            for p in range(places):
                sums = [
                    b + sum(w * read[0][c * places + p] for c, w in enumerate(row))
                    for row, b in zip(rows, biases)
                ]
                out.append(sums.index(max(sums)))
        else:
            raise AssertionError(kind)
        assert len(out) == math.prod(shape), name
        bits = widths[op["output"]]
        if "table" in op:
            # Of 2**bits entries, for a wide tensor after a dense layer or a
            # convolution.
            assert len(op["table"]) == 1 << bits and (bits == 8 or kind in ("linear", "conv2d"))
            out = [op["table"][cut(v, bits) + (1 << (bits - 1))] for v in out]
        elif kind not in ("concat", "take", "constant", "embedding", "argmax"):
            # A wide tensor with no table is cut to its width.
            assert bits > 8
            out = [cut(v, bits) for v in out]
        values[op["output"]] = out
    return values[model["tensors"][-1]["name"]]


def random_model(rng, wide=False):
    """A random graph, as a function and its input's shape. ``wide`` gives
    some of its tensors 9 to 16 bits; it draws more from ``rng``, so a graph
    without is the one it always was."""

    def weight(*shape):
        return rng.integers(-128, 128, size=shape).astype(np.int8)

    def bias(n):
        return rng.integers(-5000, 5000, size=n).astype(np.int32)

    shape = (int(rng.integers(1, 5)), int(rng.integers(2, 6)), int(rng.integers(2, 6)))
    shapes, plan, used, widths = [shape], [], set(), [8]

    def pick(test, int8=False):
        fits = [
            t for t, s in enumerate(shapes) if len(s) == 3 and test(s) and not (int8 and widths[t] > 8)
        ]
        # The newest twice as often, which makes the graph deep.
        return int(rng.choice(fits + fits[-1:])) if fits else None

    def width():
        """The width of what a layer that rescales writes."""
        return int(rng.integers(9, 17)) if wide and rng.random() < 0.5 else 8

    def put(kind, inputs, out, bits=8, **details):
        table = None
        if kind not in ("concat", "take", "constant") and bits == 8 and rng.random() < 0.4:
            table = weight(256)
        plan.append((kind, inputs, table, details))
        used.update(inputs)
        shapes.append(tuple(out))
        widths.append(bits)

    kinds = ["conv", "conv", "add", "pool", "attend", "norm", "join", "take", "constant"]
    for _ in range(int(rng.integers(2, 7))):
        kind = str(rng.choice(kinds))
        # What reads int8 alone is given int8.
        t = pick(lambda s: True, int8=kind in ("pool", "attend"))
        if t is None:
            kind, t = "constant", 0
        c, h, w = shapes[t]
        if kind == "conv":
            groups = int(rng.choice([g for g in range(1, c + 1) if c % g == 0]))
            c_out = groups * int(rng.integers(1, 3))
            pad = [int(rng.integers(0, 2)) for _ in range(2)]
            kernel = [int(rng.integers(1, min(3, n + 2 * p) + 1)) for n, p in zip((h, w), pad)]
            stride = [int(rng.integers(1, 3)) for _ in range(2)]
            bits = width()
            kernel_weight, b, shift = weight(c_out, c // groups, *kernel), bias(c_out), int(rng.integers(5, 11))
            try:
                params = st.ConvParams(
                    kernel_weight, b, shift, tuple(stride), tuple(pad), groups,
                    input_bits=widths[t], bits=bits,
                )  # fmt: skip
            except st.QuantError:
                # A wide input past the bound: smaller weights.
                params = st.ConvParams(
                    kernel_weight // 16, b, shift, tuple(stride), tuple(pad), groups,
                    input_bits=widths[t], bits=bits,
                )  # fmt: skip
            put("conv", (t,), params.output_shape(shapes[t]), bits, params=params)
        elif kind == "add":
            other = pick(lambda s: s == shapes[t])
            shifts = ((0, 0), 0)
            if rng.random() < 0.6:
                shifts = tuple(int(v) for v in rng.integers(0, 6, size=2)), int(rng.integers(1, 7))
            bits = width()
            read = (widths[t], widths[other])
            put("add", (t, other), shapes[t], bits, shifts=shifts, read=read, written=bits)
        elif kind == "pool":
            kernel = (int(rng.integers(1, min(h, 3) + 1)), int(rng.integers(1, min(w, 3) + 1)))
            pad = tuple(int(rng.integers(0, k)) for k in kernel)
            params = st.MaxPoolParams(kernel, tuple(int(v) for v in rng.integers(1, 3, size=2)), pad)
            put("pool", (t,), params.output_shape(shapes[t]), params=params)
        elif kind == "attend":
            other = pick(lambda s: s[0] == c, int8=True)
            groups = int(rng.choice([g for g in range(1, c + 1) if c % g == 0]))
            places, keys = h * w, math.prod(shapes[other][1:])
            put("dot", (t, other), (groups, places, keys), shift=int(rng.integers(5, 12)), groups=groups)
            values = pick(lambda s: s[0] % groups == 0 and s[1] * s[2] == keys, int8=True)
            table = np.sort(rng.integers(0, 256, size=256).astype(np.uint8))[::-1].copy()
            table[0] = max(table[0], 1)
            put("softmax", (len(shapes) - 1, values), (shapes[values][0], h, w), weights=table, shape=(h, w))
        elif kind == "norm":
            params = st.LayerNormParams(
                rng.integers(1, 5, size=c).astype(np.int32),
                rng.integers(-200, 200, size=c).astype(np.int32),
                int(rng.integers(0, 5)),
            )
            if widths[t] > 8:
                params = st.LayerNormParams.wide_of(params.gain, params.shift, widths[t])
            put("norm", (t,), shapes[t], params=params)
        elif kind == "join":
            axis = str(rng.choice(["channels", "positions"]))
            alike = [u for u in range(len(shapes)) if widths[u] == widths[t]]
            if axis == "channels":
                other = pick(lambda s: s[1:] == (h, w))
                if wide and other not in alike:
                    other = t
                put("concat", (t, other), (c + shapes[other][0], h, w), widths[t], axis=axis, shape=None)
            else:
                other = pick(lambda s: s[0] == c)
                if wide and other not in alike:
                    other = t
                places = h * w + math.prod(shapes[other][1:])
                column = None if rng.random() < 0.5 else (places, 1)
                put("concat", (t, other), (c, *(column or (1, places))), widths[t], axis=axis, shape=column)
        elif kind == "take":
            axis = str(rng.choice(["channels", "positions"]))
            whole = c if axis == "channels" else h * w
            start = int(rng.integers(0, whole))
            stop = int(rng.integers(start + 1, whole + 1))
            out = (stop - start, h, w) if axis == "channels" else (c, 1, stop - start)
            put("take", (t,), out, widths[t], axis=axis, start=start, stop=stop)
        else:
            put("constant", (), (c, h, w), value=weight(c, h, w))
    # Every tensor has to be read: join up the loose ends in a last layer.
    loose = [t for t in range(len(shapes)) if t not in used] or [len(shapes) - 1]
    for t in loose:
        c = shapes[t][0]
        params = st.ConvParams(weight(1, c, 1, 1), bias(1), 7, input_bits=widths[t])
        put("conv", (t,), (1, *shapes[t][1:]), params=params)
    ends = list(range(len(shapes) - len(loose), len(shapes)))
    while len(ends) > 1:
        a, b = ends.pop(), ends.pop()
        put("concat", (a, b), (1, 1, sum(math.prod(shapes[t]) for t in (a, b))), axis="positions", shape=None)
        ends.append(len(shapes) - 1)
    n = math.prod(shapes[-1])
    put("linear", (ends[0],), (3,), params=st.LinearParams(weight(3, n), bias(3), 10))

    def model(x):
        values = [x]
        for kind, inputs, table, d in plan:
            r = [values[t] for t in inputs]
            if kind == "conv":
                y = st.conv2d(r[0], d["params"])
            elif kind == "add":
                y = st.add(
                    *r, input_shifts=d["shifts"][0], shift=d["shifts"][1],
                    input_bits=d["read"], bits=d["written"],
                )  # fmt: skip
            elif kind == "pool":
                y = st.max_pool2d(r[0], d["params"].kernel, d["params"].stride, d["params"].padding)
            elif kind == "dot":
                y = st.channel_dot(*r, shift=d["shift"], groups=d["groups"])
            elif kind == "softmax":
                y = st.softmax_average(*r, d["weights"], shape=d["shape"])
            elif kind == "norm":
                y = st.layer_norm(r[0], d["params"])
            elif kind == "concat":
                y = st.concat(r, axis=d["axis"], shape=d["shape"])
            elif kind == "take":
                y = st.take(r[0], d["start"], d["stop"], axis=d["axis"])
            elif kind == "constant":
                y = st.constant(d["value"])
            else:
                y = st.linear(st.flatten(r[0]), d["params"])
            values.append(y if table is None else st.activation(y, table))
        return values[-1]

    return model, shape


KINDS = {
    "linear", "conv2d", "add", "max_pool2d", "channel_dot", "softmax_average", "layer_norm",
    "concat", "take", "constant",
}  # fmt: skip


@pytest.mark.slow
def test_the_files_of_a_model_with_wide_tensors_say_what_it_computes(prover_binary, tmp_path):
    rng, seed = np.random.default_rng(100), 100
    seen, proved, norms_proved, prover = set(), 0, 0, st.Prover(prover_binary)
    for k in range(24):
        model, shape = random_model(rng, wide=True)
        description = st.export(model, shape)
        seen |= {(op.kind, description.bits[op.output] > 8) for op in description.ops}
        seen |= {
            ("reads wide", op.kind)
            for op in description.ops
            if any(description.bits[name] > 8 for name in op.inputs)
        }
        directory = tmp_path / str(k)
        description.write(directory)
        x = rng.integers(-128, 128, size=shape).astype(np.int8)
        want = evaluate(directory, x.reshape(-1).tolist())
        read = st.ModelDescription.read(directory)
        assert read.bits == description.bits
        y, witness = st.run(model, Tensor(x), read if k % 2 else description)
        assert y.numpy().tolist() == want, (seed, k)
        assert st.evaluate_batch(description, x[None])[0].tolist() == want, (seed, k)
        # The prover proves what this reader makes of the files.
        wide_norm = any(
            op.kind == "layer_norm" and description.bits[op.inputs[0]] > 8 for op in description.ops
        )
        if proved == 6 or max(description.bits.values()) == 8:
            continue
        commitment = st.setup(description, directory, parameters="insecure-test", prover=prover)
        proof = st.prove(description, witness, directory, tmp_path / "run", prover=prover)
        for output, accepted in [(want, True), ([want[0] ^ 1, *want[1:]], False)]:
            output = np.array(output, dtype=np.int8)
            verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
            assert verdict is accepted, (seed, k)
        proved += 1
        norms_proved += wide_norm
    assert proved == 6 and norms_proved > 0
    # Each that may write a wide tensor did, and each that may read one did.
    assert {("conv2d", True), ("add", True), ("concat", True), ("take", True)} <= seen
    assert {("reads wide", kind) for kind in ("conv2d", "add", "layer_norm", "concat", "take")} <= seen


def wide_pair():
    """A convolution that writes 12 bits, and one that reads them back to int8."""
    conv = st.ConvParams(np.ones((2, 2, 1, 1), dtype=np.int8), np.zeros(2, dtype=np.int32), 1, bits=12)
    back = st.ConvParams(np.ones((2, 2, 1, 1), dtype=np.int8), np.zeros(2, dtype=np.int32), 4, input_bits=12)
    return lambda x: st.conv2d(st.conv2d(x, conv), back)


def test_the_prover_proves_a_model_with_wide_tensors(prover_binary, tmp_path):
    model = wide_pair()
    description = st.export(model, (2, 2, 2))
    assert description.spec_id == "tinystark-quant-v1"
    prover = st.Prover(prover_binary)
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    assert json.loads(commitment.read_text())["quantization"] == "tinystark-quant-v1"
    x = np.array([[[127, -128], [100, -3]], [[90, 127], [-128, 5]]], dtype=np.int8)
    y, witness = st.run(model, Tensor(x), description)
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    want = y.numpy().reshape(-1)
    for output, accepted in [(want, True), (want ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted


def test_the_prover_proves_a_layer_normalization_of_a_wide_tensor(prover_binary, tmp_path):
    rng = np.random.default_rng(4)
    weight = rng.integers(-128, 128, size=(6, 6, 1, 1)).astype(np.int8)
    conv = st.ConvParams(weight, rng.integers(-5000, 5000, size=6).astype(np.int32), 1, bits=16)
    norm = st.LayerNormParams.wide_of(np.array([40, -40, 300, 900, -7, 120], np.int32), 2, 16)

    def model(x):
        return st.layer_norm(st.conv2d(x, conv), norm)

    description = st.export(model, (6, 3, 3))
    prover = st.Prover(prover_binary)
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    x = rng.integers(-128, 128, size=(6, 3, 3)).astype(np.int8)
    x[0] = 127
    y, witness = st.run(model, Tensor(x), description)
    want = y.numpy().reshape(-1)
    assert len(set(want.tolist())) > 5
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    for output, accepted in [(want, True), (want ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted


def test_a_chain_with_wide_boundaries_is_set_up_proved_and_verified(prover_binary, tmp_path):
    """A chain cut at a tensor of 12 bits and at one of 16: each boundary is
    a segment's wide output and the next one's wide input, and is checked
    against its width where it is read."""
    rng = np.random.default_rng(5)

    def conv(input_bits, bits):
        weight = rng.integers(-128, 128, size=(6, 6, 1, 1)).astype(np.int8)
        bias = rng.integers(-5000, 5000, size=6).astype(np.int32)
        return st.ConvParams(weight, bias, 3 if bits > 8 else 9, input_bits=input_bits, bits=bits)

    convs = [conv(8, 12), conv(12, 16), conv(16, 8)]
    table = st.relu_table()

    def model(x):
        h = st.conv2d(st.conv2d(x, convs[0]), convs[1])
        return st.activation(st.conv2d(h, convs[2]), table)

    description = st.export(model, (6, 3, 3))
    boundaries = [op.output for op in description.ops[:2]]
    assert [description.bits[name] for name in boundaries] == [12, 16]
    chain = st.segment(description, cuts=boundaries)
    prover = st.Prover(prover_binary)
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    commitment = st.setup(chain, model_dir, parameters="insecure-test", prover=prover)
    stated = json.loads(commitment.read_text())
    widths = [[s["public_input"].get("bits", 8), s["public_output"].get("bits", 8)] for s in stated["segments"]]
    assert widths == [[8, 12], [12, 16], [16, 8]]
    assert stated["quantization"] == "tinystark-quant-v1"
    assert st.check_commitment(commitment, model_dir, prover=prover)
    x = rng.integers(-128, 128, size=(6, 3, 3)).astype(np.int8)
    y = st.run_chain(chain, Tensor(x), run_dir).numpy().reshape(-1)
    assert np.array_equal(y, st.evaluate_batch(description, x[None])[0].reshape(-1))
    with np.load(part_dir(run_dir, 1, 3) / "io.npz") as io:
        values = io[boundaries[0]]
        assert values.dtype == np.int16 and np.abs(values).max() > 127
    proof = st.prove_chain(model_dir, run_dir, prover=prover)
    assert proof.read_bytes()[:5] == b"STGC\x02"
    for output, accepted in [(y, True), (y ^ 1, False)]:
        verdict = st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)
        assert verdict is accepted

    # The boundary in a segment's io.npz as int8, and past its width: the
    # prover reads neither.
    io_path = part_dir(run_dir, 1, 3) / "io.npz"
    with np.load(io_path) as io:
        arrays = {name: io[name] for name in io.files}
    for changed, message in [
        (arrays[boundaries[0]].astype(np.int8), "has element type I8, expected I16"),
        (np.where(np.arange(len(values)) == 0, 2048, values).astype(np.int16), "12 bits wide, and holds 2048"),
    ]:
        np.savez(io_path, **{**arrays, boundaries[0]: changed})
        (part_dir(run_dir, 1, 3) / "proof.bin").unlink(missing_ok=True)
        with pytest.raises(st.ProverError, match=message):
            st.prove_chain(model_dir, run_dir, prover=prover)


@pytest.mark.parametrize(
    "change, message",
    [
        # The first convolution writes 12 bits, the second reads them. A
        # width changed alone is another model: each operation takes the
        # widths of the tensors it reads and writes.
        (lambda c: (c["tensors"][2].update(bits=12), c["operations"][1].pop("table")), "output is int8"),
        # A whole model's input is int8 too; a segment's may be wide.
        (lambda c: c["tensors"][0].update(bits=12), "input is int8"),
        (lambda c: c["tensors"][1].update(bits=8), "a wide tensor is 9 to 16 bits"),
        (lambda c: c["tensors"][1].update(bits=17), "a wide tensor is 9 to 16 bits"),
        (lambda c: c["tensors"][1].pop("bits"), "has an activation table"),
        (lambda c: c["tensors"][2].update(bits=12), "no activation, and no table"),
        (lambda c: c["operations"][0].update(table=list(range(-128, 128))), "no activation, and no table"),
        (lambda c: c["operations"][1].pop("table"), "has an activation table"),
        (lambda c: c.update(quantization="tinystark-quant-v0"), "a model of \"tinystark-quant-v0\" has none"),
        # A name that is no spec's, and v2, which is of wide weights.
        (lambda c: c.update(quantization="tinystark-quant-v3"), "this prover reads"),
        (lambda c: c.update(quantization="tinystark-quant-v2"), "without a weight wider than 8 bits"),
        (lambda c: c["tensors"][1].update(scale=-25), "below the spec's -24"),
    ],
)
def test_the_prover_refuses_model_files_whose_widths_are_wrong(change, message, prover_binary, tmp_path):
    st.export(wide_pair(), (2, 2, 2)).write(tmp_path)
    path = tmp_path / "model.json"
    contents = json.loads(path.read_text())
    change(contents)
    path.write_text(json.dumps(contents))
    result = st.Prover(prover_binary).setup(tmp_path)
    assert result.returncode != 0 and message in result.stderr, result.stderr


def test_the_prover_holds_a_model_of_int8_tensors_to_v0(prover_binary, tmp_path):
    conv = st.ConvParams(np.ones((2, 2, 1, 1), dtype=np.int8), np.zeros(2, dtype=np.int32), 1)
    st.export(lambda x: st.conv2d(x, conv), (2, 2, 2)).write(tmp_path)
    path = tmp_path / "model.json"
    for change, message in [
        (lambda c: c.update(quantization="tinystark-quant-v1"), "without wide tensors"),
        (lambda c: c["tensors"][1].update(scale=-1), "below the spec's 0"),
    ]:
        contents = json.loads(path.read_text())
        original = json.dumps(contents)
        change(contents)
        path.write_text(json.dumps(contents))
        result = st.Prover(prover_binary).setup(tmp_path)
        assert result.returncode != 0 and message in result.stderr, result.stderr
        path.write_text(original)


@pytest.mark.parametrize(
    "field, old",
    [("arithmetizer", "stark-tinygrad-air/m27"), ("quantization", "stark-tinygrad-quant-v1")],
)
def test_files_from_before_the_project_was_renamed_are_refused(field, old, prover_binary, tmp_path):
    """The names in the files are bound into every proof, so a file with the
    old ones is another format, by the prover's setup, by the verifier and
    by the package's reader."""
    prover, x = st.Prover(prover_binary), Tensor(np.ones((2, 2, 2), dtype=np.int8))
    description = st.export(wide_pair(), (2, 2, 2))
    commitment = st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    y, witness = st.run(wide_pair(), x, description)
    proof = st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover)
    public = {"public_input": x.numpy(), "public_output": y.numpy(), "proof": proof, "prover": prover}
    assert st.verify(commitment, **public)

    stated = json.loads(commitment.read_text())
    assert stated[field] == old.replace("stark-tinygrad", "tinystark")
    renamed = tmp_path / "commitment.json"
    renamed.write_text(json.dumps({**stated, field: old}))
    assert not st.verify(renamed, **public)

    path = tmp_path / "model" / "model.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: old}))
    result = prover.setup(tmp_path / "model")
    assert result.returncode != 0 and f'model.json has {field} "{old}"' in result.stderr, result.stderr
    if field == "quantization":
        from tinystark.export import read_layers

        with pytest.raises(st.QuantError, match="is of quantization"):
            read_layers(tmp_path / "model")


# Ten random graphs to a seed. One seed is of continuous integration.
@pytest.mark.parametrize("seed", [0, pytest.param(1, marks=pytest.mark.slow)])
def test_the_files_say_what_the_model_computes(seed, prover_binary, tmp_path):
    rng = np.random.default_rng(seed)
    prover, seen = st.Prover(prover_binary), set()
    for k in range(10):
        model, shape = random_model(rng)
        description = st.export(model, shape)
        seen |= {op.kind for op in description.ops}
        directory = tmp_path / str(k)
        description.write(directory)
        x = rng.integers(-128, 128, size=shape).astype(np.int8)
        if k % 3 == 0:
            x[rng.random(shape) < 0.5] = rng.choice([-128, 127])
        want = evaluate(directory, x.reshape(-1).tolist())
        # The description read back is the same model, for a run as well.
        read = st.ModelDescription.read(directory)
        y, witness = st.run(model, Tensor(x), read if k % 2 else description)
        assert y.numpy().tolist() == want, (seed, k)
        assert st.evaluate_batch(description, x[None])[0].tolist() == want, (seed, k)
        if k < 2:
            # The proof is about the files, and is accepted for what this
            # reader makes of them and for nothing near it.
            commitment = st.setup(description, directory, parameters="insecure-test", prover=prover)
            proof = st.prove(description, witness, directory, tmp_path / "run", prover=prover)
            for output, accepted in [(want, True), ([want[0] ^ 1, *want[1:]], False)]:
                output = np.array(output, dtype=np.int8)
                verdict = st.verify(
                    commitment, public_input=x, public_output=output, proof=proof, prover=prover
                )
                assert verdict is accepted, (seed, k)
    assert seen == KINDS


def small_model(table=None, start=0, shape=None, axis="positions"):
    conv = st.ConvParams(np.ones((2, 2, 1, 1), dtype=np.int8), np.zeros(2, dtype=np.int32), 1)

    def model(x):
        h = st.conv2d(x, conv)
        h = h if table is None else st.activation(h, table)
        part = st.take(h, start, start + 2, axis=axis, shape=shape)
        return st.conv2d(part, conv)

    return model


def test_a_description_read_back_is_still_held_to_its_model(tmp_path):
    """An activation that is left out, and the shape of a join or a part, are
    not in the files as they were given. Anything that differs in what is
    computed is still refused."""
    st.export(small_model(), (2, 2, 2)).write(tmp_path)
    read = st.ModelDescription.read(tmp_path)
    x = Tensor(np.arange(8, dtype=np.int8).reshape(2, 2, 2))
    st.run(small_model(), x, read)
    st.run(small_model(st.identity_table()), x, read)
    st.run(small_model(shape=(1, 2)), x, read)
    other = st.identity_table()
    other[0] = 5
    for what, model in [
        ("another table", small_model(other)),
        ("another part", small_model(start=1)),
        ("another shape", small_model(shape=(2, 1))),
        ("another axis", small_model(axis="channels")),
    ]:
        with pytest.raises(st.QuantError, match="ran differently"):
            st.run(model, x, read)
            pytest.fail(what)


@pytest.mark.parametrize("value", [1.9, 1.0, True, "1", None, 128, -129])
def test_a_table_entry_that_is_not_an_int8_is_refused(tmp_path, value):
    st.export(small_model(), (2, 2, 2)).write(tmp_path)
    path = tmp_path / "model.json"
    model = json.loads(path.read_text())
    model["operations"][0]["table"][7] = value
    path.write_text(json.dumps(model))
    with pytest.raises(st.QuantError, match="table in model.json"):
        st.ModelDescription.read(tmp_path)
