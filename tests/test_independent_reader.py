"""What an exported model's files say, read by a program that shares no code
with the package.

`evaluate` below takes `model.json` and `weights.npz` and an input, and works
the model out in Python integers from the prose of the spec in
docs/DESIGN.md. It imports nothing from `stark_tinygrad`: the export's own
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

import stark_tinygrad as st


def evaluate(model_dir, x):
    """The output of the model in ``model_dir`` for the flat list ``x``."""
    model = json.loads((model_dir / "model.json").read_text())
    shapes = {t["name"]: t["shape"] for t in model["tensors"]}
    weights = {k: v.tolist() for k, v in np.load(model_dir / "weights.npz").items()}
    values = {model["tensors"][0]["name"]: [int(v) for v in x]}

    def cut(v):
        return min(max(v, -128), 127)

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
            out = [rows[i][c] for c in range(len(rows[0])) for i in ids]
        else:
            raise AssertionError(kind)
        assert len(out) == math.prod(shape), name
        if "table" in op:
            out = [op["table"][cut(v) + 128] for v in out]
        values[op["output"]] = out
    return values[model["tensors"][-1]["name"]]


def random_model(rng):
    """A random graph, as a function and its input's shape."""

    def weight(*shape):
        return rng.integers(-128, 128, size=shape).astype(np.int8)

    def bias(n):
        return rng.integers(-5000, 5000, size=n).astype(np.int32)

    shape = (int(rng.integers(1, 5)), int(rng.integers(2, 6)), int(rng.integers(2, 6)))
    shapes, plan, used = [shape], [], set()

    def pick(test):
        fits = [t for t, s in enumerate(shapes) if len(s) == 3 and test(s)]
        # The newest twice as often, which makes the graph deep.
        return int(rng.choice(fits + fits[-1:])) if fits else None

    def put(kind, inputs, out, **details):
        table = None
        if kind not in ("concat", "take", "constant") and rng.random() < 0.4:
            table = weight(256)
        plan.append((kind, inputs, table, details))
        used.update(inputs)
        shapes.append(tuple(out))

    kinds = ["conv", "conv", "add", "pool", "attend", "norm", "join", "take", "constant"]
    for _ in range(int(rng.integers(2, 7))):
        kind = str(rng.choice(kinds))
        t = pick(lambda s: True)
        c, h, w = shapes[t]
        if kind == "conv":
            groups = int(rng.choice([g for g in range(1, c + 1) if c % g == 0]))
            c_out = groups * int(rng.integers(1, 3))
            pad = [int(rng.integers(0, 2)) for _ in range(2)]
            kernel = [int(rng.integers(1, min(3, n + 2 * p) + 1)) for n, p in zip((h, w), pad)]
            stride = [int(rng.integers(1, 3)) for _ in range(2)]
            params = st.ConvParams(
                weight(c_out, c // groups, *kernel), bias(c_out), int(rng.integers(5, 11)),
                tuple(stride), tuple(pad), groups,
            )  # fmt: skip
            put("conv", (t,), params.output_shape(shapes[t]), params=params)
        elif kind == "add":
            other = pick(lambda s: s == shapes[t])
            shifts = ((0, 0), 0)
            if rng.random() < 0.6:
                shifts = tuple(int(v) for v in rng.integers(0, 6, size=2)), int(rng.integers(1, 7))
            put("add", (t, other), shapes[t], shifts=shifts)
        elif kind == "pool":
            kernel = (int(rng.integers(1, min(h, 3) + 1)), int(rng.integers(1, min(w, 3) + 1)))
            pad = tuple(int(rng.integers(0, k)) for k in kernel)
            params = st.MaxPoolParams(kernel, tuple(int(v) for v in rng.integers(1, 3, size=2)), pad)
            put("pool", (t,), params.output_shape(shapes[t]), params=params)
        elif kind == "attend":
            other = pick(lambda s: s[0] == c)
            groups = int(rng.choice([g for g in range(1, c + 1) if c % g == 0]))
            places, keys = h * w, math.prod(shapes[other][1:])
            put("dot", (t, other), (groups, places, keys), shift=int(rng.integers(5, 12)), groups=groups)
            values = pick(lambda s: s[0] % groups == 0 and s[1] * s[2] == keys)
            table = np.sort(rng.integers(0, 256, size=256).astype(np.uint8))[::-1].copy()
            table[0] = max(table[0], 1)
            put("softmax", (len(shapes) - 1, values), (shapes[values][0], h, w), weights=table, shape=(h, w))
        elif kind == "norm":
            params = st.LayerNormParams(
                rng.integers(1, 5, size=c).astype(np.int32),
                rng.integers(-200, 200, size=c).astype(np.int32),
                int(rng.integers(0, 5)),
            )
            put("norm", (t,), shapes[t], params=params)
        elif kind == "join":
            axis = str(rng.choice(["channels", "positions"]))
            if axis == "channels":
                other = pick(lambda s: s[1:] == (h, w))
                put("concat", (t, other), (c + shapes[other][0], h, w), axis=axis, shape=None)
            else:
                other = pick(lambda s: s[0] == c)
                places = h * w + math.prod(shapes[other][1:])
                column = None if rng.random() < 0.5 else (places, 1)
                put("concat", (t, other), (c, *(column or (1, places))), axis=axis, shape=column)
        elif kind == "take":
            axis = str(rng.choice(["channels", "positions"]))
            whole = c if axis == "channels" else h * w
            start = int(rng.integers(0, whole))
            stop = int(rng.integers(start + 1, whole + 1))
            out = (stop - start, h, w) if axis == "channels" else (c, 1, stop - start)
            put("take", (t,), out, axis=axis, start=start, stop=stop)
        else:
            put("constant", (), (c, h, w), value=weight(c, h, w))
    # Every tensor has to be read: join up the loose ends in a last layer.
    loose = [t for t in range(len(shapes)) if t not in used] or [len(shapes) - 1]
    for t in loose:
        c = shapes[t][0]
        put("conv", (t,), (1, *shapes[t][1:]), params=st.ConvParams(weight(1, c, 1, 1), bias(1), 7))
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
                y = st.add(*r, input_shifts=d["shifts"][0], shift=d["shifts"][1])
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


@pytest.mark.parametrize("seed", range(2))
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
