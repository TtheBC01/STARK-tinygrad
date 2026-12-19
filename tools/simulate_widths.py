"""Simulates wider numbers on Laya, before any are built.

Laya's decision model in real numbers (`examples/laya.py`), with chosen
tensors rounded to a number of bits at a power-of-two scale, against the same
model unrounded. It answers which tensors must be wider than int8, and by how
much, for the model's decisions to survive: the question behind
`docs/WIDER_NUMBERS.md`.

    python tools/simulate_widths.py LAYA_DIR CALIBRATION.npz QUESTIONS.npz OUT.json

This is a simulation and not the integer model. A tensor is rounded to the
grid an integer of that width would hold, and saturated at its ends, and
that is all: layer normalization, the softmax and the rescales are computed
in floating point from the rounded values, and the weights are exact unless
`--weights` rounds them. So it measures what the width of the numbers costs,
and leaves out what the integer gadgets cost on top of it. With every tensor
at 8 bits it should land near what `tools/measure_laya.py` measured of the
real int8 model, and how near says how much of that loss is the widths.

Each tensor is of one class, by what writes and reads it:

- ``stream``: the residual stream, and every other tensor adds tie to a
  layer normalization's input, but for the branches;
- ``branch``: what a convolution writes into a stream, an attention's or a
  feed-forward layer's output;
- ``product``: a gated layer's product;
- ``scores``: attention scores;
- ``norm``: a layer normalization's output outside a stream;
- ``conv``, ``rotary``, ``softmax``: the other outputs of those layers.

A configuration gives a width to each class, as ``stream=16,branch=16``
after a default: ``8:stream=16`` is int8 with a 16-bit stream. A scale is the
power of two with the least squared error on the calibration questions, as
`st.quantize` chooses with ``percentile="least error"``.

A width followed by ``c``, as ``stream=12c``, gives each channel of the
tensor a power-of-two scale of its own, the one that just holds the
channel's largest value on the calibration questions. That is what a number
for each channel of a residual stream does, with no limit on the numbers.

``product=x2`` is the product as the integer model would have it at 13
bits: the exact product of its two rounded inputs, less its lowest 2 bits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor

ROOT = Path(__file__).resolve().parent.parent

CLASSES = ("stream", "branch", "product", "scores", "norm", "conv", "rotary", "softmax")
#: How many scales coarser than the one that holds the largest value are tried.
CANDIDATES = 5


def load_laya():
    spec = importlib.util.spec_from_file_location("laya", ROOT / "examples" / "laya.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["laya"] = module
    spec.loader.exec_module(module)
    return module


laya = load_laya()
real = laya.real


def classes_of(ops) -> list[str | None]:
    """The class of each operation's output, or None for one that is never
    rounded: an embedding, a join, a part or a constant."""
    in_stream = {t for tensors in real.streams(ops) for t in tensors}
    out = []
    for k, op in enumerate(ops):
        if op.kind in ("embedding", "concat", "take", "constant"):
            out.append(None)
        elif k + 1 in in_stream:
            out.append("branch" if op.kind in ("conv2d", "linear") else "stream")
        else:
            out.append(
                {
                    "product": "product",
                    "channel_dot": "scores",
                    "layer_norm": "norm",
                    "rotary": "rotary",
                    "softmax_average": "softmax",
                    "add": "stream",
                }.get(op.kind, "conv")
            )
    return out


def rounded(t: Tensor, bits: int, exponent) -> Tensor:
    """``t`` on the grid of integers of ``bits`` bits at scale 2**exponent,
    which is one number or one for each channel."""
    top = 2 ** (bits - 1)
    if isinstance(exponent, np.ndarray):
        scale = Tensor((2.0**exponent).astype(np.float32), device=t.device).reshape(1, -1, 1, 1)
    else:
        scale = 2.0**exponent
    return (t * scale).round().clip(-top, top - 1) / scale


def exponents(peaks: np.ndarray, bits: int) -> np.ndarray:
    """For each channel, the finest scale that holds its largest value."""
    peaks = np.where(peaks > 0, peaks, peaks.max() if peaks.max() > 0 else 1.0)
    return np.floor(np.log2((2 ** (bits - 1) - 1) / peaks))


class Runner:
    """The recorded model, run with given roundings."""

    def __init__(self, ops, weight_bits: str | None, int_softmax: bool = False):
        self.ops = ops
        #: The softmax's weights as the spec has them: 8 bits, the largest
        #: 255, so that a key below about 1/510 of the largest weighs 0.
        self.int_softmax = int_softmax
        self.classes = classes_of(ops)
        self.last_use = {}
        for k, op in enumerate(ops):
            for t in op.inputs:
                self.last_use[t] = k
        self.weights = {}
        for k, op in enumerate(ops):
            if op.kind in ("conv2d", "linear"):
                w = op.weight
                if weight_bits is not None:
                    # One power-of-two scale for the tensor, as the spec has
                    # it, or with "r" one for each row: each output channel.
                    bits, each = int(weight_bits.rstrip("r")), weight_bits.endswith("r")
                    top = 2 ** (bits - 1)
                    largest = np.abs(w).reshape(len(w), -1).max(axis=1) if each else np.abs(w).max()
                    largest = np.where(largest > 0, largest, 1.0)
                    scale = 2.0 ** np.floor(np.log2((top - 1) / largest))
                    scale = scale.reshape(-1, *[1] * (w.ndim - 1)) if each else scale
                    w = np.clip(np.rint(w * scale), -top, top - 1) / scale
                self.weights[k] = (
                    Tensor(w.astype(np.float32)).realize(),
                    Tensor(op.bias.astype(np.float32)).realize(),
                )

    def layer(self, k: int, values: dict[int, Tensor], x: Tensor) -> Tensor:
        op = self.ops[k]
        if op.kind == "embedding":
            return Tensor(real.embed(op.value, x.numpy()), device=x.device)
        h = values[op.inputs[0]] if op.inputs else x

        def float32(a):
            return Tensor(a.astype(np.float32), device=x.device)

        if op.kind == "conv2d":
            w, b = self.weights[k]
            return h.conv2d(w, b, op.groups, op.stride, 1, op.padding)
        if op.kind == "linear":
            w, b = self.weights[k]
            return h.flatten(1).linear(w.transpose(), b)
        if op.kind == "add":
            return h + values[op.inputs[1]]
        if op.kind == "layer_norm":
            if op.scale is not None:
                h = h * float32(op.scale).reshape(1, -1, 1, 1)
            centred = h - h.mean(axis=1, keepdim=True)
            variance = (centred * centred).mean(axis=1, keepdim=True)
            return centred / (variance + op.eps).sqrt() * float32(op.gain).reshape(1, -1, 1, 1)
        if op.kind == "channel_dot":
            return real.channel_dot(h, values[op.inputs[1]], groups=op.groups)
        if op.kind == "softmax_average" and self.int_softmax:
            scores, v = h / op.temperature, values[op.inputs[1]]
            n, groups, queries, keys = scores.shape
            if op.mask is not None:
                scores = Tensor(op.mask.astype(bool), device=x.device).where(scores, float("-inf"))
            weight = (255 * (scores - scores.max(axis=-1, keepdim=True)).exp() + 0.5).floor()
            share = weight / weight.sum(axis=-1, keepdim=True)
            channels = v.shape[1]
            out = v.reshape(n, groups, channels // groups, keys) @ share.transpose(2, 3)
            return out.reshape(n, channels, *op.shape[1:])
        if op.kind == "softmax_average":
            return real.softmax_average(
                h, values[op.inputs[1]], temperature=op.temperature, shape=op.shape[1:], mask=op.mask
            )
        if op.kind == "product":
            return h * values[op.inputs[1]]
        if op.kind == "rotary":
            return float32(op.cos) * h + float32(op.sin) * real.rotary_partner(h, op.half)
        if op.kind == "concat":
            return real.concat([values[t] for t in op.inputs], axis=op.move.axis, shape=op.move.shape)
        if op.kind == "take":
            return real.take(h, op.move.start, op.move.stop, axis=op.move.axis, shape=op.move.shape)
        if op.kind == "constant":
            return real.constant(float32(op.value), x).contiguous()
        raise ValueError(f"{op.kind} is not a layer of Laya")

    def run(self, x: Tensor, widths: dict, scales, observe=None, channels=None) -> Tensor:
        """The model's output on the batch ``x``. ``widths`` gives a class its
        bits and whether each channel has a scale of its own. ``scales[k]``
        is the pair of exponents for layer ``k``'s value before its
        activation and after, and ``channels[k]`` the pair of its channels'
        largest values. ``observe(k, pre, post)`` sees each layer's unrounded
        values."""
        values = {0: x}
        for k, op in enumerate(self.ops):
            pre = self.layer(k, values, x).realize()
            bits, each = widths.get(self.classes[k], (None, False)) if self.classes[k] else (None, False)
            if isinstance(bits, str) and observe is None:
                # The exact product of two rounded inputs is on the grid of
                # their two scales together; drop its lowest bits.
                sides = [(i - 1, 0 if self.ops[i - 1].activation is None else 1) for i in op.inputs]
                grid = sum(scales[j][side][widths[self.classes[j]][0]] for j, side in sides) - int(bits[1:])
                values[k + 1] = ((pre * 2.0**grid).round() / 2.0**grid).realize()
                for t in set(op.inputs):
                    if self.last_use[t] == k:
                        del values[t]
                continue

            def at(side):
                if each and len(pre.shape) == 4:
                    return exponents(channels[k][side], bits)
                return scales[k][side][bits]

            if observe is not None:
                post = pre if op.activation is None else op.activation(pre).realize()
                observe(k, pre, post)
            elif bits is None:
                post = pre if op.activation is None else op.activation(pre).realize()
            else:
                pre = rounded(pre, bits, at(0)).realize()
                post = pre
                if op.activation is not None:
                    post = rounded(op.activation(pre), bits, at(1)).realize()
            values[k + 1] = post
            for t in set(op.inputs):
                if self.last_use[t] == k:
                    del values[t]
        return values[len(self.ops)]


def calibrate(runner: Runner, samples: np.ndarray, batch: int, all_bits: list[int]):
    """For each layer, before its activation and after: the largest size, the
    root mean square, and for each width the exponent of least error."""
    n = len(runner.ops)
    peak = np.zeros((n, 2))
    squares, count = np.zeros((n, 2)), np.zeros((n, 2))
    channels = [[None, None] for _ in range(n)]

    def first(k, pre, post):
        for side, t in enumerate((pre, post)):
            peak[k, side] = max(peak[k, side], float(t.abs().max().item()))
            squares[k, side] += float((t * t).sum().item())
            count[k, side] += float(np.prod(t.shape))
            if len(t.shape) == 4 and runner.classes[k] is not None:
                each = t.abs().max(axis=(0, 2, 3)).numpy()
                channels[k][side] = each if channels[k][side] is None else np.maximum(channels[k][side], each)

    for s in range(0, len(samples), batch):
        runner.run(Tensor(samples[s : s + batch]), {}, None, observe=first)

    # The scale that just holds the largest value, and coarser ones that
    # saturate it for a finer grid below.
    errors = {bits: np.zeros((n, 2, CANDIDATES)) for bits in all_bits}

    def top(bits, k, side):
        if peak[k, side] == 0:
            return 0
        return math.floor(math.log2((2 ** (bits - 1) - 1) / peak[k, side]))

    def second(k, pre, post):
        if runner.classes[k] is None:
            return
        for side, t in enumerate((pre, post)):
            if side == 1 and runner.ops[k].activation is None:
                continue
            sums = []
            for bits in all_bits:
                for c in range(CANDIDATES):
                    d = rounded(t, bits, top(bits, k, side) + c) - t
                    sums.append((d * d).sum())
            got = Tensor.stack(*sums).numpy().reshape(len(all_bits), CANDIDATES)
            for i, bits in enumerate(all_bits):
                errors[bits][k, side] += got[i]

    for s in range(0, len(samples), batch):
        runner.run(Tensor(samples[s : s + batch]), {}, None, observe=second)
    scales = [
        tuple({bits: top(bits, k, side) + int(errors[bits][k, side].argmin()) for bits in all_bits} for side in (0, 1))
        for k in range(n)
    ]
    rms = np.sqrt(squares / np.maximum(count, 1))
    return scales, peak, rms, channels


def parse(config: str) -> dict[str, tuple[int | None, bool]]:
    """For each class, its bits, or None for exact, and whether each channel
    has a scale of its own."""

    def width(text: str) -> tuple[int | None, bool]:
        if text == "exact":
            return None, False
        if text.startswith("x"):
            return text, False
        return int(text.rstrip("c")), text.endswith("c")

    default, _, rest = config.partition(":")
    widths = {c: width(default) for c in CLASSES}
    for item in filter(None, rest.split(",")):
        name, _, bits = item.partition("=")
        if name not in CLASSES:
            raise SystemExit(f"{name!r} is not a class: {CLASSES}")
        widths[name] = width(bits)
    return widths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("laya")
    parser.add_argument("calibration")
    parser.add_argument("questions")
    parser.add_argument("out")
    parser.add_argument(
        "--configs",
        default="8;16;8:stream=16;8:stream=16,branch=16,product=16",
        help="configurations, separated by semicolons",
    )
    parser.add_argument("--limit", type=int, default=None, help="measure on the first questions only")
    parser.add_argument("--int-softmax", action="store_true", help="the softmax's weights in 8 bits, as the spec has them")
    parser.add_argument("--types", default="choice,score,noul")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--calibration-count", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument(
        "--weights",
        default=None,
        help="round every weight tensor to this many bits; with r after it, as 8r, at a scale for each row",
    )
    args = parser.parse_args()

    configs = [c.strip() for c in args.configs.split(";") if c.strip()]
    parsed = {c: parse(c) for c in configs}
    all_bits = sorted({b for w in parsed.values() for b, each in w.values() if isinstance(b, int) and not each})
    weights = laya.read_safetensors(Path(args.laya) / "model.safetensors")
    temperatures = weights["temperature"]
    with np.load(args.questions) as z:
        questions = {k: z[k] for k in z.files}
    with np.load(args.calibration) as z:
        calibration = {k: z[k] for k in z.files}
    results = {"tokens": args.tokens, "weights": args.weights, "types": {}}

    for name in args.types.split(","):
        t = laya.QUESTION_TYPES.index(name)
        pick = questions["question_type"] == t
        ids, markers, answers = (questions[key][pick][: args.limit] for key in ("ids", "markers", "answer"))
        samples = calibration["ids"][calibration["question_type"] == t][: args.calibration_count]
        model = laya.Laya(laya.Config(tokens=args.tokens), name)
        laya.load_weights(model, weights)
        ops, _ = real.record_real(model, Tensor(samples[:2]))
        runner = Runner(ops, args.weights, args.int_softmax)
        start = time.time()
        scales, peak, rms, channels = calibrate(runner, samples, args.batch, all_bits)

        def scores(widths):
            out = [
                runner.run(Tensor(ids[s : s + args.batch]), widths, scales, channels=channels)
                .numpy()
                .reshape(len(ids[s : s + args.batch]), -1)
                for s in range(0, len(ids), args.batch)
            ]
            return np.concatenate(out)

        def choices(s):
            p = [laya.decide(row, m[m >= 0], float(temperatures[t])) for row, m in zip(s, markers)]
            return p, np.array([q.argmax() for q in p])

        exact = scores({})
        p_exact, choice_exact = choices(exact)
        entry = {
            "questions": len(ids),
            "real right": float(np.mean(choice_exact == answers)),
            "calibration seconds": time.time() - start,
            "layers": [
                {"kind": op.kind, "class": c, "peak": float(peak[k, 1]), "rms": float(rms[k, 1])}
                for k, (op, c) in enumerate(zip(ops, runner.classes))
            ],
            "readers": {
                c: sorted({op.kind for op in ops if any(runner.classes[i - 1] == c for i in op.inputs if i > 0)})
                for c in CLASSES
            },
            "configs": {},
        }
        for config in configs:
            start = time.time()
            got = scores(parsed[config])
            p, choice = choices(got)
            at = [(i, m) for i, row in enumerate(markers) for m in row if m >= 0]
            a = np.array([got[i, m] for i, m in at])
            b = np.array([exact[i, m] for i, m in at])
            entry["configs"][config] = {
                "same choice": float(np.mean(choice == choice_exact)),
                "right": float(np.mean(choice == answers)),
                "probability off by": float(np.mean([np.abs(x - y).max() for x, y in zip(p, p_exact)])),
                "marker correlation": float(np.corrcoef(a, b)[0, 1]),
                "seconds": time.time() - start,
            }
            print(name, config, json.dumps(entry["configs"][config]), flush=True)
            results["types"][name] = entry
            Path(args.out).write_text(json.dumps(results, indent=1))
        del runner


if __name__ == "__main__":
    main()
