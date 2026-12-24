"""From a trained model in real numbers to an int8 one that can be proved.

    quantized = st.quantize(model, samples)

``model`` is written with `tinystark.real`, and ``samples`` are some of
the inputs it will see. The steps:

1. Record the model's layers on one batch of the samples, with batch
   normalizations, and the offsets of layer normalizations, folded into the
   layers beside them.
2. Check the record: run from its own weights, it must give the model's
   outputs on every sample. A mistake in recording or folding stops here, and
   so does a model that does not do the same to every input.
3. Run all the samples and note how large each tensor gets.
4. Choose a power-of-two scale for each tensor and round the weights, with
   the rules of `ptq`.
5. Build the int8 model from the package's layer functions, and export it.

Nothing here is part of what a proof certifies. A proof is about the int8
model, whatever the real model it came from. How well the one follows the
other is a matter of accuracy: it is measured, with `Quantized.report` and
`Quantized.evaluate`, and not proved.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import TRAINING

from . import ptq, quant, real
from .evaluate import (
    Batched,
    Step,
    each_step,
    embedder,
    evaluate_batch,
    evaluate_steps,
    lengths_of,
    model_from_steps,
    steps_of,
)
from .export import ModelDescription, export, read_layers, read_vocab
from .quant import (
    INT8_MAX,
    INT8_MIN,
    POSITIONS,
    AddLayer,
    ConstantLayer,
    ConvLayer,
    ConvParams,
    DenseLayer,
    DotLayer,
    DotParams,
    EmbeddingLayer,
    LayerNormLayer,
    LinearParams,
    MaxPoolLayer,
    MaxPoolParams,
    ProductLayer,
    ProductParams,
    QuantError,
    RotaryLayer,
    RotaryParams,
    SoftmaxLayer,
    SoftmaxParams,
    ArgmaxLayer,
    ArgmaxParams,
)
from .real import (
    ADD,
    AVG_POOL2D,
    CHANNEL_DOT,
    CONCAT,
    CONSTANT,
    CONV2D,
    EMBEDDING,
    LAYER_NORM,
    LINEAR,
    MAX_POOL2D,
    PRODUCT,
    ROTARY,
    SOFTMAX_AVERAGE,
    TAKE,
    ARGMAX,
    RealOp,
)

#: The version of ``quantized.json``.
QUANTIZED_SCHEMA_VERSION = 1
QUANTIZED_FILE = "quantized.json"
#: How large a tensor "gets", unless the caller says otherwise: this
#: percentile of its magnitudes on the samples.
DEFAULT_PERCENTILE = 99.9
#: In the place of a percentile: the scale at which a tensor's values on the
#: samples, rounded and cut to int8, have the least squared error.
LEAST_ERROR = "least error"
#: How many scales are tried for it, from the one that holds every value.
ERROR_SCALES = 6
#: How many rows are stacked in one kernel: `_stacked`.
STACK_ROWS = 64
#: How far the recorded model may be from the original, as a share of how much
#: an output varies over the samples. An offset that all samples have does not
#: make a difference smaller, so it is left out.
CHECK_TOLERANCE = 1e-3
#: A difference that is always allowed, as a share of the largest output.
#: Folding and float32 rounding give about a millionth.
ROUNDING_TOLERANCE = 1e-5
#: The scale of a rotary's integers: a cosine of 1 is 2**14, well inside the
#: 15 bits they may have.
ROTARY_SCALE = 14


# --------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorReport:
    """One layer of the int8 model: the scales it was given, and how its
    output on the samples compares with the real model's, divided by its
    channels' numbers where it has them. A rescale that was
    put in between two layers is not one of the real model's, and is not
    reported."""

    #: The tensor the layer writes, and the layer's kind, as in the exported
    #: description but for an average pooling, which is exported as a
    #: convolution.
    tensor: str
    kind: str
    #: The scale of the layer's weights; None if it has none, or if they
    #: were not chosen here.
    weight_scale: int | None
    #: The rescale shift; 0 if there is no rescale.
    shift: int
    #: The scale of the value before the activation, and of the output.
    pre_scale: int
    scale: int
    #: How large the value before the activation was taken to get.
    size: float
    #: The share of values, over all samples, past the output's range and cut
    #: to it.
    saturated: float
    #: The root mean square of the difference from the real model's output,
    #: and of that output itself.
    error: float
    magnitude: float
    #: The output's width: 8 for int8, more for a wide tensor.
    bits: int = 8
    #: The width of the layer's weights: 8 for int8, more for wide weights.
    weight_bits: int = 8


def _method(percentile: float | str) -> str:
    return percentile if percentile == LEAST_ERROR else f"percentile {percentile:g}"


@dataclass(frozen=True)
class Report:
    """How a model was quantized, and how closely it follows the real one on
    the samples."""

    samples: int
    percentile: float | str
    #: The score of each percentile tried, if a score was given.
    scores: dict[float | str, float]
    tensors: tuple[TensorReport, ...]

    def __str__(self) -> str:
        lines = [f"{self.samples} samples, sizes at {_method(self.percentile)}"]
        for percentile, score in self.scores.items():
            chosen = "  (chosen)" if percentile == self.percentile else ""
            lines.append(f"  {_method(percentile)}: score {score:.4f}{chosen}")
        wide = any(t.bits > 8 for t in self.tensors)
        lines.append(
            f"{'tensor':<8}{'layer':<12}" + (f"{'bits':>5}" if wide else "")
            + f"{'scale':>6}{'shift':>6}{'saturated':>11}{'error':>8}"
        )
        for t in self.tensors:
            error = f"{t.error / t.magnitude:.1%}" if t.magnitude else "-"
            lines.append(
                f"{t.tensor:<8}{t.kind:<12}" + (f"{t.bits:>5}" if wide else "")
                + f"{t.scale:>6}{t.shift:>6}{t.saturated:>11.3%}{error:>8}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class Quantized:
    """An int8 model, and what its integers stand for."""

    #: What `st.setup` and `st.run` take.
    description: ModelDescription
    #: For each tensor of the description its number of fractional bits: an
    #: integer ``v`` stands for ``v * 2**-scale``. Where the channels of a
    #: tensor have whole numbers, which the layer normalizations that read it
    #: hold, it stands for that times its channel's. The input and the output
    #: never have them.
    scales: dict[str, int]
    report: Report
    #: The int8 model, as a function made of the package's layer functions.
    model: Callable[[Tensor], Tensor] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if list(self.scales) != list(self.description.shapes):
            raise QuantError("there must be one scale for each tensor of the model, in order")
        # A scale below 0 is of spec v1, as a wide tensor is.
        lowest = quant.MIN_SCALE if max(self.description.bits.values()) > 8 else 0
        for name, f in self.scales.items():
            if not isinstance(f, int) or isinstance(f, bool) or f < lowest:
                what = "a non-negative integer" if lowest == 0 else f"an integer of at least {lowest}"
                raise QuantError(f"the scale of {name} must be {what}, got {f!r}")
        steps = steps_of(self.description.ops, self.description.input_name)
        object.__setattr__(self, "model", model_from_steps(steps))

    @property
    def input_scale(self) -> int:
        return self.scales[self.description.input_name]

    @property
    def output_scale(self) -> int:
        return self.scales[self.description.output_name]

    def to_input(self, x: np.ndarray | Tensor) -> np.ndarray:
        """Real inputs, one or a batch, as the int8 the model reads: rounded
        to nearest, and cut to the int8 range. Token ids are read as they
        are, as int32."""
        x = x.numpy() if isinstance(x, Tensor) else np.asarray(x)
        if self.description.vocab is not None:
            return quant.check_ids(x, self.description.vocab).astype(np.int32)
        if x.dtype.kind != "f":
            raise QuantError(f"to_input takes real numbers, got {x.dtype}")
        return ptq.quantize_values(x, self.input_scale)

    def to_real(self, y: np.ndarray | Tensor) -> np.ndarray:
        """int8 outputs, one or a batch, as the real numbers they stand for.
        A model that ends in an argmax gives ids, which stand for
        themselves: there is nothing to turn them into."""
        y = y.numpy() if isinstance(y, Tensor) else np.asarray(y)
        if self.description.choices is not None:
            raise QuantError("this model's outputs are the ids an argmax writes, not numbers")
        if y.dtype != np.int8:
            raise QuantError(f"to_real takes int8 outputs, got {y.dtype}")
        return ptq.dequantize(y, self.output_scale)

    def evaluate(self, x: np.ndarray, *, batch: int = 100, device: str | None = None) -> np.ndarray:
        """The int8 outputs for a batch of int8 inputs: see
        `st.evaluate_batch`."""
        return evaluate_batch(self.description, x, batch=batch, device=device)

    def save(self, directory: Path) -> None:
        """Writes ``model.json`` and ``weights.npz``, as `st.setup` does, and
        beside them ``quantized.json`` with the scales and the report.

        The prover never reads ``quantized.json``, and the commitment does
        not cover it. The wiring is not written: it is many times larger
        than the rest, and `load_quantized` derives it again.
        """
        directory = Path(directory)
        self.description.write_layers(directory)
        report = asdict(self.report)
        # JSON has no keys but strings.
        report["scores"] = [[p, s] for p, s in self.report.scores.items()]
        # A width is written only where it is not int8, so that the file of a
        # model of v0 is what it was.
        report["tensors"] = [
            {k: v for k, v in t.items() if (k, v) not in (("bits", 8), ("weight_bits", 8))}
            for t in report["tensors"]
        ]
        contents = {
            "schema_version": QUANTIZED_SCHEMA_VERSION,
            "scales": self.scales,
            "report": report,
        }
        (directory / QUANTIZED_FILE).write_text(json.dumps(contents, indent=2) + "\n")


def load_quantized(directory: Path, *, device: str | None = None) -> Quantized:
    """Reads what `Quantized.save` wrote. The layers are checked against the
    spec, and the model is exported again, which derives its wiring and
    checks it against what tinygrad computes."""
    directory = Path(directory)
    contents = json.loads((directory / QUANTIZED_FILE).read_text())
    version = contents.get("schema_version")
    if version != QUANTIZED_SCHEMA_VERSION:
        raise QuantError(f"{QUANTIZED_FILE} has version {version!r}, not {QUANTIZED_SCHEMA_VERSION}")
    input_shape, entries = read_layers(directory)
    vocab = read_vocab(directory)
    index, steps = {"t0": 0}, []
    for k, entry in enumerate(entries):
        unknown = [name for name in entry["inputs"] if name not in index]
        if unknown or (entry["name"], entry["output"]) != (f"op{k}", f"t{k + 1}"):
            raise QuantError(f"{directory} does not hold a model written by this package")
        steps.append((entry["layer"], tuple(index[name] for name in entry["inputs"])))
        index[entry["output"]] = k + 1
    first = steps[0][0] if steps else None
    pad = first.pad if isinstance(first, EmbeddingLayer) else None
    description = export(model_from_steps(steps), input_shape, vocab=vocab, device=device, pad=pad)
    report = dict(contents["report"])
    # A percentile is a number, and the other way of measuring a word.
    report["scores"] = {p: float(s) for p, s in report["scores"]}
    report["tensors"] = tuple(TensorReport(**t) for t in report["tensors"])
    return Quantized(description=description, scales=contents["scales"], report=Report(**report))


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------


class _Largest:
    """The largest of a stream of magnitudes: enough of them to read exact
    percentiles from, without holding them all."""

    def __init__(self, total: int, lowest_percentile: float) -> None:
        self.total = total
        self.keep = total - math.floor(lowest_percentile / 100 * (total - 1))
        self.values = np.zeros(0, dtype=np.float32)

    def add(self, values: np.ndarray) -> None:
        values = np.abs(values).reshape(-1)
        if len(self.values) == self.keep:
            # Most are smaller than all that are kept, and are dropped here.
            values = values[values > self.values.min()]
        values = np.concatenate([self.values, values])
        if len(values) > self.keep:
            values = np.partition(values, len(values) - self.keep)[-self.keep :]
        self.values = values

    def percentile(self, p: float) -> float:
        """As ``np.percentile`` has it: linear between the two nearest."""
        values = np.sort(self.values)
        position = p / 100 * (self.total - 1) - (self.total - len(values))
        low = math.floor(position)
        high = min(low + 1, len(values) - 1)
        a, b = float(values[low]), float(values[high])
        return a + (b - a) * (position - low)


def _live(kind: str, shape: tuple[int, ...], lengths: np.ndarray | None) -> np.ndarray | None:
    """In a padded model, which elements of a batch of a tensor of ``shape``
    are at the texts' positions, as booleans that broadcast against (n,
    *shape): positions before each text's ``lengths``. A channel dot's
    scores are at two, a query's and a key's. None where every element is.

    Nothing reads a value at a padded position on the way to one at a text's,
    so those values do not choose a scale."""
    if lengths is None:
        return None
    lengths = np.asarray(lengths).reshape(-1, 1, 1, 1)
    if kind == CHANNEL_DOT:
        _, queries, keys = shape
        q, k = np.arange(queries).reshape(1, 1, -1, 1), np.arange(keys).reshape(1, 1, 1, -1)
        return (q < lengths) & (k < lengths)
    _, h, w = shape
    return np.arange(h * w).reshape(1, 1, h, w) < lengths


def _live_tensor(kind: str, shape: tuple[int, ...], lengths: Tensor | None) -> Tensor | None:
    """`_live` in tinygrad, as float32 ones and zeros:
    ``min(max(length - position, 0), 1)``."""
    if lengths is None:
        return None
    lengths = lengths.reshape(-1, 1, 1, 1)

    def before(positions: np.ndarray) -> Tensor:
        at = Tensor(positions.astype(np.int32), device=lengths.device)
        return (lengths - at).clip(0, 1).float()

    if kind == CHANNEL_DOT:
        _, queries, keys = shape
        return before(np.arange(queries).reshape(1, 1, -1, 1)) * before(np.arange(keys).reshape(1, 1, 1, -1))
    _, h, w = shape
    return before(np.arange(h * w).reshape(1, 1, h, w))


def _check_padded_ops(ops: list[RealOp]) -> None:
    """In a padded model nothing but attention mixes positions: see
    `ModelDescription`, which checks the same of the int8 model."""
    for k, op in enumerate(ops):
        mixes = op.kind in (LINEAR, MAX_POOL2D, AVG_POOL2D) or (
            op.kind == CONV2D
            and (op.weight.shape[2:] != (1, 1) or op.stride != (1, 1) or op.padding != (0, 0))
        )
        if op.kind in (CONCAT, TAKE) and op.move.axis == POSITIONS:
            mixes = True
        if mixes:
            raise QuantError(
                f"{_name(k, op)} mixes positions, and in a padded model only attention does"
            )


def _measure(
    ops: list[RealOp],
    run: Batched,
    samples: np.ndarray,
    percentiles: Sequence[float],
    device,
    lengths: np.ndarray | None = None,
) -> dict[float, list[tuple[float, float]]]:
    """For each percentile, how large each layer's value gets before its
    activation and after, at the texts' positions in a padded model, whose
    ``lengths`` are given."""
    trackers = None
    for start in range(0, len(samples), run.batch):
        values = run(samples[start : start + run.batch], device)
        part = None if lengths is None else lengths[start : start + run.batch]
        if trackers is None:

            def count(op: RealOp, shape: tuple[int, ...]) -> int:
                live = _live(op.kind, shape, lengths)
                if live is None:
                    return math.prod(shape) * len(samples)
                return int(np.broadcast_to(live, (len(samples), *shape)).sum())

            each = [count(op, tuple(pre.shape[1:])) for op, (pre, _) in zip(ops, values)]
            trackers = [tuple(_Largest(n, min(percentiles)) for _ in range(2)) for n in each]
        for k, (op, (pre, post), pair) in enumerate(zip(ops, values, trackers)):
            live = _live(op.kind, tuple(pre.shape[1:]), part)
            for tensor, tracker in zip((pre, post), pair):
                array = tensor.numpy()
                if live is not None:
                    array = array[np.broadcast_to(live, array.shape)]
                if not np.isfinite(array).all():
                    raise QuantError(f"{_name(k, op)} gives a value that is not finite on the samples")
                tracker.add(array)
                if op.activation is None:
                    pair[1].values = pair[0].values
                    break
    return {p: [(a.percentile(p), b.percentile(p)) for a, b in trackers] for p in percentiles}


def _errors(value: Tensor, scales: Tensor, bits: int = 8, live: Tensor | None = None) -> Tensor:
    """The squared error of ``value`` in ``bits`` bits at each scale, added
    up, over the elements ``live`` has as 1 where it is given: the others are
    taken as 0, which every scale holds exactly. ``scales`` are the powers of
    two themselves."""
    if live is not None:
        value = value * live
    value, scales = value.reshape(1, -1), scales.reshape(-1, 1)
    held = (value * scales).round().clip(*quant.int_range(bits)) / scales
    return (held - value).square().sum(axis=1)


def _stacked(rows: Sequence[Tensor]) -> Tensor:
    """``Tensor.stack(*rows)``, realized, a group of rows at a time.

    tinygrad makes one kernel of a stack, and what it takes to lower a
    kernel that joins n tensors grows much faster than n: on CUDA at the pin,
    250 small rows took 8 seconds and 0.4 GB, and 500 took 103 seconds and
    25 GB. A language model of a thousand operations has two thousand rows.
    In groups of 64 those take 5 seconds and 0.3 GB.
    """
    if len(rows) <= STACK_ROWS:
        return Tensor.stack(*rows).realize()
    groups = [
        Tensor.stack(*rows[start : start + STACK_ROWS]).realize()
        for start in range(0, len(rows), STACK_ROWS)
    ]
    return Tensor.cat(*groups).realize()


def _least_error_sizes(
    ops: list[RealOp],
    samples: np.ndarray,
    largest: list[tuple[float, float]],
    batch: int,
    device,
    before: Callable | None = None,
    widths: Sequence[int] | None = None,
    lowest: int = 0,
    lengths: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[tuple[float, float]]:
    """For each layer's value before its activation and after, the size that
    stands for the scale of least error: the largest value it holds, in the
    layer's width. ``widths`` has one for each tensor, the input first. A
    padded model's ``lengths`` give the texts' lengths, and the errors are at
    the texts' positions alone."""
    widths = [8] * (len(ops) + 1) if widths is None else widths
    first = [
        tuple(ptq.scale_for(size, bits, lowest) for size in pair)
        for pair, bits in zip(largest, widths[1:])
    ]
    tried = [
        tuple(
            Tensor([2.0 ** min(f + k, ptq.MAX_SCALE) for k in range(ERROR_SCALES)], device=device).realize()
            for f in pair
        )
        for pair in first
    ]

    def errors(x: Tensor, *given: Tensor) -> Tensor:
        found = given[0] if given else None
        # One mask for each shape, and not one for each tensor: a kernel that
        # reads hundreds of buffers stalls tinygrad's NV backend.
        masks: dict[tuple, Tensor | None] = {}

        def live(op: RealOp, value: Tensor) -> Tensor | None:
            key = (op.kind == CHANNEL_DOT, tuple(value.shape[2:]))
            if key not in masks:
                masks[key] = _live_tensor(op.kind, tuple(value.shape[1:]), found)
            return masks[key]

        rows = [
            _errors(value, scales, bits, live(op, value))
            for op, pair, powers, bits in zip(ops, real.run_ops(ops, x, found), tried, widths[1:])
            for value, scales in zip(pair, powers)
        ]
        return _stacked(rows)

    run = Batched(errors, batch, before, lengths)
    total = np.zeros((2 * len(ops), ERROR_SCALES))
    for start in range(0, len(samples), batch):
        total += run(samples[start : start + batch], device).numpy()
    # The first of the least, which is the coarsest: it holds more.
    chosen = total.argmin(axis=1).reshape(-1, 2)
    return [
        tuple(ptq.largest_held(min(f + int(k), ptq.MAX_SCALE), bits) for f, k in zip(pair, steps))
        for pair, steps, bits in zip(first, chosen, widths[1:])
    ]


def _channel_sizes(
    ops: list[RealOp],
    streams: list[list[int]],
    samples: np.ndarray,
    batch: int,
    device,
    before: Callable | None = None,
) -> list[np.ndarray]:
    """For each stream, how large each of its channels gets: the root mean
    square over the samples, in whichever of its tensors that is largest."""

    def squares(x: Tensor) -> list[Tensor]:
        values = real.run_ops(ops, x)
        return [
            Tensor.stack(*[values[t - 1][1].square().mean(axis=(2, 3)).sum(axis=0) for t in tensors]).realize()
            for tensors in streams
        ]

    run, total = Batched(squares, batch, before), [0.0] * len(streams)
    for start in range(0, len(samples), batch):
        for k, part in enumerate(run(samples[start : start + batch], device)):
            total[k] = total[k] + part.numpy().astype(np.float64)
    return [np.sqrt(each / len(samples)).max(axis=0) for each in total]


def _name(k: int, op: RealOp) -> str:
    return f"layer {k} ({op.kind})"


# --------------------------------------------------------------------------
# Choosing scales
# --------------------------------------------------------------------------


def _input_scale(samples: np.ndarray) -> int:
    """The largest scale that holds every sample. Unlike `ptq.scale_for` it
    uses that int8 reaches one further down than up, so that bytes less 128,
    over 128, are held exactly."""
    low, high = float(samples.min()), float(samples.max())
    f = 0
    while f < ptq.MAX_SCALE:
        step = 2.0 ** (f + 1)
        if np.rint(high * step) > INT8_MAX or np.rint(low * step) < INT8_MIN:
            break
        f += 1
    return f


def _table(
    op: RealOp, f_in: int, size_out: float, lowest: int = 0, bits: int = 8
) -> tuple[np.ndarray | None, int]:
    """The activation table of a layer whose value is at scale ``f_in`` and
    of ``bits`` bits, and the scale of what it gives."""
    if op.activation is None:
        return None, f_in
    if op.activation is real._relu and bits == 8:
        # max(x, 0) at any scale, so the scale stays.
        return quant.relu_table(), f_in
    low, high = quant.int_range(bits)
    n = high - low + 1
    points = np.arange(low, high + 1) * 2.0**-f_in

    def values(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        out = op.activation(Tensor(x.astype(np.float32).reshape(shape)))
        return out.numpy().astype(np.float64).reshape(-1)

    given = values(points, (1, n))
    # In parts, in another order and shape, an element has other neighbours
    # and must give the same. The parts matter: all the points have one mean
    # in any order.
    order = np.random.default_rng(0).permutation(n)
    again = np.empty(n)
    rest = (32, 5) if n == 256 else (-1, 8)
    for part, shape in ((order[:96], (2, 3, 4, 4)), (order[96:], rest)):
        again[part] = values(points[part], shape)
    if not np.isfinite(given).all():
        raise QuantError(f"its activation is not finite everywhere on the range of {bits} bits")
    if not np.allclose(given, again, rtol=1e-4, atol=1e-6):
        raise QuantError("its activation is not a function of one value at a time")
    if op.activation is real._relu:
        return quant.table_from_function(lambda v: max(v, 0.0), f_in, f_in, bits), f_in
    f_out = ptq.scale_for(size_out, bits, lowest)
    by_point = dict(zip(points.tolist(), given.tolist()))
    return quant.table_from_function(lambda v: by_point[v], f_in, f_out, bits), f_out


#: A layer reading a wide tensor is given it only where its accumulator,
#: from its int8 weights alone, stays below two to this. The bound of the
#: spec, with the bias and the rescale's rounding, allows about one more bit.
WIDE_READER_BITS = 28


#: Where weights wider than int8 are asked for, a layer that reads a wide
#: tensor shares one bound between its weights and its input. Its input is
#: made no narrower than this for the weights' sake: the weights are then as
#: wide as that leaves room for. On SmolLM2 the integer model scored the
#: same, within what one measurement shows, at 10, 12 and 14
#: (`docs/LANGUAGE_MODEL_ACCURACY.md`, step 2); 12 is the middle of them.
WIDE_WEIGHT_INPUT_BITS = 12


#: A softmax's values, as `_widths` and `_reader_bits` name what reads them.
VALUES = 1


def _row_sum(op: RealOp, weight_bits: int, cache: dict) -> int:
    """The largest sum of sizes of a row of ``op``'s weights, as integers of
    ``weight_bits`` bits at their scale: what an accumulator's bound is
    made of. ``cache`` keeps it, since a large layer is asked more than once."""
    key = (id(op), weight_bits)
    if key not in cache:
        weight = np.asarray(op.weight, dtype=np.float64)
        f_w = ptq.scale_for(np.abs(weight).max(), weight_bits)
        integers = ptq.quantize_values(weight, f_w, weight_bits)
        cache[key] = int(np.abs(integers.astype(np.int64)).reshape(len(integers), -1).sum(axis=1).max())
    return cache[key]


def _fits(op: RealOp, input_bits: int, weight_bits: int, cache: dict) -> bool:
    """Whether the accumulator of ``op``, reading ``input_bits`` bits with
    weights of ``weight_bits``, stays below two to `WIDE_READER_BITS`."""
    return quant.abs_max(input_bits) * _row_sum(op, weight_bits, cache) < 1 << WIDE_READER_BITS


def _exact_in_int8(op: RealOp, cache: dict) -> bool:
    """Whether int8 already holds every weight of ``op`` exactly, as it does
    a convolution that only multiplies by a power of two. Wider weights
    would then be the same numbers with a longer shift."""
    key = (id(op), "exact")
    if key not in cache:
        weight = np.asarray(op.weight, dtype=np.float64)
        scaled = weight * 2.0 ** ptq.scale_for(np.abs(weight).max())
        cache[key] = bool(np.array_equal(scaled, np.rint(scaled)))
    return cache[key]


def _weight_bits(op: RealOp, input_bits: int, weight_bits: int, cache: dict) -> int:
    """The width of ``op``'s weights where it reads ``input_bits`` bits: the
    widest of up to ``weight_bits`` that its bound has room for, and int8
    where int8 loses nothing."""
    if weight_bits == 8 or _exact_in_int8(op, cache):
        return 8
    for bits in range(weight_bits, 8, -1):
        if _fits(op, input_bits, bits, cache):
            return bits
    return 8


def _reader_bits(
    op: RealOp,
    max_bits: int,
    slot: int = 0,
    shape: tuple[int, ...] = (),
    weight_bits: int = 8,
    cache: dict | None = None,
) -> int:
    """The widest tensor of at most ``max_bits`` bits that ``op`` can read as
    its input ``slot``, a tensor of ``shape``. A convolution or dense layer
    whose weights may have ``weight_bits`` bits gives some of its input's
    width up for them, down to `WIDE_WEIGHT_INPUT_BITS`."""
    if op.kind == ADD:
        return max_bits
    if op.kind == ROTARY:
        cos, sin = (np.rint(a * 2.0**ROTARY_SCALE).astype(np.int64) for a in (op.cos, op.sin))
        largest = int((np.abs(cos) + np.abs(sin)).max(initial=1))
        for bits in range(max_bits, 8, -1):
            if quant.abs_max(bits) * largest < 1 << WIDE_READER_BITS:
                return bits
        return 8
    if op.kind == PRODUCT:
        # Both sides at their largest, of one width.
        for bits in range(max_bits, 8, -1):
            if quant.abs_max(bits) ** 2 < 1 << WIDE_READER_BITS:
                return bits
        return 8
    if op.kind == SOFTMAX_AVERAGE:
        if slot != VALUES:
            return 8
        keys = int(np.prod(shape[1:]))
        for bits in range(max_bits, 8, -1):
            if keys <= quant.max_softmax_keys(bits):
                return bits
        return 8
    if op.kind == LAYER_NORM:
        if op.scale is not None:
            return 8
        n = op.gain.size
        for bits in range(max_bits, 8, -1):
            try:
                quant.wide_layer_norm_bound(np.zeros(n, dtype=np.int32), 0, bits)
                return bits
            except QuantError:
                continue
        return 8
    if op.kind in (CONV2D, LINEAR, ARGMAX):
        cache = {} if cache is None else cache
        widest = 8 if weight_bits == 8 or _exact_in_int8(op, cache) else weight_bits
        least = min(max_bits, WIDE_WEIGHT_INPUT_BITS)
        for weights in range(widest, 7, -1):
            # The widest input these weights leave room for.
            bits = next((b for b in range(max_bits, 8, -1) if _fits(op, b, weights, cache)), 8)
            if weights == 8 or bits >= least:
                return bits
    # A join or a part copies; anything else reads int8 alone.
    return max_bits if op.kind in (CONCAT, TAKE) else 8


def _widths(
    ops: list[RealOp], max_bits: int, wide_reads: int | None = None, weight_bits: int = 8
) -> list[int]:
    """The width of each tensor of the real model, the input first.

    A tensor is wide where it has no activation and is written by an add, by
    a convolution or dense layer that an add reads (what writes into a
    residual stream), or by a product (the gate of a feed-forward layer); and
    then as wide, up to ``max_bits``, as every layer that reads it allows. A
    join and the tensors it joins have one width, and a part has its input's.
    The model's input and output are int8.

    With ``wide_reads``, so is what a convolution or dense layer writes, with
    or without an activation, where everything that reads it is a rotary, a
    product, or a softmax as its values: up to ``wide_reads`` bits. A
    softmax's average is then as wide as its values.

    With ``weight_bits`` above 8, a tensor that a convolution or dense layer
    reads may be narrower than it would be, to leave room for wider weights:
    see `_reader_bits`.
    """
    n = len(ops)
    widths = [8] * (n + 1)
    if max_bits == 8:
        return widths
    rows: dict = {}
    readers: list[list[tuple[RealOp, int]]] = [[] for _ in range(n + 1)]
    for op in ops:
        for slot, t in enumerate(op.inputs):
            readers[t].append((op, slot))
    added = {t for op in ops if op.kind == ADD for t in op.inputs}
    for k, op in enumerate(ops):
        if k + 1 == n:
            continue
        if wide_reads is not None and op.kind in (CONV2D, LINEAR) and readers[k + 1] and all(
            o.kind in (ROTARY, PRODUCT) or (o.kind == SOFTMAX_AVERAGE and slot == VALUES)
            for o, slot in readers[k + 1]
        ):
            widths[k + 1] = min(wide_reads, max_bits)
            continue
        if op.activation is not None:
            continue
        if op.kind in (ADD, PRODUCT) or (op.kind in (CONV2D, LINEAR) and k + 1 in added):
            widths[k + 1] = max_bits
    # Copies: a join or part and what it reads, which must be alike; and a
    # softmax's average and its values.
    tied = [[t, k + 1] for k, op in enumerate(ops) if op.kind in (CONCAT, TAKE) for t in op.inputs]
    for k, op in enumerate(ops):
        if op.kind in (CONCAT, TAKE) and k + 1 != n:
            widths[k + 1] = max_bits
        if op.kind == SOFTMAX_AVERAGE and wide_reads is not None and k + 1 != n:
            tied.append([op.inputs[VALUES], k + 1])
            widths[k + 1] = max_bits
    changed = True
    while changed:
        changed = False
        for t in range(n + 1):
            shape = ops[t - 1].shape if t > 0 else ()
            allowed = min(
                [widths[t]]
                + [_reader_bits(op, max_bits, slot, shape, weight_bits, rows) for op, slot in readers[t]]
            )
            for a, b in tied:
                if t in (a, b):
                    allowed = min(allowed, widths[a], widths[b])
            if allowed != widths[t]:
                widths[t], changed = allowed, True
    return widths


@dataclass(frozen=True)
class _Choice:
    """The int8 layer a real one became, and the scales chosen for it."""

    #: The number of the tensor it writes in the int8 model, which may have
    #: layers the real one does not.
    tensor: int
    weight_scale: int | None
    shift: int
    pre_scale: int
    scale: int
    #: An embedding whose rows each fill the int8 range, which has no one
    #: scale; see `_convert`.
    rows: bool = False
    bits: int = 8
    weight_bits: int = 8


class _Conversion:
    """The int8 model, built a layer at a time."""

    def __init__(
        self,
        ops: list[RealOp],
        input_shape: tuple[int, ...],
        input_scale: int,
        widths: Sequence[int] | None = None,
        lowest: int = 0,
        weight_bits: int = 8,
    ) -> None:
        self.ops = ops
        #: The widest a layer's weights may be, and what `_row_sum` keeps.
        self.weight_bits = weight_bits
        self.rows: dict = {}
        self.shapes = [tuple(input_shape)] + [op.shape for op in ops]
        #: The width each tensor of the real model is to have, and the lowest
        #: scale any may.
        self.widths = [8] * (len(ops) + 1) if widths is None else list(widths)
        self.lowest = lowest
        self.steps: list[Step] = []
        #: The scale and width of each tensor of the int8 model.
        self.scales = [input_scale]
        self.bits = [8]
        self.choices: list[_Choice] = []
        #: For each tensor of the real model, its number in the int8 one.
        self.place = [0]
        self.readers = [0] * (len(ops) + 1)
        for op in ops:
            for t in op.inputs:
                self.readers[t] += 1

    def scale(self, t: int) -> int:
        """The scale of tensor ``t`` of the real model."""
        return self.scales[self.place[t]]

    def width(self, t: int) -> int:
        """The width of tensor ``t`` of the real model, as held."""
        return self.bits[self.place[t]]

    def step(self, layer, inputs: tuple[int, ...], scale: int, bits: int = 8) -> int:
        self.steps.append((layer, inputs))
        self.scales.append(int(scale))
        self.bits.append(int(bits))
        return len(self.steps)

    def at_scale(self, t: int, scale: int) -> int:
        """The int8 tensor that holds tensor ``t`` at ``scale``, which is at
        most its own."""
        held = self.place[t]
        finer = self.scales[held] - scale
        if finer == 0:
            return held
        op = self.ops[t - 1] if t > 0 else None
        if op is not None and op.kind == CONSTANT and self.readers[t] == 1:
            # Nothing else has seen it, so it is simply rounded again.
            self.steps[held - 1] = (ConstantLayer(ptq.quantize_values(op.value, scale)), ())
            self.scales[held] = scale
            at = t - 1
            self.choices[at] = replace(self.choices[at], pre_scale=scale, scale=scale)
            return held
        # A rescale: a convolution that does nothing else.
        channels, bits = self.shapes[t][0], self.bits[held]
        params = ConvParams(
            np.ones((channels, 1, 1, 1), dtype=np.int8),
            np.zeros(channels, dtype=np.int32),
            finer,
            groups=channels,
            input_bits=bits,
            bits=bits,
        )
        return self.step(ConvLayer(params), (held,), scale, bits)


def _choose(
    ops: list[RealOp],
    sizes: list[tuple[float, float]],
    input_shape: tuple[int, ...],
    input_scale: int,
    widths: Sequence[int] | None = None,
    lowest: int = 0,
    weight_bits: int = 8,
) -> _Conversion:
    c = _Conversion(ops, input_shape, input_scale, widths, lowest, weight_bits)
    for k, (op, (size, size_out)) in enumerate(zip(ops, sizes)):
        try:
            _convert(c, op, size, size_out)
        except QuantError as error:
            raise QuantError(f"{_name(k, op)} cannot be quantized: {error}") from error
    return c


def _convert(c: _Conversion, op: RealOp, size: float, size_out: float) -> None:
    """Adds the int8 layer that does what ``op`` does. ``size`` is how large
    its value gets before its activation, and ``size_out`` after."""
    inputs = tuple(c.place[t] for t in op.inputs)
    given = [c.scale(t) for t in op.inputs]
    read = [c.width(t) for t in op.inputs]
    # The width of what it writes, and the lowest scale it may have.
    bits, lowest = c.widths[len(c.place)], c.lowest
    f_x = given[0] if given else 0
    f_w, shift, table = None, 0, None
    weight_bits = 8
    if op.kind in (CONV2D, LINEAR):
        # The widest weights the bound has room for. The estimate leaves out
        # the bias and the rescale's rounding, so where the spec's own bound
        # then refuses the layer, the next width down is tried.
        weight_bits = _weight_bits(op, read[0], c.weight_bits, c.rows)
        while True:
            try:
                q = ptq.quantize_layer(op.weight, op.bias, f_x, size, bits, lowest, weight_bits)
                widths = dict(input_bits=read[0], bits=bits, weight_bits=weight_bits)
                if op.kind == LINEAR:
                    params = LinearParams(q.weight, q.bias, q.shift, **widths)
                else:
                    params = ConvParams(
                        q.weight, q.bias, q.shift, op.stride, op.padding, op.groups, **widths
                    )
                break
            except QuantError:
                if weight_bits == 8:
                    raise
                weight_bits -= 1
        f_w, shift, f_pre = q.f_w, q.shift, q.f_y
        table, f_y = _table(op, f_pre, size_out, lowest, bits)
        layer = DenseLayer(params, table) if op.kind == LINEAR else ConvLayer(params, table)
    elif op.kind == ARGMAX:
        # Weights and a bias as a convolution's, and nothing after them: the
        # sums are compared as they are, so there is no scale to choose for
        # what it writes, which is ids.
        weight = np.asarray(op.weight, dtype=np.float64).reshape(len(op.weight), -1)
        weight_bits = _weight_bits(op, read[0], c.weight_bits, c.rows)
        while True:
            try:
                f_w = ptq.scale_for(np.abs(weight).max(), weight_bits)
                offsets = np.rint(np.asarray(op.bias, dtype=np.float64) * 2.0 ** (f_w + f_x))
                if not np.isfinite(offsets).all() or np.abs(offsets).max(initial=0) >= 2**31:
                    raise QuantError("a bias does not fit int32 at the accumulator's scale")
                params = ArgmaxParams(
                    ptq.quantize_values(weight, f_w, weight_bits),
                    offsets.astype(np.int32),
                    input_bits=read[0],
                    weight_bits=weight_bits,
                )
                break
            except QuantError:
                if weight_bits == 8:
                    raise
                weight_bits -= 1
        layer = ArgmaxLayer(params)
        # The scale of the sums, for the report; the ids have none.
        f_pre, f_y, bits = f_w + f_x, 0, 8
    elif op.kind == ADD:
        f_pre = ptq.scale_for(size, bits, lowest)
        input_shifts, shift = ptq.add_shifts(*given, f_pre, lowest)
        table, f_y = _table(op, f_pre, size_out, lowest)
        layer = AddLayer(table, input_shifts, shift, tuple(read), bits)
    elif op.kind == CHANNEL_DOT:
        # A product of two values has both their scales, and a rescale shifts
        # by at least one bit.
        f_pre = min(ptq.scale_for(size, 8, lowest), sum(given) - 1)
        if f_pre < lowest:
            raise QuantError(f"its inputs are at scales {given}, which leaves no shift")
        shift = sum(given) - f_pre
        table, f_y = _table(op, f_pre, size_out)
        layer = DotLayer(DotParams(op.channels, shift, op.groups), table)
    elif op.kind == SOFTMAX_AVERAGE:
        # An average of the values has the values' scale.
        f_pre = given[1]
        table, f_y = _table(op, f_pre, size_out, lowest)
        weights = quant.softmax_weights(f_x, op.temperature)
        mask = None if op.mask is None else op.mask.astype(np.uint8)
        bits = read[VALUES]
        layer = SoftmaxLayer(SoftmaxParams(weights, op.shape[1:], mask, op.padded, bits), table)
    elif op.kind == PRODUCT:
        # As a channel dot's: a product has both scales.
        f_pre = min(ptq.scale_for(size, bits, lowest), sum(given) - 1)
        if f_pre < lowest:
            raise QuantError(f"its inputs are at scales {given}, which leaves no shift")
        shift = sum(given) - f_pre
        table, f_y = _table(op, f_pre, size_out, lowest)
        layer = ProductLayer(ProductParams(shift, bits, tuple(read)), table)
    elif op.kind == ROTARY:
        cos, sin = (
            np.rint(a * 2.0**ROTARY_SCALE).astype(np.int32) for a in (op.cos, op.sin)
        )
        f_pre = min(ptq.scale_for(size, 8, lowest), f_x + ROTARY_SCALE - 1)
        shift = f_x + ROTARY_SCALE - f_pre
        table, f_y = _table(op, f_pre, size_out, lowest)
        layer = RotaryLayer(RotaryParams(cos, sin, shift, op.half, read[0]), table)
    elif op.kind == EMBEDDING:
        # The largest entry of the whole table, and not only of the rows the
        # samples read, so that no row is cut.
        f_pre = f_y = ptq.scale_for(float(np.abs(op.value).max()))
        readers = [o for o in c.ops if 1 in o.inputs]
        if readers and all(o.kind == LAYER_NORM for o in readers):
            # Read by layer normalizations alone, whose output is the same
            # for a token's row times any positive number: the int8 one has
            # no epsilon. So each row fills the range by itself. One scale for
            # the table would leave most entries at a step or two, where a
            # few rows, like Laya's special tokens', are 50 times the rest.
            largest = np.abs(op.value).max(axis=1, keepdims=True)
            stretch = np.divide(INT8_MAX, largest, out=np.zeros_like(largest), where=largest > 0)
            rows = np.clip(np.rint(op.value * stretch), INT8_MIN, INT8_MAX).astype(np.int8)
            layer = EmbeddingLayer(rows, op.pad)
            c.place.append(c.step(layer, inputs, f_y))
            c.choices.append(_Choice(c.place[-1], None, 0, f_pre, f_y, rows=True))
            return
        layer = EmbeddingLayer(ptq.quantize_values(op.value, f_pre), op.pad)
    elif op.kind == LAYER_NORM:
        f_pre = ptq.scale_for(size)
        table, f_y = _table(op, f_pre, size_out, lowest)
        scale = None if op.scale is None else op.scale.astype(np.int32)
        params = ptq.quantize_layer_norm(op.gain, f_pre, scale, read[0])
        layer = LayerNormLayer(params, table)
    elif op.kind == CONSTANT:
        f_pre = f_y = ptq.scale_for(size, 8, lowest)
        layer = ConstantLayer(ptq.quantize_values(op.value, f_pre))
    elif op.kind == CONCAT:
        # The coarsest of what is joined holds them all.
        f_pre = f_y = min(given)
        inputs = tuple(c.at_scale(t, f_pre) for t in op.inputs)
        layer = op.move
    elif op.kind == TAKE:
        f_pre = f_y = f_x
        layer = op.move
    else:
        # A pooling leaves the scale as it is.
        f_pre = f_x
        table, f_y = _table(op, f_pre, size_out, lowest)
        if op.kind == MAX_POOL2D:
            layer = MaxPoolLayer(MaxPoolParams(op.kernel, op.stride, op.padding), table)
        else:
            assert op.kind == AVG_POOL2D
            params = quant.avg_pool_params(op.channels, op.kernel, op.stride, op.padding)
            layer, shift = ConvLayer(params, table), params.shift
    if op.kind in (CONCAT, TAKE):
        # A copy is as wide as what it copies.
        bits = c.bits[inputs[0]]
    c.place.append(c.step(layer, inputs, f_y, bits))
    c.choices.append(_Choice(c.place[-1], f_w, shift, f_pre, f_y, bits=bits, weight_bits=weight_bits))


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def _compare(ops, run, converted, sizes, samples, device, lengths=None) -> tuple[TensorReport, ...]:
    """Runs both models on the samples and compares them, tensor by tensor:
    in a padded model, whose ``lengths`` give the texts' lengths, at the
    texts' positions alone.

    The two run side by side a layer at a time, and each layer's values are
    let go once compared and read: a text of 512 tokens has more of them
    than a GPU holds at once."""
    choices, input_scale = converted.choices, converted.scales[0]
    first = converted.steps[0][0]
    ids = isinstance(first, EmbeddingLayer)
    to_int8 = embedder(first) if ids else None
    counts = np.zeros(len(ops))
    saturated, squares, magnitudes = (np.zeros(len(ops)) for _ in range(3))
    for start in range(0, len(samples), run.batch):
        part = samples[start : start + run.batch]
        given = []
        if run.lengths is not None:
            given.append(Tensor(run.lengths(part), device=device).realize())
        x = Tensor(part if run.before is None else run.before(part), device=device)
        x_int = part if ids else ptq.quantize_values(part, input_scale)
        x_int = Tensor(x_int if to_int8 is None else to_int8(x_int), device=device).realize()
        reals = real.each_op(ops, x, *given)
        integers = each_step(converted.steps, x_int, *given)
        found = None if lengths is None else lengths[start : start + run.batch]
        at = 0
        for k, ((_, want), choice, op) in enumerate(zip(reals, choices, ops)):
            while at < choice.tensor:
                q, got = next(integers)
                at += 1
            if op.kind == ARGMAX:
                # The real model's scores against the integer model's ids:
                # how many places the two choose differently.
                picks = _real_argmax(want.numpy())
                counts[k] += picks.size
                squares[k] += np.count_nonzero(picks != got.numpy().reshape(picks.shape))
                continue
            q = q.numpy()
            want = want.numpy().astype(np.float64)
            got = ptq.dequantize(got.numpy(), choice.scale).reshape(want.shape)
            live = _live(op.kind, tuple(want.shape[1:]), found)
            if live is not None:
                q = q.reshape(want.shape)[np.broadcast_to(live, want.shape)]
                got, want = (a[np.broadcast_to(live, a.shape)] for a in (got, want))
            low, high = quant.int_range(choice.bits)
            counts[k] += q.size
            saturated[k] += np.count_nonzero((q < low) | (q > high))
            squares[k] += np.square(got - want).sum()
            magnitudes[k] += np.square(want).sum()
            del q, got, want
    for k, choice in enumerate(choices):
        if choice.rows:
            # Its rows have no one scale to compare at; the normalization
            # that reads it is compared.
            squares[k] = magnitudes[k] = 0.0
    return tuple(
        TensorReport(
            tensor=f"t{choice.tensor}",
            kind=op.kind,
            weight_scale=choice.weight_scale,
            shift=choice.shift,
            pre_scale=choice.pre_scale,
            scale=choice.scale,
            size=size,
            saturated=float(saturated[k] / counts[k]),
            # For an argmax, the share of places where the integer model's
            # choice is not the real model's, out of 1.
            error=float(squares[k] / counts[k] if op.kind == ARGMAX else np.sqrt(squares[k] / counts[k])),
            magnitude=1.0 if op.kind == ARGMAX else float(np.sqrt(magnitudes[k] / counts[k])),
            bits=choice.bits,
            weight_bits=choice.weight_bits,
        )
        for k, (op, choice, (size, _)) in enumerate(zip(ops, choices, sizes))
    )


# --------------------------------------------------------------------------
# Quantizing
# --------------------------------------------------------------------------


def _checked_samples(samples) -> np.ndarray:
    samples = samples.numpy() if isinstance(samples, Tensor) else np.asarray(samples)
    if samples.dtype.kind in "iu":
        # Token ids, for a model of text.
        if samples.ndim != 2 or 0 in samples.shape:
            raise QuantError(f"token ids are a batch of shape (n, tokens), got {samples.shape}")
        if samples.min() < 0 or samples.max() > np.iinfo(np.int32).max:
            raise QuantError("token ids are not negative")
        return samples.astype(np.int32)
    if samples.dtype.kind != "f":
        raise QuantError(f"samples must be real numbers, as the model reads them, got {samples.dtype}")
    if samples.ndim not in (2, 4) or 0 in samples.shape:
        raise QuantError(
            "samples must be a batch, of shape (n, features) or (n, channels, height, width), "
            f"got {samples.shape}"
        )
    samples = samples.astype(np.float32)
    if not np.isfinite(samples).all():
        raise QuantError("samples must be finite")
    return samples


def _checked_percentiles(percentile) -> tuple[float | str, ...]:
    given = percentile if isinstance(percentile, (tuple, list)) else (percentile,)
    try:
        chosen = tuple(p if p == LEAST_ERROR else float(p) for p in given)
    except (TypeError, ValueError):
        chosen = ()
    if (
        not chosen
        or len(set(chosen)) != len(chosen)
        or any(p != LEAST_ERROR and not 0 < p <= 100 for p in chosen)
    ):
        raise QuantError(
            f"percentile must be above 0 and at most 100, or {LEAST_ERROR!r}, or several, got "
            f"{percentile!r}"
        )
    return chosen


def _real_argmax(scores: np.ndarray) -> np.ndarray:
    """What an argmax picks of a batch of real scores of (n, choices, ...):
    at each place the lowest index among the largest, int32 of (n, places)."""
    n, choices = scores.shape[:2]
    flat = scores.reshape(n, choices, -1)
    index = np.arange(choices).reshape(1, choices, 1)
    return np.where(flat == flat.max(axis=1, keepdims=True), index, choices).min(axis=1).astype(np.int32)


#: The share of places at which a model that ends in an argmax and its
#: record may choose differently: two runs of the same sums in floating
#: point may break a near tie two ways.
ARGMAX_TOLERANCE = 1e-3


def _check_argmax_record(scores: np.ndarray, ids: np.ndarray) -> None:
    """The recorded layers of a model that ends in an argmax give scores,
    and the model gave ids: the largest score must be at the id."""
    if not np.isfinite(scores).all():
        raise QuantError("the model gives scores that are not finite on the samples")
    picks = _real_argmax(scores)
    unlike = float(np.mean(picks != ids.reshape(picks.shape)))
    if not unlike <= ARGMAX_TOLERANCE:
        raise QuantError(
            f"the recorded layers do not choose what the model chose: they differ at {unlike:.2%} "
            f"of places, where {ARGMAX_TOLERANCE:.2%} is allowed"
        )


def _check_record(got: np.ndarray, want: np.ndarray) -> None:
    """The recorded layers must give what the model gave."""
    got, want = got.astype(np.float64).reshape(want.shape), want.astype(np.float64)
    if not np.isfinite(want).all():
        raise QuantError("the model gives outputs that are not finite on the samples")
    # Of one sample there is only how its outputs differ from each other.
    varies = np.abs(want - want.mean(axis=0 if len(want) > 1 else None)).max()
    allowed = max(CHECK_TOLERANCE * varies, ROUNDING_TOLERANCE * np.abs(want).max())
    difference = np.abs(got - want).max()
    # Written so that a difference that is not a number fails too.
    if not difference <= allowed:
        raise QuantError(
            "the recorded layers do not give the model's outputs: they differ by up to "
            f"{difference:.3g}, where {allowed:.3g} is allowed"
        )


def quantize(
    model: Callable[[Tensor], Tensor],
    samples: np.ndarray | Tensor,
    *,
    percentile: float | str | Sequence[float | str] = DEFAULT_PERCENTILE,
    score: Callable[[Quantized], float] | None = None,
    input_scale: int | None = None,
    channel_numbers: int = 1,
    max_bits: int = 8,
    wide_reads: int | None = None,
    weight_bits: int = 8,
    batch: int = 100,
    device: str | None = None,
) -> Quantized:
    """Quantizes a trained model written with `tinystark.real`.

    ``samples`` is a batch of real inputs like those the model will see; a
    few hundred is usual. They decide the scales, and no label is needed.

    ``percentile`` says how large a tensor is taken to get: that percentile
    of its magnitudes on the samples. 100 is the largest of all. Below it a
    few outliers are cut to the int8 range and everything else is held more
    finely. Give several, with a ``score`` that takes a `Quantized` and
    returns a number, to keep the one that scores highest; the first, if
    several do. Score on data that is neither in the samples nor what the
    final accuracy is measured on. In the place of a percentile it may be
    ``"least error"``: each tensor is given the scale at which rounding and
    cutting its values on the samples costs the least squared error. That
    suits a network whose few largest values matter, as in a pre-trained
    transformer, where a percentile that is right for one tensor is wrong for
    another.

    ``channel_numbers`` is for a transformer with layer normalization in
    which a few channels of the residual stream are far larger than the rest,
    as in many that are pre-trained. Above 1, each channel of such a stream
    is held divided by a whole number of up to that, the larger the channel
    the larger the number, so that the few do not cost the others their
    precision. Nothing is approximated by it, and the proof costs the same.

    ``max_bits`` above 8 is the other way, of quantization spec v1: the
    residual stream is held in wider integers, of up to that many bits, so
    that its few large values and its many small ones both fit. What is made
    wide is every add's output, what a convolution or dense layer writes into
    an add, and a gated product, where none has an activation, each as wide
    as the layers that read it allow: see `_widths`. A scale may then be
    below 0. The weights stay int8 unless ``weight_bits`` says otherwise, and
    so do every other tensor and the model's input and output. It cannot be
    given with ``channel_numbers``.

    ``weight_bits`` above 8 is of quantization spec v2: the weights of each
    convolution and dense layer are integers of up to that many bits, still
    at one scale for the layer. It suits a model whose weights have a few
    large values and many small ones, which int8 at one scale leaves two or
    three bits. Each layer gets the widest weights its bound has room for,
    and one that int8 already holds exactly keeps int8. A layer that reads a
    wide tensor shares its bound between the two: with ``max_bits`` above 8
    its input may be made narrower for the weights' sake, down to 12 bits.
    See `docs/LANGUAGE_MODEL_ACCURACY.md`.

    ``wide_reads``, with ``max_bits`` above 8, widens what reads a layer
    normalization in a transformer block as well: what a convolution or dense
    layer writes into a rotary, a product or a softmax's values, with its
    activation, up to that many bits, and a softmax's average with its values.
    The prover does not yet take these (`docs/WIDER_ATTENTION.md`).

    ``input_scale`` is the input's number of fractional bits: an int8 ``v``
    stands for ``v * 2**-input_scale``. By default it is the largest that
    holds every sample. Give it where the range of the input is known.

    ``batch`` is how many samples are run at once.
    """
    if TRAINING:
        raise QuantError(
            "tinygrad is in training mode, in which a batch normalization uses the batch's own "
            "statistics; quantize outside of Context(TRAINING=1)"
        )
    samples = _checked_samples(samples)
    ids = samples.dtype == np.int32
    percentiles = _checked_percentiles(percentile)
    if len(percentiles) > 1 and score is None:
        raise QuantError("to choose among several percentiles, give a score")
    if batch < 1:
        raise QuantError("batch must be at least 1")
    if ids:
        if input_scale is not None:
            raise QuantError("token ids have no scale")
        input_scale = 0
    elif input_scale is None:
        input_scale = _input_scale(samples)
    elif not isinstance(input_scale, int) or not 0 <= input_scale <= ptq.MAX_SCALE:
        raise QuantError(f"input_scale must be an integer from 0 to {ptq.MAX_SCALE}")

    if not isinstance(channel_numbers, int) or isinstance(channel_numbers, bool) or channel_numbers < 1:
        raise QuantError(f"channel_numbers must be a positive integer, got {channel_numbers!r}")
    max_bits = quant.check_bits(max_bits, "max_bits")
    weight_bits = quant.check_bits(weight_bits, "weight_bits")
    if max_bits > 8 and channel_numbers > 1:
        raise QuantError(
            "channel_numbers and max_bits are two ways of holding a residual stream; give one"
        )
    lowest = quant.MIN_SCALE if max_bits > 8 else 0
    if wide_reads is not None:
        if max_bits == 8:
            raise QuantError("wide_reads is for a model of wide tensors: give max_bits as well")
        wide_reads = quant.check_bits(wide_reads, "wide_reads")

    batch = min(batch, len(samples))
    ops, output = real.record_real(model, Tensor(samples[:batch], device=device))
    vocab = None
    pad = ops[0].pad if ops[0].kind == EMBEDDING else None
    lengths = None if pad is None else quant.text_lengths(samples, pad)
    lengths_from = lengths_of(pad)
    if pad is not None and channel_numbers > 1:
        raise QuantError("a padded model is held with max_bits, not channel_numbers")
    if pad is not None:
        _check_padded_ops(ops)
    if ids:
        if ops[0].kind != EMBEDDING:
            raise QuantError("a model that reads token ids begins with an embedding")
        vocab = len(ops[0].value)

        def before(x: np.ndarray) -> np.ndarray:
            return real.embed(ops[0].value, x)

    else:
        before = None
    run = Batched(lambda x, *found: real.run_ops(ops, x, *found), batch, before, lengths_from)
    # The layers were noted on the first batch. A model that does something
    # else to other inputs, as one that branches on its data may, is not the
    # record, and the int8 model would silently follow the record. So every
    # sample is compared.
    got, want = [run(samples[:batch], device)[-1][1].numpy()], [output.numpy()]
    for start in range(batch, len(samples), batch):
        part = samples[start : start + batch]
        got.append(run(part, device)[-1][1].numpy())
        want.append(model(Tensor(part, device=device)).numpy())
    # A model that ends in an argmax gives ids, and its record scores.
    check = _check_argmax_record if ops[-1].kind == ARGMAX else _check_record
    check(np.concatenate(got), np.concatenate(want))

    streams = real.streams(ops) if channel_numbers > 1 else []
    if streams:
        channels = _channel_sizes(ops, streams, samples, batch, device, before)
        for tensors, each in zip(streams, channels):
            ops = real.hold_channels(ops, tensors, ptq.channel_scales(each, channel_numbers))
        run = Batched(lambda x: real.run_ops(ops, x), batch, before)
        # It must still be the same model.
        again = _check_argmax_record if ops[-1].kind == ARGMAX else _check_record
        again(run(samples[:batch], device)[-1][1].numpy(), output.numpy())

    widths = _widths(ops, max_bits, wide_reads, weight_bits)
    numbers = [p for p in percentiles if p != LEAST_ERROR]
    if LEAST_ERROR in percentiles and 100.0 not in numbers:
        numbers.append(100.0)
    sizes = _measure(ops, run, samples, numbers, device, lengths)
    if LEAST_ERROR in percentiles:
        sizes[LEAST_ERROR] = _least_error_sizes(
            ops, samples, sizes[100.0], batch, device, before, widths, lowest, lengths_from
        )
    shape = tuple(samples.shape[1:])
    best, best_score, scores = None, None, {}
    for p in percentiles:
        converted = _choose(ops, sizes[p], shape, input_scale, widths, lowest, weight_bits)
        description = export(
            model_from_steps(converted.steps), shape, vocab=vocab, device=device, pad=pad
        )
        scales = dict(zip(description.shapes, converted.scales, strict=True))
        candidate = Quantized(description, scales, Report(len(samples), p, {}, ()))
        if score is not None:
            value = float(score(candidate))
            if math.isnan(value):
                raise QuantError(f"the score of {_method(p)} is not a number")
            scores[p] = value
            if best is not None and value <= best_score:
                continue
            best_score = value
        best = (candidate, converted)
    candidate, converted = best
    p = candidate.report.percentile
    tensors = _compare(ops, run, converted, sizes[p], samples, device, lengths)
    return Quantized(candidate.description, candidate.scales, Report(len(samples), p, scores, tensors))


__all__ = [
    "DEFAULT_PERCENTILE",
    "Quantized",
    "Report",
    "TensorReport",
    "load_quantized",
    "quantize",
]
