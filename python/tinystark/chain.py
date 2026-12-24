"""A model cut into segments, each proved on its own.

A model too large for one proof is proved as a chain of segments. A segment
is a run of consecutive operations that reads one tensor and writes one
tensor, so it is a model as the prover already knows one: it has its own
files, its own commitment and its own proof. The tensor that crosses from one
segment to the next, a boundary, is the public output of one segment's proof
and the public input of the next one's.

A model may be cut after an operation only where exactly one tensor crosses:
where of everything written so far, one tensor alone is read later. That
tensor is then the last operation's output. In a transformer such places are
between the blocks, where the residual stream is all that goes on. A
boundary is a tensor of the model, so its shape is one the prover takes for
an input: one or three dimensions, and at most 2^26 elements.

See ``docs/SEGMENTED_PROVING.md``. This module cuts a description and runs
the chain. ``st.setup`` takes a chain and writes its commitment, a list of
the segments' commitments; ``st.prove_chain`` proves it, and ``st.verify``
verifies the chain's proof.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor

from .evaluate import model_from_steps, steps_of
from .export import ModelDescription, OpDescription
from .quant import QuantError, check_ids, text_length
from .run import run
from .trace import CONSTANT, MOVING_KINDS, SOFTMAX_AVERAGE

#: The most operations a segment may have: the prover's limit for a model,
#: ``MAX_OPS`` in ``prover/src/model.rs``.
MAX_SEGMENT_OPS = 1024


def segment_dir(root: Path, index: int) -> Path:
    """Where segment ``index`` of a chain keeps its files under a model or a
    run directory."""
    return Path(root) / "segments" / f"{index:03d}"


def part_dir(root: Path, index: int, count: int) -> Path:
    """Where segment ``index`` of ``count`` keeps its files. A chain of one
    segment is a model, and keeps them in ``root`` itself."""
    return Path(root) if count == 1 else segment_dir(root, index)


def crossings(description: ModelDescription) -> list[tuple[str, ...]]:
    """For each operation but the last, the tensors that cross a cut after
    it: those written by it or before it, the model's input included, that
    an operation after it reads. In the order they were written."""
    ops = description.ops
    last_read = {}
    for k, op in enumerate(ops):
        for name in op.inputs:
            last_read[name] = k
    order = {name: i for i, name in enumerate(description.shapes)}
    live = {description.input_name}
    result = []
    for k, op in enumerate(ops[:-1]):
        live = {name for name in live if last_read[name] > k}
        if last_read.get(op.output, -1) > k:
            live.add(op.output)
        result.append(tuple(sorted(live, key=order.__getitem__)))
    return result


def cuts(description: ModelDescription) -> list[str]:
    """The tensors at which ``description`` may be cut, in order: the output
    of each operation after which no other tensor crosses.

    Whether a list of them gives a chain also depends on what lies between
    them: every segment needs an operation that computes something, which a
    join, a part or a constant does not.
    """
    ops = description.ops
    return [
        ops[k].output
        for k, crossing in enumerate(crossings(description))
        if crossing == (ops[k].output,)
    ]


@dataclass(frozen=True)
class Chain:
    """A model and the segments it is cut into, in the order they run. Each
    segment's input is the previous segment's output, and the tensors keep
    the names they have in the whole model."""

    description: ModelDescription
    segments: tuple[ModelDescription, ...]

    @property
    def boundaries(self) -> tuple[str, ...]:
        """The tensors between segments: each segment's output but the last."""
        return tuple(segment.output_name for segment in self.segments[:-1])

    @property
    def elements(self) -> tuple[int, ...]:
        """How many tensor elements each segment has: its input and every
        operation's output. A segment's cost follows this number. An argmax
        counts as the sums it compares, one for each output at each position,
        and not as the ids it writes: its table has a row for each sum."""
        return tuple(_elements(segment) for segment in self.segments)

    def write(self, model_dir: Path) -> None:
        """Writes each segment's ``model.json``, ``weights.npz`` and
        ``wiring.npz`` to its directory under ``model_dir``. A chain of one
        segment is written as a model."""
        for index, segment in enumerate(self.segments):
            segment.write(part_dir(model_dir, index, len(self.segments)))


def _sizes(description: ModelDescription) -> dict[str, int]:
    """What each tensor counts for when a model is cut: its elements, but
    for the ids an argmax writes, which count as the sums the argmax
    compares. A vocabulary of 49,152 at 127 positions is 127 ids and six
    million sums, and it is the sums that the prover has a row for."""
    sizes = {name: int(np.prod(shape)) for name, shape in description.shapes.items()}
    if description.choices is not None:
        sizes[description.output_name] *= description.choices
    return sizes


def _elements(description: ModelDescription) -> int:
    return sum(_sizes(description).values())


def _computes(ops: Sequence[OpDescription]) -> bool:
    return any(op.kind not in MOVING_KINDS for op in ops)


def segment(
    description: ModelDescription,
    *,
    cuts: Sequence[str] | None = None,
    max_elements: int | None = None,
) -> Chain:
    """Cuts ``description`` into a chain of segments.

    ``cuts`` names the tensors to cut at, each one that :func:`cuts` lists.
    Or ``max_elements`` chooses them: each segment is made as long as it can
    be while its tensors have at most that many elements in all, counting its
    input. A stretch between two places to cut that is larger by itself
    becomes a segment by itself. Give one or neither; with neither the chain
    has one segment.
    """
    if cuts is not None and max_elements is not None:
        raise ValueError("give the cuts or max_elements, not both")
    if max_elements is not None:
        at = _greedy(description, max_elements)
    else:
        at = _positions(description, list(cuts or ()))
    segments, start = [], 0
    for index, end in enumerate([*at, len(description.ops) - 1]):
        ops = description.ops[start : end + 1]
        if not _computes(ops):
            raise QuantError(
                f"segment {index}, {ops[0].name} to {ops[-1].name}, has only joins, parts and "
                "constants: a segment needs an operation that computes something"
            )
        if len(ops) > MAX_SEGMENT_OPS:
            raise QuantError(
                f"segment {index} has {len(ops)} operations; the prover takes at most "
                f"{MAX_SEGMENT_OPS}. Cut it further"
            )
        input_name = description.input_name if start == 0 else description.ops[start - 1].output
        part = ModelDescription(
            ops=tuple(ops),
            input_shape=description.shapes[input_name],
            vocab=description.vocab if start == 0 else None,
            # A segment may begin at a wide tensor, and end at one.
            input_bits=description.bits[input_name],
            # A segment of a padded model after the first, with a padded
            # softmax, is given the text's length.
            padded=start > 0
            and description.pad is not None
            and any(op.kind == SOFTMAX_AVERAGE for op in ops),
        )
        if part.input_name != input_name:
            raise AssertionError(f"segment {index} reads {part.input_name}, not {input_name}")
        segments.append(part)
        start = end + 1
    return Chain(description=description, segments=tuple(segments))


def _positions(description: ModelDescription, names: list[str]) -> list[int]:
    """The operations after which to cut, from the tensors named."""
    ops = description.ops
    written = {op.output: k for k, op in enumerate(ops)}
    constants = {op.output for op in ops if op.kind == CONSTANT}
    if len(set(names)) != len(names):
        raise QuantError("a tensor is named twice among the cuts")
    every = crossings(description)
    at = []
    for name in names:
        if name not in written:
            raise QuantError(f"{name!r} is not the output of an operation of the model")
        k = written[name]
        if k == len(ops) - 1:
            raise QuantError(f"{name} is the model's output: there is nothing after it to cut from")
        crossing = every[k]
        if crossing != (name,):
            others = [t for t in crossing if t != name]
            why = f"the model cannot be cut at {name}: {', '.join(others)} also crosses"
            held = [t for t in others if t in constants]
            if held:
                why += (
                    f". {', '.join(held)} is a constant read on both sides; a segment cannot "
                    "repeat a constant yet, so cut where it is no longer read"
                )
            raise QuantError(why)
        at.append(k)
    return sorted(at)


def _greedy(description: ModelDescription, max_elements: int) -> list[int]:
    """Cuts as few as the budget allows: each segment runs to the last place
    to cut before its tensors pass ``max_elements`` in all."""
    if max_elements < 1:
        raise ValueError("max_elements must be positive")
    ops = description.ops
    places = set(cuts(description))
    size = _sizes(description)
    at: list[int] = []
    start, total, best = 0, size[description.input_name], None
    k = 0
    while k < len(ops):
        total += size[ops[k].output]
        over = total > max_elements or k - start + 1 > MAX_SEGMENT_OPS
        if over and best is not None:
            at.append(best)
            start, best = best + 1, None
            total = size[ops[start - 1].output]
            k = start
            continue
        if ops[k].output in places and _computes(ops[start : k + 1]) and k < len(ops) - 1:
            best = k
        k += 1
    # The last segment must compute something too; if it does not, it joins
    # the one before.
    while at and not _computes(ops[at[-1] + 1 :]):
        at.pop()
    return at


def run_chain(chain: Chain, x: Tensor | np.ndarray, run_dir: Path) -> Tensor:
    """Runs the chain on ``x``, one segment at a time, and returns the model's
    output.

    Each segment's witness and its ``io.npz``, whose input is the previous
    segment's output, are written to its directory under ``run_dir`` and
    then let go, so that one segment's values are held at a time. The
    segments run as their descriptions say, with the package's int8 layer
    functions. ``run_dir/io.npz`` gets the chain's public input and output,
    the statement a chain proof is verified on.
    """
    if isinstance(x, Tensor):
        h = x
    elif chain.description.vocab is not None:
        # Token ids, checked before they are narrowed, so that none wraps
        # round to another.
        h = Tensor(check_ids(np.asarray(x), chain.description.vocab).astype(np.int32))
    else:
        h = Tensor(np.asarray(x, dtype=np.int8))
    first = h.numpy().reshape(-1)
    pad = chain.description.pad
    length = None if pad is None else text_length(first, pad)
    for index, part in enumerate(chain.segments):
        model = model_from_steps(steps_of(part.ops, part.input_name))
        h, witness = run(model, h, part, length if part.padded else None)
        witness.write(part_dir(run_dir, index, len(chain.segments)), part)
        del witness
    np.savez(
        Path(run_dir) / "io.npz",
        **{chain.description.input_name: first, chain.description.output_name: h.numpy().reshape(-1)},
    )
    return h
