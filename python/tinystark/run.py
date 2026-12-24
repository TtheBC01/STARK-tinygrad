"""Running a model for a proof: the forward pass with every intermediate
kept, and the hints the prover needs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from tinygrad import Tensor

from . import quant
from .export import (
    ALL_HINT_PARTS,
    AddValues,
    ArgmaxValues,
    DotValues,
    LayerValues,
    ModelDescription,
    MovedValues,
    NormValues,
    PoolValues,
    ScaledAddValues,
    SoftmaxValues,
    add_values,
    dot_values,
    hint_parts,
    layer_values,
    norm_values,
    pool_values,
    scaled_add_values,
    softmax_values,
)
from .quant import QuantError
from .trace import (
    ADD,
    CHANNEL_DOT,
    CONCAT,
    CONV2D,
    LAYER_NORM,
    MAX_POOL2D,
    MOVING_KINDS,
    PRODUCT,
    ROTARY,
    SOFTMAX_AVERAGE,
    TAKE,
    ARGMAX,
    record,
)


@dataclass
class Witness:
    """What one inference supplies: the model's input and every operation's
    values. The accumulators, quotients, saturated values and outputs are
    tinygrad's own execution; the remaining hints are derived from them."""

    x: np.ndarray
    layers: list[
        LayerValues
        | AddValues
        | ScaledAddValues
        | PoolValues
        | DotValues
        | SoftmaxValues
        | NormValues
        | ArgmaxValues
        | MovedValues
    ]
    #: The text's length, for a part of a padded model that does not read the
    #: ids, whose statement gives it. None for another.
    length: int | None = None

    @property
    def output(self) -> np.ndarray:
        return self.layers[-1].y

    def write(self, run_dir: Path, description: ModelDescription) -> None:
        """Writes ``witness.npz``, and ``io.npz`` with the public input and
        output taken from the witness. Every array is one dimension: a
        tensor's elements in row-major order."""
        if len(self.layers) != len(description.ops):
            raise QuantError("the witness and the description have different layer counts")
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        x = self.x.reshape(-1)
        arrays = {description.input_name: x}
        # A tensor's elements are int8, or int16 where it is wide; so is the
        # saturated value of the operation that writes it.
        held = {name: quant.numpy_dtype(bits) for name, bits in description.bits.items()}
        for op, layer in zip(description.ops, self.layers):
            arrays[op.output] = layer.y
            if op.kind == ARGMAX:
                # Ids, as the ids a model reads: int32, and nothing before them
                # that is saturated.
                held[op.output] = np.int32
            elif op.kind not in MOVING_KINDS:
                arrays[f"{op.name}.pre"] = layer.pre
                held[f"{op.name}.pre"] = held[op.output]
            for part in hint_parts(op):
                arrays[f"{op.name}.{part}"] = getattr(layer, part)
        for key, array in arrays.items():
            expected = np.int64 if key.rsplit(".", 1)[-1] in ALL_HINT_PARTS else held[key]
            if key == description.input_name and description.vocab is not None:
                # Token ids.
                expected = np.int32
            if array.dtype != expected:
                raise QuantError(f"witness array {key} must be {np.dtype(expected).name}")
            if array.ndim != 1:
                raise QuantError(f"witness array {key} must have one dimension")
        np.savez(run_dir / "witness.npz", **arrays)
        public = {description.input_name: x, description.output_name: self.output}
        if description.padded != (self.length is not None):
            raise QuantError("a part of a padded model's run, and it alone, has the text's length")
        if description.padded:
            public["length"] = np.array([self.length], dtype=np.int32)
        np.savez(run_dir / "io.npz", **public)


def _same_params(a, b, kind: str) -> bool:
    if a is b:
        return True
    if kind in (CHANNEL_DOT, SOFTMAX_AVERAGE, LAYER_NORM, PRODUCT, ROTARY, ARGMAX, *MOVING_KINDS):
        return a == b
    if kind == MAX_POOL2D:
        return (a.kernel, a.stride, a.padding) == (b.kernel, b.stride, b.padding)
    same = a.shift == b.shift and np.array_equal(a.weight, b.weight) and np.array_equal(a.bias, b.bias)
    same = same and (a.input_bits, a.bits) == (b.input_bits, b.bits)
    if kind == CONV2D:
        same = same and (a.stride, a.padding, a.groups) == (b.stride, b.padding, b.groups)
    return same


def _same_layer(recorded, op, tensor_index: dict[str, int], shape: tuple[int, ...]) -> bool:
    """Whether a recorded layer is the described one: the same kind, reading
    the same tensors, with the same parameters and table, and writing a tensor
    of the described ``shape``."""
    if recorded.kind != op.kind:
        return False
    if recorded.inputs != tuple(tensor_index[name] for name in op.inputs):
        return False
    if tuple(recorded.output.shape) != shape:
        return False
    if op.kind == ADD:
        if recorded.params != op.layer.params:
            return False
    elif op.kind in (CONCAT, TAKE):
        # The shape of the positions may be left out of one and not the other,
        # as it is where a description was read back. The output's is compared.
        if replace(recorded.params, shape=None) != replace(op.params, shape=None):
            return False
    elif not _same_params(recorded.params, op.params, op.kind):
        return False
    if op.kind in MOVING_KINDS or op.kind == ARGMAX:
        return True
    # No activation is the identity table: the files know only that.
    table = quant.identity_table() if recorded.table is None else recorded.table
    return np.array_equal(table, op.table)


def run(
    model: Callable[[Tensor], Tensor],
    x: Tensor,
    description: ModelDescription,
    length: int | None = None,
) -> tuple[Tensor, Witness]:
    """Runs ``model`` on ``x`` with tinygrad, on whatever backend ``x`` lives
    on, and returns its output and the witness for a proof.

    The run must apply the layers the description was exported from. A part
    of a padded model that does not read the ids, a segment of a chain, is
    given the text's ``length``.
    """
    if description.padded != (length is not None):
        raise QuantError("a part of a padded model, and it alone, is given the text's length")
    if tuple(x.shape) != description.input_shape:
        raise QuantError(
            f"the model was exported for an input of shape {description.input_shape}, "
            f"not {tuple(x.shape)}"
        )
    recorded = record(model, x, description.input_bits, length)
    if len(recorded.ops) != len(description.ops):
        raise QuantError("the model applied a different number of layers than its description has")
    tensor_index = {name: i for i, name in enumerate(description.shapes)}
    layers = []
    for got, op in zip(recorded.ops, description.ops):
        if not _same_layer(got, op, tensor_index, description.shapes[op.output]):
            raise QuantError(f"layer {op.name} ran differently from the exported one")
        if op.kind in MOVING_KINDS:
            layers.append(MovedValues(got.output.numpy().reshape(-1)))
            continue
        q = got.q.numpy().astype(np.int64)
        inputs = [t.numpy() for t in got.input_tensors]
        if op.kind == ADD and op.layer.params.scaled:
            acc = got.acc.numpy().astype(np.int64)
            values = scaled_add_values(op, inputs[0], inputs[1], acc, q)
        elif op.kind == ADD:
            values = add_values(op, inputs[0], inputs[1], q)
        elif op.kind in (CHANNEL_DOT, PRODUCT):
            acc = got.acc.numpy().astype(np.int64)
            values = dot_values(op, inputs[0], inputs[1], acc, q)
        elif op.kind == SOFTMAX_AVERAGE:
            # The largest scores, the weights and the remainders are found
            # here, from tinygrad's scores and values. The sums and the
            # averages they lead to must be tinygrad's.
            values = softmax_values(
                op, *inputs, hints_of=quant.softmax_hints, length=recorded.length
            )
            acc = got.acc.numpy().astype(np.int64).reshape(-1)
            if not np.array_equal(values.acc, acc) or not np.array_equal(values.q, q.reshape(-1)):
                raise QuantError(f"layer {op.name}: tinygrad's averages are not the spec's")
        elif op.kind == LAYER_NORM:
            # The sums and roots are found here. The quotients they lead to
            # must be tinygrad's.
            values = norm_values(op, inputs[0])
            if not np.array_equal(values.q, q.reshape(-1)):
                raise QuantError(f"layer {op.name}: tinygrad's quotients are not the spec's")
        elif op.kind == ARGMAX:
            # The accumulators and the ids are tinygrad's. The reference
            # must find the same ids in those accumulators.
            acc = got.acc.numpy().astype(np.int64)
            if not np.array_equal(quant.argmax_of_ref(acc), q.reshape(-1)):
                raise QuantError(f"layer {op.name}: tinygrad's choices are not the spec's")
            ids = got.output.numpy().reshape(-1)
            values = ArgmaxValues(
                x=inputs[0].reshape(-1), pre=ids, y=ids, q=q.reshape(-1), acc=acc.reshape(-1)
            )
        elif op.kind == MAX_POOL2D:
            # Which element holds each maximum is found here, through the
            # exported wiring. The maximum itself is tinygrad's.
            values = pool_values(op, inputs[0], description.shapes[op.input])
            if not np.array_equal(values.q, q.reshape(-1)):
                raise QuantError(f"layer {op.name}: tinygrad's maxima are not the wiring's")
        else:
            values = layer_values(op, inputs[0], got.acc.numpy().astype(np.int64), q)
        # The saturated value and the output are tinygrad's, not derived.
        values.pre = got.pre.numpy().reshape(-1)
        values.y = got.output.numpy().reshape(-1)
        layers.append(values)
    return recorded.result, Witness(x=x.numpy(), layers=layers, length=length)
