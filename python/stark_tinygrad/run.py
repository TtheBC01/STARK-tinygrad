"""Running a model for a proof: the forward pass with every intermediate
kept, and the hints the prover needs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor

from .export import HINT_PARTS, LayerValues, ModelDescription, layer_values
from .quant import QuantError
from .trace import record


@dataclass
class Witness:
    """What one inference supplies: the model's input and every layer's
    values. The accumulators, quotients, saturated values and outputs are
    tinygrad's own execution; the remaining hints are derived from them."""

    x: np.ndarray
    layers: list[LayerValues]

    @property
    def output(self) -> np.ndarray:
        return self.layers[-1].y

    def write(self, run_dir: Path, description: ModelDescription) -> None:
        """Writes ``witness.npz``, and ``io.npz`` with the public input and
        output taken from the witness."""
        if len(self.layers) != len(description.ops):
            raise QuantError("the witness and the description have different layer counts")
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        arrays = {description.input_name: self.x}
        for op, layer in zip(description.ops, self.layers):
            arrays[op.output] = layer.y
            arrays[f"{op.name}.pre"] = layer.pre
            for part in HINT_PARTS:
                arrays[f"{op.name}.{part}"] = getattr(layer, part)
        for key, array in arrays.items():
            expected = np.int64 if key.rsplit(".", 1)[-1] in HINT_PARTS else np.int8
            if array.dtype != expected:
                raise QuantError(f"witness array {key} must be {np.dtype(expected).name}")
        np.savez(run_dir / "witness.npz", **arrays)
        np.savez(
            run_dir / "io.npz",
            **{description.input_name: self.x, description.output_name: self.output},
        )


def _same_layer(recorded, op) -> bool:
    """Whether a recorded layer has the parameters and table of a described one."""
    a, b = recorded.params, op.layer.linear
    if a is not b and not (
        a.shift == b.shift
        and np.array_equal(a.weight, b.weight)
        and np.array_equal(a.bias, b.bias)
    ):
        return False
    ta, tb = recorded.table, op.layer.table
    if ta is None or tb is None:
        return ta is None and tb is None
    return np.array_equal(ta, tb)


def run(
    model: Callable[[Tensor], Tensor], x: Tensor, description: ModelDescription
) -> tuple[Tensor, Witness]:
    """Runs ``model`` on ``x`` with tinygrad, on whatever backend ``x`` lives
    on, and returns its output and the witness for a proof.

    The run must apply the layers the description was exported from.
    """
    recorded = record(model, x)
    if len(recorded.ops) != len(description.ops):
        raise QuantError("the model applied a different number of layers than its description has")
    layers = []
    for got, op in zip(recorded.ops, description.ops):
        if not _same_layer(got, op):
            raise QuantError(f"layer {op.name} ran with parameters other than the exported ones")
        values = layer_values(
            op,
            got.input.numpy(),
            got.acc.numpy().astype(np.int64),
            got.q.numpy().astype(np.int64),
        )
        # The saturated value and the output are tinygrad's, not derived.
        values.pre = got.pre.numpy()
        values.y = got.output.numpy()
        layers.append(values)
    return recorded.output, Witness(x=x.numpy(), layers=layers)
