"""The model description: what the prover is told about a model.

:func:`export` records one call of the model and turns the record into a
:class:`ModelDescription`: the operations, their parameters, and for each
multiply the index of the weight and of the input element it reads.

The wiring is not written down by hand and not read out of tinygrad. Each
layer has an unfold, a function made only of movement operations, that lays
its input out the way its multiplies read it. The values go through it at
run time; here a tensor of element indices goes through the same function.

Export then checks itself: it evaluates the description in numpy, using only
the exported arrays, on a probe input, and requires every accumulator to
equal what tinygrad computed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes

from . import quant
from .quant import DenseLayer, LinearParams, QuantError
from .trace import record

SCHEMA_VERSION = 1
ARITHMETIZER = "stark-tinygrad-air/m5"
FIELD = "m31"

WIRING_PARTS = ("weight_index", "input_index", "reset")


@dataclass(frozen=True)
class OpDescription:
    """One dense layer, with the tensors it reads and writes."""

    name: str
    input: str
    output: str
    layer: DenseLayer
    #: Per multiply row: ``weight_index`` and ``input_index`` (int64) and
    #: ``reset`` (uint8), 1 on the first row of each output element.
    wiring: dict[str, np.ndarray]

    @property
    def table(self) -> np.ndarray:
        """The activation table. A layer with no activation has the identity
        table, so that the prover knows one kind of layer."""
        return quant.identity_table() if self.layer.table is None else self.layer.table


@dataclass(frozen=True)
class ModelDescription:
    """A chain of dense layers."""

    ops: tuple[OpDescription, ...]

    @property
    def input_name(self) -> str:
        return self.ops[0].input

    @property
    def output_name(self) -> str:
        return self.ops[-1].output

    @property
    def n_in(self) -> int:
        return self.ops[0].layer.linear.n_in

    @property
    def n_out(self) -> int:
        return self.ops[-1].layer.linear.n_out

    def write(self, model_dir: Path) -> None:
        """Writes ``model.json``, ``weights.npz`` and ``wiring.npz``."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        tensors = [{"name": self.input_name, "shape": [self.n_in], "scale": 0}]
        tensors += [
            {"name": op.output, "shape": [op.layer.linear.n_out], "scale": 0} for op in self.ops
        ]
        description = {
            "schema_version": SCHEMA_VERSION,
            "arithmetizer": ARITHMETIZER,
            "field": FIELD,
            "quantization": quant.SPEC_ID,
            "tensors": tensors,
            "operations": [
                {
                    "name": op.name,
                    "type": "linear",
                    "input": op.input,
                    "output": op.output,
                    "shift": int(op.layer.linear.shift),
                    "table": [int(v) for v in op.table],
                }
                for op in self.ops
            ],
        }
        (model_dir / "model.json").write_text(json.dumps(description, indent=2) + "\n")
        weights, wiring = {}, {}
        for op in self.ops:
            weights[f"{op.name}.weight"] = op.layer.linear.weight
            weights[f"{op.name}.bias"] = op.layer.linear.bias
            for part in WIRING_PARTS:
                wiring[f"{op.name}.{part}"] = op.wiring[part]
        np.savez(model_dir / "weights.npz", **weights)
        np.savez(model_dir / "wiring.npz", **wiring)

    @classmethod
    def read(cls, model_dir: Path) -> ModelDescription:
        """Reads back what :meth:`write` wrote."""
        model_dir = Path(model_dir)
        description = json.loads((model_dir / "model.json").read_text())
        with np.load(model_dir / "weights.npz") as weights, np.load(
            model_dir / "wiring.npz"
        ) as wiring:
            ops = tuple(
                OpDescription(
                    name=op["name"],
                    input=op["input"],
                    output=op["output"],
                    layer=DenseLayer(
                        linear=LinearParams(
                            weight=weights[f"{op['name']}.weight"],
                            bias=weights[f"{op['name']}.bias"],
                            shift=op["shift"],
                        ),
                        table=np.array(op["table"], dtype=np.int8),
                    ),
                    wiring={part: wiring[f"{op['name']}.{part}"] for part in WIRING_PARTS},
                )
                for op in description["operations"]
            )
        return cls(ops=ops)


def dense_wiring(n_in: int, n_out: int, device: str | None = None) -> dict[str, np.ndarray]:
    """The wiring of a dense layer, derived by pushing element indices through
    the layer's own unfold.

    Rows run output by output. Row ``j * n_in + i`` multiplies weight
    ``(j, i)`` by whatever input element the unfold put at ``(j, i)``.
    """
    indices = Tensor(np.arange(n_in, dtype=np.int32), device=device)
    grid = quant.dense_unfold(indices, n_out)
    if grid.shape != (n_out, n_in):
        raise QuantError(f"the unfold gave shape {grid.shape}, expected {(n_out, n_in)}")
    reset = np.zeros((n_out, n_in), dtype=np.uint8)
    reset[:, 0] = 1
    return {
        "weight_index": np.arange(n_out * n_in, dtype=np.int64),
        "input_index": grid.numpy().astype(np.int64).reshape(-1),
        "reset": reset.reshape(-1),
    }


@dataclass
class LayerValues:
    """Every value of one layer, in numpy. ``x``, ``pre`` and ``y`` are int8;
    the rest are int64 with one entry per output element."""

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray
    b_lo: np.ndarray
    b_hi: np.ndarray
    d: np.ndarray


TENSOR_PARTS = ("x", "pre", "y")
HINT_PARTS = ("acc", "q", "r", "b_lo", "b_hi", "d")


def layer_values(op: OpDescription, x: np.ndarray, acc: np.ndarray, q: np.ndarray) -> LayerValues:
    """Fills in everything that follows from a layer's accumulator and
    quotient: the remainder, the saturate hints, and the output."""
    shift = op.layer.linear.shift
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    pre, b_lo, b_hi, d = quant.saturate_hints_ref(q)
    y = quant.activation_ref(pre, op.table)
    return LayerValues(x=x, pre=pre, y=y, acc=acc, q=q, r=r, b_lo=b_lo, b_hi=b_hi, d=d)


def evaluate_ref(description: ModelDescription, x: np.ndarray) -> list[LayerValues]:
    """Evaluates a description in numpy, from its exported arrays alone.

    The accumulators are gathered row by row through the wiring: nothing here
    knows that the layers are dense. This is the independent re-evaluation
    that an exported model is checked against.
    """
    if x.dtype != np.int8 or x.shape != (description.n_in,):
        raise QuantError(f"x must be an int8 array of shape ({description.n_in},)")
    values = []
    for op in description.ops:
        linear = op.layer.linear
        weight = linear.weight.astype(np.int64).reshape(-1)
        products = weight[op.wiring["weight_index"]] * x.astype(np.int64)[op.wiring["input_index"]]
        group = np.cumsum(op.wiring["reset"].astype(np.int64)) - 1
        acc = linear.bias.astype(np.int64).copy()
        np.add.at(acc, group, products)
        layer = layer_values(op, x, acc, quant.rescale_ref(acc, linear.shift))
        values.append(layer)
        x = layer.y
    return values


def _probe_input(n_in: int) -> np.ndarray:
    """A fixed input that exercises the extremes."""
    rng = np.random.default_rng(0x5EED)
    x = rng.integers(-128, 128, size=n_in, dtype=np.int64)
    x[rng.random(n_in) < 0.1] = -128
    x[rng.random(n_in) < 0.1] = 127
    return x.astype(np.int8)


def export(
    model: Callable[[Tensor], Tensor], input_shape: tuple[int, ...] | int, *, device: str | None = None
) -> ModelDescription:
    """Records ``model`` and returns its description.

    The model is called once on a probe input. The description is then
    evaluated in numpy from its own arrays, and every accumulator must equal
    what tinygrad computed; a description that disagrees is never returned.
    """
    shape = (input_shape,) if isinstance(input_shape, int) else tuple(input_shape)
    if len(shape) != 1 or shape[0] < 1:
        raise QuantError("version 0 exports models with a 1-D input")
    probe = _probe_input(shape[0])
    recorded = record(model, Tensor(probe, device=device))

    ops = []
    for k, op in enumerate(recorded.ops):
        params = op.params
        if op.input.shape != (params.n_in,):
            raise QuantError(f"layer {k} reads a tensor of shape {op.input.shape}")
        ops.append(
            OpDescription(
                name=f"op{k}",
                input=f"t{k}",
                output=f"t{k + 1}",
                layer=DenseLayer(linear=params, table=op.table),
                wiring=dense_wiring(params.n_in, params.n_out, device),
            )
        )
    description = ModelDescription(ops=tuple(ops))

    for k, (got, want) in enumerate(zip(recorded.ops, evaluate_ref(description, probe))):
        checks = (
            ("accumulator", got.acc.numpy().astype(np.int64), want.acc),
            ("quotient", got.q.numpy().astype(np.int64), want.q),
            ("saturated value", got.pre.numpy(), want.pre),
            ("output", got.output.numpy(), want.y),
        )
        for what, tinygrad_value, exported_value in checks:
            if not np.array_equal(tinygrad_value, exported_value):
                raise QuantError(
                    f"export self-check failed: layer {k}'s {what} from the exported wiring "
                    "differs from what tinygrad computed"
                )
    if recorded.output.dtype != dtypes.int8:
        raise QuantError("the model's output must be int8")
    return description
