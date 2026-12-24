"""The model description: what the prover is told about a model.

:func:`export` records one call of the model and turns the record into a
:class:`ModelDescription`: the operations, the tensors they read and write,
their parameters, and for each multiply the input element it reads.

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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes

from . import quant
from .quant import (
    POSITIONS,
    AddLayer,
    ConcatLayer,
    ConstantLayer,
    ConvLayer,
    ConvParams,
    DenseLayer,
    DotLayer,
    DotParams,
    EmbeddingLayer,
    LayerNormLayer,
    LayerNormParams,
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
    TakeLayer,
    ArgmaxLayer,
    ArgmaxParams,
)
from .trace import (
    ADD,
    CHANNEL_DOT,
    CONCAT,
    CONSTANT,
    CONV2D,
    EMBEDDING,
    LAYER_NORM,
    LINEAR,
    MAX_POOL2D,
    MOVING_KINDS,
    PRODUCT,
    ROTARY,
    SOFTMAX_AVERAGE,
    TAKE,
    ARGMAX,
    record,
)

SCHEMA_VERSION = 1
ARITHMETIZER = "tinystark-air/m27"
FIELD = "m31"

#: The wiring arrays of each kind of operation, as keys of ``wiring.npz``.
WIRING_PARTS = ("weight_index", "input_index", "reset")
CONV_WIRING_PARTS = ("unfold_index",)
WIRING_PARTS_BY_KIND = {
    LINEAR: WIRING_PARTS,
    CONV2D: CONV_WIRING_PARTS,
    ADD: (),
    MAX_POOL2D: CONV_WIRING_PARTS,
    CHANNEL_DOT: (),
    SOFTMAX_AVERAGE: (),
    LAYER_NORM: (),
    CONCAT: (),
    TAKE: (),
    CONSTANT: (),
    PRODUCT: (),
    ROTARY: (),
    EMBEDDING: (),
    ARGMAX: (),
}

Layer = (
    DenseLayer
    | ConvLayer
    | AddLayer
    | MaxPoolLayer
    | DotLayer
    | SoftmaxLayer
    | LayerNormLayer
    | ConcatLayer
    | TakeLayer
    | ConstantLayer
    | ProductLayer
    | RotaryLayer
    | EmbeddingLayer
    | ArgmaxLayer
)
KIND_OF_LAYER = {
    DenseLayer: LINEAR,
    ConvLayer: CONV2D,
    AddLayer: ADD,
    MaxPoolLayer: MAX_POOL2D,
    DotLayer: CHANNEL_DOT,
    SoftmaxLayer: SOFTMAX_AVERAGE,
    LayerNormLayer: LAYER_NORM,
    ConcatLayer: CONCAT,
    TakeLayer: TAKE,
    ConstantLayer: CONSTANT,
    ProductLayer: PRODUCT,
    RotaryLayer: ROTARY,
    EmbeddingLayer: EMBEDDING,
    ArgmaxLayer: ARGMAX,
}
#: The kinds whose weights may be wider than int8.
WEIGHTED_KINDS = (LINEAR, CONV2D, ARGMAX)
#: The kinds of operation that read two tensors.
TWO_INPUT_KINDS = (ADD, CHANNEL_DOT, SOFTMAX_AVERAGE, PRODUCT)


@dataclass(frozen=True)
class OpDescription:
    """One operation, with the tensors it reads and writes.

    ``layer`` says what kind it is: a :class:`DenseLayer`, a
    :class:`ConvLayer`, an :class:`AddLayer`, a :class:`MaxPoolLayer`, a
    :class:`DotLayer`, a :class:`SoftmaxLayer`, a :class:`LayerNormLayer`, a
    :class:`ConcatLayer`, a :class:`TakeLayer` or a :class:`ConstantLayer`.
    An add, a channel dot and a softmax read two tensors, a join two or more,
    and a constant none; the others read one.
    """

    name: str
    output: str
    layer: Layer
    #: Dense: per multiply row, ``weight_index`` and ``input_index`` (int64)
    #: and ``reset`` (uint8), 1 on the first row of each output element.
    #: Convolution: ``unfold_index`` (int64), for each element of each input
    #: channel's window and each output position the input element read, or
    #: -1 for padding. It does not depend on the convolution's groups.
    #: An add has no wiring: element ``i`` reads element ``i`` of each input.
    #: A channel dot, a softmax, a layer normalization, a join and a part have
    #: none either: their shapes say what they read.
    #: Max pooling: ``unfold_index`` (int64), as a convolution's, for a
    #: kernel that reads each channel on its own.
    wiring: dict[str, np.ndarray] = field(default_factory=dict)
    #: The tensor read, for an operation that reads one.
    input: str = ""
    #: The tensors read. Left empty, it is ``(input,)``.
    inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        inputs = tuple(self.inputs) or ((self.input,) if self.input else ())
        count = {CONSTANT: 0, CONCAT: max(len(inputs), 2)}.get(
            self.kind, 2 if self.kind in TWO_INPUT_KINDS else 1
        )
        if len(inputs) != count:
            raise QuantError(f"operation {self.name!r} reads the wrong number of tensors")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "input", inputs[0] if inputs else "")

    @property
    def kind(self) -> str:
        return KIND_OF_LAYER[type(self.layer)]

    @property
    def params(
        self,
    ) -> (
        LinearParams
        | ConvParams
        | MaxPoolParams
        | DotParams
        | SoftmaxParams
        | LayerNormParams
        | ProductParams
        | RotaryParams
        | ConcatLayer
        | TakeLayer
        | ConstantLayer
        | EmbeddingLayer
        | ArgmaxParams
        | None
    ):
        """The parameters of the layer; None for an add. A layer that computes
        nothing is its own."""
        if self.kind in MOVING_KINDS:
            return self.layer
        return {
            LINEAR: lambda: self.layer.linear,
            CONV2D: lambda: self.layer.conv,
            MAX_POOL2D: lambda: self.layer.pool,
            CHANNEL_DOT: lambda: self.layer.dot,
            SOFTMAX_AVERAGE: lambda: self.layer.softmax,
            LAYER_NORM: lambda: self.layer.norm,
            PRODUCT: lambda: self.layer.product,
            ROTARY: lambda: self.layer.rotary,
            ARGMAX: lambda: self.layer.argmax,
        }.get(self.kind, lambda: None)()

    @property
    def table(self) -> np.ndarray:
        """The activation table. An operation with no activation has the
        identity table, so that the prover knows one kind of each. One that
        computes nothing has none, and this is not used."""
        return quant.identity_table() if self.layer.table is None else self.layer.table

    def output_bits(self, input_bits: list[int]) -> int:
        """The width of the output, given the widths of the inputs. Raises if
        the operation does not read tensors of those widths: a dense layer, a
        convolution, an add, a layer normalization, a product and a rotary read
        the widths their parameters were bounded for, a softmax int8 scores
        and values of its width, a join tensors of one width, and every other
        operation int8."""
        if self.kind == EMBEDDING:
            return 8
        declared = {
            LINEAR: lambda: [self.layer.linear.input_bits],
            CONV2D: lambda: [self.layer.conv.input_bits],
            ADD: lambda: list(self.layer.input_bits),
            LAYER_NORM: lambda: [self.layer.norm.input_bits],
            PRODUCT: lambda: list(self.layer.product.input_bits),
            ROTARY: lambda: [self.layer.rotary.input_bits],
            SOFTMAX_AVERAGE: lambda: [8, self.layer.softmax.bits],
            # What it writes is ids, which have no width, and keep 8 as the
            # ids a model reads do.
            ARGMAX: lambda: [self.layer.argmax.input_bits],
        }.get(self.kind)
        if self.kind in (CONCAT, TAKE):
            if len(set(input_bits)) != 1:
                raise QuantError(f"{self.name}: a join reads tensors of one width")
            return input_bits[0]
        want = declared() if declared is not None else [8] * len(input_bits)
        if list(input_bits) != want:
            raise QuantError(
                f"{self.name}: it reads tensors of {want} bits, and is given ones of "
                f"{list(input_bits)}"
            )
        if self.kind == ADD:
            return self.layer.bits
        params = self.params
        return getattr(params, "bits", 8) if params is not None else 8

    def output_shape(self, input_shapes: list[tuple[int, ...]]) -> tuple[int, ...]:
        """The shape of the output, given the shapes of the inputs. Raises if
        the operation cannot read tensors of those shapes."""
        if self.kind == LINEAR:
            n_in = self.layer.linear.n_in
            if int(np.prod(input_shapes[0])) != n_in:
                raise QuantError(
                    f"{self.name}: a linear layer with {n_in} inputs cannot read a tensor of "
                    f"shape {input_shapes[0]}"
                )
            return (self.layer.linear.n_out,)
        if self.kind == CONV2D:
            return self.layer.conv.output_shape(input_shapes[0])
        if self.kind == MAX_POOL2D:
            return self.layer.pool.output_shape(input_shapes[0])
        if self.kind == CHANNEL_DOT:
            return self.layer.dot.output_shape(*input_shapes)
        if self.kind == SOFTMAX_AVERAGE:
            return self.layer.softmax.output_shape(*input_shapes)
        if self.kind == LAYER_NORM:
            return self.layer.norm.output_shape(input_shapes[0])
        if self.kind == CONCAT:
            return self.layer.output_shape(input_shapes)
        if self.kind == TAKE:
            return self.layer.output_shape(input_shapes[0])
        if self.kind == CONSTANT:
            return self.layer.value.shape
        if self.kind == PRODUCT:
            return self.layer.product.output_shape(*input_shapes)
        if self.kind == ROTARY:
            return self.layer.rotary.output_shape(input_shapes[0])
        if self.kind == EMBEDDING:
            return self.layer.output_shape(input_shapes[0])
        if self.kind == ARGMAX:
            return self.layer.argmax.output_shape(input_shapes[0])
        if input_shapes[0] != input_shapes[1]:
            raise QuantError(f"{self.name}: an add needs two tensors of the same shape")
        return input_shapes[0]


@dataclass(frozen=True)
class ModelDescription:
    """A model: operations in the order they run. Each reads the model's
    input or the output of an earlier operation, and the last one's output is
    the model's."""

    ops: tuple[OpDescription, ...]
    #: The shape of the model's input. Left out, it is the input count of the
    #: first operation that reads it, which must be a dense layer.
    input_shape: tuple[int, ...] | None = None
    #: For a model whose input is token ids, the vocabulary's size: the ids
    #: are from 0 to one less. None for an int8 input.
    vocab: int | None = None
    #: The width of the model's input: 8 for int8, more for a wide tensor,
    #: as a segment of a chain may read. Token ids have none, and keep 8.
    input_bits: int = 8
    #: Whether it is a part of a padded model that does not read the ids: a
    #: segment of a chain after the first, with a padded softmax. Its
    #: statement gives the text's length, which its runs are given.
    padded: bool = False
    #: The shape of every tensor, by name, in the order they are produced.
    shapes: dict[str, tuple[int, ...]] = field(init=False, compare=False)
    #: The width of every tensor, by name.
    bits: dict[str, int] = field(init=False, compare=False)
    #: The name of the model's input: the first tensor read that no operation
    #: before its reader has written.
    input_name: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not self.ops:
            raise QuantError("a model has at least one operation")
        first, written = None, set()
        for op in self.ops:
            unknown = [name for name in op.inputs if name not in written]
            if unknown:
                first = op
                object.__setattr__(self, "input_name", unknown[0])
                break
            written.add(op.output)
        if first is None:
            raise QuantError("a model must read its input")
        if all(op.kind in MOVING_KINDS for op in self.ops):
            raise QuantError("a model needs a layer that computes something")
        shape = self.input_shape
        if shape is None:
            if first.kind != LINEAR:
                raise QuantError("input_shape is needed unless the first operation is linear")
            shape = (first.layer.linear.n_in,)
        shape = tuple(int(n) for n in shape)
        object.__setattr__(self, "input_shape", shape)
        shapes = {self.input_name: shape}
        for op in self.ops:
            for name in op.inputs:
                if name not in shapes:
                    raise QuantError(f"{op.name} reads {name!r}, which nothing before it produces")
            if op.output in shapes:
                raise QuantError(f"tensor {op.output!r} is produced twice")
            shapes[op.output] = op.output_shape([shapes[name] for name in op.inputs])
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "input_bits", quant.check_bits(self.input_bits, "the input's width"))
        if self.vocab is not None and self.input_bits != 8:
            raise QuantError("token ids have no width to give")
        bits = {self.input_name: self.input_bits}
        for op in self.ops:
            bits[op.output] = op.output_bits([bits[name] for name in op.inputs])
        # A segment of a chain may end at a wide tensor; a whole model's
        # output is int8, which `export` checks.
        object.__setattr__(self, "bits", bits)
        readers = [op for op in self.ops if self.input_name in op.inputs]
        if self.vocab is not None:
            if not isinstance(self.vocab, (int, np.integer)) or self.vocab < 1:
                raise QuantError(f"a vocabulary's size is a positive integer, not {self.vocab!r}")
            object.__setattr__(self, "vocab", int(self.vocab))
            if len(shape) != 1:
                raise QuantError("token ids have one dimension")
            if readers != [self.ops[0]] or self.ops[0].kind != EMBEDDING:
                raise QuantError("token ids are read by the model's first layer, an embedding, alone")
            if self.ops[0].layer.vocab != self.vocab:
                raise QuantError(
                    f"the embedding has {self.ops[0].layer.vocab} rows, and the vocabulary "
                    f"{self.vocab} tokens"
                )
        elif any(op.kind == EMBEDDING for op in self.ops):
            raise QuantError("an embedding reads token ids, and this model's input is not ids")
        if any(op.kind == ARGMAX for op in self.ops[:-1]):
            raise QuantError("an argmax is a model's last operation: nothing reads its ids")
        self._check_padding()

    @property
    def pad(self) -> int | None:
        """The padding token of a padded model, which its embedding holds;
        None for another."""
        first = self.ops[0]
        return first.layer.pad if first.kind == EMBEDDING else None

    def _check_padding(self) -> None:
        """A padded model's softmaxes are all padded, and nothing else in it
        mixes positions: the outputs at a text's positions must be what the
        model gives for the text alone. A model that is not padded has no
        padded softmax."""
        softmaxes = [op for op in self.ops if op.kind == SOFTMAX_AVERAGE]
        if self.padded and (self.vocab is not None or not any(op.params.padded for op in softmaxes)):
            raise QuantError(
                "a part of a padded model that is given the text's length reads no ids and has a "
                "padded softmax"
            )
        if self.pad is None and not self.padded:
            if any(op.params.padded for op in softmaxes):
                raise QuantError(
                    "a softmax is padded only in a model whose embedding has a padding token, or "
                    "in a part of a padded model"
                )
            return
        if not all(op.params.padded for op in softmaxes):
            raise QuantError("a padded model's softmaxes are all padded")
        scores = {op.inputs[0] for op in softmaxes}
        for op in self.ops:
            if op.kind == CHANNEL_DOT:
                readers = [r for r in self.ops if op.output in r.inputs]
                if not readers or any(
                    r.kind != SOFTMAX_AVERAGE or r.inputs[0] != op.output or op.output in r.inputs[1:]
                    for r in readers
                ):
                    raise QuantError(
                        f"{op.name}: in a padded model a channel dot's scores are read by softmaxes "
                        "alone, as their scores"
                    )
            elif op.kind == LINEAR or op.kind == MAX_POOL2D:
                raise QuantError(f"{op.name}: a padded model has no {op.kind}, which mixes positions")
            elif op.kind == CONV2D and (
                op.params.kernel != (1, 1) or op.params.stride != (1, 1) or op.params.padding != (0, 0)
            ):
                raise QuantError(
                    f"{op.name}: a padded model's convolutions are of one position, 1 x 1 with a "
                    "stride of 1 and no padding"
                )
            elif op.kind in (CONCAT, TAKE) and op.layer.axis == POSITIONS:
                raise QuantError(
                    f"{op.name}: a padded model joins and takes along the channels alone"
                )
            elif op.output in scores and op.kind != CHANNEL_DOT:
                raise QuantError(f"{op.name}: a padded softmax's scores are a channel dot's")

    @property
    def output_name(self) -> str:
        return self.ops[-1].output

    @property
    def choices(self) -> int | None:
        """For a model that ends in an argmax, how many it chooses among:
        its output is ids from 0 to one less. None for an int8 output."""
        last = self.ops[-1]
        return last.layer.argmax.choices if last.kind == ARGMAX else None

    @property
    def spec_id(self) -> str:
        """The spec the model is of: v2 if a layer's weights are wider than
        8 bits; if none are, v1 if it has a wide tensor, and v0, as every
        model before v1, if it has none."""
        if any(op.kind in WEIGHTED_KINDS and op.params.weight_bits > 8 for op in self.ops):
            return quant.SPEC_ID_V2
        return quant.SPEC_ID if max(self.bits.values()) > 8 else quant.SPEC_ID_V0

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self.shapes[self.output_name]

    @property
    def n_in(self) -> int:
        return int(np.prod(self.input_shape))

    @property
    def n_out(self) -> int:
        return int(np.prod(self.output_shape))

    def write(self, model_dir: Path) -> None:
        """Writes ``model.json``, ``weights.npz`` and ``wiring.npz``."""
        self.write_layers(model_dir)
        wiring = {
            f"{op.name}.{part}": op.wiring[part]
            for op in self.ops
            for part in WIRING_PARTS_BY_KIND[op.kind]
        }
        np.savez(Path(model_dir) / "wiring.npz", **wiring)

    def write_layers(self, model_dir: Path) -> None:
        """Writes ``model.json`` and ``weights.npz``: the model without its
        wiring, which is far larger than the rest and follows from it."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        operations, weights = [], {}
        for op in self.ops:
            entry = {"name": op.name, "type": op.kind}
            if op.kind == ADD:
                entry["inputs"] = list(op.inputs)
                entry["output"] = op.output
                entry["input_shifts"] = list(op.layer.input_shifts)
                entry["shift"] = int(op.layer.shift)
            elif op.kind == CHANNEL_DOT:
                # Both sides are computed, so there are no weights.
                entry["inputs"] = list(op.inputs)
                entry["output"] = op.output
                entry["shift"] = int(op.params.shift)
                entry["groups"] = int(op.params.groups)
            elif op.kind == SOFTMAX_AVERAGE:
                # The output's height and width are in its tensor's shape.
                entry["inputs"] = list(op.inputs)
                entry["output"] = op.output
                entry["weights"] = [int(w) for w in op.params.weights]
                if op.params.mask is not None:
                    entry["mask"] = True
                    weights[f"{op.name}.mask"] = op.params.mask
                if op.params.padded:
                    entry["padded"] = True
            elif op.kind == LAYER_NORM:
                entry["input"] = op.input
                entry["output"] = op.output
                entry["shift"] = int(op.params.shift)
                # A wide tensor's has every scale 1, and none is written.
                if not op.params.wide:
                    weights[f"{op.name}.scale"] = op.params.scale
                weights[f"{op.name}.gain"] = op.params.gain
            elif op.kind == CONCAT:
                # The output's height and width are in its tensor's shape.
                entry["inputs"] = list(op.inputs)
                entry["output"] = op.output
                entry["axis"] = op.layer.axis
            elif op.kind == TAKE:
                entry["input"] = op.input
                entry["output"] = op.output
                entry["axis"] = op.layer.axis
                entry["start"], entry["stop"] = op.layer.start, op.layer.stop
            elif op.kind == CONSTANT:
                entry["output"] = op.output
                weights[f"{op.name}.value"] = op.layer.value
            elif op.kind == PRODUCT:
                entry["inputs"] = list(op.inputs)
                entry["output"] = op.output
                entry["shift"] = int(op.params.shift)
            elif op.kind == ROTARY:
                entry["input"] = op.input
                entry["output"] = op.output
                entry["shift"] = int(op.params.shift)
                entry["half"] = int(op.params.half)
                weights[f"{op.name}.cos"] = op.params.cos
                weights[f"{op.name}.sin"] = op.params.sin
            elif op.kind == EMBEDDING:
                entry["input"] = op.input
                entry["output"] = op.output
                if op.layer.pad is not None:
                    entry["pad"] = op.layer.pad
                weights[f"{op.name}.rows"] = op.layer.rows
            elif op.kind == MAX_POOL2D:
                # No weights and no rescale: there is nothing to shift.
                entry["input"] = op.input
                entry["output"] = op.output
            elif op.kind == ARGMAX:
                # Weights and no rescale: the accumulators are compared as
                # they are, and what is written is ids, with no table.
                entry["input"] = op.input
                entry["output"] = op.output
                if op.params.weight_bits > 8:
                    entry["weight_bits"] = int(op.params.weight_bits)
                weights[f"{op.name}.weight"] = op.params.weight
                weights[f"{op.name}.bias"] = op.params.bias
            else:
                entry["input"] = op.input
                entry["output"] = op.output
                entry["shift"] = int(op.params.shift)
                # Written only where the weights are wider than int8, so that
                # the file of a model without them is what it was.
                if op.params.weight_bits > 8:
                    entry["weight_bits"] = int(op.params.weight_bits)
                weights[f"{op.name}.weight"] = op.params.weight
                weights[f"{op.name}.bias"] = op.params.bias
            # A wide tensor has no table, unless a dense layer or a
            # convolution gives it an activation.
            tabled = op.kind not in MOVING_KINDS and op.kind != ARGMAX
            if tabled and (self.bits[op.output] == 8 or op.layer.table is not None):
                entry["table"] = [int(v) for v in op.table]
            if op.kind in (CONV2D, MAX_POOL2D):
                entry["kernel"] = list(op.params.kernel)
                entry["stride"] = list(op.params.stride)
                entry["padding"] = list(op.params.padding)
            if op.kind == CONV2D:
                entry["groups"] = int(op.params.groups)
            operations.append(entry)
        description = {
            "schema_version": SCHEMA_VERSION,
            "arithmetizer": ARITHMETIZER,
            "field": FIELD,
            "quantization": self.spec_id,
            "tensors": [
                # The ids an argmax writes have no scale and no width:
                # they say how many it chose among.
                {"name": name, "shape": list(shape), "choices": self.choices}
                if self.choices is not None and name == self.output_name
                else {"name": name, "shape": list(shape), "scale": 0}
                | ({"vocab": self.vocab} if self.vocab is not None and k == 0 else {})
                | ({"padded": True} if self.padded and k == 0 else {})
                | ({"bits": self.bits[name]} if self.bits[name] > 8 else {})
                for k, (name, shape) in enumerate(self.shapes.items())
            ],
            "operations": operations,
        }
        (model_dir / "model.json").write_text(json.dumps(description, indent=2) + "\n")
        np.savez(model_dir / "weights.npz", **weights)

    @classmethod
    def read(cls, model_dir: Path) -> ModelDescription:
        """Reads back what :meth:`write` wrote."""
        model_dir = Path(model_dir)
        input_shape, entries = read_layers(model_dir)
        vocab = read_vocab(model_dir)
        input_bits = read_bits(model_dir)[0]
        tensors = json.loads((model_dir / "model.json").read_text())["tensors"]
        padded = tensors[0].get("padded", False)
        if padded is not True and padded is not False or any("padded" in t for t in tensors[1:]):
            raise QuantError("only a model's input says, as true, that it is a part of a padded text")
        with np.load(model_dir / "wiring.npz") as wiring:
            ops = tuple(
                OpDescription(
                    wiring={
                        part: wiring[f"{entry['name']}.{part}"]
                        for part in WIRING_PARTS_BY_KIND[KIND_OF_LAYER[type(entry["layer"])]]
                    },
                    **entry,
                )
                for entry in entries
            )
        return cls(
            ops=ops, input_shape=input_shape, vocab=vocab, input_bits=input_bits, padded=padded
        )


def read_bits(model_dir: Path) -> list[int]:
    """The width of each tensor of ``model.json``, in order: 8 where it has
    no ``bits``, which only a wide tensor has."""
    description = json.loads((Path(model_dir) / "model.json").read_text())
    widths = []
    for tensor in description["tensors"]:
        bits = tensor.get("bits", 8)
        if type(bits) is not int or ("bits" in tensor and bits <= 8):
            raise QuantError("a tensor's width in model.json is an integer of 9 to 16 bits")
        widths.append(quant.check_bits(bits))
    return widths


def _integers(values: list, dtype: type) -> np.ndarray:
    """A list read from JSON, as an array. numpy would cut 1.9 down to 1."""
    if any(type(v) is not int for v in values):
        raise QuantError("a table in model.json holds something that is not an integer")
    try:
        return np.array(values, dtype=dtype)
    except OverflowError as error:
        raise QuantError(f"a table in model.json does not fit {np.dtype(dtype).name}") from error


def read_vocab(model_dir: Path) -> int | None:
    """The vocabulary's size, for a model whose input is token ids."""
    description = json.loads((Path(model_dir) / "model.json").read_text())
    vocab = description["tensors"][0].get("vocab")
    if vocab is not None and type(vocab) is not int:
        raise QuantError("a vocabulary's size in model.json is an integer")
    return vocab


def _stated_weight_bits(op: dict, wide_weights: bool) -> int:
    """The width of a layer's weights as ``model.json`` states it: 8 where
    it says nothing, and from 9 to 16 where it does, which only a
    convolution or dense layer of a model of v2 may."""
    name = op["name"]
    if "weight_bits" not in op:
        return 8
    bits = op["weight_bits"]
    if op["type"] not in WEIGHTED_KINDS:
        raise QuantError(
            f"{name}: only a dense layer, a convolution or an argmax has weight_bits"
        )
    if not wide_weights:
        raise QuantError(f"{name}: weights wider than 8 bits are of {quant.SPEC_ID_V2}")
    if type(bits) is not int or not quant.MIN_BITS < bits <= quant.MAX_BITS:
        raise QuantError(
            f"{name}: weight_bits is an integer from {quant.MIN_BITS + 1} to {quant.MAX_BITS}, "
            f"got {bits!r}; int8 weights have none"
        )
    return bits


def read_layers(model_dir: Path) -> tuple[tuple[int, ...], list[dict]]:
    """Reads what :meth:`ModelDescription.write_layers` wrote: the shape of
    the model's input, and for each operation its ``name``, ``inputs``,
    ``output`` and ``layer``. Building the layers checks them against the
    spec."""
    model_dir = Path(model_dir)
    description = json.loads((model_dir / "model.json").read_text())
    specs = (quant.SPEC_ID_V2, quant.SPEC_ID, quant.SPEC_ID_V0)
    if description.get("quantization") not in specs:
        raise QuantError(f"model.json is of quantization {description.get('quantization')!r}")
    wide_weights = description["quantization"] == quant.SPEC_ID_V2
    shapes = {tensor["name"]: tuple(tensor["shape"]) for tensor in description["tensors"]}
    widths = dict(zip(shapes, read_bits(model_dir)))
    if description["quantization"] == quant.SPEC_ID_V0 and max(widths.values()) > 8:
        raise QuantError("a model of v0 has no wide tensor")
    # Only what an argmax writes, the model's last tensor, says how many
    # it was chosen among; and it says nothing of a scale or a width.
    chosen = {t["name"]: t["choices"] for t in description["tensors"] if "choices" in t}
    for tensor in description["tensors"]:
        if "choices" in tensor and (
            type(tensor["choices"]) is not int or "scale" in tensor or "bits" in tensor
        ):
            raise QuantError(
                f"tensor {tensor['name']!r}: what an argmax writes has choices, an integer, "
                "and no scale or width"
            )
    last = description["operations"][-1] if description["operations"] else {}
    if chosen and (last.get("type") != ARGMAX or list(chosen) != [last.get("output")]):
        raise QuantError("only the tensor an argmax writes, a model's last, has choices")
    entries, widest_weights = [], 8
    with np.load(model_dir / "weights.npz") as weights:
        for op in description["operations"]:
            name, kind = op["name"], op["type"]
            reads = [widths[t] for t in (op["inputs"] if "inputs" in op else [op["input"]] if "input" in op else [])]
            first = reads[0] if reads else 8
            bits = widths[op["output"]]
            weight_bits = _stated_weight_bits(op, wide_weights)
            widest_weights = max(widest_weights, weight_bits)
            # A wide tensor has no table, unless a dense layer or a
            # convolution gives it an activation.
            tabled = kind not in MOVING_KINDS and kind != ARGMAX
            has_table = tabled and (bits == 8 or kind in (LINEAR, CONV2D) and "table" in op)
            if kind == ARGMAX and ("table" in op or "shift" in op):
                raise QuantError(f"{name}: an argmax has no shift and no table: it writes ids")
            if has_table != ("table" in op):
                raise QuantError(
                    f"{name}: an int8 output has a table, and a wide one none unless a dense layer "
                    "or a convolution writes it"
                )
            table = _integers(op["table"], quant.numpy_dtype(bits)) if has_table else None
            if kind in (CONCAT, TAKE):
                # Along the channels the positions are the input's.
                shape = shapes[op["output"]][1:] if op["axis"] == POSITIONS else None
                if kind == CONCAT:
                    layer = ConcatLayer(op["axis"], shape)
                else:
                    layer = TakeLayer(op["axis"], op["start"], op["stop"], shape)
            elif kind == CONSTANT:
                layer = ConstantLayer(weights[f"{name}.value"])
            elif kind == ADD:
                layer = AddLayer(
                    table=table,
                    input_shifts=tuple(op["input_shifts"]),
                    shift=op["shift"],
                    input_bits=tuple(reads),
                    bits=bits,
                )
            elif kind == CHANNEL_DOT:
                channels = shapes[op["inputs"][0]][0]
                layer = DotLayer(dot=DotParams(channels, op["shift"], op["groups"]), table=table)
            elif kind == SOFTMAX_AVERAGE:
                mask = weights[f"{name}.mask"] if op.get("mask") is True else None
                if op.get("padded", True) is not True:
                    raise QuantError(f"{name}: a softmax's padded is true, or left out")
                params = SoftmaxParams(
                    _integers(op["weights"], np.uint8),
                    shapes[op["output"]][1:],
                    mask,
                    "padded" in op,
                    reads[1],
                )
                layer = SoftmaxLayer(softmax=params, table=table)
            elif kind == PRODUCT:
                layer = ProductLayer(product=ProductParams(op["shift"], bits, tuple(reads)), table=table)
            elif kind == ROTARY:
                params = RotaryParams(
                    weights[f"{name}.cos"], weights[f"{name}.sin"], op["shift"], op["half"], first
                )
                layer = RotaryLayer(rotary=params, table=table)
            elif kind == EMBEDDING:
                pad = op.get("pad")
                if "pad" in op and type(pad) is not int:
                    raise QuantError(f"{name}: an embedding's padding token is an integer")
                layer = EmbeddingLayer(weights[f"{name}.rows"], pad)
            elif kind == LAYER_NORM:
                if first > 8:
                    params = LayerNormParams.wide_of(weights[f"{name}.gain"], op["shift"], first)
                else:
                    params = LayerNormParams(
                        weights[f"{name}.scale"], weights[f"{name}.gain"], op["shift"]
                    )
                layer = LayerNormLayer(norm=params, table=table)
            elif kind == MAX_POOL2D:
                layer = MaxPoolLayer(
                    pool=MaxPoolParams(
                        kernel=tuple(op["kernel"]),
                        stride=tuple(op["stride"]),
                        padding=tuple(op["padding"]),
                    ),
                    table=table,
                )
            elif kind == CONV2D:
                layer = ConvLayer(
                    conv=ConvParams(
                        weight=weights[f"{name}.weight"],
                        bias=weights[f"{name}.bias"],
                        shift=op["shift"],
                        stride=tuple(op["stride"]),
                        padding=tuple(op["padding"]),
                        groups=op["groups"],
                        input_bits=first,
                        bits=bits,
                        weight_bits=weight_bits,
                    ),
                    table=table,
                )
            elif kind == LINEAR:
                layer = DenseLayer(
                    linear=LinearParams(
                        weight=weights[f"{name}.weight"],
                        bias=weights[f"{name}.bias"],
                        shift=op["shift"],
                        input_bits=first,
                        bits=bits,
                        weight_bits=weight_bits,
                    ),
                    table=table,
                )
            elif kind == ARGMAX:
                layer = ArgmaxLayer(
                    argmax=ArgmaxParams(
                        weight=weights[f"{name}.weight"],
                        bias=weights[f"{name}.bias"],
                        input_bits=first,
                        weight_bits=weight_bits,
                    )
                )
                if chosen.get(op["output"]) != layer.argmax.choices:
                    raise QuantError(
                        f"{name}: an argmax of {layer.argmax.choices} outputs writes a tensor "
                        f"that says so, and this one says {chosen.get(op['output'])!r}"
                    )
            else:
                raise QuantError(f"unknown operation type {kind!r}")
            if kind == CONSTANT:
                inputs = ()
            elif kind in (*TWO_INPUT_KINDS, CONCAT):
                inputs = tuple(op["inputs"])
            else:
                inputs = (op["input"],)
            entries.append(dict(name=name, inputs=inputs, output=op["output"], layer=layer))
    if wide_weights and widest_weights == 8:
        raise QuantError(f"a model of {quant.SPEC_ID_V2} has a weight wider than 8 bits")
    return tuple(description["tensors"][0]["shape"]), entries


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


def conv_wiring(
    params: ConvParams, input_shape: tuple[int, ...], device: str | None = None
) -> dict[str, np.ndarray]:
    """The wiring of a convolution, derived by pushing element indices through
    the convolution's own unfold, padded with -1.

    Entry ``k * positions + p`` is the input element that element ``k`` of
    the kernel reads at output position ``p``, or -1 where it reads padding.
    """
    c_out, oh, ow = params.output_shape(input_shape)
    count = int(np.prod(input_shape))
    indices = Tensor(np.arange(count, dtype=np.int32).reshape(input_shape), device=device)
    grid = quant.conv_unfold(indices, params.kernel, params.stride, params.padding, -1)
    # A row for each element of each input channel's window, whatever the
    # groups: they decide which weights multiply a row, not what it reads.
    expected = (params.c_in * params.kernel[0] * params.kernel[1], oh * ow)
    if grid.shape != expected:
        raise QuantError(f"the unfold gave shape {grid.shape}, expected {expected}")
    return {"unfold_index": grid.numpy().astype(np.int64).reshape(-1)}


def max_pool_wiring(
    params: MaxPoolParams, input_shape: tuple[int, ...], device: str | None = None
) -> dict[str, np.ndarray]:
    """The wiring of a max pooling, derived as a convolution's is: element
    indices go through the unfold the values go through, padded with -1.

    Entry ``(c * window + t) * positions + p`` is the input element that
    element ``t`` of the window reads for channel ``c`` at output position
    ``p``, or -1 where it falls on padding.
    """
    c, oh, ow = params.output_shape(input_shape)
    count = int(np.prod(input_shape))
    indices = Tensor(np.arange(count, dtype=np.int32).reshape(input_shape), device=device)
    grid = quant.conv_unfold(indices, params.kernel, params.stride, params.padding, -1)
    expected = (c * params.window, oh * ow)
    if grid.shape != expected:
        raise QuantError(f"the unfold gave shape {grid.shape}, expected {expected}")
    return {"unfold_index": grid.numpy().astype(np.int64).reshape(-1)}


@dataclass
class LayerValues:
    """Every value of one dense layer or convolution, in numpy, each as one
    dimension. ``x``, ``pre`` and ``y`` are int8; the rest are int64 with one
    entry per output element."""

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray
    b_lo: np.ndarray
    b_hi: np.ndarray
    d: np.ndarray


@dataclass
class AddValues:
    """Every value of one add. ``a``, ``b``, ``pre`` and ``y`` are int8; the
    sum ``q`` and the saturate hints are int64."""

    a: np.ndarray
    b: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    q: np.ndarray
    b_lo: np.ndarray
    b_hi: np.ndarray
    d: np.ndarray


@dataclass
class ScaledAddValues:
    """Every value of one add that shifts its inputs. ``a``, ``b``, ``pre``
    and ``y`` are int8. ``acc`` is the sum of the shifted inputs, and the
    rest are the hints of its rescale and saturation, as a layer has them."""

    a: np.ndarray
    b: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray
    b_lo: np.ndarray
    b_hi: np.ndarray
    d: np.ndarray


@dataclass
class DotValues(ScaledAddValues):
    """Every value of one channel dot. They are a scaled add's: two tensors,
    here of shapes of their own, an accumulator for each output element, and
    the hints of its rescale and saturation."""


@dataclass
class SoftmaxValues:
    """Every value of one softmax average. ``a`` (the scores), ``b`` (the
    values), ``pre`` (the average) and ``y`` are int8. The rest are int64:
    see `quant.SoftmaxHints`. ``q`` is ``pre`` again."""

    a: np.ndarray
    b: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray
    max: np.ndarray
    arg: np.ndarray
    weight: np.ndarray
    total: np.ndarray


@dataclass
class NormValues:
    """Every value of one layer normalization. ``x``, ``pre`` and ``y`` are
    int8; ``q``, the quotient before saturation, is int64, and so are the
    hints, one for each position: see `quant.LayerNormHints`."""

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    q: np.ndarray
    sum: np.ndarray
    squares: np.ndarray
    root: np.ndarray


@dataclass
class PoolValues:
    """Every value of one max pooling. ``x``, ``pre`` and ``y`` are int8:
    ``pre`` is the maximum of each window. ``q`` is the same in int64, and
    ``arg`` (int64) says which element of its window each maximum is,
    counted along the kernel's rows; the first, where several hold it."""

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    q: np.ndarray
    arg: np.ndarray


@dataclass
class ArgmaxValues:
    """Every value of one argmax. ``x`` is what it reads; ``acc`` is its
    accumulators, int64, of (choices, positions) flattened; ``y`` is the ids
    it writes, int32, one for each position. ``pre`` is ``y`` again and ``q``
    is ``y`` in int64: nothing is rescaled or saturated."""

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    q: np.ndarray
    acc: np.ndarray


@dataclass
class MovedValues:
    """The one value of a join, of a part, and of a constant: its output,
    int8."""

    y: np.ndarray


TENSOR_PARTS = ("x", "pre", "y")
HINT_PARTS = ("acc", "q", "r", "b_lo", "b_hi", "d")
#: The hints an add supplies. Its sum is not one: it follows from its inputs.
ADD_HINT_PARTS = ("b_lo", "b_hi", "d")
#: The hint a max pooling supplies. Its maximum is ``pre``.
MAX_POOL_HINT_PARTS = ("arg",)
#: The hints a softmax supplies. Its quotient is ``pre``.
SOFTMAX_HINT_PARTS = ("acc", "r", "max", "arg", "weight", "total")
#: The hints a layer normalization supplies, one for each position.
LAYER_NORM_HINT_PARTS = ("sum", "squares", "root")
HINT_PARTS_BY_KIND = {
    LINEAR: HINT_PARTS,
    CONV2D: HINT_PARTS,
    ADD: ADD_HINT_PARTS,
    MAX_POOL2D: MAX_POOL_HINT_PARTS,
    CHANNEL_DOT: HINT_PARTS,
    SOFTMAX_AVERAGE: SOFTMAX_HINT_PARTS,
    LAYER_NORM: LAYER_NORM_HINT_PARTS,
    CONCAT: (),
    TAKE: (),
    CONSTANT: (),
    PRODUCT: HINT_PARTS,
    ROTARY: HINT_PARTS,
    EMBEDDING: (),
    # Its accumulators, and nothing else: which is largest follows from them.
    ARGMAX: ("acc",),
}
#: Every hint, of any operation. These are int64 in ``witness.npz``.
ALL_HINT_PARTS = (
    HINT_PARTS + SOFTMAX_HINT_PARTS + LAYER_NORM_HINT_PARTS + MAX_POOL_HINT_PARTS
)


def hint_parts(op: OpDescription) -> tuple[str, ...]:
    """The hints an operation supplies. An add that shifts its inputs has an
    accumulator and a rescale, so it supplies what a layer does."""
    if op.kind == ADD and op.layer.params.scaled:
        return HINT_PARTS
    return HINT_PARTS_BY_KIND[op.kind]


def layer_values(op: OpDescription, x: np.ndarray, acc: np.ndarray, q: np.ndarray) -> LayerValues:
    """Fills in everything that follows from a layer's accumulator and
    quotient: the remainder, the saturate hints, and the output."""
    shift = op.params.shift
    x, acc, q = x.reshape(-1), acc.reshape(-1), q.reshape(-1)
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    pre, b_lo, b_hi, d = quant.saturate_hints_ref(q, _bits(op))
    y = _activated(op, pre)
    return LayerValues(x=x, pre=pre, y=y, acc=acc, q=q, r=r, b_lo=b_lo, b_hi=b_hi, d=d)


def _bits(op: OpDescription) -> int:
    """The width of what an operation that computes writes."""
    if op.kind == ADD:
        return op.layer.bits
    return getattr(op.params, "bits", 8)


def _activated(op: OpDescription, pre: np.ndarray) -> np.ndarray:
    """The output: the activation of ``pre``, or for a wide tensor with no
    activation ``pre`` itself."""
    if _bits(op) > 8 and op.layer.table is None:
        return pre
    return quant.activation_ref(pre, op.table)


def add_values(op: OpDescription, a: np.ndarray, b: np.ndarray, q: np.ndarray) -> AddValues:
    """Fills in everything that follows from an add's sum."""
    a, b, q = a.reshape(-1), b.reshape(-1), q.reshape(-1)
    pre, b_lo, b_hi, d = quant.saturate_hints_ref(q, _bits(op))
    y = _activated(op, pre)
    return AddValues(a=a, b=b, pre=pre, y=y, q=q, b_lo=b_lo, b_hi=b_hi, d=d)


def scaled_add_values(
    op: OpDescription, a: np.ndarray, b: np.ndarray, acc: np.ndarray, q: np.ndarray
) -> ScaledAddValues:
    """Fills in everything that follows from the accumulator and quotient of
    an add that shifts its inputs."""
    shift = op.layer.shift
    a, b, acc, q = a.reshape(-1), b.reshape(-1), acc.reshape(-1), q.reshape(-1)
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    pre, b_lo, b_hi, d = quant.saturate_hints_ref(q, _bits(op))
    y = _activated(op, pre)
    return ScaledAddValues(
        a=a, b=b, pre=pre, y=y, acc=acc, q=q, r=r, b_lo=b_lo, b_hi=b_hi, d=d
    )


def dot_values(
    op: OpDescription, a: np.ndarray, b: np.ndarray, acc: np.ndarray, q: np.ndarray
) -> DotValues:
    """Fills in everything that follows from a channel dot's accumulator and
    quotient."""
    # What follows from them is the same for every operation that rescales.
    rest = layer_values(op, a, acc, q)
    values = {part: getattr(rest, part) for part in ("pre", "y") + HINT_PARTS}
    return DotValues(a=a.reshape(-1), b=b.reshape(-1), **values)


def softmax_values(
    op: OpDescription,
    scores: np.ndarray,
    values: np.ndarray,
    hints_of: Callable[..., quant.SoftmaxHints] = quant.softmax_hints_ref,
    length: int | None = None,
) -> SoftmaxValues:
    """A softmax's values, from the two tensors it reads, in their shapes, by
    the reference unless told otherwise. A padded softmax needs the text's
    ``length``."""
    hints = hints_of(scores, values, op.params, length)
    pre = quant._int8_average(hints.y, op.params.bits).reshape(-1)
    parts = {part: getattr(hints, part).reshape(-1) for part in SOFTMAX_HINT_PARTS}
    return SoftmaxValues(
        a=scores.reshape(-1),
        b=values.reshape(-1),
        pre=pre,
        y=_activated(op, pre),
        q=pre.astype(np.int64),
        **parts,
    )


def norm_values(op: OpDescription, x: np.ndarray) -> NormValues:
    """A layer normalization's values, from the tensor it reads, in its
    shape."""
    hints = quant.layer_norm_hints_ref(x, op.params)
    pre = quant.saturate_ref(hints.q).reshape(-1)
    return NormValues(
        x=x.reshape(-1),
        pre=pre,
        y=quant.activation_ref(pre, op.table),
        q=hints.q.reshape(-1),
        sum=hints.sum,
        squares=hints.squares,
        root=hints.root,
    )


def pool_values(op: OpDescription, x: np.ndarray, input_shape: tuple[int, ...]) -> PoolValues:
    """A max pooling's values, from its input and its exported wiring alone:
    each window is gathered through the wiring, and an element the wiring
    marks as padding is left out."""
    x = x.reshape(-1)
    channels, oh, ow = op.layer.pool.output_shape(input_shape)
    index = op.wiring["unfold_index"].reshape(channels, op.layer.pool.window, oh * ow)
    # Below every int8 value, so that padding is never the largest.
    below = np.int64(quant.INT8_MIN) - 1
    windows = np.where(index >= 0, x.astype(np.int64)[np.maximum(index, 0)], below)
    q = windows.max(axis=1).reshape(-1)
    if q.min() < quant.INT8_MIN:
        raise QuantError(f"{op.name}: a window of the wiring has no element off the padding")
    # The first element that holds the maximum.
    arg = windows.argmax(axis=1).astype(np.int64).reshape(-1)
    pre = q.astype(np.int8)
    return PoolValues(x=x, pre=pre, y=quant.activation_ref(pre, op.table), q=q, arg=arg)


def evaluate_ref(
    description: ModelDescription, x: np.ndarray, length: int | None = None
) -> list[
    LayerValues
    | AddValues
    | ScaledAddValues
    | PoolValues
    | DotValues
    | SoftmaxValues
    | NormValues
    | MovedValues
]:
    """Evaluates a description in numpy, from its exported arrays alone: the
    values of every operation, in order. See `each_ref`."""
    return list(each_ref(description, x, length))


def each_ref(description: ModelDescription, x: np.ndarray, length: int | None = None):
    """The values of each operation of `evaluate_ref`, one at a time, so that
    what has been read can be let go: all of a long text's values at once
    are more than memory holds.

    The accumulators are gathered through the wiring: nothing here knows what
    a dense layer or a convolution is, only which input element each multiply
    reads, and for a max pooling which elements each window holds. A channel
    dot, a softmax, a layer normalization, a join and a part have no wiring,
    and are the spec's reference on tensors of the declared shapes; the
    channel dot and the softmax in their forms without loops
    (`quant.channel_dot_sums`, `quant.softmax_hints`), which tests hold to
    the reference, since a text of 512 tokens has millions of scores. This is
    the independent re-evaluation that an exported model is checked against.
    """
    if description.vocab is not None:
        # The embedding checks each id against its rows.
        if x.size != description.n_in:
            raise QuantError(f"x must be {description.n_in} token ids")
    else:
        quant._check_int_array(x, description.input_bits, "x")
        if x.size != description.n_in:
            raise QuantError(f"x must be an array of {description.n_in} elements")
    tensors = {description.input_name: x.reshape(-1)}
    if description.pad is not None:
        length = quant.text_length(x.reshape(-1), description.pad)
    elif description.padded != (length is not None):
        raise QuantError("a part of a padded model, and it alone, is given the text's length")
    for op in description.ops:
        inputs = [tensors[name] for name in op.inputs]
        if op.kind == ADD:
            a, b = inputs
            params = op.layer.params
            total = quant.add_sum_ref(a, b, params.input_shifts, params.input_bits)
            if params.scaled:
                layer = scaled_add_values(
                    op, a, b, total, quant.rescale_ref(total, params.shift)
                )
            else:
                layer = add_values(op, a, b, total)
        elif op.kind == MAX_POOL2D:
            layer = pool_values(op, inputs[0], description.shapes[op.input])
        elif op.kind == CHANNEL_DOT:
            a, b = (x.reshape(description.shapes[name]) for x, name in zip(inputs, op.inputs))
            acc = quant.channel_dot_sums(a, b, op.params)
            layer = dot_values(op, a, b, acc, quant.rescale_ref(acc, op.params.shift))
        elif op.kind == SOFTMAX_AVERAGE:
            a, b = (x.reshape(description.shapes[name]) for x, name in zip(inputs, op.inputs))
            layer = softmax_values(op, a, b, quant.softmax_hints, length)
        elif op.kind == CONCAT:
            shaped = [x.reshape(description.shapes[name]) for x, name in zip(inputs, op.inputs)]
            layer = MovedValues(quant.concat_ref(shaped, op.layer).reshape(-1))
        elif op.kind == TAKE:
            x = inputs[0].reshape(description.shapes[op.input])
            layer = MovedValues(quant.take_ref(x, op.layer).reshape(-1))
        elif op.kind == CONSTANT:
            layer = MovedValues(op.layer.value.reshape(-1))
        elif op.kind == EMBEDDING:
            layer = MovedValues(quant.embedding_ref(inputs[0], op.layer).reshape(-1))
        elif op.kind == ARGMAX:
            x = inputs[0].reshape(description.shapes[op.input])
            acc = quant.argmax_accumulate_ref(x, op.params)
            y = quant.argmax_of_ref(acc)
            layer = ArgmaxValues(
                x=inputs[0], pre=y, y=y, q=y.astype(np.int64), acc=acc.reshape(-1)
            )
        elif op.kind == PRODUCT:
            a, b = (x.reshape(description.shapes[name]) for x, name in zip(inputs, op.inputs))
            acc = quant.product_accumulate_ref(a, b, op.params)
            layer = dot_values(op, a, b, acc, quant.rescale_ref(acc, op.params.shift))
        elif op.kind == ROTARY:
            x = inputs[0].reshape(description.shapes[op.input])
            acc = quant.rotary_accumulate_ref(x, op.params)
            layer = layer_values(op, x, acc, quant.rescale_ref(acc, op.params.shift))
        elif op.kind == LAYER_NORM:
            layer = norm_values(op, inputs[0].reshape(description.shapes[op.input]))
        else:
            x64 = inputs[0].astype(np.int64)
            if op.kind == LINEAR:
                weight = op.params.weight.astype(np.int64).reshape(-1)
                products = weight[op.wiring["weight_index"]] * x64[op.wiring["input_index"]]
                group = np.cumsum(op.wiring["reset"].astype(np.int64)) - 1
                acc = op.params.bias.astype(np.int64).copy()
                np.add.at(acc, group, products)
            else:
                # A group at a time: each has its own block of the weights
                # and its own run of the unfolded rows.
                groups = op.params.groups
                c_out, window = op.params.matrix.shape
                matrix = op.params.matrix.astype(np.int64).reshape(groups, c_out // groups, window)
                index = op.wiring["unfold_index"].reshape(groups, window, -1)
                # An index of -1 is padding: the multiply reads zero.
                unfolded = np.where(index >= 0, x64[np.maximum(index, 0)], 0)
                # In float64, where numpy has a fast product: every partial
                # sum is at most the layer's accumulator bound, below 2**30,
                # so each is an exact integer whatever the order of the sums.
                floats = matrix.astype(np.float64) @ unfolded.astype(np.float64)
                products = floats.astype(np.int64).reshape(c_out, -1)
                acc = (products + op.params.bias.astype(np.int64)[:, None]).reshape(-1)
            layer = layer_values(op, inputs[0], acc, quant.rescale_ref(acc, op.params.shift))
        tensors[op.output] = layer.y
        yield layer


def _probe_input(
    shape: tuple[int, ...], vocab: int | None = None, input_bits: int = 8, pad: int | None = None
) -> np.ndarray:
    """A fixed input that exercises the extremes. For a padded model, a text
    of about two thirds of its length, then the padding token."""
    rng = np.random.default_rng(0x5EED)
    n_in = int(np.prod(shape))
    if vocab is not None:
        ids = rng.integers(0, vocab, size=n_in)
        ids[rng.random(n_in) < 0.1] = 0
        ids[rng.random(n_in) < 0.1] = vocab - 1
        if pad is not None:
            if vocab < 2:
                raise QuantError("a padded model's vocabulary has a token beside the padding token")
            others = np.delete(np.arange(vocab), pad)
            ids = np.where(ids == pad, others[ids % len(others)], ids)
            ids[max(1, -(-2 * n_in // 3)) :] = pad
        return ids.astype(np.int32).reshape(shape)
    low, high = quant.int_range(input_bits)
    x = rng.integers(low, high + 1, size=n_in, dtype=np.int64)
    x[rng.random(n_in) < 0.1] = low
    x[rng.random(n_in) < 0.1] = high
    return x.astype(quant.numpy_dtype(input_bits)).reshape(shape)


def export(
    model: Callable[[Tensor], Tensor],
    input_shape: tuple[int, ...] | int,
    *,
    vocab: int | None = None,
    device: str | None = None,
    input_bits: int = 8,
    pad: int | None = None,
) -> ModelDescription:
    """Records ``model`` and returns its description.

    For a model of text, whose input is token ids read by an `embedding`,
    ``input_shape`` is the number of tokens and ``vocab`` the vocabulary's
    size. ``pad`` is the padding token of a padded model, whose embedding
    has it; the probe input is then padded. ``input_bits`` is the width of an input that is not int8, as a
    segment of a chain may read.

    The model is called once on a probe input. The description is then
    evaluated in numpy from its own arrays, and every accumulator must equal
    what tinygrad computed; a description that disagrees is never returned.
    """
    shape = (input_shape,) if isinstance(input_shape, int) else tuple(input_shape)
    if len(shape) not in (1, 3) or any(n < 1 for n in shape):
        raise QuantError(
            "a model's input has one dimension, or three: (channels, height, width)"
        )
    if vocab is not None and len(shape) != 1:
        raise QuantError("token ids have one dimension: the number of tokens")
    if pad is not None and vocab is None:
        raise QuantError("a padded model reads token ids")
    probe = _probe_input(shape, vocab, input_bits, pad)
    recorded = record(model, Tensor(probe, device=device), input_bits)
    first = recorded.ops[0] if recorded.ops else None
    has = first.params.pad if first is not None and first.kind == EMBEDDING else None
    if has != pad:
        raise QuantError(
            f"export was given the padding token {pad}, and the model's embedding has {has}"
        )

    ops = []
    for k, op in enumerate(recorded.ops):
        common = dict(name=f"op{k}", output=f"t{k + 1}", inputs=tuple(f"t{i}" for i in op.inputs))
        if op.kind == LINEAR:
            layer = DenseLayer(linear=op.params, table=op.table)
            wiring = dense_wiring(op.params.n_in, op.params.n_out, device)
        elif op.kind == CONV2D:
            layer = ConvLayer(conv=op.params, table=op.table)
            wiring = conv_wiring(op.params, tuple(op.input_tensors[0].shape), device)
        elif op.kind == MAX_POOL2D:
            layer = MaxPoolLayer(pool=op.params, table=op.table)
            wiring = max_pool_wiring(op.params, tuple(op.input_tensors[0].shape), device)
        elif op.kind == CHANNEL_DOT:
            layer, wiring = DotLayer(dot=op.params, table=op.table), {}
        elif op.kind == SOFTMAX_AVERAGE:
            layer, wiring = SoftmaxLayer(softmax=op.params, table=op.table), {}
        elif op.kind == LAYER_NORM:
            layer, wiring = LayerNormLayer(norm=op.params, table=op.table), {}
        elif op.kind == PRODUCT:
            layer, wiring = ProductLayer(product=op.params, table=op.table), {}
        elif op.kind == ROTARY:
            layer, wiring = RotaryLayer(rotary=op.params, table=op.table), {}
        elif op.kind in MOVING_KINDS:
            layer, wiring = op.params, {}
        elif op.kind == ARGMAX:
            layer, wiring = ArgmaxLayer(argmax=op.params), {}
        else:
            layer = AddLayer(
                table=op.table,
                input_shifts=op.params.input_shifts,
                shift=op.params.shift,
                input_bits=op.params.input_bits,
                bits=op.params.bits,
            )
            wiring = {}
        ops.append(OpDescription(layer=layer, wiring=wiring, **common))
    description = ModelDescription(
        ops=tuple(ops), input_shape=shape, vocab=vocab, input_bits=input_bits
    )

    for k, (got, want) in enumerate(zip(recorded.ops, each_ref(description, probe))):
        checks = [("output", got.output.numpy(), want.y)]
        if got.kind not in MOVING_KINDS:
            checks += [
                ("value before saturation", got.q.numpy().astype(np.int64), want.q),
                ("saturated value", got.pre.numpy(), want.pre),
            ]
        if got.acc is not None:
            checks.append(("accumulator", got.acc.numpy().astype(np.int64), want.acc))
        for what, tinygrad_value, exported_value in checks:
            if not np.array_equal(tinygrad_value.reshape(-1), exported_value):
                raise QuantError(
                    f"export self-check failed: layer {k}'s {what} from the exported wiring "
                    "differs from what tinygrad computed"
                )
    # A model's output is int8, or the ids of an argmax.
    if recorded.output.dtype != (dtypes.int8 if description.choices is None else dtypes.int32):
        raise QuantError("the model's output must be int8, or the ids an argmax writes")
    return description
