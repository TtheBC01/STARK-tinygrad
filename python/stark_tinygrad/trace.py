"""The layer functions a model is written with, and the recorder behind them.

A model is an ordinary Python function that takes a tinygrad Tensor and
returns one, built from :func:`linear` and :func:`activation`:

    def model(x):
        x = st.activation(st.linear(x, layer0), st.relu_table())
        x = st.activation(st.linear(x, layer1), st.relu_table())
        return st.linear(x, layer2)

Called normally, the functions just compute, with tinygrad. Called while a
:class:`Recorder` is active, they also note what they were asked to do and
keep every intermediate tensor. The exporter and the run mode are both a
recorded call of the model; neither looks inside tinygrad.

Version 0 records a plain chain: each layer reads the tensor the previous
layer produced, and reads it once. Anything else is refused.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from tinygrad import Tensor, dtypes

from . import quant
from .quant import LinearParams, QuantError


@dataclass
class RecordedOp:
    """One dense layer as it ran: its parameters and every intermediate
    tensor, each realized so that its buffer stays readable."""

    params: LinearParams
    #: The activation table, or None if no activation followed the layer.
    table: np.ndarray | None
    #: The tensor the layer read.
    input: Tensor
    acc: Tensor
    q: Tensor
    #: The saturated value, before any activation.
    pre: Tensor
    #: The layer's output: ``pre``, or the activation of it.
    output: Tensor


class Recorder:
    """Records the layers a model applies to one input."""

    def __init__(self, x: Tensor) -> None:
        self.input = x
        self.ops: list[RecordedOp] = []
        # The tensor the next layer must read. Compared by identity: a tensor
        # that went through any tinygrad operation of the model's own is a
        # different object, and is refused.
        self._head: Tensor = x

    @property
    def output(self) -> Tensor:
        return self._head

    def _require_head(self, x: Tensor, what: str) -> None:
        if x is not self._head:
            raise QuantError(
                f"{what} must read the tensor produced by the layer before it (or the model's "
                "input), unchanged. Version 0 supports a plain chain of layers only."
            )

    def linear(self, x: Tensor, params: LinearParams) -> Tensor:
        self._require_head(x, "a linear layer")
        acc = quant.linear_accumulate(x, params).realize()
        q = quant.rescale(acc, params.shift).realize()
        pre = quant.saturate(q).realize()
        self.ops.append(
            RecordedOp(params=params, table=None, input=x, acc=acc, q=q, pre=pre, output=pre)
        )
        self._head = pre
        return pre

    def activation(self, x: Tensor, table: np.ndarray) -> Tensor:
        self._require_head(x, "an activation")
        if not self.ops or self.ops[-1].table is not None:
            raise QuantError("an activation must directly follow a linear layer")
        op = self.ops[-1]
        out = quant.activation(x, table).realize()
        op.table = table
        op.output = out
        self._head = out
        return out


_active: contextvars.ContextVar[Recorder | None] = contextvars.ContextVar(
    "stark_tinygrad_recorder", default=None
)


def linear(x: Tensor, params: LinearParams) -> Tensor:
    """A dense layer: accumulate, rescale and saturate. int8 in, int8 out."""
    recorder = _active.get()
    if recorder is None:
        return quant.linear(x, params)
    return recorder.linear(x, params)


def activation(x: Tensor, table: np.ndarray) -> Tensor:
    """A table activation: ``y = table[x + 128]``."""
    recorder = _active.get()
    if recorder is None:
        return quant.activation(x, table)
    return recorder.activation(x, table)


def record(model: Callable[[Tensor], Tensor], x: Tensor) -> Recorder:
    """Runs ``model`` on ``x`` and returns what it did."""
    if not isinstance(x, Tensor) or x.dtype != dtypes.int8 or len(x.shape) != 1:
        raise QuantError("a model's input must be a 1-D int8 Tensor in version 0")
    if _active.get() is not None:
        raise QuantError("a model is already being recorded")
    recorder = Recorder(x)
    token = _active.set(recorder)
    try:
        result = model(x)
    finally:
        _active.reset(token)
    if not recorder.ops:
        raise QuantError("the model applied no stark_tinygrad layer")
    if result is not recorder.output:
        raise QuantError("the model must return the tensor its last layer produced, unchanged")
    return recorder
