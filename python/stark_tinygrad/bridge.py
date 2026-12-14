"""Writes the files the prover reads, and invokes the prover binary.

Arrays go into uncompressed ``.npz`` archives. The prover reads only stored
members, so they must be written with ``numpy.savez``, never
``savez_compressed``. Each archive holds exactly the arrays listed.

    <model dir>/model.json      the description, including the activation table
    <model dir>/weights.npz     <op>.weight        int8   (n_out, n_in)
                                <op>.bias          int32  (n_out,)
    <model dir>/wiring.npz      <op>.weight_index  int64  (n_out * n_in,)
                                <op>.input_index   int64  (n_out * n_in,)
                                <op>.reset         uint8  (n_out * n_in,)
    <model dir>/commitment.json written by `setup`
    <run dir>/witness.npz       <input tensor>     int8   (n_in,)
                                <output tensor>    int8   (n_out,)
                                <op>.pre           int8   (n_out,)  saturated, before the activation
                                <op>.acc           int64  (n_out,)
                                <op>.q, .r         int64  (n_out,)  rescale hints
                                <op>.b_lo, .b_hi, .d  int64 (n_out,)  saturate hints
    <run dir>/io.npz            <input tensor>     int8   (n_in,)   the public statement
                                <output tensor>    int8   (n_out,)
    <run dir>/proof.bin         written by `prove`
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor

from . import quant
from .quant import DenseLayer, QuantError

SCHEMA_VERSION = 1
ARITHMETIZER = "stark-tinygrad-air/m3"
FIELD = "m31"
INSECURE_TEST_PARAMETERS = "insecure-test"

#: verify's exit statuses.
ACCEPTED = 0
NOT_ACCEPTED = 1
USAGE_ERROR = 2


# --------------------------------------------------------------------------
# The model description
# --------------------------------------------------------------------------


def dense_wiring(n_in: int, n_out: int) -> dict[str, np.ndarray]:
    """For each multiply row of a dense layer: the weight and input element it
    reads, and whether it starts a new output element. Rows run output by
    output, inputs in order."""
    rows = np.arange(n_in * n_out, dtype=np.int64)
    return {
        "weight_index": rows,
        "input_index": rows % n_in,
        "reset": (rows % n_in == 0).astype(np.uint8),
    }


def layer_table(layer: DenseLayer) -> np.ndarray:
    """The layer's activation table. A layer without an activation is written
    with the identity table, so that the prover has one kind of layer."""
    return quant.identity_table() if layer.table is None else layer.table


def write_model(
    model_dir: Path,
    layer: DenseLayer,
    *,
    name: str = "fc0",
    input_name: str = "x",
    output_name: str = "y",
    input_scale: int = 0,
    output_scale: int = 0,
) -> None:
    """Writes the description of a model that is one dense layer."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    params = layer.linear
    description = {
        "schema_version": SCHEMA_VERSION,
        "arithmetizer": ARITHMETIZER,
        "field": FIELD,
        "quantization": quant.SPEC_ID,
        "tensors": [
            {"name": input_name, "shape": [params.n_in], "scale": input_scale},
            {"name": output_name, "shape": [params.n_out], "scale": output_scale},
        ],
        "operations": [
            {
                "name": name,
                "type": "linear",
                "input": input_name,
                "output": output_name,
                "shift": int(params.shift),
                "table": [int(v) for v in layer_table(layer)],
            }
        ],
    }
    (model_dir / "model.json").write_text(json.dumps(description, indent=2) + "\n")
    np.savez(
        model_dir / "weights.npz",
        **{f"{name}.weight": params.weight, f"{name}.bias": params.bias},
    )
    wiring = dense_wiring(params.n_in, params.n_out)
    np.savez(model_dir / "wiring.npz", **{f"{name}.{part}": a for part, a in wiring.items()})


# --------------------------------------------------------------------------
# The witness
# --------------------------------------------------------------------------

#: Witness arrays that are int8 tensors, and those that are int64 hints.
TENSOR_PARTS = ("x", "pre", "y")
HINT_PARTS = ("acc", "q", "r", "b_lo", "b_hi", "d")


@dataclass
class DenseWitness:
    """What one inference supplies for a dense layer.

    ``x`` is the input, ``pre`` the saturated value before the activation and
    ``y`` the output; all int8. The rest are int64 hints, one entry per output
    element: the accumulator, the rescale's quotient and remainder, and the
    saturate's two selector bits and distance.
    """

    x: np.ndarray
    pre: np.ndarray
    y: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray
    b_lo: np.ndarray
    b_hi: np.ndarray
    d: np.ndarray


def _check_input(layer: DenseLayer, shape) -> None:
    if tuple(shape) != (layer.linear.n_in,):
        raise QuantError(f"x must have shape ({layer.linear.n_in},), got {tuple(shape)}")


def _witness_from(layer: DenseLayer, x: np.ndarray, acc: np.ndarray, q: np.ndarray) -> DenseWitness:
    """Fills in the hints that follow from the accumulator and quotient."""
    shift = layer.linear.shift
    r = acc + (1 << (shift - 1)) - q * (1 << shift)
    pre, b_lo, b_hi, d = quant.saturate_hints_ref(q)
    y = quant.activation_ref(pre, layer_table(layer))
    return DenseWitness(x=x, pre=pre, y=y, acc=acc, q=q, r=r, b_lo=b_lo, b_hi=b_hi, d=d)


def dense_witness_ref(layer: DenseLayer, x: np.ndarray) -> DenseWitness:
    """The witness computed by the numpy reference."""
    _check_input(layer, x.shape)
    acc = quant.linear_accumulate_ref(x, layer.linear)
    return _witness_from(layer, x, acc, quant.rescale_ref(acc, layer.linear.shift))


def dense_witness(layer: DenseLayer, x: Tensor) -> DenseWitness:
    """The witness computed by tinygrad: the accumulator, quotient, saturated
    value and output are the model's own execution, on whatever backend ``x``
    lives on. The remaining hints are derived from those."""
    _check_input(layer, x.shape)
    acc_t = quant.linear_accumulate(x, layer.linear).realize()
    q_t = quant.rescale(acc_t, layer.linear.shift).realize()
    pre_t = quant.saturate(q_t).realize()
    y_t = quant.activation(pre_t, layer_table(layer)).realize()
    witness = _witness_from(
        layer, x.numpy(), acc_t.numpy().astype(np.int64), q_t.numpy().astype(np.int64)
    )
    # The saturated value and the output are tinygrad's, not the reference's.
    witness.pre = pre_t.numpy()
    witness.y = y_t.numpy()
    return witness


def write_run(
    run_dir: Path,
    witness: DenseWitness,
    *,
    name: str = "fc0",
    input_name: str = "x",
    output_name: str = "y",
) -> None:
    """Writes one inference: the witness, and the public input and output
    taken from it."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    arrays = {input_name: witness.x, output_name: witness.y, f"{name}.pre": witness.pre}
    for array in arrays.values():
        if array.dtype != np.int8:
            raise QuantError("the input, output and pre-activation tensors must be int8")
    for part in HINT_PARTS:
        array = getattr(witness, part)
        if array.dtype != np.int64:
            raise QuantError(f"{part} must be int64")
        arrays[f"{name}.{part}"] = array
    np.savez(run_dir / "witness.npz", **arrays)
    np.savez(run_dir / "io.npz", **{input_name: witness.x, output_name: witness.y})


# --------------------------------------------------------------------------
# The prover binary
# --------------------------------------------------------------------------


def default_prover_path() -> Path:
    """The release binary inside this repository, or STARK_TINYGRAD_PROVER."""
    override = os.environ.get("STARK_TINYGRAD_PROVER")
    if override:
        return Path(override)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "prover" / "target" / "release" / "stark-tinygrad-prover"


class Prover:
    """The three entry points of the prover binary. Each method returns the
    completed process; nothing here interprets a proof."""

    def __init__(self, binary: Path | None = None) -> None:
        self.binary = Path(binary) if binary is not None else default_prover_path()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.binary), *args], capture_output=True, text=True, timeout=600
        )

    def setup(
        self, model_dir: Path, parameters: str = INSECURE_TEST_PARAMETERS
    ) -> subprocess.CompletedProcess:
        """Writes ``<model dir>/commitment.json``."""
        return self._run("setup", str(model_dir), "--params", parameters)

    def prove(
        self, model_dir: Path, run_dir: Path, *, allow_commitment_mismatch: bool = False
    ) -> subprocess.CompletedProcess:
        """Reads the run's ``witness.npz`` and ``io.npz`` and writes its
        ``proof.bin``."""
        flags = ["--allow-commitment-mismatch"] if allow_commitment_mismatch else []
        return self._run("prove", str(model_dir), str(run_dir), *flags)

    def verify(self, commitment: Path, io: Path, proof: Path) -> subprocess.CompletedProcess:
        """Checks that the committed model, on the public input in ``io``,
        produces the public output in ``io``.

        Exit status 0 means accepted, 1 not accepted, 2 a usage error.
        """
        return self._run("verify", str(commitment), str(io), str(proof))
