"""Writes the files the prover reads, and invokes the prover binary.

Arrays go into uncompressed ``.npz`` archives. The prover reads only stored
members, so they must be written with ``numpy.savez``, never
``savez_compressed``. Each archive holds exactly the arrays listed.

    <model dir>/model.json
    <model dir>/weights.npz     <op>.weight        int8   (n_out, n_in)
                                <op>.bias          int32  (n_out,)
    <model dir>/wiring.npz      <op>.weight_index  int64  (n_out * n_in,)
                                <op>.input_index   int64  (n_out * n_in,)
                                <op>.reset         uint8  (n_out * n_in,)
    <model dir>/commitment.json written by `setup`
    <run dir>/witness.npz       <input tensor>     int8   (n_in,)
                                <op>.acc           int64  (n_out,)
                                <op>.q             int64  (n_out,)
                                <op>.r             int64  (n_out,)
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
from .quant import LinearParams, QuantError

SCHEMA_VERSION = 1
ARITHMETIZER = "stark-tinygrad-air/m2"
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


def write_linear_model(
    model_dir: Path,
    params: LinearParams,
    *,
    name: str = "fc0",
    input_name: str = "x",
    output_name: str = "y",
    input_scale: int = 0,
    output_scale: int = 0,
) -> None:
    """Writes the description of a model that is one linear layer."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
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


@dataclass
class LinearWitness:
    """What one inference supplies for a linear layer. ``x`` is int8; the rest
    are int64, one entry per output element."""

    x: np.ndarray
    acc: np.ndarray
    q: np.ndarray
    r: np.ndarray


def _remainder(acc: np.ndarray, q: np.ndarray, shift: int) -> np.ndarray:
    return acc + (1 << (shift - 1)) - q * (1 << shift)


def linear_witness_ref(params: LinearParams, x: np.ndarray) -> LinearWitness:
    """The witness computed by the numpy reference."""
    if x.shape != (params.n_in,):
        raise QuantError(f"x must have shape ({params.n_in},), got {x.shape}")
    acc = quant.linear_accumulate_ref(x, params)
    q, r = quant.rescale_hints_ref(acc, params.shift)
    return LinearWitness(x=x, acc=acc, q=q, r=r)


def linear_witness(params: LinearParams, x: Tensor) -> LinearWitness:
    """The witness computed by tinygrad: the accumulator and quotient are the
    model's own execution, on whatever backend ``x`` lives on."""
    if x.shape != (params.n_in,):
        raise QuantError(f"x must have shape ({params.n_in},), got {x.shape}")
    acc_t = quant.linear_accumulate(x, params).realize()
    q_t = quant.rescale(acc_t, params.shift).realize()
    acc = acc_t.numpy().astype(np.int64)
    q = q_t.numpy().astype(np.int64)
    return LinearWitness(x=x.numpy(), acc=acc, q=q, r=_remainder(acc, q, params.shift))


def write_linear_run(
    run_dir: Path, witness: LinearWitness, *, name: str = "fc0", input_name: str = "x"
) -> None:
    """Writes one inference's witness."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if witness.x.dtype != np.int8:
        raise QuantError("the input must be int8")
    arrays = {input_name: witness.x}
    for part in ("acc", "q", "r"):
        array = getattr(witness, part)
        if array.dtype != np.int64:
            raise QuantError(f"{part} must be int64")
        arrays[f"{name}.{part}"] = array
    np.savez(run_dir / "witness.npz", **arrays)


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
        """Writes ``<run dir>/proof.bin``."""
        flags = ["--allow-commitment-mismatch"] if allow_commitment_mismatch else []
        return self._run("prove", str(model_dir), str(run_dir), *flags)

    def verify(
        self, commitment: Path, proof: Path, *, unsound_partial_statement: bool = False
    ) -> subprocess.CompletedProcess:
        """Exit status 0 means accepted, 1 not accepted, 2 a usage error.

        Until milestone 3 a proof says nothing about a public input and output,
        and the binary refuses to verify unless ``unsound_partial_statement``
        is set.
        """
        flags = ["--unsound-partial-statement"] if unsound_partial_statement else []
        return self._run("verify", str(commitment), str(proof), *flags)
