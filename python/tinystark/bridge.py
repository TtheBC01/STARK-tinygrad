"""Invokes the prover binary, and holds the files a single dense layer needs.

Arrays go into uncompressed ``.npz`` archives. The prover reads only stored
members, so they must be written with ``numpy.savez``, never
``savez_compressed``. Each archive holds exactly the arrays listed.

    <model dir>/model.json      the description: tensors, operations, activation tables
    <model dir>/weights.npz     <op>.weight        int8   dense (n_out, n_in);
                                                          convolution
                                                          (c_out, c_in / groups, kh, kw)
                                <op>.bias          int32  one per output or output channel
    <model dir>/wiring.npz      dense layer:
                                <op>.weight_index  int64  (n_out * n_in,)
                                <op>.input_index   int64  (n_out * n_in,)
                                <op>.reset         uint8  (n_out * n_in,)
                                convolution and max pooling:
                                <op>.unfold_index  int64  (window elements * positions,)
                                                          the input element read, -1 for padding
    <model dir>/commitment.json written by `setup`
    <run dir>/witness.npz       <model input>      int8   every tensor is one dimension:
                                <op's output>      int8   its elements in row-major order
                                <op>.pre           int8   before the activation: the
                                                          saturated value, or a max
                                                          pooling's maximum
                                dense layer, convolution and add that shifts:
                                <op>.acc           int64  accumulators
                                <op>.q, .r         int64  rescale hints
                                dense layer, convolution and add:
                                <op>.b_lo, .b_hi, .d  int64  saturate hints
                                max pooling:
                                <op>.arg           int64  which element of its window
                                                          each maximum is
    <run dir>/io.npz            <model input>      int8   the public statement
                                <model output>     int8
    <run dir>/proof.bin         written by `prove`

`export.py` writes the model directory and `run.py` the run directory for a
model of any number of layers. The functions here do the same for one dense
layer given directly, which is what the gadget-level tests use.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sysconfig
import tempfile
import warnings
from pathlib import Path

import numpy as np
from tinygrad import Tensor

from . import quant
from .export import (  # noqa: F401 - re-exported
    ARITHMETIZER,
    FIELD,
    HINT_PARTS,
    SCHEMA_VERSION,
    TENSOR_PARTS,
    LayerValues,
    ModelDescription,
    OpDescription,
    dense_wiring,
    evaluate_ref,
    layer_values,
)
from .chain import Chain
from .quant import DenseLayer, QuantError
from .run import Witness

# Proof parameters are chosen by name. Neither set is claimed to give any
# security level: the first is for tests, and the second is a first draft of
# real parameters that nobody has reviewed. See docs/MEASUREMENTS.md.
INSECURE_TEST_PARAMETERS = "insecure-test"
UNREVIEWED_DRAFT_1_PARAMETERS = "unreviewed-draft-1"

# How a linear layer's products are proved. This is a choice of the proof
# system, made at setup and recorded in the commitment; it is not part of the
# model description.
MATMUL_CHECK = "check"  # the randomized matmul check: one row per input element
MATMUL_ROWS = "rows"  # one table row per scalar multiply
MATMUL_CHOICES = (MATMUL_CHECK, MATMUL_ROWS)

#: verify's exit statuses.
ACCEPTED = 0
NOT_ACCEPTED = 1
USAGE_ERROR = 2

#: Kept under its old name: the values of one dense layer.
DenseWitness = LayerValues


# --------------------------------------------------------------------------
# One dense layer, given directly
# --------------------------------------------------------------------------


def describe_layer(
    layer: DenseLayer, *, name: str = "fc0", input_name: str = "x", output_name: str = "y"
) -> ModelDescription:
    """The description of a model that is one dense layer."""
    linear = layer.linear
    return ModelDescription(
        ops=(
            OpDescription(
                name=name,
                input=input_name,
                output=output_name,
                layer=layer,
                wiring=dense_wiring(linear.n_in, linear.n_out),
            ),
        )
    )


def write_model(model_dir: Path, layer: DenseLayer, **names: str) -> None:
    """Writes the description of a model that is one dense layer."""
    describe_layer(layer, **names).write(model_dir)


def dense_witness_ref(layer: DenseLayer, x: np.ndarray) -> LayerValues:
    """One layer's witness computed by the numpy reference."""
    if x.shape != (layer.linear.n_in,):
        raise QuantError(f"x must have shape ({layer.linear.n_in},), got {x.shape}")
    return evaluate_ref(describe_layer(layer), x)[0]


def dense_witness(layer: DenseLayer, x: Tensor) -> LayerValues:
    """One layer's witness computed by tinygrad, on whatever backend ``x``
    lives on. The remainder and the saturate hints are derived from
    tinygrad's accumulator and quotient."""
    if tuple(x.shape) != (layer.linear.n_in,):
        raise QuantError(f"x must have shape ({layer.linear.n_in},), got {tuple(x.shape)}")
    acc_t = quant.linear_accumulate(x, layer.linear).realize()
    q_t = quant.rescale(acc_t, layer.linear.shift).realize()
    pre_t = quant.saturate(q_t).realize()
    table = quant.identity_table() if layer.table is None else layer.table
    y_t = quant.activation(pre_t, table).realize()
    values = layer_values(
        describe_layer(layer).ops[0],
        x.numpy(),
        acc_t.numpy().astype(np.int64),
        q_t.numpy().astype(np.int64),
    )
    values.pre = pre_t.numpy()
    values.y = y_t.numpy()
    return values


def write_run(run_dir: Path, witness: LayerValues, **names: str) -> None:
    """Writes one inference of a one-layer model: the witness, and the public
    input and output taken from it."""
    description = describe_layer(_placeholder_layer(witness), **names)
    Witness(x=witness.x, layers=[witness]).write(run_dir, description)


def _placeholder_layer(witness: LayerValues) -> DenseLayer:
    """A layer of the right shape, used only for its names when writing a
    one-layer run. Its weights are never read."""
    n_in, n_out = witness.x.shape[0], witness.y.shape[0]
    return DenseLayer(
        linear=quant.LinearParams(
            weight=np.zeros((n_out, n_in), dtype=np.int8),
            bias=np.zeros(n_out, dtype=np.int32),
            shift=1,
        ),
        table=None,
    )


# --------------------------------------------------------------------------
# The prover binary
# --------------------------------------------------------------------------


class ProverError(RuntimeError):
    """The prover binary is missing, cannot run, or failed where it was
    expected to succeed."""


class InsecureParametersWarning(UserWarning):
    """A model was set up with parameters whose proofs can be forged, without
    naming them, or a proof made with them was accepted."""


PROVER_NAME = "tinystark-prover"

# The proof library's backends the prover can compute a proof on. A backend
# is how a commitment and a proof are computed: they are the same bytes
# whichever makes them, and the verifier has none to choose.
BACKEND_SIMD = "simd"
BACKEND_TINYGRAD = "tinygrad"
BACKENDS = (BACKEND_SIMD, BACKEND_TINYGRAD)
# Where a model set up for the tinygrad backend keeps its kernel pack, in
# its directory.
KERNELS_DIR = "kernels"


def default_prover_path() -> Path:
    """Where the prover is: ``TINYSTARK_PROVER`` if it is set; in a copy
    of the repository, the release binary built there; and otherwise the one
    installed with this package."""
    override = os.environ.get("TINYSTARK_PROVER")
    if override:
        return Path(override)
    package = Path(__file__).resolve().parent
    crate = package.parents[1] / "prover"
    if (crate / "Cargo.toml").is_file():
        built = crate / "target" / "release" / PROVER_NAME
        if not built.is_file():
            raise ProverError(
                f"the prover is not built. Run `cargo build --release` in {crate}"
            )
        return built
    return _installed_prover(package)


def _installed_prover(package: Path) -> Path:
    """The program an installer put beside Python's own scripts. Where that
    is depends on how the package was installed, so it is looked for first by
    where the package itself is."""
    places = [
        # <prefix>/lib/pythonX.Y/site-packages/tinystark
        *[parent / "bin" for parent in package.parents[3:4]],
        # pip install --target <directory>
        package.parent / "bin",
        Path(sysconfig.get_path("scripts")),
    ]
    for place in places:
        if (place / PROVER_NAME).is_file():
            return place / PROVER_NAME
    raise ProverError(
        f"the prover, {PROVER_NAME}, is not installed with this package. Looked in "
        + ", ".join(dict.fromkeys(map(str, places)))
        + ". TINYSTARK_PROVER can name it."
    )


class Prover:
    """The three entry points of the prover binary. Each method returns the
    completed process; nothing here interprets a proof.

    ``backend`` names the backend of the proof library that ``setup`` and
    ``prove`` compute on: ``"simd"``, or ``"tinygrad"`` for a prover built
    with it (``docs/TINYGRAD_BACKEND.md``). Left out, it is the prover's own
    choice: what ``TINYSTARK_BACKEND`` says, and the SIMD backend when that
    says nothing. ``kernels`` is the directory of the kernel pack the
    tinygrad backend computes with, which :mod:`tinystark.kernels` writes;
    :func:`setup` with ``backend="tinygrad"`` writes one and names it.
    """

    def __init__(
        self,
        binary: Path | None = None,
        *,
        backend: str | None = None,
        kernels: Path | None = None,
    ) -> None:
        if backend is not None and backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
        if kernels is not None and backend != BACKEND_TINYGRAD:
            raise ValueError("kernels are the tinygrad backend's: backend must be 'tinygrad'")
        self.binary = Path(binary) if binary is not None else default_prover_path()
        self.backend = backend
        self.kernels = Path(kernels) if kernels is not None else None

    def _environment(self) -> dict[str, str] | None:
        """The environment the prover runs in: this process's, with the
        backend and its kernels named where this object names them."""
        if self.backend is None:
            return None
        environment = dict(os.environ)
        environment["TINYSTARK_BACKEND"] = self.backend
        if self.kernels is not None:
            environment["TINYSTARK_KERNEL_PACK"] = str(self.kernels)
        return environment

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            timeout=3600,
            env=self._environment(),
        )
        if result.returncode == -signal.SIGILL:
            # Not an answer about a proof: the program cannot run here.
            raise ProverError(
                f"this processor cannot run {self.binary}: it uses instructions the processor "
                "does not have. The installed prover needs x86-64-v3, which includes AVX2. "
                "Build it on this machine from the repository, and name it in "
                "TINYSTARK_PROVER."
            )
        return result

    def setup(
        self,
        model_dir: Path,
        parameters: str = INSECURE_TEST_PARAMETERS,
        *,
        matmul: str | None = None,
    ) -> subprocess.CompletedProcess:
        """Writes ``<model dir>/commitment.json``.

        ``matmul`` says how each layer's products are proved: ``"check"`` or
        ``"rows"``. Left out, the prover's default is used.
        """
        choice = [] if matmul is None else ["--matmul", matmul]
        return self._run("setup", str(model_dir), "--params", parameters, *choice)

    def prove(
        self, model_dir: Path, *run_dirs: Path, allow_commitment_mismatch: bool = False
    ) -> subprocess.CompletedProcess:
        """Reads each run's ``witness.npz`` and ``io.npz`` and writes its
        ``proof.bin``.

        Given several run directories, the prover prepares the model once and
        proves them in order. It stops at the first run it cannot prove; the
        runs before that one have their proofs.
        """
        if not run_dirs:
            raise ValueError("prove needs at least one run directory")
        flags = ["--allow-commitment-mismatch"] if allow_commitment_mismatch else []
        return self._run("prove", str(model_dir), *map(str, run_dirs), *flags)

    def verify(self, commitment: Path, io: Path, proof: Path) -> subprocess.CompletedProcess:
        """Checks that the committed model, on the public input in ``io``,
        produces the public output in ``io``.

        Exit status 0 means accepted, 1 not accepted, 2 a usage error.
        """
        return self._run("verify", str(commitment), str(io), str(proof))


# --------------------------------------------------------------------------
# The workflow: setup, prove, verify
# --------------------------------------------------------------------------


def _prover_on(
    backend: str | None,
    prover: Prover | None,
    model_dir: Path,
    *,
    write_kernels: bool,
    matmul: str | None = None,
) -> Prover:
    """The prover that computes on ``backend`` for the model in ``model_dir``:
    ``prover`` itself where no backend is named, and otherwise its binary on
    that backend.

    The tinygrad backend computes with the kernel pack in the model's
    directory. ``write_kernels`` says whether to write it now, which is where
    tinygrad's code generator runs, or to ask that it is there. A pack is
    written for the model: the prover says what its constraints are, under
    ``matmul``, and the pack has a kernel for each.
    """
    if backend is None:
        return prover or Prover()
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    binary = prover.binary if prover is not None else None
    if backend != BACKEND_TINYGRAD:
        return Prover(binary, backend=backend)
    # Read only where it is needed: it reaches into tinygrad's code generator.
    from . import kernels

    pack = Path(model_dir) / KERNELS_DIR
    if write_kernels:
        choice = [] if matmul is None else ["--matmul", matmul]
        result = Prover(binary)._run("symbols", str(model_dir), *choice)
        if result.returncode != 0:
            raise ProverError(f"reading the model's constraints failed: {result.stderr.strip()}")
        kernels.write_pack(pack, kernels.parse_structures(result.stdout))
    elif not (pack / kernels.MANIFEST_FILE).is_file():
        raise ProverError(
            f"{model_dir} has no kernels for the tinygrad backend. Set the model up with "
            'backend="tinygrad", which writes them'
        )
    return Prover(binary, backend=backend, kernels=pack)


def setup(
    description: ModelDescription | Chain,
    model_dir: Path,
    *,
    parameters: str | None = None,
    matmul: str = MATMUL_CHECK,
    prover: Prover | None = None,
    backend: str | None = None,
) -> Path:
    """Writes the description to ``model_dir``, computes the model commitment
    and returns the path of ``commitment.json``.

    ``parameters`` names the proof parameters. Left out they are
    ``"insecure-test"``, with a warning: proofs made with those can be
    forged. ``"unreviewed-draft-1"`` is the other set. Neither is claimed to
    give any security level.

    ``matmul`` chooses how each layer's products are proved. Both choices
    prove the same statement; they give different commitments, and a proof
    made under one is not a proof under the other.

    Given a :class:`~tinystark.Chain`, it writes each segment's files
    under ``model_dir/segments/``, sets each up, and writes the chain's
    commitment: a list of the segments' commitments.

    ``backend`` names the backend of the proof library to compute on, as
    :class:`Prover` has it. With ``"tinygrad"``, tinygrad writes the
    backend's kernels into ``model_dir/kernels`` first, among them one for
    each kind of constraint the model's tables have: some fifteen seconds'
    work and a third of a second for each of those, and as long again for
    the system's C compiler, which the prover runs; the commitment is
    computed with them. :func:`prove` and
    :func:`prove_chain` with the same ``backend`` then find them there and
    need no tinygrad. The commitment is the same file whichever backend
    computes it.
    """
    if matmul not in MATMUL_CHOICES:
        raise ValueError(f"matmul must be one of {MATMUL_CHOICES}, not {matmul!r}")
    if parameters is None:
        parameters = INSECURE_TEST_PARAMETERS
        warnings.warn(
            f'setting up with the "{parameters}" parameters, whose proofs can be forged. Name '
            "the parameters to choose them and to silence this: "
            f'parameters="{UNREVIEWED_DRAFT_1_PARAMETERS}" is an unreviewed draft of real ones.',
            InsecureParametersWarning,
            stacklevel=2,
        )
    model_dir = Path(model_dir)
    description.write(model_dir)
    prover = _prover_on(backend, prover, model_dir, write_kernels=True, matmul=matmul)
    result = prover.setup(model_dir, parameters, matmul=matmul)
    if result.returncode != 0:
        raise ProverError(f"setup failed: {result.stderr.strip()}")
    return model_dir / "commitment.json"


def prove_chain(
    model_dir: Path, run_dir: Path, *, prover: Prover | None = None, backend: str | None = None
) -> Path:
    """Proves a chain on the run that :func:`~tinystark.run_chain` wrote
    to ``run_dir``, against the chain set up in ``model_dir``, and returns
    the path of the chain's ``proof.bin``.

    Segment by segment, one in memory at a time. A segment whose proof is
    already there and accepted is not proved again, so a run that stopped
    goes on where it stopped. To prove several runs of one chain, which sets
    each segment up once for all of them, give them all to
    ``Prover().prove(model_dir, *run_dirs)``.

    ``backend`` is as :func:`setup` has it. The proofs are the same bytes
    on any.
    """
    prover = _prover_on(backend, prover, Path(model_dir), write_kernels=False)
    result = prover.prove(Path(model_dir), Path(run_dir))
    if result.returncode != 0:
        raise ProverError(f"prove failed: {result.stderr.strip()}")
    return Path(run_dir) / "proof.bin"


def prove(
    description: ModelDescription,
    witness: Witness,
    model_dir: Path,
    run_dir: Path,
    *,
    prover: Prover | None = None,
    backend: str | None = None,
) -> Path:
    """Writes the witness to ``run_dir``, proves it against the model in
    ``model_dir`` and returns the path of ``proof.bin``.

    ``backend`` is as :func:`setup` has it: with ``"tinygrad"``, the model
    was set up with it, and its kernels are in ``model_dir``. The proof is
    the same bytes on any."""
    run_dir = Path(run_dir)
    witness.write(run_dir, description)
    prover = _prover_on(backend, prover, Path(model_dir), write_kernels=False)
    result = prover.prove(model_dir, run_dir)
    if result.returncode != 0:
        raise ProverError(f"prove failed: {result.stderr.strip()}")
    return run_dir / "proof.bin"


def verify(
    commitment: Path,
    *,
    public_input: np.ndarray,
    public_output: np.ndarray,
    proof: Path,
    prover: Prover | None = None,
) -> bool:
    """Whether the proof shows that the committed model, on ``public_input``,
    produces ``public_output``.

    Needs only the commitment, the two public arrays and the proof. The
    arrays must be int8, but for a model whose input is token ids, whose
    commitment gives the vocabulary's size: its input is integers, which are
    written as int32 if each fits one, and are accepted only if each is at
    least 0 and below that size. The output of a model that ends in an argmax
    is ids too, taken the same way: below the number the argmax chooses
    among, which the commitment gives. They are written to a temporary
    ``io.npz`` under the tensor names the commitment gives.

    If the commitment names the ``"insecure-test"`` parameters, an accepted
    proof comes with an :class:`InsecureParametersWarning`: anyone can forge
    one. Whoever made the commitment chose them, and the caller may not know.

    The commitment is taken as it is. :func:`check_commitment` says whether
    it is the commitment of a given model.

    A chain's commitment and proof are taken the same way: the public input
    and output are the first segment's input and the last segment's output.
    """
    names = json.loads(Path(commitment).read_text())
    first, last = _ends(names)

    def stated(tensor: dict, values: np.ndarray) -> np.ndarray:
        """A tensor as its elements in row-major order. Ids are int32 in
        io.npz: token ids read, or the ids an argmax writes. A cast is made
        only where it changes no value: an id that does not fit stays as it
        is, and is refused."""
        values = np.asarray(values).reshape(-1)
        if "vocab" in tensor and np.issubdtype(values.dtype, np.integer):
            int32 = np.iinfo(np.int32)
            if values.size == 0 or (values.min() >= int32.min and values.max() <= int32.max):
                values = values.astype(np.int32)
        return values

    arrays = {
        first["public_input"]["name"]: stated(first["public_input"], public_input),
        last["public_output"]["name"]: stated(last["public_output"], public_output),
    }
    with tempfile.TemporaryDirectory() as tmp:
        io_path = Path(tmp) / "io.npz"
        np.savez(io_path, **arrays)
        result = (prover or Prover()).verify(Path(commitment), io_path, Path(proof))
    if result.returncode == USAGE_ERROR:
        raise ProverError(f"verify was invoked incorrectly: {result.stderr.strip()}")
    accepted = result.returncode == ACCEPTED
    if accepted and names["parameters"] == INSECURE_TEST_PARAMETERS:
        warnings.warn(
            f'the proof was accepted under the "{INSECURE_TEST_PARAMETERS}" parameters, which '
            "this commitment names. Anyone can forge a proof under them, so it shows nothing.",
            InsecureParametersWarning,
            stacklevel=2,
        )
    return accepted


def _ends(commitment: dict) -> tuple[dict, dict]:
    """The commitments that name a model's public input and output: a
    model's own, or a chain's first and last segments'."""
    if isinstance(commitment, dict) and commitment.get("schema_version") == CHAIN_SCHEMA_VERSION:
        segments = commitment.get("segments")
        if not isinstance(segments, list) or not segments:
            raise ValueError("a chain's commitment has no segments")
        return segments[0], segments[-1]
    return commitment, commitment


#: What a model directory holds before setup.
MODEL_FILES = ("model.json", "weights.npz", "wiring.npz")
#: The ``schema_version`` of a chain's commitment.
CHAIN_SCHEMA_VERSION = 2


def _differences(stated: dict, computed: dict, prefix: str = "") -> list[str]:
    return [
        prefix + key
        for key in sorted(stated.keys() | computed.keys())
        if key not in stated or key not in computed or stated[key] != computed[key]
    ]


def commitment_differences(
    commitment: Path, model_dir: Path, *, prover: Prover | None = None
) -> list[str]:
    """The fields in which a commitment is not the one `setup` computes from
    the model files in ``model_dir``. Empty if it is that commitment.

    Setup runs on a copy of the files, with the proof parameters and the way
    of proving products that the commitment names. A commitment already in
    ``model_dir`` is neither read nor changed.

    For a chain, ``model_dir`` holds the segments, and a difference in a
    segment is named with its place, as ``segments[2].preprocessed_root``.
    """
    stated = json.loads(Path(commitment).read_text())
    chain = isinstance(stated, dict) and stated.get("schema_version") == CHAIN_SCHEMA_VERSION
    parts = stated.get("segments") if chain else [stated]
    if not isinstance(parts, list) or not parts or not all(
        isinstance(p, dict) and isinstance(p.get("tables"), list) for p in parts
    ):
        raise ValueError(f"{commitment} is not a model commitment")
    by_rows = any(
        isinstance(t, dict) and t.get("kind") == "mac" for part in parts for t in part["tables"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        if chain:
            source = Path(model_dir) / "segments"
            for index in range(sum(1 for _ in source.iterdir())):
                name = f"{index:03d}"
                (Path(tmp) / "segments" / name).mkdir(parents=True)
                for file in MODEL_FILES:
                    shutil.copyfile(source / name / file, Path(tmp) / "segments" / name / file)
        else:
            for name in MODEL_FILES:
                shutil.copyfile(Path(model_dir) / name, Path(tmp) / name)
        result = (prover or Prover()).setup(
            Path(tmp),
            str(stated.get("parameters")),
            matmul=MATMUL_ROWS if by_rows else MATMUL_CHECK,
        )
        if result.returncode != 0:
            raise ProverError(f"setup failed: {result.stderr.strip()}")
        computed = json.loads((Path(tmp) / "commitment.json").read_text())
    if not chain or not isinstance(computed.get("segments"), list):
        return _differences(stated, computed)
    found = [key for key in _differences(stated, computed) if key != "segments"]
    if len(parts) != len(computed["segments"]):
        return sorted([*found, "segments"])
    for index, (a, b) in enumerate(zip(parts, computed["segments"])):
        found += _differences(a, b, f"segments[{index}].")
    return sorted(found)


def check_commitment(
    commitment: Path, model_dir: Path, *, prover: Prover | None = None
) -> bool:
    """Whether a commitment is the one of the model in ``model_dir``.

    A proof is about a commitment, and a commitment is a hash. Unless it
    comes from someone the caller trusts, this is what ties it to a model:
    it needs the model's files (``model.json``, ``weights.npz`` and
    ``wiring.npz``, or for a chain those of each segment) and no secret, so
    anyone can run it. On the command line it is
    ``python -m tinystark check-commitment``.

    It says nothing of where the model files themselves come from.
    """
    return not commitment_differences(commitment, model_dir, prover=prover)
