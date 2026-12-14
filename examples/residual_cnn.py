"""Proves one inference of a small convolutional network with a residual
connection, end to end.

The model reads a 1 x 16 x 16 image:

    conv 3x3, 1 -> 8 channels, ReLU
    conv 3x3, 8 -> 8 channels            \\  the residual block: the second
    add the first convolution's output   /  convolution's output plus its input
    ReLU
    conv 3x3, stride 2, 8 -> 16 channels, ReLU
    dense, 1024 -> 10

The weights are random. Nothing is hand-written: the description comes from
recording the model, the witness from running it with tinygrad.

    uv run python examples/residual_cnn.py [work directory]

The proof parameters are the insecure test set. This shows that the pipeline
works and what it costs to run, not that the result is secure.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor

try:
    import stark_tinygrad as st
except ModuleNotFoundError:
    # The package is not installed into the environment yet: it is imported
    # straight from the repository's python/ directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    import stark_tinygrad as st

INPUT_SHAPE = (1, 16, 16)
CLASSES = 10


def build_layers(seed: int = 0) -> dict:
    """Random int8 weights and small biases. The shifts are chosen so that
    the layers' outputs use the int8 range without saturating everywhere."""
    rng = np.random.default_rng(seed)

    def conv(c_out, c_in, shift, stride=1):
        weight = rng.integers(-128, 128, size=(c_out, c_in, 3, 3), dtype=np.int64).astype(np.int8)
        bias = rng.integers(-2048, 2049, size=c_out, dtype=np.int64).astype(np.int32)
        return st.ConvParams(weight=weight, bias=bias, shift=shift, stride=stride, padding=1)

    fc_weight = rng.integers(-128, 128, size=(CLASSES, 16 * 8 * 8), dtype=np.int64).astype(np.int8)
    fc_bias = rng.integers(-4096, 4097, size=CLASSES, dtype=np.int64).astype(np.int32)
    return {
        "stem": conv(8, 1, 8),
        "block": conv(8, 8, 10),
        "down": conv(16, 8, 10, stride=2),
        "fc": st.LinearParams(weight=fc_weight, bias=fc_bias, shift=10),
    }


def make_model(layers: dict):
    relu = st.relu_table()

    def model(x: Tensor) -> Tensor:
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        r = st.conv2d(h, layers["block"])
        h = st.activation(st.add(r, h), relu)  # the residual connection
        h = st.activation(st.conv2d(h, layers["down"]), relu)
        return st.linear(st.flatten(h), layers["fc"])

    return model


def multiplies(layers: dict) -> int:
    """Scalar multiplies in one inference, counting padding as a multiply."""
    return (
        layers["stem"].matrix.size * 16 * 16
        + layers["block"].matrix.size * 16 * 16
        + layers["down"].matrix.size * 8 * 8
        + layers["fc"].weight.size
    )


def main(
    workdir: Path, *, seed: int = 0, device: str | None = None, matmul: str = st.MATMUL_CHECK
) -> dict:
    """Exports, commits, runs, proves and verifies. Returns what happened.

    ``matmul`` chooses how the dense layer's products are proved. The
    convolutions are always proved with the matmul check.
    """
    workdir = Path(workdir)
    model_dir, run_dir = workdir / "model", workdir / "run"
    layers = build_layers(seed)
    model = make_model(layers)
    timings = {}

    def timed(name, fn):
        start = time.perf_counter()
        result = fn()
        timings[name] = time.perf_counter() - start
        return result

    # Once per model.
    description = timed("export", lambda: st.export(model, input_shape=INPUT_SHAPE, device=device))
    commitment = timed("setup", lambda: st.setup(description, model_dir, matmul=matmul))

    # Per inference.
    rng = np.random.default_rng(seed + 1)
    image = rng.integers(-128, 128, size=INPUT_SHAPE, dtype=np.int64).astype(np.int8)
    x = Tensor(image, device=device)
    y, witness = timed("run", lambda: st.run(model, x, description))
    proof = timed("prove", lambda: st.prove(description, witness, model_dir, run_dir))

    # Anywhere: only the commitment, the public input and output, and the proof.
    accepted = timed(
        "verify",
        lambda: st.verify(commitment, public_input=x.numpy(), public_output=y.numpy(), proof=proof),
    )
    return {
        "matmul": matmul,
        "accepted": accepted,
        "description": description,
        "witness": witness,
        "input": x.numpy(),
        "output": y.numpy(),
        "commitment": commitment,
        "proof": proof,
        "model_dir": model_dir,
        "run_dir": run_dir,
        "timings": timings,
        "proof_bytes": proof.stat().st_size,
        "multiplies": multiplies(layers),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp))
        shapes = result["description"].shapes
        print("tensors: " + ", ".join(f"{name} {shape}" for name, shape in shapes.items()))
        print(f"{result['multiplies']:,} multiplies")
        print(f"output: {result['output'].tolist()}")
        for step, seconds in result["timings"].items():
            print(f"  {step:<7}{seconds:8.2f} s")
        print(f"  proof  {result['proof_bytes']:>8,} bytes (insecure test parameters)")
        print("ACCEPTED" if result["accepted"] else "REJECTED")
        sys.exit(0 if result["accepted"] else 1)
