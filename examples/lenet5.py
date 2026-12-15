"""Proves one inference of a network with the layers of LeNet-5, end to end.

The model reads a 1 x 32 x 32 image:

    conv 5x5, 1 -> 6 channels, ReLU        6 x 28 x 28
    max pooling 2x2                        6 x 14 x 14
    conv 5x5, 6 -> 16 channels, ReLU       16 x 10 x 10
    max pooling 2x2                        16 x 5 x 5
    dense, 400 -> 120, ReLU
    dense, 120 -> 84, ReLU
    dense, 84 -> 10

That is 7 operations and about 416,000 multiplies. It is LeNet-5 as it is
usually written today: the original subsampled with a scaled average and
used tanh, where this has max pooling and ReLU. The weights are random: this
is the architecture, not a trained classifier.

    uv run python examples/lenet5.py [work directory]

The proof parameters are the insecure test set unless another is asked for.
This shows that the pipeline works and what it costs to run, not that the
result is secure.
"""

from __future__ import annotations

import math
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

from stark_tinygrad.bridge import INSECURE_TEST_PARAMETERS

INPUT_SHAPE = (1, 32, 32)
CLASSES = 10


def build_layers(seed: int = 0) -> dict:
    """Random int8 weights and small biases. Each shift is chosen from the
    layer's fan-in so that its outputs use the int8 range without saturating
    everywhere."""
    rng = np.random.default_rng(seed)

    def shift_for(fan_in):
        return max(1, math.ceil(math.log2(math.sqrt(fan_in) * 85)))

    def conv(c_out, c_in, kernel=5):
        weight = rng.integers(-128, 128, size=(c_out, c_in, kernel, kernel), dtype=np.int64)
        bias = rng.integers(-2048, 2049, size=c_out, dtype=np.int64).astype(np.int32)
        return st.ConvParams(
            weight=weight.astype(np.int8), bias=bias, shift=shift_for(c_in * kernel * kernel)
        )

    def dense(n_out, n_in):
        weight = rng.integers(-128, 128, size=(n_out, n_in), dtype=np.int64).astype(np.int8)
        bias = rng.integers(-2048, 2049, size=n_out, dtype=np.int64).astype(np.int32)
        return st.LinearParams(weight=weight, bias=bias, shift=shift_for(n_in))

    return {
        "conv1": conv(6, 1),
        "conv2": conv(16, 6),
        "fc1": dense(120, 16 * 5 * 5),
        "fc2": dense(84, 120),
        "fc3": dense(CLASSES, 84),
    }


def make_model(layers: dict):
    relu = st.relu_table()

    def model(x: Tensor) -> Tensor:
        h = st.activation(st.conv2d(x, layers["conv1"]), relu)
        h = st.max_pool2d(h, 2)
        h = st.activation(st.conv2d(h, layers["conv2"]), relu)
        h = st.max_pool2d(h, 2)
        h = st.activation(st.linear(st.flatten(h), layers["fc1"]), relu)
        h = st.activation(st.linear(h, layers["fc2"]), relu)
        return st.linear(h, layers["fc3"])

    return model


def main(
    workdir: Path,
    *,
    seed: int = 0,
    device: str | None = None,
    parameters: str = INSECURE_TEST_PARAMETERS,
) -> dict:
    """Exports, commits, runs, proves and verifies. Returns what happened."""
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
    commitment = timed("setup", lambda: st.setup(description, model_dir, parameters=parameters))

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
        "parameters": parameters,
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
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp))
        kinds = [op.kind for op in result["description"].ops]
        print(
            f"{len(kinds)} operations: {kinds.count('conv2d')} convolutions, "
            f"{kinds.count('max_pool2d')} max poolings, {kinds.count('linear')} dense"
        )
        print(f"output: {result['output'].tolist()}")
        for step, seconds in result["timings"].items():
            print(f"  {step:<7}{seconds:8.2f} s")
        print(f"  proof  {result['proof_bytes']:>8,} bytes ({result['parameters']} parameters)")
        print("ACCEPTED" if result["accepted"] else "REJECTED")
        sys.exit(0 if result["accepted"] else 1)
