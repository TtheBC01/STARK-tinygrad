"""Proves one inference of an MNIST-scale MLP, end to end.

The model is 784 -> 128 -> 64 -> 10 with ReLU between the layers: the shape
of a small MNIST classifier, about 109,000 weights. The weights here are
random. Nothing is hand-written: the description comes from recording the
model, the witness from running it with tinygrad.

    uv run python examples/mnist_scale_mlp.py [work directory]

The same inference is proved twice: with one table row per scalar multiply,
and with the randomized matmul check, which needs one row per input element.
Both prove the same statement. `cargo run --release --example compare_matmul`
in `prover/` measures the two without the file handling in between.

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

WIDTHS = (784, 128, 64, 10)
#: Rescale shifts, chosen so that the layers' outputs use the int8 range
#: without saturating everywhere.
SHIFTS = (11, 10, 9)


def build_layers(seed: int = 0) -> list[st.DenseLayer]:
    """Random int8 weights and small biases, with ReLU on the hidden layers."""
    rng = np.random.default_rng(seed)
    layers = []
    for k, (n_in, n_out) in enumerate(zip(WIDTHS, WIDTHS[1:])):
        weight = rng.integers(-128, 128, size=(n_out, n_in), dtype=np.int64).astype(np.int8)
        bias = rng.integers(-4096, 4097, size=n_out, dtype=np.int64).astype(np.int32)
        table = st.relu_table() if k + 1 < len(WIDTHS) - 1 else None
        layers.append(
            st.DenseLayer(linear=st.LinearParams(weight=weight, bias=bias, shift=SHIFTS[k]), table=table)
        )
    return layers


def make_model(layers: list[st.DenseLayer]):
    def model(x: Tensor) -> Tensor:
        for layer in layers:
            x = st.linear(x, layer.linear)
            if layer.table is not None:
                x = st.activation(x, layer.table)
        return x

    return model


def main(
    workdir: Path, *, seed: int = 0, device: str | None = None, matmul: str = st.MATMUL_CHECK
) -> dict:
    """Exports, commits, runs, proves and verifies. Returns what happened.

    ``matmul`` chooses how the layers' products are proved: ``"check"`` or
    ``"rows"``.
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
    description = timed("export", lambda: st.export(model, input_shape=(WIDTHS[0],), device=device))
    commitment = timed("setup", lambda: st.setup(description, model_dir, matmul=matmul))

    # Per inference.
    rng = np.random.default_rng(seed + 1)
    x = Tensor(rng.integers(-128, 128, size=WIDTHS[0], dtype=np.int64).astype(np.int8), device=device)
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
        "multiplies": sum(a * b for a, b in zip(WIDTHS, WIDTHS[1:])),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp)
        results = [main(workdir / matmul, matmul=matmul) for matmul in (st.MATMUL_ROWS, st.MATMUL_CHECK)]
        first = results[0]
        print(f"model: {' -> '.join(map(str, WIDTHS))}, {first['multiplies']:,} multiplies")
        print(f"output: {first['output'].tolist()}")
        assert all(np.array_equal(r["output"], first["output"]) for r in results)
        print(f"  {'':<7}" + "".join(f"{r['matmul']:>12}" for r in results))
        for step in first["timings"]:
            print(f"  {step:<7}" + "".join(f"{r['timings'][step]:>10.2f} s" for r in results))
        print(f"  {'proof':<7}" + "".join(f"{r['proof_bytes']:>10,} B" for r in results))
        print("  (insecure test parameters; the first export includes tinygrad's compile)")
        accepted = all(r["accepted"] for r in results)
        print("ACCEPTED" if accepted else "REJECTED")
        sys.exit(0 if accepted else 1)
