"""Proves one inference of a network with the layers of ResNet-20, end to
end.

The model reads a 3 x 32 x 32 image, as CIFAR-10 images are:

    conv 3x3, 3 -> 16 channels, ReLU
    three stages of three residual blocks, at 16, 32 and 64 channels:
        conv 3x3, ReLU
        conv 3x3
        add the block's input, ReLU
      the first block of the second and third stage halves the image with a
      stride of 2, and its input reaches the add through a 1x1 convolution
      with the same stride
    global average pooling, 64 x 8 x 8 -> 64
    dense, 64 -> 10

That is 32 operations and 41 million multiplies. The weights are random:
this is the architecture, not a trained classifier, and there is no batch
normalization, which a trained network would have folded into its
convolutions. The original network pads its shortcuts with zeros where this
one uses a 1x1 convolution.

    uv run python examples/resnet20.py [work directory]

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

CLASSES = 10


def build_layers(seed: int = 0, *, blocks: int = 3, width: int = 16) -> dict:
    """Random int8 weights and small biases. Each shift is chosen from the
    layer's fan-in so that its outputs use the int8 range without saturating
    everywhere."""
    rng = np.random.default_rng(seed)

    def conv(c_out, c_in, kernel=3, stride=1):
        fan_in = c_in * kernel * kernel
        weight = rng.integers(-128, 128, size=(c_out, c_in, kernel, kernel), dtype=np.int64)
        bias = rng.integers(-2048, 2049, size=c_out, dtype=np.int64).astype(np.int32)
        return st.ConvParams(
            weight=weight.astype(np.int8),
            bias=bias,
            shift=max(1, math.ceil(math.log2(math.sqrt(fan_in) * 85))),
            stride=stride,
            padding=kernel // 2,
        )

    layers = {"stem": conv(width, 3), "stages": []}
    channels = width
    for stage in range(3):
        stage_blocks = []
        for block in range(blocks):
            shrink = stage > 0 and block == 0
            out = 2 * channels if shrink else channels
            stage_blocks.append(
                {
                    "first": conv(out, channels, stride=2 if shrink else 1),
                    "second": conv(out, out),
                    "shortcut": conv(out, channels, kernel=1, stride=2) if shrink else None,
                }
            )
            channels = out
        layers["stages"].append(stage_blocks)
    fc_weight = rng.integers(-128, 128, size=(CLASSES, channels), dtype=np.int64).astype(np.int8)
    fc_bias = rng.integers(-2048, 2049, size=CLASSES, dtype=np.int64).astype(np.int32)
    layers["fc"] = st.LinearParams(weight=fc_weight, bias=fc_bias, shift=9)
    return layers


def make_model(layers: dict):
    relu = st.relu_table()

    def model(x: Tensor) -> Tensor:
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        for stage in layers["stages"]:
            for block in stage:
                r = st.activation(st.conv2d(h, block["first"]), relu)
                r = st.conv2d(r, block["second"])
                if block["shortcut"] is not None:
                    h = st.conv2d(h, block["shortcut"])
                h = st.activation(st.add(r, h), relu)
        # Global average pooling: the kernel is the whole feature map.
        h = st.avg_pool2d(h, (int(h.shape[1]), int(h.shape[2])))
        return st.linear(st.flatten(h), layers["fc"])

    return model


def main(
    workdir: Path,
    *,
    seed: int = 0,
    device: str | None = None,
    blocks: int = 3,
    width: int = 16,
    size: int = 32,
    parameters: str = INSECURE_TEST_PARAMETERS,
) -> dict:
    """Exports, commits, runs, proves and verifies. Returns what happened.

    ``blocks``, ``width`` and ``size`` make a smaller or larger network of
    the same shape: residual blocks to a stage, channels in the first stage,
    and the side of the image, which must be a multiple of 4.
    """
    workdir = Path(workdir)
    model_dir, run_dir = workdir / "model", workdir / "run"
    input_shape = (3, size, size)
    layers = build_layers(seed, blocks=blocks, width=width)
    model = make_model(layers)
    timings = {}

    def timed(name, fn):
        start = time.perf_counter()
        result = fn()
        timings[name] = time.perf_counter() - start
        return result

    # Once per model.
    description = timed("export", lambda: st.export(model, input_shape=input_shape, device=device))
    commitment = timed("setup", lambda: st.setup(description, model_dir, parameters=parameters))

    # Per inference.
    rng = np.random.default_rng(seed + 1)
    image = rng.integers(-128, 128, size=input_shape, dtype=np.int64).astype(np.int8)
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
        description = result["description"]
        kinds = [op.kind for op in description.ops]
        print(
            f"{len(kinds)} operations: {kinds.count('conv2d')} convolutions "
            f"(one of them the pooling), {kinds.count('add')} adds, "
            f"{kinds.count('linear')} dense"
        )
        print(f"output: {result['output'].tolist()}")
        for step, seconds in result["timings"].items():
            print(f"  {step:<7}{seconds:8.2f} s")
        print(f"  proof  {result['proof_bytes']:>8,} bytes ({result['parameters']} parameters)")
        print("ACCEPTED" if result["accepted"] else "REJECTED")
        sys.exit(0 if result["accepted"] else 1)
