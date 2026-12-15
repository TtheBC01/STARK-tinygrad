"""Proves inferences of a trained MobileNet on CIFAR-10 images, end to end.

The model is the one `examples/train_mobilenet_cifar10.py` trained and
quantized, stored in `examples/models/mobilenet_cifar10/`. It has the blocks
of MobileNetV2 at the size of CIFAR-10's images, with ReLU for ReLU6:

    conv 3x3, 3 -> 32 channels, ReLU
    eleven inverted residual blocks, up to 96 channels:
        conv 1x1 to more channels, ReLU
        depthwise conv 3x3: each channel on its own, ReLU
        conv 1x1 to fewer channels
        add the block's input, where the shape is the same
    conv 1x1, 96 -> 256 channels, ReLU
    global average pooling, 256 x 8 x 8 -> 256
    dense, 256 -> 10                        the ten scores

Nothing here says so: the network is written down once, in the training
script, in real numbers. What is stored is what `st.quantize` made of it,
and `st.load_quantized` reads any such model.

An image is read as the ResNet-20 example reads it: 3 x 32 x 32 bytes, each
less 128. What a proof states is: the committed model, on this image,
produces these ten scores.

    uv run python examples/mobilenet_cifar10.py [work directory] [--download]

The images are CIFAR-10's test set, read from tinygrad's download cache. If
it is not there, nothing is fetched unless `--download` is given.

The proof parameters are the insecure test set unless another is asked for.
This shows that the pipeline works on a trained model, not that the result
is secure.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resnet20_cifar10 as resnet  # noqa: E402  (the data, and how an image is read)

import stark_tinygrad as st  # noqa: E402  (resnet20_cifar10 has put it on the path)
from stark_tinygrad.bridge import INSECURE_TEST_PARAMETERS, Prover  # noqa: E402

#: A model as `Quantized.save` writes it.
MODEL_PATH = Path(__file__).resolve().parent / "models" / "mobilenet_cifar10"
FACTS_PATH = MODEL_PATH.with_suffix(".json")


# --------------------------------------------------------------------------
# Proving
# --------------------------------------------------------------------------


def main(
    workdir: Path,
    *,
    images: np.ndarray,
    labels: np.ndarray | None = None,
    device: str | None = None,
    parameters: str = INSECURE_TEST_PARAMETERS,
) -> dict:
    """Exports and commits the trained model once, then runs, proves and
    verifies it on each image. ``images`` is bytes of shape (n, 3, 32, 32).
    Returns what happened."""
    workdir = Path(workdir)
    model_dir = workdir / "model"
    timings = {}

    def timed(name, fn):
        start = time.perf_counter()
        result = fn()
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
        return result

    # Once per model. Loading it exports it.
    quantized = timed("load", lambda: st.load_quantized(MODEL_PATH, device=device))
    description, model = quantized.description, quantized.model
    commitment = timed("setup", lambda: st.setup(description, model_dir, parameters=parameters))

    # Per inference: run each image, then prove them all with one call, which
    # prepares the model once.
    inputs = resnet.preprocess(images)
    run_dirs, outputs = [], []
    for k, x in enumerate(inputs):
        y, witness = timed("run", lambda: st.run(model, Tensor(x, device=device), description))
        run_dir = workdir / f"run{k}"
        witness.write(run_dir, description)
        run_dirs.append(run_dir)
        outputs.append(y.numpy())
    proved = timed("prove", lambda: Prover().prove(model_dir, *run_dirs))
    if proved.returncode != 0:
        raise RuntimeError(f"prove failed: {proved.stderr.strip()}")

    # Anywhere: only the commitment, the public input and output, and the proof.
    proofs = [run_dir / "proof.bin" for run_dir in run_dirs]
    accepted = [
        timed(
            "verify",
            lambda: st.verify(commitment, public_input=x, public_output=y, proof=proof),
        )
        for x, y, proof in zip(inputs, outputs, proofs)
    ]
    return {
        "parameters": parameters,
        "accepted": accepted,
        "quantized": quantized,
        "description": description,
        "inputs": inputs,
        "outputs": outputs,
        "classes": [resnet.named_class(y) for y in outputs],
        "labels": None if labels is None else [int(label) for label in labels],
        "commitment": commitment,
        "proofs": proofs,
        "model_dir": model_dir,
        "run_dirs": run_dirs,
        "timings": timings,
        "proof_bytes": [proof.stat().st_size for proof in proofs],
    }


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--download"]
    data = resnet.load_cifar10(download="--download" in sys.argv[1:])
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        sys.exit(2)
    facts = json.loads(FACTS_PATH.read_text())
    print(
        f"trained MobileNet: {facts['int8_test_accuracy']:.2%} of CIFAR-10's test set right in "
        f"int8, {facts['float_test_accuracy']:.2%} before quantization"
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = main(
            Path(arguments[0]) if arguments else Path(tmp),
            images=data["test_images"][:8],
            labels=data["test_labels"][:8],
        )
    count = len(result["accepted"])
    for k in range(count):
        verdict = "ACCEPTED" if result["accepted"][k] else "REJECTED"
        print(
            f"  image {k}: labelled {resnet.CLASSES[result['labels'][k]]}, model says "
            f"{resnet.CLASSES[result['classes'][k]]}, proof {result['proof_bytes'][k]:,} bytes, {verdict}"
        )
    timings = result["timings"]
    print(f"  load {timings['load']:.2f} s and setup {timings['setup']:.2f} s, once")
    for step in ("run", "prove", "verify"):
        print(f"  {step:<7}{timings[step] / count:8.3f} s an image")
    print(f"  ({result['parameters']} parameters)")
    sys.exit(0 if all(result["accepted"]) else 1)
