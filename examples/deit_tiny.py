"""Proves what a pre-trained DeiT-Tiny says of a photograph, end to end.

DeiT-Tiny is a vision transformer that Facebook AI trained on ImageNet: 5.7
million weights, twelve blocks, 224 x 224 images, 1,000 classes
(https://github.com/facebookresearch/deit). Nothing here was trained for this
project. `examples/quantize_deit_tiny.py` turned the published weights into
the int8 model in `examples/models/deit_tiny/`, with `st.quantize`.

What a proof states is: the committed model, on this image, produces these
1,000 scores.

    uv run --with pillow examples/deit_tiny.py photo.jpg ... [--draft]

Each photograph is resized and its middle cut out as the model's authors did.
That is done here and is not proved: the proof is about the 224 x 224 pixels.
Pillow reads the photographs, and nothing else here needs it.

Proving takes about 13 GB of memory.

The proof parameters are the insecure test set, or with `--draft` the
unreviewed draft. This shows that the pipeline works on a model other people
use, not that the result is secure.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import stark_tinygrad as st  # noqa: E402
from stark_tinygrad.bridge import INSECURE_TEST_PARAMETERS, Prover  # noqa: E402

#: A model as `Quantized.save` writes it.
MODEL_PATH = Path(__file__).resolve().parent / "models" / "deit_tiny"
FACTS_PATH = MODEL_PATH.with_suffix(".json")
DRAFT_PARAMETERS = "unreviewed-draft-1"

SIDE = 224
INPUT_SHAPE = (3, SIDE, SIDE)
CLASSES = 1000
#: The scale of the model's input: a byte `p` is read as `p - 128`, which
#: stands for `(p - 128) / 128`.
INPUT_SCALE = 7
#: How large an image is made before its middle is cut out, as the published
#: model's settings have it: 224 over 0.9, on the shorter side.
RESIZED = 248
#: The ten of ImageNet's classes that Imagenette has, by their numbers.
NAMES = {
    0: "tench",
    217: "English springer",
    482: "cassette player",
    491: "chain saw",
    497: "church",
    566: "French horn",
    569: "garbage truck",
    571: "gas pump",
    574: "golf ball",
    701: "parachute",
}


def read_image(file) -> np.ndarray:
    """A photograph, from a path or an open file, as bytes of shape
    (3, 224, 224)."""
    from PIL import Image

    with Image.open(file) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = RESIZED / min(width, height)
        size = (round(width * scale), round(height * scale))
        image = image.resize(size, Image.Resampling.BICUBIC)
        left, top = (size[0] - SIDE) // 2, (size[1] - SIDE) // 2
        image = image.crop((left, top, left + SIDE, top + SIDE))
        return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)


def preprocess(images: np.ndarray) -> np.ndarray:
    """Bytes as the int8 network reads them."""
    if images.dtype != np.uint8 or images.shape[-3:] != INPUT_SHAPE:
        raise ValueError(f"images are bytes of shape (n, 3, {SIDE}, {SIDE})")
    return (images.astype(np.int16) - 128).astype(np.int8)


def named(label: int) -> str:
    return NAMES.get(label, f"class {label}")


def main(
    workdir: Path,
    *,
    images: np.ndarray,
    device: str | None = None,
    parameters: str = INSECURE_TEST_PARAMETERS,
) -> dict:
    """Exports and commits the model once, then runs, proves and verifies it
    on each image. ``images`` is bytes of shape (n, 3, 224, 224). Returns what
    happened."""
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
    model, description = quantized.model, quantized.description
    commitment = timed("setup", lambda: st.setup(description, model_dir, parameters=parameters))

    # Per inference: run each image, then prove them all with one call, which
    # prepares the model once.
    inputs = preprocess(images)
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
        "description": description,
        "inputs": inputs,
        "outputs": outputs,
        "classes": [int(y.argmax()) for y in outputs],
        "commitment": commitment,
        "proofs": proofs,
        "timings": timings,
        "proof_bytes": [proof.stat().st_size for proof in proofs],
    }


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not files:
        print("usage: uv run --with pillow examples/deit_tiny.py photo.jpg ... [--draft]")
        sys.exit(2)
    facts = json.loads(FACTS_PATH.read_text())
    print(
        f"DeiT-Tiny: {facts['int8_accuracy']:.2%} of Imagenette's validation images right in "
        f"int8, {facts['float_accuracy']:.2%} before quantization"
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = main(
            Path(tmp),
            images=np.stack([read_image(file) for file in files]),
            parameters=DRAFT_PARAMETERS if "--draft" in sys.argv[1:] else INSECURE_TEST_PARAMETERS,
        )
    for file, label, size, accepted in zip(
        files, result["classes"], result["proof_bytes"], result["accepted"]
    ):
        verdict = "ACCEPTED" if accepted else "REJECTED"
        print(f"  {file}: {named(label)}, proof {size:,} bytes, {verdict}")
    timings = result["timings"]
    print(f"  load {timings['load']:.2f} s and setup {timings['setup']:.2f} s, once")
    for step in ("run", "prove", "verify"):
        print(f"  {step:<7}{timings[step] / len(files):8.3f} s an image")
    print(f"  ({result['parameters']} parameters)")
    sys.exit(0 if all(result["accepted"]) else 1)
