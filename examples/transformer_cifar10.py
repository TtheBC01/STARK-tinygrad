"""Proves inferences of a trained transformer on CIFAR-10 images, end to end.

There are two models, which `examples/train_transformer_cifar10.py` trained
and quantized. They are stored in `examples/models/transformer_cifar10/` and
`examples/models/transformer_ln_cifar10/`, and are one small vision
transformer with two kinds of normalization:

    two 3x3 convolutions with stride 2, ReLU between them: 64 tokens, one
        for each place of an 8 x 8 grid, of 128 channels
    six blocks of:
        a depthwise 3x3 convolution, added to its input: where a token is
        queries, keys and values, in four heads
        the attention scores, softmax, the average of the values it gives,
            and a linear layer, added to the input
        a linear layer to 256 channels, GELU, a linear layer back, added to
            the input
    the mean over the tokens, and a dense layer to the ten scores

A linear layer applied to every token is a 1x1 convolution. Before each
attention, before each pair of linear layers and before the mean, the tokens
are normalized:

* The first model was trained with batch normalization, which is folded into
  the layers that read it. Nothing of it is left to prove.
* The second has layer normalization, as nearly every transformer does. It
  divides by a standard deviation that depends on the token, and is proved.

What a proof states is: the committed model, on this image, produces these
ten scores. The products in it are of two kinds. Most are of a computed
tensor with the model's weights. Those of attention are of two computed
tensors, and the softmax divides by a number that depends on the image.

    uv run python examples/transformer_cifar10.py [work directory] [--layer-norm] [--download]

Without `--layer-norm` it is the first model.

The images are CIFAR-10's test set, read from tinygrad's download cache. If
it is not there, nothing is fetched unless `--download` is given.

The proof parameters are the insecure test set unless another is asked for.
This shows that the pipeline works on a trained transformer, not that the
result is secure.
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
import resnet20_cifar10 as resnet  # noqa: E402

import stark_tinygrad as st  # noqa: E402  (resnet20_cifar10 has put it on the path)
from stark_tinygrad.bridge import INSECURE_TEST_PARAMETERS, Prover  # noqa: E402
from stark_tinygrad.evaluate import model_from_steps  # noqa: E402
from stark_tinygrad.export import read_layers  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent / "models" / "transformer_cifar10"
FACTS_PATH = MODEL_PATH.with_suffix(".json")
LAYER_NORM_MODEL_PATH = MODEL_PATH.with_name("transformer_ln_cifar10")
LAYER_NORM_FACTS_PATH = LAYER_NORM_MODEL_PATH.with_suffix(".json")

CHANNELS = 128
HEADS = 4
DEPTH = 6
HIDDEN = 256
#: The tokens are the places of a grid this many to a side.
GRID = 8


def load_model(path: Path | None = None, *, device: str | None = None):
    """A stored model, the first unless told: a function made of the package's layer functions,
    and its description. The layers are checked against the spec as they are
    read, and exporting checks the model against what tinygrad computes."""
    input_shape, entries = read_layers(MODEL_PATH if path is None else path)
    index = {"t0": 0} | {entry["output"]: k + 1 for k, entry in enumerate(entries)}
    steps = [(entry["layer"], tuple(index[name] for name in entry["inputs"])) for entry in entries]
    model = model_from_steps(steps)
    return model, st.export(model, input_shape, device=device)


def main(
    workdir: Path,
    *,
    images: np.ndarray,
    labels: np.ndarray | None = None,
    path: Path | None = None,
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
    model, description = timed("load", lambda: load_model(path, device=device))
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
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    layer_norm = "--layer-norm" in sys.argv[1:]
    data = resnet.load_cifar10(download="--download" in sys.argv[1:])
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        sys.exit(2)
    facts = json.loads((LAYER_NORM_FACTS_PATH if layer_norm else FACTS_PATH).read_text())
    print(
        f"trained transformer, {facts['training']['normalization']}: "
        f"{facts['int8_test_accuracy']:.2%} of CIFAR-10's test set right in "
        f"int8, {facts['float_test_accuracy']:.2%} before quantization"
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = main(
            Path(arguments[0]) if arguments else Path(tmp),
            images=data["test_images"][:8],
            labels=data["test_labels"][:8],
            path=LAYER_NORM_MODEL_PATH if layer_norm else MODEL_PATH,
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
