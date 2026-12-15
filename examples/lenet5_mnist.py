"""Proves inferences of a trained LeNet-5 on MNIST digits, end to end.

The model is the one `examples/train_lenet5_mnist.py` trained and quantized,
stored in `examples/models/lenet5_mnist.npz`:

    conv 5x5, 1 -> 6 channels, padding 2, ReLU     6 x 28 x 28
    max pooling 2x2                                6 x 14 x 14
    conv 5x5, 6 -> 16 channels, ReLU               16 x 10 x 10
    max pooling 2x2                                16 x 5 x 5
    dense, 400 -> 120, ReLU
    dense, 120 -> 84, ReLU
    dense, 84 -> 10                                the ten scores

A digit is a 28 x 28 image of bytes. The model reads each byte halved, which
is an int8 from 0 to 127, and the digit it names is the largest of its ten
scores. What a proof states is: the committed model, on this image, produces
these ten scores. Which digit that is, and whether it is right, follow from
the scores; they are not part of the proof.

    uv run python examples/lenet5_mnist.py [work directory] [--download]

The digits are MNIST's test set, read from tinygrad's download cache. If it
is not there, nothing is fetched unless `--download` is given.

The proof parameters are the insecure test set unless another is asked for.
This shows that the pipeline works on a trained model, not that the result
is secure.
"""

from __future__ import annotations

import hashlib
import json
import struct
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

from stark_tinygrad.bridge import INSECURE_TEST_PARAMETERS, Prover

MODEL_PATH = Path(__file__).resolve().parent / "models" / "lenet5_mnist.npz"
FACTS_PATH = MODEL_PATH.with_suffix(".json")
INPUT_SHAPE = (1, 28, 28)
#: The scale of the model's input: a halved byte `x` stands for `x / 128`.
INPUT_SCALE = 7
LAYERS = ("conv1", "conv2", "fc1", "fc2", "fc3")

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------


def mnist_cache_path(file: str) -> Path:
    """Where tinygrad keeps a file of MNIST once it has fetched it."""
    from tinygrad.helpers import _ensure_downloads_dir

    name = hashlib.md5((MNIST_URL + file).encode()).hexdigest() + ".gunzip"
    return Path(_ensure_downloads_dir()) / name


def load_mnist(*, download: bool = False) -> dict[str, np.ndarray] | None:
    """MNIST as numpy arrays: images uint8 of shape (n, 1, 28, 28), labels
    uint8 of shape (n,). Read from tinygrad's download cache.

    Returns None if the files are not there and ``download`` is not set.
    Nothing is ever fetched without ``download``.
    """
    paths = {key: mnist_cache_path(file) for key, file in MNIST_FILES.items()}
    if not all(path.is_file() for path in paths.values()):
        if not download:
            return None
        from tinygrad.nn.datasets import mnist

        mnist()  # fetches the four files into the cache
    data = {}
    for key, path in paths.items():
        raw = path.read_bytes()
        magic, count = struct.unpack(">II", raw[:8])
        if key.endswith("images"):
            if magic != 2051 or len(raw) != 16 + count * 784:
                raise ValueError(f"{path} is not an MNIST image file")
            data[key] = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 1, 28, 28)
        else:
            if magic != 2049 or len(raw) != 8 + count:
                raise ValueError(f"{path} is not an MNIST label file")
            data[key] = np.frombuffer(raw, dtype=np.uint8, offset=8)
    return data


def preprocess(pixels: np.ndarray) -> np.ndarray:
    """The model's input for images of bytes: each byte halved, as int8."""
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8:
        raise ValueError("an image is an array of bytes")
    return (pixels >> 1).astype(np.int8)


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


def save_layers(path: Path, layers: dict) -> None:
    """Writes the quantized model: for each layer its int8 weight, its int32
    bias and its shift."""
    arrays = {}
    for name in LAYERS:
        params = layers[name]
        arrays[f"{name}.weight"] = params.weight
        arrays[f"{name}.bias"] = params.bias
        arrays[f"{name}.shift"] = np.array(params.shift, dtype=np.int64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_layers(path: Path = MODEL_PATH) -> dict:
    """Reads the quantized model. Building the parameters checks them
    against the spec, so a file that loads is a model that can be proved."""
    with np.load(path) as archive:
        if set(archive.files) != {f"{n}.{part}" for n in LAYERS for part in ("weight", "bias", "shift")}:
            raise ValueError(f"{path} does not hold the layers of this model")
        arrays = {key: archive[key] for key in archive.files}

    def part(name, what):
        return arrays[f"{name}.{what}"]

    layers = {}
    for name in LAYERS:
        weight, bias, shift = part(name, "weight"), part(name, "bias"), int(part(name, "shift"))
        if name == "conv1":
            layers[name] = st.ConvParams(weight, bias, shift, padding=2)
        elif name == "conv2":
            layers[name] = st.ConvParams(weight, bias, shift)
        else:
            layers[name] = st.LinearParams(weight, bias, shift)
    expected = [(6, 1, 5, 5), (16, 6, 5, 5), (120, 400), (84, 120), (10, 84)]
    if [layers[name].weight.shape for name in LAYERS] != expected:
        raise ValueError(f"{path} does not hold LeNet-5's weights")
    return layers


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


def forward_batch(layers: dict, x: np.ndarray) -> np.ndarray:
    """The model's ten scores for a batch of inputs, in numpy integers.

    This is for measuring accuracy over thousands of images, where running
    the model one image at a time would take minutes. It is a separate
    implementation of the same integer arithmetic, a batch at a time, and a
    test holds it against the model itself, image by image.

    ``x`` is int8 of shape (n, 1, 28, 28); the result is int8 of shape
    (n, 10).
    """
    if x.dtype != np.int8 or x.shape[1:] != INPUT_SHAPE:
        raise ValueError("a batch is int8 of shape (n, 1, 28, 28)")

    def rescale(acc, shift):
        # On signed integers >> is an arithmetic shift, which floors.
        return np.clip((acc + (1 << (shift - 1))) >> shift, -128, 127)

    def conv(h, params):
        pad = params.padding[0]
        h = np.pad(h, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(h, params.kernel, axis=(2, 3))
        # Every window against every output channel's kernel: sum over the
        # windows' channel and their two kernel axes.
        acc = np.tensordot(windows, params.weight.astype(np.int64), axes=([1, 4, 5], [1, 2, 3]))
        acc = acc.transpose(0, 3, 1, 2) + params.bias.astype(np.int64)[None, :, None, None]
        return rescale(acc, params.shift)

    def pool(h):
        n, c, height, width = h.shape
        return h.reshape(n, c, height // 2, 2, width // 2, 2).max(axis=(3, 5))

    def dense(h, params):
        acc = h @ params.weight.astype(np.int64).T + params.bias.astype(np.int64)
        return rescale(acc, params.shift)

    out = []
    for start in range(0, len(x), 1000):
        h = x[start : start + 1000].astype(np.int64)
        h = pool(np.maximum(conv(h, layers["conv1"]), 0))
        h = pool(np.maximum(conv(h, layers["conv2"]), 0))
        h = np.maximum(dense(h.reshape(len(h), -1), layers["fc1"]), 0)
        h = np.maximum(dense(h, layers["fc2"]), 0)
        out.append(dense(h, layers["fc3"]))
    return np.concatenate(out).astype(np.int8)


def digit(scores: np.ndarray) -> int:
    """The digit a vector of ten scores names: the first largest."""
    return int(np.argmax(scores))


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
    verifies it on each image. ``images`` is bytes of shape (n, 1, 28, 28).
    Returns what happened."""
    workdir = Path(workdir)
    model_dir = workdir / "model"
    layers = load_layers()
    model = make_model(layers)
    timings = {}

    def timed(name, fn):
        start = time.perf_counter()
        result = fn()
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
        return result

    # Once per model.
    description = timed("export", lambda: st.export(model, input_shape=INPUT_SHAPE, device=device))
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
        "digits": [digit(y) for y in outputs],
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
    data = load_mnist(download="--download" in sys.argv[1:])
    if data is None:
        print("MNIST is not in tinygrad's download cache. Run again with --download to fetch it.")
        sys.exit(2)
    facts = json.loads(FACTS_PATH.read_text())
    print(
        f"trained LeNet-5: {facts['int8_test_accuracy']:.2%} of MNIST's test set right in "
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
            f"  digit {k}: label {result['labels'][k]}, model says {result['digits'][k]}, "
            f"proof {result['proof_bytes'][k]:,} bytes, {verdict}"
        )
    timings = result["timings"]
    print(f"  export {timings['export']:.2f} s and setup {timings['setup']:.2f} s, once")
    for step in ("run", "prove", "verify"):
        print(f"  {step:<7}{timings[step] / count:8.3f} s a digit")
    print(f"  ({result['parameters']} parameters)")
    sys.exit(0 if all(result["accepted"]) else 1)
