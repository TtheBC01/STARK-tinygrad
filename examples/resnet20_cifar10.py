"""Proves inferences of a trained ResNet-20 on CIFAR-10 images, end to end.

The model is the one `examples/train_resnet20_cifar10.py` trained and
quantized, stored in `examples/models/resnet20_cifar10.npz`:

    conv 3x3, 3 -> 16 channels, ReLU
    three stages of three residual blocks, at 16, 32 and 64 channels:
        conv 3x3, ReLU
        conv 3x3
        add the block's input, ReLU
      the first block of the second and third stage halves the image with a
      stride of 2, and its input reaches the add through a 1x1 convolution
      with the same stride
    global average pooling, 64 x 8 x 8 -> 64
    dense, 64 -> 10                         the ten scores

It was trained with batch normalization after every convolution, which is
folded into the convolution's weights and bias: the model here has none.
Each residual add takes its two inputs at their own scales, with the shifts
the quantizer chose for them.

An image is 3 x 32 x 32 bytes. The model reads each byte less 128, which is
an int8, and the class it names is the largest of its ten scores. What a
proof states is: the committed model, on this image, produces these ten
scores.

    uv run python examples/resnet20_cifar10.py [work directory] [--download]

The images are CIFAR-10's test set, read from tinygrad's download cache. If
it is not there, nothing is fetched unless `--download` is given.

The proof parameters are the insecure test set unless another is asked for.
This shows that the pipeline works on a trained model, not that the result
is secure.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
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

MODEL_PATH = Path(__file__).resolve().parent / "models" / "resnet20_cifar10.npz"
FACTS_PATH = MODEL_PATH.with_suffix(".json")
INPUT_SHAPE = (3, 32, 32)
#: The scale of the model's input: a byte `p` is read as `p - 128`, which
#: stands for `(p - 128) / 128`.
INPUT_SCALE = 7
BLOCKS = 9
WIDTHS = (16, 32, 64)
CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CIFAR10_URL = "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz"
CIFAR10_FOLDER = "cifar-10-batches-bin"
TRAIN_FILES = tuple(f"data_batch_{k}.bin" for k in range(1, 6))
TEST_FILE = "test_batch.bin"


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------


def cifar10_cache_path() -> Path:
    """Where tinygrad keeps CIFAR-10, unpacked from gzip, once it has
    fetched it."""
    from tinygrad.helpers import _ensure_downloads_dir

    name = hashlib.md5(CIFAR10_URL.encode()).hexdigest() + ".gunzip"
    return Path(_ensure_downloads_dir()) / name


def load_cifar10(*, download: bool = False) -> dict[str, np.ndarray] | None:
    """CIFAR-10 as numpy arrays: images uint8 of shape (n, 3, 32, 32),
    labels uint8 of shape (n,). Read from tinygrad's download cache.

    Returns None if the archive is not there and ``download`` is not set.
    Nothing is ever fetched without ``download``.

    The archive is read member by member, by name. Nothing in it is written
    to disk.
    """
    path = cifar10_cache_path()
    if not path.is_file():
        if not download:
            return None
        from tinygrad.helpers import fetch

        fetch(CIFAR10_URL, gunzip=True)  # into the cache, at `path`

    def batch(archive, name):
        member = archive.getmember(f"{CIFAR10_FOLDER}/{name}")
        if not member.isfile() or member.size != 10000 * 3073:
            raise ValueError(f"{name} in {path} is not a CIFAR-10 batch")
        rows = np.frombuffer(archive.extractfile(member).read(), dtype=np.uint8).reshape(-1, 3073)
        if rows[:, 0].max() > 9:
            raise ValueError(f"{name} in {path} has a label that is no class")
        return rows[:, 1:].reshape(-1, 3, 32, 32), rows[:, 0]

    try:
        with tarfile.open(path) as archive:
            train = [batch(archive, name) for name in TRAIN_FILES]
            test_images, test_labels = batch(archive, TEST_FILE)
    except (tarfile.TarError, KeyError) as error:
        raise ValueError(f"{path} is not the CIFAR-10 archive: {error}") from error
    return {
        "train_images": np.concatenate([images for images, _ in train]),
        "train_labels": np.concatenate([labels for _, labels in train]),
        "test_images": test_images,
        "test_labels": test_labels,
    }


def preprocess(pixels: np.ndarray) -> np.ndarray:
    """The model's input for images of bytes: each byte less 128, as int8."""
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8:
        raise ValueError("an image is an array of bytes")
    return (pixels.astype(np.int16) - 128).astype(np.int8)


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


def block_plan() -> list[tuple[int, int, int]]:
    """For each residual block: its input channels, its output channels and
    its stride."""
    plan, channels = [], WIDTHS[0]
    for stage, width in enumerate(WIDTHS):
        for block in range(BLOCKS // len(WIDTHS)):
            plan.append((channels, width, 2 if stage > 0 and block == 0 else 1))
            channels = width
    return plan


def layer_names() -> list[str]:
    """Every layer with weights, in the order the model applies them."""
    names = ["stem"]
    for k, (c_in, c_out, stride) in enumerate(block_plan()):
        names += [f"block{k}.first", f"block{k}.second"]
        if stride != 1 or c_in != c_out:
            names.append(f"block{k}.shortcut")
    return names + ["fc"]


def save_layers(path: Path, layers: dict) -> None:
    """Writes the quantized model: for each layer its int8 weight, its int32
    bias and its shift, and for each block's add its two input shifts and
    its shift."""
    arrays = {}
    for name in layer_names():
        params = layers[name]
        arrays[f"{name}.weight"] = params.weight
        arrays[f"{name}.bias"] = params.bias
        arrays[f"{name}.shift"] = np.array(params.shift, dtype=np.int64)
    for k in range(BLOCKS):
        add = layers[f"block{k}.add"]
        arrays[f"block{k}.add"] = np.array([*add.input_shifts, add.shift], dtype=np.int64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_layers(path: Path = MODEL_PATH) -> dict:
    """Reads the quantized model. Building the parameters checks them
    against the spec, so a file that loads is a model that can be proved."""
    expected = {f"{n}.{part}" for n in layer_names() for part in ("weight", "bias", "shift")}
    expected |= {f"block{k}.add" for k in range(BLOCKS)}
    with np.load(path) as archive:
        if set(archive.files) != expected:
            raise ValueError(f"{path} does not hold the layers of this model")
        arrays = {key: archive[key] for key in archive.files}

    def conv(name, c_out, c_in, kernel, stride):
        weight = arrays[f"{name}.weight"]
        if weight.shape != (c_out, c_in, kernel, kernel):
            raise ValueError(f"{path}: {name} does not have ResNet-20's shape")
        return st.ConvParams(
            weight,
            arrays[f"{name}.bias"],
            int(arrays[f"{name}.shift"]),
            stride=stride,
            padding=kernel // 2,
        )

    layers = {"stem": conv("stem", WIDTHS[0], 3, 3, 1)}
    for k, (c_in, c_out, stride) in enumerate(block_plan()):
        layers[f"block{k}.first"] = conv(f"block{k}.first", c_out, c_in, 3, stride)
        layers[f"block{k}.second"] = conv(f"block{k}.second", c_out, c_out, 3, 1)
        if stride != 1 or c_in != c_out:
            layers[f"block{k}.shortcut"] = conv(f"block{k}.shortcut", c_out, c_in, 1, stride)
        shifts = arrays[f"block{k}.add"]
        if shifts.shape != (3,) or shifts.dtype != np.int64:
            raise ValueError(f"{path}: block{k}.add is not three shifts")
        layers[f"block{k}.add"] = st.AddParams((int(shifts[0]), int(shifts[1])), int(shifts[2]))
    if arrays["fc.weight"].shape != (len(CLASSES), WIDTHS[-1]):
        raise ValueError(f"{path}: fc does not have ResNet-20's shape")
    layers["fc"] = st.LinearParams(arrays["fc.weight"], arrays["fc.bias"], int(arrays["fc.shift"]))
    return layers


def make_model(layers: dict):
    relu = st.relu_table()

    def model(x: Tensor) -> Tensor:
        h = st.activation(st.conv2d(x, layers["stem"]), relu)
        for k in range(BLOCKS):
            r = st.activation(st.conv2d(h, layers[f"block{k}.first"]), relu)
            r = st.conv2d(r, layers[f"block{k}.second"])
            shortcut = layers.get(f"block{k}.shortcut")
            if shortcut is not None:
                h = st.conv2d(h, shortcut)
            add = layers[f"block{k}.add"]
            h = st.activation(st.add(r, h, input_shifts=add.input_shifts, shift=add.shift), relu)
        # Global average pooling: the kernel is the whole feature map.
        h = st.avg_pool2d(h, (int(h.shape[1]), int(h.shape[2])))
        return st.linear(st.flatten(h), layers["fc"])

    return model


def forward_batch(layers: dict, x: np.ndarray) -> np.ndarray:
    """The model's ten scores for a batch of inputs.

    This is for measuring accuracy over thousands of images, where running
    the model one image at a time would take hours. It is a separate
    implementation of the same integer arithmetic, a batch at a time, and a
    test holds it against the spec's reference, image by image.

    Everything is computed in float64, where numpy can use a fast matrix
    multiply, on several threads. That is exact: every value here is an
    integer far below 2**53, so no product, sum, halving or floor is
    rounded.

    ``x`` is int8 of shape (n, 3, 32, 32); the result is int8 of shape
    (n, 10).
    """
    if x.dtype != np.int8 or x.shape[1:] != INPUT_SHAPE:
        raise ValueError("a batch is int8 of shape (n, 3, 32, 32)")

    def rescale(acc, shift):
        # Dividing by a power of two and flooring are exact in float64.
        return np.clip(np.floor((acc + float(1 << (shift - 1))) * 2.0**-shift), -128.0, 127.0)

    weights = {
        name: (layers[name].weight.astype(np.float64), layers[name].bias.astype(np.float64))
        for name in layer_names()
    }

    def conv(h, name):
        params, (weight, bias) = layers[name], weights[name]
        (pad, _), (stride, _) = params.padding, params.stride
        h = np.pad(h, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        windows = np.lib.stride_tricks.sliding_window_view(h, params.kernel, axis=(2, 3))
        windows = windows[:, :, ::stride, ::stride]
        # Every window against every output channel's kernel.
        acc = np.tensordot(windows, weight, axes=([1, 4, 5], [1, 2, 3])).transpose(0, 3, 1, 2)
        return rescale(acc + bias[None, :, None, None], params.shift)

    def add(a, b, params):
        s_a, s_b = params.input_shifts
        total = a * float(1 << s_a) + b * float(1 << s_b)
        return rescale(total, params.shift) if params.scaled else np.clip(total, -128.0, 127.0)

    def scores(chunk):
        h = np.maximum(conv(chunk.astype(np.float64), "stem"), 0.0)
        for k in range(BLOCKS):
            r = np.maximum(conv(h, f"block{k}.first"), 0.0)
            r = conv(r, f"block{k}.second")
            if f"block{k}.shortcut" in layers:
                h = conv(h, f"block{k}.shortcut")
            h = np.maximum(add(r, h, layers[f"block{k}.add"]), 0.0)
        # The average over 64 elements, exactly: a shift of 6.
        h = rescale(h.sum(axis=(2, 3)), 6)
        weight, bias = weights["fc"]
        return rescale(h @ weight.T + bias, layers["fc"].shift).astype(np.int8)

    from concurrent.futures import ThreadPoolExecutor

    chunks = [x[start : start + 100] for start in range(0, len(x), 100)]
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(scores, chunks)))


def named_class(scores: np.ndarray) -> int:
    """The class a vector of ten scores names: the first largest."""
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
    verifies it on each image. ``images`` is bytes of shape (n, 3, 32, 32).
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
        "classes": [named_class(y) for y in outputs],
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
    data = load_cifar10(download="--download" in sys.argv[1:])
    if data is None:
        print("CIFAR-10 is not in tinygrad's download cache. Run again with --download to fetch it.")
        sys.exit(2)
    facts = json.loads(FACTS_PATH.read_text())
    print(
        f"trained ResNet-20: {facts['int8_test_accuracy']:.2%} of CIFAR-10's test set right in "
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
            f"  image {k}: labelled {CLASSES[result['labels'][k]]}, model says "
            f"{CLASSES[result['classes'][k]]}, proof {result['proof_bytes'][k]:,} bytes, {verdict}"
        )
    timings = result["timings"]
    print(f"  export {timings['export']:.2f} s and setup {timings['setup']:.2f} s, once")
    for step in ("run", "prove", "verify"):
        print(f"  {step:<7}{timings[step] / count:8.3f} s an image")
    print(f"  ({result['parameters']} parameters)")
    sys.exit(0 if all(result["accepted"]) else 1)
