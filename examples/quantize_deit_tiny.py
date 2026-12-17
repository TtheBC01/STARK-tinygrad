"""Quantizes the published DeiT-Tiny to the int8 spec, and writes the model
`examples/deit_tiny.py` proves.

    uv run --with pillow examples/quantize_deit_tiny.py [--download] [--write]

1. Read the weights Facebook AI published (Apache-2.0), as the timm project
   keeps them, into the network below. It is written with
   `stark_tinygrad.real` and is not trained here.
2. Quantize it with `st.quantize`, with each tensor's scale the one of least
   error, and whole numbers of up to 4 for the channels of its residual
   stream. 100 of Imagenette's training photographs decide the scales.
3. Measure both models on Imagenette's 3,925 validation photographs, which are
   of ten of ImageNet's thousand classes. The models choose among all the
   thousand.

Without `--write` it only reports. With it, the model goes to
`examples/models/deit_tiny/`, and what was measured to the `.json` beside it.

The weights (23 MB) and the photographs (326 MB) are read from tinygrad's
download cache. If they are not there, nothing is fetched unless `--download`
is given. Each must have the checksum below. Pillow decodes the photographs.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deit_tiny as deit  # noqa: E402

import stark_tinygrad as st  # noqa: E402  (deit_tiny has put it on the path)
from stark_tinygrad import real  # noqa: E402

REVISION = "80e968688553f219e4a86f940ed945a23709c16f"
WEIGHTS_URL = (
    f"https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/{REVISION}/model.safetensors"
)
WEIGHTS_SHA256 = "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"
IMAGES_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGES_SHA256 = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
#: Imagenette's folders, and the number ImageNet gives each one's class.
FOLDERS = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}

CHANNELS, HEADS, DEPTH, HIDDEN = 192, 3, 12, 768
PATCH, GRID, CLASSES = 16, 14, deit.CLASSES
TOKENS = GRID**2 + 1
#: What the original subtracts from a pixel from 0 to 1 and divides it by.
PIXEL_MEAN = np.array([0.485, 0.456, 0.406])
PIXEL_STD = np.array([0.229, 0.224, 0.225])

#: Of each class's training photographs, how many decide the scales, and how
#: many after them say how well the result does without touching those it is
#: measured on.
CALIBRATION, HELD_OUT = 10, 100
METHOD = "least error"
CHANNEL_NUMBERS = 4
BATCH = 25


# --------------------------------------------------------------------------
# The network in real numbers
# --------------------------------------------------------------------------


def gelu(x: Tensor) -> Tensor:
    """The exact one, by the error function, as the original has it."""
    return x.gelu("none")


class Block:
    def __init__(self) -> None:
        self.norm1, self.norm2 = (nn.LayerNorm(CHANNELS, eps=1e-6) for _ in range(2))
        self.query, self.key, self.value, self.out = (nn.Conv2d(CHANNELS, CHANNELS, 1) for _ in range(4))
        self.up, self.down = nn.Conv2d(CHANNELS, HIDDEN, 1), nn.Conv2d(HIDDEN, CHANNELS, 1)

    def __call__(self, x: Tensor) -> Tensor:
        h = real.layer_norm(x, self.norm1)
        q, k, v = (real.conv2d(h, layer) for layer in (self.query, self.key, self.value))
        scores = real.channel_dot(q, k, groups=HEADS)
        h = real.softmax_average(scores, v, temperature=math.sqrt(CHANNELS // HEADS))
        x = real.add(x, real.conv2d(h, self.out))
        h = real.conv2d(real.layer_norm(x, self.norm2), self.up)
        return real.add(x, real.conv2d(real.activation(h, gelu), self.down))


class DeiT:
    """In real numbers, on (n, 3, 224, 224) batches of `(byte - 128) / 128`."""

    def __init__(self) -> None:
        self.patches = nn.Conv2d(3, CHANNELS, PATCH, stride=PATCH)
        self.token = Tensor.zeros(CHANNELS, 1, 1)
        self.position = Tensor.zeros(CHANNELS, 1, TOKENS)
        self.blocks = [Block() for _ in range(DEPTH)]
        self.norm = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.head = nn.Linear(CHANNELS, CLASSES)

    def __call__(self, x: Tensor) -> Tensor:
        h = real.conv2d(x, self.patches)
        h = real.concat([real.constant(self.token, x), h], axis="positions")
        h = real.add(h, real.constant(self.position, x))
        for block in self.blocks:
            h = block(h)
        token = real.take(real.layer_norm(h, self.norm), 0, 1, axis="positions")
        return real.linear(real.flatten(token), self.head)


# --------------------------------------------------------------------------
# The published weights
# --------------------------------------------------------------------------


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a safetensors file: a header that says where each is, and
    their bytes. Nothing in it is run."""
    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    if not 2 <= length <= min(len(data) - 8, 1 << 20):
        raise ValueError(f"{path} is not a safetensors file")
    header, body = json.loads(data[8 : 8 + length]), data[8 + length :]
    header.pop("__metadata__", None)
    out = {}
    for name, entry in header.items():
        start, stop = entry["data_offsets"]
        shape = tuple(entry["shape"])
        if entry["dtype"] != "F32" or not 0 <= start <= stop <= len(body):
            raise ValueError(f"{path}: {name} is not an array of float32 in the file")
        out[name] = np.frombuffer(body[start:stop], dtype="<f4").reshape(shape)
    return out


def load_network(path: Path) -> DeiT:
    """The network with the published weights, from timm's
    `deit_tiny_patch16_224.fb_in1k`. Every array must be there with its shape,
    and no other."""
    given = read_safetensors(path)
    net = DeiT()

    def take(name: str, *shape: int) -> np.ndarray:
        array = given.pop(name)
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, not {shape}")
        return array.astype(np.float64)

    def put(tensor_of, attribute: str, value: np.ndarray) -> None:
        old = getattr(tensor_of, attribute)
        new = Tensor(value.astype(np.float32).reshape(old.shape)).realize()
        setattr(tensor_of, attribute, new)

    # The original reads (pixel / 255 - mean) / std. This one reads
    # (pixel - 128) / 128, and the difference goes into the first layer.
    weight = take("patch_embed.proj.weight", CHANNELS, 3, PATCH, PATCH)
    bias = take("patch_embed.proj.bias", CHANNELS)
    offset = (128 / 255 - PIXEL_MEAN) / PIXEL_STD
    put(net.patches, "weight", weight * (128 / 255 / PIXEL_STD)[None, :, None, None])
    put(net.patches, "bias", bias + weight.sum(axis=(2, 3)) @ offset)
    put(net, "token", take("cls_token", 1, 1, CHANNELS))
    put(net, "position", take("pos_embed", 1, TOKENS, CHANNELS)[0].T)

    def layer(target, name: str, rows: int, columns: int) -> None:
        put(target, "weight", take(f"{name}.weight", rows, columns))
        put(target, "bias", take(f"{name}.bias", rows))

    def norm(target, name: str) -> None:
        put(target, "weight", take(f"{name}.weight", CHANNELS))
        put(target, "bias", take(f"{name}.bias", CHANNELS))

    for k, block in enumerate(net.blocks):
        at = f"blocks.{k}"
        norm(block.norm1, f"{at}.norm1")
        norm(block.norm2, f"{at}.norm2")
        weights = take(f"{at}.attn.qkv.weight", 3 * CHANNELS, CHANNELS).reshape(3, CHANNELS, CHANNELS)
        biases = take(f"{at}.attn.qkv.bias", 3 * CHANNELS).reshape(3, CHANNELS)
        for target, w, b in zip((block.query, block.key, block.value), weights, biases):
            put(target, "weight", w)
            put(target, "bias", b)
        layer(block.out, f"{at}.attn.proj", CHANNELS, CHANNELS)
        layer(block.up, f"{at}.mlp.fc1", HIDDEN, CHANNELS)
        layer(block.down, f"{at}.mlp.fc2", CHANNELS, HIDDEN)
    norm(net.norm, "norm")
    layer(net.head, "head", CLASSES, CHANNELS)
    if given:
        raise ValueError(f"{path} has arrays DeiT-Tiny does not: {sorted(given)[:3]}")
    return net


# --------------------------------------------------------------------------
# The photographs
# --------------------------------------------------------------------------


def cached(url: str, sha256: str, *, download: bool) -> Path | None:
    """A file in tinygrad's download cache, with the checksum it must have.
    None if it is not there and ``download`` is not set."""
    from tinygrad.helpers import _ensure_downloads_dir, fetch

    path = Path(_ensure_downloads_dir()) / hashlib.md5(url.encode()).hexdigest()
    if not path.is_file():
        if not download:
            return None
        fetch(url)  # into the cache, at `path`
    with open(path, "rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != sha256:
        raise ValueError(f"{path} is not the file {url} should be")
    return path


def load_images(archive: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Imagenette's validation photographs, and the first of each class's
    training ones in two parts, as bytes with their classes' numbers.

    The archive is read member by member. Nothing in it is written to disk.
    """
    images = {part: [] for part in ("calibration", "held_out", "validation")}
    labels = {part: [] for part in images}
    seen = collections.Counter()
    with tarfile.open(archive) as files:
        for member in files:
            parts = member.name.split("/")
            if not member.isfile() or len(parts) != 4 or not parts[3].endswith(".JPEG"):
                continue
            _, split, folder, _ = parts
            if split == "val":
                part = "validation"
            else:
                seen[folder] += 1
                if seen[folder] > CALIBRATION + HELD_OUT:
                    continue
                part = "calibration" if seen[folder] <= CALIBRATION else "held_out"
            images[part].append(deit.read_image(io.BytesIO(files.extractfile(member).read())))
            labels[part].append(FOLDERS[folder])
    return {part: (np.stack(images[part]), np.array(labels[part])) for part in images}


def real_input(images: np.ndarray) -> np.ndarray:
    """Bytes as the real network reads them."""
    return (images.astype(np.float32) - 128) / 128


# --------------------------------------------------------------------------
# The whole of it
# --------------------------------------------------------------------------


def float_scores(net: DeiT, images: np.ndarray) -> np.ndarray:
    parts = (images[k : k + BATCH] for k in range(0, len(images), BATCH))
    return np.concatenate([net(Tensor(real_input(part))).numpy() for part in parts])


def accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float((scores.argmax(axis=1) == labels).mean())


def quantize(net: DeiT, images: np.ndarray) -> st.Quantized:
    return st.quantize(
        net,
        real_input(images),
        percentile=METHOD,
        channel_numbers=CHANNEL_NUMBERS,
        input_scale=deit.INPUT_SCALE,
        batch=min(BATCH, 20),
    )


def weight_count(quantized: st.Quantized) -> int:
    """The weights, biases, gains and constants of the int8 model."""
    count = 0
    for op in quantized.description.ops:
        if op.kind in ("conv2d", "linear"):
            count += op.params.weight.size + op.params.bias.size
        elif op.kind == "layer_norm":
            count += op.params.gain.size
        elif op.kind == "constant":
            count += op.layer.value.size
    return count


def main(*, download: bool = False, write: bool = False) -> dict | None:
    weights = cached(WEIGHTS_URL, WEIGHTS_SHA256, download=download)
    archive = cached(IMAGES_URL, IMAGES_SHA256, download=download)
    if weights is None or archive is None:
        print("The weights or the photographs are not in tinygrad's download cache. Run again with")
        print("--download to fetch them: 23 MB and 326 MB.")
        return None
    net = load_network(weights)
    images = load_images(archive)
    quantized = quantize(net, images["calibration"][0])

    held, held_labels = images["held_out"]
    x, labels = images["validation"]
    real_scores = float_scores(net, x)
    int8_scores = quantized.evaluate(deit.preprocess(x), batch=BATCH)
    numbers = next(op.params.scale for op in quantized.description.ops if op.kind == "layer_norm")
    facts = {
        "model": "DeiT-Tiny, patches of 16 x 16 pixels, images of 224 x 224",
        "weights": WEIGHTS_URL,
        "weights_sha256": WEIGHTS_SHA256,
        "weights_license": "Apache-2.0, Facebook AI; quantized to int8 here",
        "dataset": "Imagenette, 320 pixels: ten of ImageNet's classes",
        "dataset_sha256": IMAGES_SHA256,
        "quantization": {
            "method": f"one power-of-two scale a tensor, of {METHOD}; round to nearest",
            "calibration_images": len(images["calibration"][0]),
            "channel_numbers_up_to": CHANNEL_NUMBERS,
            "channels_with_a_number_above_1": int((numbers > 1).sum()),
            "backend": Device.DEFAULT,
        },
        "float_held_out_accuracy": accuracy(float_scores(net, held), held_labels),
        "int8_held_out_accuracy": accuracy(
            quantized.evaluate(deit.preprocess(held), batch=BATCH), held_labels
        ),
        "held_out_images": len(held),
        "float_accuracy": accuracy(real_scores, labels),
        "int8_accuracy": accuracy(int8_scores, labels),
        "int8_correct": int((int8_scores.argmax(axis=1) == labels).sum()),
        "images": len(x),
        "images_the_two_models_agree_on": int(
            (int8_scores.argmax(axis=1) == real_scores.argmax(axis=1)).sum()
        ),
        "weights_biases_and_constants": weight_count(quantized),
    }
    print(quantized.report)
    for key in ("float_held_out_accuracy", "int8_held_out_accuracy", "float_accuracy", "int8_accuracy"):
        print(f"  {key}: {facts[key]:.4f}")
    if write:
        quantized.save(deit.MODEL_PATH)
        deit.FACTS_PATH.write_text(json.dumps(facts, indent=2) + "\n")
        print(f"wrote {deit.MODEL_PATH} and {deit.FACTS_PATH.name}")
    return facts


if __name__ == "__main__":
    result = main(download="--download" in sys.argv[1:], write="--write" in sys.argv[1:])
    sys.exit(0 if result is not None else 2)
