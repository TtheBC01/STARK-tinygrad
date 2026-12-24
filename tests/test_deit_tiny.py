"""Milestone 22, and the end of the transformer plan: a pre-trained model that
other people use.

DeiT-Tiny with the weights its authors published, quantized by `st.quantize`
and proved on photographs. The int8 model is in the repository. The published
weights and the photographs are read from tinygrad's download cache and never
fetched, and Pillow decodes the photographs: where any of them is missing the
tests that need it are skipped.

    uv run --with pillow pytest tests/test_deit_tiny.py

Proving takes about 13 GB of memory, and is skipped on a machine with less
than twice that.
"""

import io
import json
import math
import os
import struct

import numpy as np
import pytest
from test_trained_mobilenet import load_example
from tinygrad import Tensor

import tinystark as st

# DeiT-Tiny has 5.7 million weights: reading the stored model alone takes
# longer than a test of continuous integration may. A full run takes these.
pytestmark = pytest.mark.slow

deit = load_example("deit_tiny")
source = load_example("quantize_deit_tiny")


@pytest.fixture(scope="module")
def stored():
    return st.load_quantized(deit.MODEL_PATH)


@pytest.fixture(scope="module")
def facts():
    return json.loads(deit.FACTS_PATH.read_text())


@pytest.fixture(scope="module")
def photographs():
    pytest.importorskip("PIL", reason="Pillow is not installed")
    archive = source.cached(source.IMAGES_URL, source.IMAGES_SHA256, download=False)
    if archive is None:
        pytest.skip("Imagenette is not in tinygrad's download cache")
    return source.load_images(archive)


@pytest.fixture
def enough_memory():
    pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    if pages * size < 24 * 2**30:
        pytest.skip("proving DeiT-Tiny takes about 13 GB of memory")


# --------------------------------------------------------------------------
# Reading the published weights
# --------------------------------------------------------------------------


def safetensors(arrays, **edits):
    """The bytes of a file that holds the arrays."""
    header, body = {"__metadata__": {"format": "pt"}}, b""
    for name, array in arrays.items():
        data = array.astype("<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [len(body), len(body) + len(data)],
        }
        header[name].update(edits.get(name, {}))
        body += data
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + body


def made_up_weights(seed=0):
    """Every array of the published file, with random numbers."""
    rng = np.random.default_rng(seed)
    c, hidden = source.CHANNELS, source.HIDDEN
    shapes = {
        "cls_token": (1, 1, c),
        "pos_embed": (1, source.TOKENS, c),
        "patch_embed.proj.weight": (c, 3, 16, 16),
        "patch_embed.proj.bias": (c,),
        "norm.weight": (c,),
        "norm.bias": (c,),
        "head.weight": (1000, c),
        "head.bias": (1000,),
    }
    for k in range(source.DEPTH):
        at = f"blocks.{k}"
        for name, shape in {
            "norm1.weight": (c,),
            "norm1.bias": (c,),
            "norm2.weight": (c,),
            "norm2.bias": (c,),
            "attn.qkv.weight": (3 * c, c),
            "attn.qkv.bias": (3 * c,),
            "attn.proj.weight": (c, c),
            "attn.proj.bias": (c,),
            "mlp.fc1.weight": (hidden, c),
            "mlp.fc1.bias": (hidden,),
            "mlp.fc2.weight": (c, hidden),
            "mlp.fc2.bias": (c,),
        }.items():
            shapes[f"{at}.{name}"] = shape
    return {
        name: (rng.normal(size=shape) * (0.04 if len(shape) > 1 else 0.3) + ("norm" in name and "weight" in name)).astype(np.float32)
        for name, shape in shapes.items()
    }


def vision_transformer(p, pixels):
    """DeiT-Tiny as its authors describe it, in numpy and from the arrays as
    they are published: tokens by channels, and pixels from 0 to 1."""

    def norm(x, name):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * p[f"{name}.weight"] + p[f"{name}.bias"]

    def linear(x, name):
        return x @ p[f"{name}.weight"].T + p[f"{name}.bias"]

    erf = np.vectorize(math.erf)
    x = (pixels - source.PIXEL_MEAN[:, None, None]) / source.PIXEL_STD[:, None, None]
    patches = x.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, -1)
    h = patches @ p["patch_embed.proj.weight"].reshape(192, -1).T + p["patch_embed.proj.bias"]
    h = np.concatenate([p["cls_token"][0], h]) + p["pos_embed"][0]
    for k in range(12):
        at = f"blocks.{k}"
        qkv = linear(norm(h, f"{at}.norm1"), f"{at}.attn.qkv").reshape(197, 3, 3, 64)
        q, key, v = qkv.transpose(1, 2, 0, 3)
        scores = q @ key.transpose(0, 2, 1) / 8
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        h = h + linear((weights @ v).transpose(1, 0, 2).reshape(197, 192), f"{at}.attn.proj")
        u = linear(norm(h, f"{at}.norm2"), f"{at}.mlp.fc1")
        h = h + linear(0.5 * u * (1 + erf(u / math.sqrt(2))), f"{at}.mlp.fc2")
    return linear(norm(h, "norm")[0], "head")


def test_the_network_is_the_published_one(tmp_path):
    """With random numbers for its weights: which array goes where, how they
    are laid out, and how pixels are read."""
    weights = made_up_weights()
    path = tmp_path / "model.safetensors"
    path.write_bytes(safetensors(weights))
    net = source.load_network(path)
    image = np.random.default_rng(1).integers(0, 256, deit.INPUT_SHAPE).astype(np.uint8)
    got = net(Tensor(source.real_input(image[None]))).numpy()[0]
    want = vision_transformer({k: v.astype(np.float64) for k, v in weights.items()}, image / 255)
    assert want.std() > 0.1
    # To within float32. The usual approximation of GELU would be off by a part
    # in ten thousand.
    assert np.abs(got - want).max() < 1e-5 * np.abs(want).max()


def test_weights_that_are_not_the_models_are_refused(tmp_path):
    weights, path = made_up_weights(), tmp_path / "model.safetensors"

    def loaded(arrays, **edits):
        path.write_bytes(safetensors(arrays, **edits))
        return source.load_network(path)

    with pytest.raises(KeyError):
        loaded({k: v for k, v in weights.items() if k != "head.bias"})
    with pytest.raises(ValueError, match="does not"):
        loaded({**weights, "head_dist.bias": np.zeros(1000)})
    with pytest.raises(ValueError, match="shape"):
        loaded({**weights, "head.bias": np.zeros(999)})
    for edit in (dict(dtype="F16"), dict(data_offsets=[0, 1 << 40]), dict(data_offsets=[-4, 0])):
        with pytest.raises(ValueError, match="not an array"):
            loaded(weights, **{"norm.bias": edit})
    for junk in (b"\0" * 16, struct.pack("<Q", 1 << 40) + b"{}"):
        path.write_bytes(junk)
        with pytest.raises(ValueError, match="not a safetensors"):
            source.read_safetensors(path)


def test_a_cached_file_must_have_its_checksum(tmp_path, monkeypatch):
    import tinygrad.helpers

    monkeypatch.setattr(tinygrad.helpers, "_ensure_downloads_dir", lambda: tmp_path)
    url = "https://example.invalid/file"
    assert source.cached(url, "0" * 64, download=False) is None
    import hashlib

    (tmp_path / hashlib.md5(url.encode()).hexdigest()).write_bytes(b"made up")
    with pytest.raises(ValueError, match="is not the file"):
        source.cached(url, "0" * 64, download=False)
    right = hashlib.sha256(b"made up").hexdigest()
    assert source.cached(url, right, download=False).read_bytes() == b"made up"


def test_a_photograph_is_read_as_the_authors_did():
    image_module = pytest.importorskip("PIL.Image", reason="Pillow is not installed")
    # Wide, with its left third red: the middle square keeps some of it.
    pixels = np.zeros((300, 600, 3), dtype=np.uint8)
    pixels[:, :200] = (250, 0, 0)
    file = io.BytesIO()
    image_module.fromarray(pixels).save(file, "PNG")
    got = deit.read_image(file)
    assert got.shape == deit.INPUT_SHAPE and got.dtype == np.uint8
    # 248 high and 496 wide, of which the middle 224 begin at 136. A third of
    # 496 is 165.
    assert (got[0, :, :26] > 240).all() and (got[0, :, 34:] < 10).all() and not got[1:].any()


# --------------------------------------------------------------------------
# The stored model
# --------------------------------------------------------------------------


def test_the_stored_model_is_deit_tiny(stored, facts):
    description = stored.description
    ops, shapes = description.ops, description.shapes
    kinds = [op.kind for op in ops]
    count = {kind: kinds.count(kind) for kind in set(kinds)}
    blocks = source.DEPTH
    assert count == {
        # Six for each block, the patches, and a rescale that brings the patches
        # to the class token's scale.
        "conv2d": 6 * blocks + 2,
        "channel_dot": blocks,
        "softmax_average": blocks,
        "layer_norm": 2 * blocks + 1,
        "add": 2 * blocks + 1,
        "constant": 2,
        "concat": 1,
        "take": 1,
        "linear": 1,
    }
    assert description.input_shape == deit.INPUT_SHAPE and description.output_shape == (1000,)
    assert all(shapes[op.output] == (3, 197, 197) for op in ops if op.kind == "channel_dot")
    assert source.weight_count(stored) == facts["weights_biases_and_constants"]
    assert 5.7e6 < facts["weights_biases_and_constants"] < 5.8e6
    assert stored.input_scale == deit.INPUT_SCALE


def test_the_residual_stream_holds_a_few_channels_by_larger_numbers(stored, facts):
    norms = [op.params.scale for op in stored.description.ops if op.kind == "layer_norm"]
    # One stream, so every normalization has the same.
    assert all(np.array_equal(scale, norms[0]) for scale in norms)
    above = int((norms[0] > 1).sum())
    assert 1 <= above <= 20 and norms[0].max() == source.CHANNEL_NUMBERS
    assert facts["quantization"]["channels_with_a_number_above_1"] == above


def test_the_record_says_quantizing_cost_at_most_five_points(facts):
    """The milestone's limit."""
    assert facts["images"] == 3925 and facts["float_accuracy"] == pytest.approx(0.7597, abs=1e-3)
    assert facts["float_accuracy"] - facts["int8_accuracy"] <= 0.05
    assert facts["int8_correct"] == round(facts["int8_accuracy"] * facts["images"])
    assert facts["weights"] == source.WEIGHTS_URL and facts["weights_sha256"] == source.WEIGHTS_SHA256


def test_the_license_of_the_weights_is_beside_them():
    notice = (deit.MODEL_PATH / "NOTICE.md").read_text()
    assert "Apache License" in notice and "Facebook" in notice and "changed" in notice


def test_the_stored_model_has_the_accuracy_recorded_for_it(stored, facts, photographs):
    images, labels = photographs["validation"]
    scores = stored.evaluate(deit.preprocess(images), batch=source.BATCH)
    assert int((scores.argmax(axis=1) == labels).sum()) == facts["int8_correct"]


def check_proved(result, images):
    assert result["accepted"] == [True] * len(images)
    scores = st.evaluate_batch(result["description"], deit.preprocess(images))
    for k in range(len(images)):
        assert np.array_equal(result["outputs"][k], scores[k])
    x, y, proof = result["inputs"][0], result["outputs"][0], result["proofs"][0]
    wrong = y.copy()
    wrong[result["classes"][0]] -= 1
    assert not st.verify(result["commitment"], public_input=x, public_output=wrong, proof=proof)
    other = x.copy()
    other[0, 100, 100] ^= 1
    assert not st.verify(result["commitment"], public_input=other, public_output=y, proof=proof)


def test_an_inference_on_a_made_up_image_is_proved(prover_binary, tmp_path, monkeypatch, enough_memory):
    """Needs nothing that is not in the repository."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images = np.random.default_rng(22).integers(0, 256, (1, *deit.INPUT_SHAPE)).astype(np.uint8)
    check_proved(deit.main(tmp_path, images=images), images)


def test_inferences_on_photographs_are_proved(
    prover_binary, tmp_path, monkeypatch, enough_memory, photographs
):
    """The exit test: pre-trained weights, real images, the draft
    parameters."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images, labels = photographs["validation"]
    # The first of each of four classes.
    pick = [int(np.argmax(labels == label)) for label in (482, 497, 566, 574)]
    result = deit.main(tmp_path, images=images[pick], parameters=deit.DRAFT_PARAMETERS)
    check_proved(result, images[pick])
    assert sum(a == b for a, b in zip(result["classes"], labels[pick])) >= 2
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == deit.DRAFT_PARAMETERS


def test_deit_tiny_proved_in_four_segments(prover_binary, tmp_path, stored):
    """Milestone 23's exit test, in part: the stored DeiT-Tiny cut between
    its blocks into four segments, set up, run, proved and verified, states
    the output the whole model computes. Four segments prove in about a
    third of the memory of one, so unlike the tests above this one runs on
    a machine of 16 GB."""
    pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    if pages * size < 12 * 2**30:
        pytest.skip("proving DeiT-Tiny in four segments takes about 4 GB of memory")
    description = stored.description
    # After the second residual add of blocks 2, 5 and 8.
    cuts = [description.ops[16 + 12 * block].output for block in (2, 5, 8)]
    chain = st.segment(description, cuts=cuts)
    assert [len(part.ops) for part in chain.segments] == [41, 36, 36, 40]
    prover = st.Prover(prover_binary)
    commitment = st.setup(chain, tmp_path / "model", parameters="insecure-test", prover=prover)

    image = np.random.default_rng(23).integers(0, 256, (1, *deit.INPUT_SHAPE)).astype(np.uint8)
    x = deit.preprocess(image)[0]
    y = st.run_chain(chain, Tensor(x), tmp_path / "run").numpy()
    whole, _ = st.run(stored.model, Tensor(x), description)
    assert np.array_equal(y, whole.numpy())

    proof = st.prove_chain(tmp_path / "model", tmp_path / "run", prover=prover)
    with pytest.warns(st.InsecureParametersWarning):
        assert st.verify(commitment, public_input=x, public_output=y, proof=proof, prover=prover)
    wrong = y.copy()
    wrong[int(np.argmax(y))] -= 1
    assert not st.verify(commitment, public_input=x, public_output=wrong, proof=proof, prover=prover)
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)
