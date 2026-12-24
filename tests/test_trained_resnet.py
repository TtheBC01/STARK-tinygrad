"""Milestone 15: a trained residual network.

A ResNet-20 trained on CIFAR-10 with tinygrad, with batch normalization
folded into its convolutions, quantized to the int8 spec with residual adds
at two scales, and proved. These tests check the folding, that the stored
model is what its record says, that the batch evaluation used to measure
accuracy is the model itself, and that inferences of the trained model on
real images are proved end to end.

CIFAR-10 is read from tinygrad's download cache and never fetched. Where it
is not there, the tests that need real images are skipped and the rest run
on made-up images.
"""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor

import tinystark as st
from tinystark import ptq
from tinystark import quant as Q

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load_example(name):
    # One copy for all the test files: the examples import one another, and a
    # test that replaces something in a module must replace it in theirs.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


resnet = load_example("resnet20_cifar10")
import hand_conversion as hand  # noqa: E402


@pytest.fixture(scope="module")
def layers():
    return resnet.load_layers()


@pytest.fixture(scope="module")
def facts():
    return json.loads(resnet.FACTS_PATH.read_text())


@pytest.fixture(scope="module")
def cifar():
    data = resnet.load_cifar10()
    if data is None:
        pytest.skip("CIFAR-10 is not in tinygrad's download cache")
    return data


def made_up_images(seed, count):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(count, 3, 32, 32), dtype=np.int64).astype(np.uint8)


def reference_scores(layers, x):
    """The model on one int8 image, from the spec's numpy reference, a layer
    at a time."""
    relu = st.relu_table()
    h = Q.activation_ref(Q.conv2d_ref(x, layers["stem"]), relu)
    for k in range(resnet.BLOCKS):
        r = Q.activation_ref(Q.conv2d_ref(h, layers[f"block{k}.first"]), relu)
        r = Q.conv2d_ref(r, layers[f"block{k}.second"])
        if f"block{k}.shortcut" in layers:
            h = Q.conv2d_ref(h, layers[f"block{k}.shortcut"])
        add = layers[f"block{k}.add"]
        h = Q.activation_ref(Q.add_ref(r, h, add.input_shifts, add.shift), relu)
    h = Q.avg_pool2d_ref(h, 8).reshape(-1)
    return Q.linear_ref(h, layers["fc"])


def random_layers(seed, *, shifts=(10, 7), adds=((0, 1), 1)):
    """A network of ResNet-20's shape with random weights."""
    rng = np.random.default_rng(seed)

    def conv(c_out, c_in, kernel, stride):
        weight = rng.integers(-128, 128, size=(c_out, c_in, kernel, kernel), dtype=np.int64)
        bias = rng.integers(-1000, 1001, size=c_out, dtype=np.int64).astype(np.int32)
        shift = shifts[0] if kernel == 3 else shifts[1]
        return st.ConvParams(weight.astype(np.int8), bias, shift, stride=stride, padding=kernel // 2)

    layers = {"stem": conv(16, 3, 3, 1)}
    for k, (c_in, c_out, stride) in enumerate(resnet.block_plan()):
        layers[f"block{k}.first"] = conv(c_out, c_in, 3, stride)
        layers[f"block{k}.second"] = conv(c_out, c_out, 3, 1)
        if stride != 1:
            layers[f"block{k}.shortcut"] = conv(c_out, c_in, 1, stride)
        layers[f"block{k}.add"] = st.AddParams(*adds) if k % 2 else st.AddParams((1, 0), 2)
    weight = rng.integers(-128, 128, size=(10, 64), dtype=np.int64).astype(np.int8)
    layers["fc"] = st.LinearParams(weight, np.zeros(10, dtype=np.int32), 8)
    return layers


# --------------------------------------------------------------------------
# The stored model
# --------------------------------------------------------------------------


def test_the_network_has_the_layers_of_resnet20():
    plan = resnet.block_plan()
    assert plan == [
        (16, 16, 1),
        (16, 16, 1),
        (16, 16, 1),
        (16, 32, 2),
        (32, 32, 1),
        (32, 32, 1),
        (32, 64, 2),
        (64, 64, 1),
        (64, 64, 1),
    ]
    names = resnet.layer_names()
    # A stem, two convolutions a block, two shortcuts, and the dense layer:
    # twenty layers with weights but for the two shortcuts.
    assert len(names) == 1 + 18 + 2 + 1
    assert [n for n in names if n.endswith("shortcut")] == ["block3.shortcut", "block6.shortcut"]
    assert (names[0], names[-1]) == ("stem", "fc")
    assert len(resnet.CLASSES) == 10 and resnet.CLASSES[3] == "cat"


def test_the_stored_model_is_what_its_record_says(layers, facts):
    count = sum(layers[n].weight.size + layers[n].bias.size for n in resnet.layer_names())
    assert count == facts["weights_and_biases"]
    # 270,000 weights, give or take: ResNet-20, with two 1 x 1 shortcuts.
    assert 270_000 < count < 276_000
    scales = facts["quantization"]["scales"]
    assert scales["input"] == resnet.INPUT_SCALE == 7

    def check(name, f_x):
        s = scales[name]
        assert layers[name].shift == s["shift"] == s["weight"] + f_x - s["output"] >= 1, name
        # A trained layer uses the int8 range, as the choice of scale makes it.
        assert np.abs(layers[name].weight.astype(np.int64)).max() >= 64, name
        return s["output"]

    f = check("stem", 7)
    for k in range(resnet.BLOCKS):
        f_second = check(f"block{k}.second", check(f"block{k}.first", f))
        f_shortcut = check(f"block{k}.shortcut", f) if f"block{k}.shortcut" in layers else f
        add, recorded = layers[f"block{k}.add"], scales[f"block{k}.add"]
        assert recorded["inputs"] == [f_second, f_shortcut]
        f = recorded["output"]
        # The stored shifts are the ones the three scales call for.
        assert (add.input_shifts, add.shift) == ptq.add_shifts(f_second, f_shortcut, f)
        assert (list(add.input_shifts), add.shift) == (recorded["input_shifts"], recorded["shift"])
    check("fc", f)
    # What this milestone is for: a trained network's residual adds do not
    # all have their two inputs at one scale.
    two_scales = [k for k in range(resnet.BLOCKS) if len(set(scales[f"block{k}.add"]["inputs"])) == 2]
    assert two_scales, "no add of the trained model has inputs at two scales"
    assert all(layers[f"block{k}.add"].scaled for k in two_scales)
    assert facts["int8_test_correct"] == round(facts["int8_test_accuracy"] * facts["test_images"])
    # The trained model is a classifier, and quantizing it cost little.
    assert facts["float_test_accuracy"] > 0.85
    assert facts["float_test_accuracy"] - facts["int8_test_accuracy"] < 0.02
    # The way of measuring a tensor's size was chosen on the images kept
    # aside, and it is the best of those tried there.
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert tried[str(facts["quantization"]["percentile"])] == max(tried.values())
    assert facts["int8_held_out_accuracy"] == max(tried.values())


def test_a_file_that_is_not_the_model_is_refused(layers, tmp_path):
    saved = tmp_path / "saved.npz"
    resnet.save_layers(saved, layers)
    assert saved.read_bytes() == resnet.MODEL_PATH.read_bytes()
    with np.load(saved) as archive:
        arrays = {key: archive[key] for key in archive.files}

    def attempt(change):
        changed = dict(arrays)
        change(changed)
        path = tmp_path / "bad.npz"
        np.savez(path, **changed)
        with pytest.raises(ValueError):
            resnet.load_layers(path)

    attempt(lambda a: a.pop("block4.second.bias"))
    attempt(lambda a: a.pop("block2.add"))
    attempt(lambda a: a.__setitem__("extra", np.zeros(1)))
    attempt(lambda a: a.__setitem__("fc.weight", a["fc.weight"][:9]))
    attempt(lambda a: a.__setitem__("stem.weight", a["stem.weight"].astype(np.int16)))
    attempt(lambda a: a.__setitem__("block0.first.shift", np.array(0, dtype=np.int64)))
    # An add that shifts an input and does not rescale; shifts of the wrong
    # form.
    attempt(lambda a: a.__setitem__("block0.add", np.array([1, 0, 0], dtype=np.int64)))
    attempt(lambda a: a.__setitem__("block0.add", np.array([0, 0], dtype=np.int64)))
    attempt(lambda a: a.__setitem__("block0.add", np.array([0, 0, 1], dtype=np.int32)))

    # A layer the spec accepts and that is not this model's.
    def narrow_stem(a):
        a["stem.weight"], a["stem.bias"] = a["stem.weight"][:8], a["stem.bias"][:8]

    attempt(narrow_stem)


def test_an_image_is_read_as_bytes_less_128():
    pixels = np.array([0, 1, 127, 128, 129, 254, 255], dtype=np.uint8)
    x = resnet.preprocess(pixels)
    assert x.dtype == np.int8 and x.tolist() == [-128, -127, -1, 0, 1, 126, 127]
    with pytest.raises(ValueError):
        resnet.preprocess(pixels.astype(np.int8))


# --------------------------------------------------------------------------
# The batch evaluation is the model
# --------------------------------------------------------------------------


def test_the_batch_evaluation_is_the_reference(layers):
    """Accuracy is measured a batch at a time, here with the hand-written
    evaluation, in float64. It must be the spec's integer arithmetic: here it is
    held against the numpy reference, a layer at a time, image by image."""
    x = resnet.preprocess(made_up_images(3, 6))
    x[0], x[1] = -128, 127
    scores = hand.resnet_forward_batch(layers, x)
    assert scores.dtype == np.int8 and scores.shape == (6, 10)
    for k in range(6):
        assert np.array_equal(scores[k], reference_scores(layers, x[k])), k
    with pytest.raises(ValueError):
        hand.resnet_forward_batch(layers, x.astype(np.int16))
    with pytest.raises(ValueError):
        hand.resnet_forward_batch(layers, x[:, :, :, :16])


def test_the_batch_evaluation_saturates_and_shifts_as_the_reference_does():
    """The trained model seldom saturates. Random weights with small shifts
    saturate at every layer, and with other shifts on the adds than the
    trained model has."""
    for seed, adds in [(1, ((0, 1), 1)), (2, ((2, 0), 3)), (3, ((0, 0), 0))]:
        loud = random_layers(seed, shifts=(7, 5), adds=adds)
        x = resnet.preprocess(made_up_images(seed + 10, 3))
        first = Q.rescale_ref(Q.conv_accumulate_ref(x[0], loud["stem"]), loud["stem"].shift)
        assert first.max() > 127 and first.min() < -128
        scores = hand.resnet_forward_batch(loud, x)
        for k in range(3):
            assert np.array_equal(scores[k], reference_scores(loud, x[k])), (seed, k)
        assert len(set(scores.reshape(-1).tolist())) > 5


def test_the_batch_evaluation_is_the_model_tinygrad_runs(layers, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    model = resnet.make_model(layers)
    x = resnet.preprocess(made_up_images(5, 2))
    scores = hand.resnet_forward_batch(layers, x)
    for k in range(2):
        assert np.array_equal(model(Tensor(x[k], device=device)).numpy(), scores[k])


def test_the_class_is_the_first_largest_score():
    assert resnet.named_class(np.array([1, 5, 5, -3, 0, 0, 0, 0, 0, 0], dtype=np.int8)) == 1
    assert resnet.named_class(np.array([-128] * 9 + [-127], dtype=np.int8)) == 9


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------


def write_archive(path, members):
    with tarfile.open(path, "w") as archive:
        for name, body in members.items():
            info = tarfile.TarInfo(f"{resnet.CIFAR10_FOLDER}/{name}")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))


def test_nothing_is_fetched_unless_asked(monkeypatch, tmp_path):
    """Without the cache the loader gives nothing, and does not touch the
    network. Asked to download, it goes through tinygrad's own fetch."""
    import urllib.request

    import tinygrad.helpers as helpers

    def refuse(*args, **kwargs):
        raise AssertionError("the network was used")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    cache = tmp_path / "archive"
    monkeypatch.setattr(resnet, "cifar10_cache_path", lambda: cache)
    assert resnet.load_cifar10() is None
    assert resnet.load_cifar10(download=False) is None
    # With download: tinygrad's fetch is called with the archive's address.
    # Here a stand-in writes something that is not the archive, which is
    # refused and not read.
    called = []

    def fake_fetch(url, **kwargs):
        called.append((url, kwargs))
        cache.write_bytes(b"not a tar archive at all" * 100)
        return cache

    monkeypatch.setattr(helpers, "fetch", fake_fetch)
    with pytest.raises(ValueError, match="not the CIFAR-10 archive"):
        resnet.load_cifar10(download=True)
    assert called == [(resnet.CIFAR10_URL, {"gunzip": True})]
    # An archive with a file missing, and one with a batch of the wrong
    # size or with a label that is no class.
    batch = np.zeros((10000, 3073), dtype=np.uint8)
    batch[:, 0] = np.arange(10000) % 10
    good = {name: batch.tobytes() for name in (*resnet.TRAIN_FILES, resnet.TEST_FILE)}
    write_archive(cache, {name: good[name] for name in resnet.TRAIN_FILES})
    with pytest.raises(ValueError, match="not the CIFAR-10 archive"):
        resnet.load_cifar10()
    write_archive(cache, {**good, resnet.TEST_FILE: batch[:9999].tobytes()})
    with pytest.raises(ValueError, match="not a CIFAR-10 batch"):
        resnet.load_cifar10()
    wrong = batch.copy()
    wrong[5, 0] = 10
    write_archive(cache, {**good, resnet.TRAIN_FILES[2]: wrong.tobytes()})
    with pytest.raises(ValueError, match="no class"):
        resnet.load_cifar10()
    # And one of the right form is read, with nothing written beside it.
    batch[7, 1:] = np.arange(3072) % 256
    write_archive(cache, {**good, resnet.TEST_FILE: batch.tobytes()})
    data = resnet.load_cifar10()
    assert data["train_images"].shape == (50000, 3, 32, 32)
    assert data["test_images"].shape == (10000, 3, 32, 32) and data["test_images"].dtype == np.uint8
    assert data["test_labels"][:12].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
    # Row-major: a channel at a time, then rows, then columns.
    assert data["test_images"][7, 0, 0, :4].tolist() == [0, 1, 2, 3]
    assert data["test_images"][7, 1, 0, 0] == 1024 % 256
    assert sorted(p.name for p in tmp_path.iterdir()) == ["archive"]


def test_the_cached_data_is_cifar10(cifar, facts):
    assert cifar["train_images"].shape == (50000, 3, 32, 32)
    assert cifar["test_images"].shape == (10000, 3, 32, 32)
    # A thousand test images of each class, five thousand training images.
    assert np.bincount(cifar["test_labels"]).tolist() == [1000] * 10
    assert np.bincount(cifar["train_labels"]).tolist() == [5000] * 10
    # And it is the data the model was measured on.
    digest = hashlib.sha256(resnet.cifar10_cache_path().read_bytes()).hexdigest()
    assert digest == facts["dataset_sha256"]


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_stored_model_has_the_accuracy_recorded_for_it(layers, facts, cifar):
    """The whole test set, in the integer arithmetic the proofs are about.
    This is exact: the model and the data are fixed, so the count of right
    answers is one number."""
    description = st.export(resnet.make_model(layers), resnet.INPUT_SHAPE)
    scores = st.evaluate_batch(description, resnet.preprocess(cifar["test_images"]))
    predicted = scores.argmax(axis=1)
    correct = int((predicted == cifar["test_labels"]).sum())
    assert correct == facts["int8_test_correct"]
    assert facts["test_images"] == 10000
    # It is right on most images of every class, not on some classes only.
    for label in range(10):
        of_label = cifar["test_labels"] == label
        assert (predicted[of_label] == label).mean() > 0.7, resnet.CLASSES[label]


# --------------------------------------------------------------------------
# The exit test: proofs of the trained model's inferences
# --------------------------------------------------------------------------


def check_proved(result, layers, images):
    count = len(images)
    assert result["accepted"] == [True] * count
    x = resnet.preprocess(images)
    scores = hand.resnet_forward_batch(layers, x)
    for k in range(count):
        # What was proved is the model's scores for this image.
        assert np.array_equal(result["outputs"][k], scores[k])
        assert np.array_equal(result["inputs"][k], x[k])
        assert result["classes"][k] == int(scores[k].argmax())
    kinds = [op.kind for op in result["description"].ops]
    # 21 convolutions and the pooling, 9 adds, 1 dense layer.
    assert (kinds.count("conv2d"), kinds.count("add"), kinds.count("linear")) == (22, 9, 1)
    # The trained model's adds are in the tables of adds that shift.
    tables = json.loads(result["commitment"].read_text())["tables"]
    scaled = sorted(op for t in tables if t["kind"] == "scaled_add" for op in t["ops"])
    plain = sorted(op for t in tables if t["kind"] == "add" for op in t["ops"])
    adds = [k for k, kind in enumerate(kinds) if kind == "add"]
    assert sorted(scaled + plain) == adds and scaled
    assert len(scaled) == sum(layers[f"block{k}.add"].scaled for k in range(resnet.BLOCKS))
    # A proof is for its own image and its own scores.
    wrong = result["outputs"][0].copy()
    wrong[result["classes"][0]] -= 1
    assert not st.verify(
        result["commitment"], public_input=x[0], public_output=wrong, proof=result["proofs"][0]
    )
    if count > 1:
        assert not st.verify(
            result["commitment"],
            public_input=x[1],
            public_output=result["outputs"][0],
            proof=result["proofs"][0],
        )


def test_inferences_of_the_trained_model_on_made_up_images_are_proved(
    prover_binary, tmp_path, monkeypatch, layers
):
    """Needs no dataset: the trained model, on images that are noise."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images = made_up_images(9, 2)
    result = resnet.main(tmp_path, images=images)
    check_proved(result, layers, images)
    assert result["labels"] is None


@pytest.mark.slow
@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_trained_model_is_proved_on_real_images(
    prover_binary, tmp_path, monkeypatch, layers, cifar, parameters
):
    """The milestone 15 exit test: a ResNet-20 trained on CIFAR-10, on
    images of the test set. The proofs verify, and what each proved output
    names is what the model names."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images, labels = cifar["test_images"][:4], cifar["test_labels"][:4]
    result = resnet.main(tmp_path, images=images, labels=labels, parameters=parameters)
    check_proved(result, layers, images)
    # The first four test images are a cat, two ships and an airplane.
    assert result["labels"] == [3, 8, 8, 0]
    assert sum(c == label for c, label in zip(result["classes"], result["labels"])) >= 3
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters
    assert commitment["public_input"]["len"] == 3072 and commitment["public_output"]["len"] == 10


def test_an_image_the_model_gets_wrong_is_proved_like_any_other(
    prover_binary, tmp_path, monkeypatch, layers, cifar
):
    """A proof says what the model computed, not that it was right."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    scores = hand.resnet_forward_batch(layers, resnet.preprocess(cifar["test_images"][:200]))
    wrong = np.flatnonzero(scores.argmax(axis=1) != cifar["test_labels"][:200])
    assert len(wrong) > 0
    k = int(wrong[0])
    result = resnet.main(
        tmp_path, images=cifar["test_images"][k : k + 1], labels=cifar["test_labels"][k : k + 1]
    )
    assert result["accepted"] == [True]
    assert result["classes"][0] != result["labels"][0]
    assert np.array_equal(result["outputs"][0], scores[k])


# --------------------------------------------------------------------------
# The training script
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trainer():
    return load_example("train_resnet20_cifar10")


def test_folding_a_batch_normalization_gives_the_same_convolution(trainer):
    """A convolution and its batch normalization, with the statistics the
    normalization has gathered, are one convolution with a bias. The folded
    weights compute what the two compute."""
    Tensor.manual_seed(3)
    rng = np.random.default_rng(3)
    for kernel, stride in [(3, 1), (3, 2), (1, 2)]:
        part = trainer.ConvBn(4, 6, kernel, stride)
        # Statistics and an affine part that are not the identity.
        part.bn.running_mean.assign(Tensor(rng.normal(0, 1, 6).astype(np.float32))).realize()
        part.bn.running_var.assign(Tensor(rng.uniform(0.3, 3, 6).astype(np.float32))).realize()
        part.bn.weight.assign(Tensor(rng.normal(1, 0.5, 6).astype(np.float32))).realize()
        part.bn.bias.assign(Tensor(rng.normal(0, 1, 6).astype(np.float32))).realize()
        x = rng.normal(0, 1, (2, 4, 8, 8)).astype(np.float32)
        want = part(Tensor(x)).numpy()
        weight, bias = hand.folded(part)
        assert weight.shape == (6, 4, kernel, kernel) and bias.shape == (6,)
        got = (
            Tensor(x)
            .conv2d(
                Tensor(weight.astype(np.float32)),
                Tensor(bias.astype(np.float32)),
                stride=stride,
                padding=kernel // 2,
            )
            .numpy()
        )
        assert np.abs(got - want).max() < 1e-4
        # It is not the convolution's own weights.
        assert np.abs(weight - part.conv.weight.numpy()).max() > 0.01


def test_the_real_network_reads_what_the_int8_input_stands_for(trainer):
    pixels = np.arange(256, dtype=np.uint8).reshape(1, 1, 16, 16)
    real = trainer.real_input(pixels)
    assert real.dtype == np.float32
    assert np.array_equal(real * 2**resnet.INPUT_SCALE, resnet.preprocess(pixels))
    assert real.min() == -1 and real.max() == 127 / 128


def test_augmentation_crops_and_flips_and_changes_nothing_else(trainer):
    rng = np.random.default_rng(0)
    images = made_up_images(1, 64)
    out = trainer.augment(rng, images)
    assert out.shape == images.shape and out.dtype == np.uint8
    moved = flipped = 0
    for before, after in zip(images, out):
        # Each is the image, perhaps flipped, moved by up to 4 either way,
        # with zeros where it moved off.
        found = False
        for flip in (False, True):
            source = before[:, :, ::-1] if flip else before
            padded = np.pad(source, ((0, 0), (4, 4), (4, 4)))
            for down in range(9):
                for right in range(9):
                    if np.array_equal(padded[:, down : down + 32, right : right + 32], after):
                        found = True
                        moved += (down, right) != (4, 4)
                        flipped += flip
        assert found
    assert moved > 40 and 15 < flipped < 50


def test_the_learning_rate_rises_then_falls(trainer):
    rates = [trainer.learning_rate(k, 100, 4000) for k in range(4000)]
    assert max(rates) == pytest.approx(trainer.PEAK_LEARNING_RATE)
    assert rates.index(max(rates)) in (199, 200)
    assert all(a < b for a, b in zip(rates[:199], rates[1:200]))
    assert all(a >= b for a, b in zip(rates[200:-1], rates[201:]))
    assert rates[0] > 0 and rates[-1] < 1e-4


@pytest.mark.slow
def test_an_untrained_network_quantizes_to_a_model_the_spec_accepts(trainer):
    """The quantizer on a network nobody trained: every layer it makes is a
    layer the spec accepts, the scales follow from one another, and the
    int8 network computes what the real one does."""
    Tensor.manual_seed(5)
    net = trainer.FloatResNet()
    images = made_up_images(2, 24)
    sizes = hand.resnet_magnitudes(net, images, 100.0)
    assert set(sizes) == set(resnet.layer_names()) | {f"block{k}.add" for k in range(9)}
    smaller = hand.resnet_magnitudes(net, images, 99.0)
    assert all(smaller[name] <= sizes[name] for name in sizes)
    layers, scales = hand.resnet_quantize(net, sizes)
    f = scales["stem"]["output"]
    for k in range(resnet.BLOCKS):
        recorded = scales[f"block{k}.add"]
        f_shortcut = scales[f"block{k}.shortcut"]["output"] if f"block{k}.shortcut" in layers else f
        assert recorded["inputs"] == [scales[f"block{k}.second"]["output"], f_shortcut]
        add = layers[f"block{k}.add"]
        assert (add.input_shifts, add.shift) == ptq.add_shifts(*recorded["inputs"], recorded["output"])
        # The sum's scale is the largest that holds how large the sum gets.
        assert recorded["output"] == ptq.scale_for(sizes[f"block{k}.add"])
        f = recorded["output"]
    # Likewise every layer's output, where the shift of at least 1 allows it.
    for name in resnet.layer_names():
        s = scales[name]
        wanted = ptq.scale_for(sizes[name])
        assert s["output"] == wanted or (s["shift"] == 1 and s["output"] < wanted), name
    # The same layers, written and read back.
    assert set(resnet.layer_names()) | {f"block{k}.add" for k in range(9)} == set(layers)
    # The real network's scores, at the output's scale, against the int8
    # network's: close, on images it was calibrated on.
    real = net(Tensor(trainer.real_input(images))).numpy()
    got = ptq.dequantize(
        hand.resnet_forward_batch(layers, resnet.preprocess(images)), scales["fc"]["output"]
    )
    spread = real.max() - real.min()
    assert np.abs(got - real).max() < 0.25 * spread


@pytest.mark.slow
def test_the_training_script_trains_quantizes_and_measures(trainer, monkeypatch, capsys, tmp_path):
    """A short run of the script that made the stored model, on a twentieth
    of the data, with nothing written. Its int8 model follows its real one.
    The data is made up where CIFAR-10 is not there: this is a test of the
    script, not of what it learns."""
    data = resnet.load_cifar10()
    if data is None:
        rng = np.random.default_rng(0)
        data = {
            "train_images": made_up_images(1, 2000),
            "train_labels": rng.integers(0, 10, 2000).astype(np.uint8),
            "test_images": made_up_images(2, 300),
            "test_labels": rng.integers(0, 10, 300).astype(np.uint8),
        }
        # The script records the digest of the file the data came from.
        stand_in = tmp_path / "archive"
        stand_in.write_bytes(b"made up")
        monkeypatch.setattr(resnet, "cifar10_cache_path", lambda: stand_in)
    small = {
        "train_images": data["train_images"][:2000],
        "train_labels": data["train_labels"][:2000],
        "test_images": data["test_images"][:300],
        "test_labels": data["test_labels"][:300],
    }
    monkeypatch.setattr(resnet, "load_cifar10", lambda download=False: small)
    # Three epochs were too few: whether the int8 model then followed the real
    # one closely enough turned on how the training happened to round.
    monkeypatch.setattr(trainer, "EPOCHS", 6)
    monkeypatch.setattr(trainer, "HELD_OUT", 300)
    monkeypatch.setattr(trainer, "CALIBRATION", 200)
    monkeypatch.setattr(trainer, "PERCENTILES", (100.0, 99.9))
    before = (resnet.MODEL_PATH.read_bytes(), resnet.FACTS_PATH.read_bytes())
    facts = trainer.main()
    assert (resnet.MODEL_PATH.read_bytes(), resnet.FACTS_PATH.read_bytes()) == before
    assert "wrote" not in capsys.readouterr().out
    assert facts["training"]["images"] == 1700 and facts["test_images"] == 300
    # A network trained for a few seconds has no firm opinion of any image,
    # so the two models' answers differ more than a trained network's do.
    # They still agree on far more images than two unrelated answers would,
    # which is one in ten.
    assert facts["test_images_the_two_models_agree_on"] > 150
    assert abs(facts["float_test_accuracy"] - facts["int8_test_accuracy"]) < 0.1
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert set(tried) == {"100.0", "99.9"}
    assert facts["int8_held_out_accuracy"] == max(tried.values())
    assert 270_000 < facts["weights_and_biases"] < 276_000
