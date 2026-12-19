"""Milestone 13: a trained model.

A LeNet-5 trained on MNIST with tinygrad, quantized to the int8 spec, and
proved. These tests check the quantization helpers, that the stored model is
what its record says, that the batch evaluation used to measure accuracy is
the model itself, and that inferences of the trained model on real digits
are proved end to end.

MNIST is read from tinygrad's download cache and never fetched. Where it is
not there, the tests that need real digits are skipped and the rest run on
made-up images.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import ptq
from stark_tinygrad import quant as Q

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


lenet = load_example("lenet5_mnist")
import hand_conversion as hand  # noqa: E402


@pytest.fixture(scope="module")
def layers():
    return lenet.load_layers()


@pytest.fixture(scope="module")
def facts():
    return json.loads(lenet.FACTS_PATH.read_text())


@pytest.fixture(scope="module")
def mnist(facts):
    """MNIST from the cache, if it is there and is the data the model was
    measured on."""
    data = lenet.load_mnist()
    if data is None:
        pytest.skip("MNIST is not in tinygrad's download cache")
    return data


def made_up_images(seed, count):
    """Bytes in the shape of digits: mostly dark, with bright strokes."""
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(count, 1, 28, 28), dtype=np.int64)
    images[rng.random(images.shape) < 0.7] = 0
    return images.astype(np.uint8)


def reference_scores(layers, x):
    """The model on one int8 image, from the spec's numpy reference, a layer
    at a time."""
    relu = st.relu_table()
    pool = Q.MaxPoolParams(2)
    h = Q.activation_ref(Q.conv2d_ref(x, layers["conv1"]), relu)
    h = Q.max_pool2d_ref(h, pool)
    h = Q.activation_ref(Q.conv2d_ref(h, layers["conv2"]), relu)
    h = Q.max_pool2d_ref(h, pool).reshape(-1)
    h = Q.activation_ref(Q.linear_ref(h, layers["fc1"]), relu)
    h = Q.activation_ref(Q.linear_ref(h, layers["fc2"]), relu)
    return Q.linear_ref(h, layers["fc3"])


# --------------------------------------------------------------------------
# Quantization helpers
# --------------------------------------------------------------------------


def test_a_scale_is_the_largest_that_holds_the_magnitude():
    # 1.0 at scale 6 is 64; at scale 7 it would be 128.
    assert ptq.scale_for(1.0) == 6
    # Just under 1 still rounds to 127 at scale 7.
    assert ptq.scale_for(0.99) == 7
    assert ptq.scale_for(127.0) == 0 and ptq.scale_for(64.0) == 0
    # 63.5 doubles to 127 exactly; 63.75 doubles to 127.5, which rounds up.
    assert ptq.scale_for(63.5) == 1 and ptq.scale_for(63.75) == 0
    assert ptq.scale_for(0.3) == 8  # 76.8 -> 77
    # Nothing to hold: the cap. Too large for any scale: 0, and it saturates.
    assert ptq.scale_for(0.0) == ptq.MAX_SCALE == 24
    assert ptq.scale_for(1e-12) == 24
    assert ptq.scale_for(1000.0) == 0
    for magnitude in [0.001, 0.07, 0.5, 0.999, 1.0, 3.3, 20.0, 126.0]:
        f = ptq.scale_for(magnitude)
        assert np.rint(magnitude * 2.0**f) <= 127
        assert f == ptq.MAX_SCALE or np.rint(magnitude * 2.0 ** (f + 1)) > 127
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(Q.QuantError):
            ptq.scale_for(bad)


def test_values_are_rounded_to_nearest_and_saturated():
    values = np.array([0.0, 0.25, 0.26, -0.25, 0.74, 1.5, -1.5, 100.0, -100.0, 31.75, -32.0])
    got = ptq.quantize_values(values, 2)
    assert got.dtype == np.int8
    assert got.tolist() == [0, 1, 1, -1, 3, 6, -6, 127, -128, 127, -128]
    # Halves go to the even integer.
    assert ptq.quantize_values(np.array([0.5, 1.5, 2.5, -0.5, -1.5]), 0).tolist() == [0, 2, 2, 0, -2]
    assert ptq.dequantize(got[:3], 2).tolist() == [0.0, 0.25, 0.25]
    with pytest.raises(Q.QuantError):
        ptq.quantize_values(np.array([np.nan]), 2)
    # Within its scale a value is off by at most half a step.
    rng = np.random.default_rng(0)
    values = rng.normal(0, 0.2, size=1000)
    f = ptq.scale_for(np.abs(values).max())
    error = np.abs(ptq.dequantize(ptq.quantize_values(values, f), f) - values)
    assert error.max() <= 2.0 ** -(f + 1)


def test_a_layer_is_quantized_to_the_spec():
    rng = np.random.default_rng(1)
    weight = rng.normal(0, 0.3, size=(4, 6))
    bias = rng.normal(0, 0.5, size=4)
    q = ptq.quantize_layer(weight, bias, 7, 5.0)
    assert q.f_w == ptq.scale_for(np.abs(weight).max())
    assert q.f_y == ptq.scale_for(5.0) == 4
    assert q.shift == q.f_w + 7 - q.f_y >= 1
    assert q.weight.dtype == np.int8 and q.bias.dtype == np.int32
    assert np.array_equal(q.weight, np.rint(weight * 2.0**q.f_w).astype(np.int8))
    # The bias is at the accumulator's scale.
    assert np.array_equal(q.bias, np.rint(bias * 2.0 ** (q.f_w + 7)).astype(np.int32))
    # It is a layer the spec accepts, and it computes the real layer to
    # within the rounding of its output.
    params = st.LinearParams(q.weight, q.bias, q.shift)
    x = rng.integers(-128, 128, size=6).astype(np.int8)
    real = weight @ ptq.dequantize(x, 7) + bias
    got = ptq.dequantize(Q.linear_ref(x, params), q.f_y)
    inside = np.abs(real) < 7.5
    assert inside.any()
    # Half a step of the output, and the weights' and bias's own rounding.
    slack = 2.0 ** -(q.f_y + 1) + 6 * 2.0 ** -(q.f_w + 1) + 2.0 ** -(q.f_w + 8)
    assert np.abs(got - real)[inside].max() <= slack


def test_the_output_scale_leaves_a_shift_of_at_least_one():
    weight = np.array([[100.0, -50.0]])  # scale 0
    q = ptq.quantize_layer(weight, np.array([0.0]), 3, 0.01)
    # The output would hold 13 fractional bits; the shift allows 2.
    assert (q.f_w, q.f_y, q.shift) == (0, 2, 1)
    with pytest.raises(Q.QuantError, match="no shift"):
        ptq.quantize_layer(weight, np.array([0.0]), 0, 1.0)
    for bad_f in (-1, 1.5, True):
        with pytest.raises(Q.QuantError):
            ptq.quantize_layer(weight, np.array([0.0]), bad_f, 1.0)
    with pytest.raises(Q.QuantError):
        ptq.quantize_layer(weight, np.array([0.0, 0.0]), 3, 1.0)
    with pytest.raises(Q.QuantError, match="int32"):
        ptq.quantize_layer(np.array([[0.001]]), np.array([1e9]), 7, 1.0)


# --------------------------------------------------------------------------
# The stored model
# --------------------------------------------------------------------------


def test_the_stored_model_is_what_its_record_says(layers, facts):
    shapes = [layers[name].weight.shape for name in lenet.LAYERS]
    assert shapes == [(6, 1, 5, 5), (16, 6, 5, 5), (120, 400), (84, 120), (10, 84)]
    count = sum(p.weight.size + p.bias.size for p in layers.values())
    assert count == facts["weights_and_biases"] == 61706
    assert layers["conv1"].padding == (2, 2) and layers["conv2"].padding == (0, 0)
    scales = facts["quantization"]["scales"]
    assert scales["input"] == lenet.INPUT_SCALE == 7
    f_x = scales["input"]
    for name in lenet.LAYERS:
        assert layers[name].shift == scales[name]["shift"]
        assert scales[name]["shift"] == scales[name]["weight"] + f_x - scales[name]["output"] >= 1
        f_x = scales[name]["output"]
        # A trained layer uses the int8 range: its largest weight is in the
        # upper half, as the choice of scale makes it.
        assert np.abs(layers[name].weight.astype(np.int64)).max() >= 64
    assert facts["int8_test_correct"] == round(facts["int8_test_accuracy"] * facts["test_images"])
    # The trained model is a classifier, and quantizing it cost little.
    assert facts["int8_test_accuracy"] > 0.98
    assert abs(facts["float_test_accuracy"] - facts["int8_test_accuracy"]) < 0.005


def test_a_file_that_is_not_the_model_is_refused(layers, tmp_path):
    arrays = {}
    for name in lenet.LAYERS:
        arrays[f"{name}.weight"] = layers[name].weight
        arrays[f"{name}.bias"] = layers[name].bias
        arrays[f"{name}.shift"] = np.array(layers[name].shift, dtype=np.int64)
    good = tmp_path / "good.npz"
    np.savez(good, **arrays)
    again = lenet.load_layers(good)
    assert all(np.array_equal(again[n].weight, layers[n].weight) for n in lenet.LAYERS)

    def attempt(change, error):
        changed = dict(arrays)
        change(changed)
        path = tmp_path / "bad.npz"
        np.savez(path, **changed)
        with pytest.raises(error):
            lenet.load_layers(path)

    attempt(lambda a: a.pop("fc2.bias"), ValueError)
    attempt(lambda a: a.__setitem__("extra", np.zeros(1)), ValueError)
    attempt(lambda a: a.__setitem__("fc3.weight", a["fc3.weight"][:9]), ValueError)

    # A last layer of nine scores: a layer the spec accepts, and not this
    # model's.
    def nine_scores(a):
        a["fc3.weight"], a["fc3.bias"] = a["fc3.weight"][:9], a["fc3.bias"][:9]

    attempt(nine_scores, ValueError)
    with pytest.raises(ValueError, match="does not hold LeNet-5's weights"):
        changed = dict(arrays)
        nine_scores(changed)
        np.savez(tmp_path / "nine.npz", **changed)
        lenet.load_layers(tmp_path / "nine.npz")
    attempt(lambda a: a.__setitem__("conv1.weight", a["conv1.weight"].astype(np.int16)), ValueError)
    attempt(lambda a: a.__setitem__("fc1.shift", np.array(0, dtype=np.int64)), ValueError)
    # Saved again by the example's own function, it is the same file.
    lenet.save_layers(tmp_path / "saved.npz", layers)
    assert (tmp_path / "saved.npz").read_bytes() == lenet.MODEL_PATH.read_bytes()


def test_an_image_is_read_as_halved_bytes():
    pixels = np.array([0, 1, 2, 127, 128, 254, 255], dtype=np.uint8)
    x = lenet.preprocess(pixels)
    assert x.dtype == np.int8 and x.tolist() == [0, 0, 1, 63, 64, 127, 127]
    with pytest.raises(ValueError):
        lenet.preprocess(pixels.astype(np.int8))


# --------------------------------------------------------------------------
# The batch evaluation is the model
# --------------------------------------------------------------------------


def test_the_batch_evaluation_is_the_reference(layers):
    """Accuracy is measured a batch at a time, here with the hand-written
    evaluation. It must be the spec's arithmetic: here it is held against the
    numpy reference, a layer at a time, image by image."""
    x = lenet.preprocess(made_up_images(3, 40))
    # Extremes too: all dark, all bright, and int8 values an image never has.
    x[0], x[1] = 0, 127
    x[2] = np.random.default_rng(4).integers(-128, 128, size=(1, 28, 28)).astype(np.int8)
    scores = hand.lenet_forward_batch(layers, x)
    assert scores.dtype == np.int8 and scores.shape == (40, 10)
    for k in range(40):
        assert np.array_equal(scores[k], reference_scores(layers, x[k])), k
    assert len({tuple(row) for row in scores.tolist()}) > 30
    with pytest.raises(ValueError):
        hand.lenet_forward_batch(layers, x.astype(np.int16))
    with pytest.raises(ValueError):
        hand.lenet_forward_batch(layers, x.reshape(40, 28, 28))


def test_the_batch_evaluation_saturates_as_the_reference_does():
    """The trained model seldom saturates, so its own weights would not show
    a batch evaluation that forgot to. Random weights with small shifts
    saturate at every layer."""
    rng = np.random.default_rng(12)

    def weights(*shape):
        return rng.integers(-128, 128, size=shape, dtype=np.int64).astype(np.int8)

    def bias(n):
        return rng.integers(-500, 501, size=n, dtype=np.int64).astype(np.int32)

    loud = {
        "conv1": st.ConvParams(weights(6, 1, 5, 5), bias(6), 5, padding=2),
        "conv2": st.ConvParams(weights(16, 6, 5, 5), bias(16), 7),
        "fc1": st.LinearParams(weights(120, 400), bias(120), 8),
        "fc2": st.LinearParams(weights(84, 120), bias(84), 7),
        "fc3": st.LinearParams(weights(10, 84), bias(10), 6),
    }
    x = lenet.preprocess(made_up_images(6, 12))
    # Both ways, at the first layer and at the last.
    first = Q.rescale_ref(Q.conv_accumulate_ref(x[0], loud["conv1"]), 5)
    assert first.max() > 127 and first.min() < -128
    scores = hand.lenet_forward_batch(loud, x)
    assert (scores == 127).any() and (scores == -128).any()
    for k in range(12):
        assert np.array_equal(scores[k], reference_scores(loud, x[k])), k


def test_the_batch_evaluation_is_the_model_tinygrad_runs(layers, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    model = lenet.make_model(layers)
    x = lenet.preprocess(made_up_images(5, 4))
    scores = hand.lenet_forward_batch(layers, x)
    for k in range(4):
        assert np.array_equal(model(Tensor(x[k], device=device)).numpy(), scores[k])


def test_the_digit_is_the_first_largest_score():
    assert lenet.digit(np.array([1, 5, 5, -3, 0, 0, 0, 0, 0, 0], dtype=np.int8)) == 1
    assert lenet.digit(np.array([-128] * 9 + [-127], dtype=np.int8)) == 9


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------


def test_nothing_is_fetched_unless_asked(monkeypatch, tmp_path):
    """Without the cache the loader gives nothing, and does not touch the
    network. Asked to download, it goes through tinygrad's own loader."""
    import urllib.request

    def refuse(*args, **kwargs):
        raise AssertionError("the network was used")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(lenet, "mnist_cache_path", lambda file: tmp_path / file)
    assert lenet.load_mnist() is None
    assert lenet.load_mnist(download=False) is None
    # With download: tinygrad's loader is called, here a stand-in that
    # writes four small files of the right form.
    import tinygrad.nn.datasets as datasets

    called = []

    def fake_mnist():
        called.append(True)
        for key, file in lenet.MNIST_FILES.items():
            count = 3
            if key.endswith("images"):
                body = (2051).to_bytes(4, "big") + count.to_bytes(4, "big") + bytes(8)
                body += bytes(range(256)) * 9 + bytes(count * 784 - 2304)
            else:
                body = (2049).to_bytes(4, "big") + count.to_bytes(4, "big") + bytes([7, 2, 1])
            (tmp_path / file).write_bytes(body)

    monkeypatch.setattr(datasets, "mnist", fake_mnist)
    data = lenet.load_mnist(download=True)
    assert called == [True]
    assert data["test_images"].shape == (3, 1, 28, 28) and data["test_images"].dtype == np.uint8
    assert data["test_labels"].tolist() == [7, 2, 1]
    assert data["train_images"][0, 0, 0, :4].tolist() == [0, 1, 2, 3]
    # A file that is not what it should be is refused, not read.
    (tmp_path / lenet.MNIST_FILES["test_labels"]).write_bytes(bytes(20))
    with pytest.raises(ValueError, match="not an MNIST label file"):
        lenet.load_mnist()
    (tmp_path / lenet.MNIST_FILES["test_labels"]).write_bytes(
        (2049).to_bytes(4, "big") + (3).to_bytes(4, "big") + bytes(3)
    )
    (tmp_path / lenet.MNIST_FILES["test_images"]).write_bytes(
        (2051).to_bytes(4, "big") + (3).to_bytes(4, "big") + bytes(100)
    )
    with pytest.raises(ValueError, match="not an MNIST image file"):
        lenet.load_mnist()


def test_the_cached_data_is_mnist(mnist, facts):
    import hashlib

    assert mnist["train_images"].shape == (60000, 1, 28, 28)
    assert mnist["test_images"].shape == (10000, 1, 28, 28)
    # The test set's labels, counted: MNIST's own numbers.
    counts = np.bincount(mnist["test_labels"]).tolist()
    assert counts == [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
    # And it is the data the model was measured on.
    for key, file in lenet.MNIST_FILES.items():
        digest = hashlib.sha256(lenet.mnist_cache_path(file).read_bytes()).hexdigest()
        assert digest == facts["dataset_sha256"][key], key


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------


def test_the_stored_model_has_the_accuracy_recorded_for_it(layers, facts, mnist):
    """The whole test set, in the integer arithmetic the proofs are about.
    This is exact: the model and the data are fixed, so the count of right
    answers is one number."""
    scores = hand.lenet_forward_batch(layers, lenet.preprocess(mnist["test_images"]))
    predicted = scores.argmax(axis=1)
    correct = int((predicted == mnist["test_labels"]).sum())
    assert correct == facts["int8_test_correct"] == 9888
    assert facts["test_images"] == 10000
    # It is right on every kind of digit, not on some.
    for label in range(10):
        of_label = mnist["test_labels"] == label
        assert (predicted[of_label] == label).mean() > 0.97, label
    # The held-out part of the training set, likewise.
    held = hand.lenet_forward_batch(layers, lenet.preprocess(mnist["train_images"][-5000:]))
    held_accuracy = float((held.argmax(axis=1) == mnist["train_labels"][-5000:]).mean())
    assert held_accuracy == pytest.approx(facts["int8_held_out_accuracy"], abs=1e-9)


# --------------------------------------------------------------------------
# The exit test: proofs of the trained model's inferences
# --------------------------------------------------------------------------


def check_proved(result, layers, images):
    count = len(images)
    assert result["accepted"] == [True] * count
    x = lenet.preprocess(images)
    scores = hand.lenet_forward_batch(layers, x)
    for k in range(count):
        # What was proved is the model's scores for this image.
        assert np.array_equal(result["outputs"][k], scores[k])
        assert np.array_equal(result["inputs"][k], x[k])
        assert result["digits"][k] == int(scores[k].argmax())
    kinds = [op.kind for op in result["description"].ops]
    assert kinds == ["conv2d", "max_pool2d", "conv2d", "max_pool2d", "linear", "linear", "linear"]
    # A proof is for its own image and its own scores.
    wrong = result["outputs"][0].copy()
    wrong[result["digits"][0]] -= 1
    assert not st.verify(
        result["commitment"], public_input=x[0], public_output=wrong, proof=result["proofs"][0]
    )
    if count > 1:
        assert not np.array_equal(x[0], x[1])
        assert not st.verify(
            result["commitment"],
            public_input=x[1],
            public_output=result["outputs"][0],
            proof=result["proofs"][0],
        )
        assert not st.verify(
            result["commitment"],
            public_input=x[1],
            public_output=result["outputs"][1],
            proof=result["proofs"][0],
        )


def test_inferences_of_the_trained_model_on_made_up_images_are_proved(
    prover_binary, tmp_path, monkeypatch, layers
):
    """Needs no dataset: the trained model, on images that are not digits."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    images = made_up_images(9, 2)
    result = lenet.main(tmp_path, images=images)
    check_proved(result, layers, images)
    assert result["labels"] is None


@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_trained_model_is_proved_on_real_digits(
    prover_binary, tmp_path, monkeypatch, layers, mnist, parameters
):
    """The milestone 13 exit test: a LeNet-5 trained on MNIST, on digits of
    the test set. The proofs verify, and the digit each proved output names
    is the image's label."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    images, labels = mnist["test_images"][:5], mnist["test_labels"][:5]
    result = lenet.main(tmp_path, images=images, labels=labels, parameters=parameters)
    check_proved(result, layers, images)
    assert labels.tolist() == [7, 2, 1, 0, 4]
    assert result["digits"] == result["labels"] == [7, 2, 1, 0, 4]
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters
    assert commitment["public_input"]["len"] == 784 and commitment["public_output"]["len"] == 10
    # One commitment for every digit: the model was set up once.
    assert len(result["proofs"]) == 5 and len({p.parent for p in result["proofs"]}) == 5


def test_a_digit_the_model_gets_wrong_is_proved_like_any_other(
    prover_binary, tmp_path, monkeypatch, layers, mnist
):
    """A proof says what the model computed, not that it was right. The
    first test digit the model misnames is proved, and the proved scores
    name the wrong digit."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    scores = hand.lenet_forward_batch(layers, lenet.preprocess(mnist["test_images"][:2000]))
    wrong = np.flatnonzero(scores.argmax(axis=1) != mnist["test_labels"][:2000])
    assert len(wrong) > 0
    k = int(wrong[0])
    result = lenet.main(
        tmp_path, images=mnist["test_images"][k : k + 1], labels=mnist["test_labels"][k : k + 1]
    )
    assert result["accepted"] == [True]
    assert result["digits"][0] != result["labels"][0]
    assert np.array_equal(result["outputs"][0], scores[k])


# --------------------------------------------------------------------------
# The training script
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_training_script_trains_quantizes_and_measures(mnist, monkeypatch, capsys):
    """A short run of the script that made the stored model: a few hundred
    steps, and nothing written. It learns, and its int8 model follows its
    real one."""
    trainer = load_example("train_lenet5_mnist")
    monkeypatch.setattr(trainer, "STEPS", 300)
    before = (lenet.MODEL_PATH.read_bytes(), lenet.FACTS_PATH.read_bytes())
    facts = trainer.main()
    assert (lenet.MODEL_PATH.read_bytes(), lenet.FACTS_PATH.read_bytes()) == before
    assert "wrote" not in capsys.readouterr().out
    assert facts["float_test_accuracy"] > 0.9
    assert abs(facts["float_test_accuracy"] - facts["int8_test_accuracy"]) < 0.02
    assert facts["test_digits_the_two_models_agree_on"] > 9700
    assert facts["weights_and_biases"] == 61706
    assert facts["training"]["images"] == 55000
    for name in lenet.LAYERS:
        assert facts["quantization"]["scales"][name]["shift"] >= 1


def test_the_real_network_reads_what_the_int8_input_stands_for():
    """Training sees exactly the values the int8 input stands for, so the
    input is not a place where the two models differ."""
    trainer = load_example("train_lenet5_mnist")
    pixels = np.arange(256, dtype=np.uint8).reshape(1, 1, 16, 16)
    real = trainer.real_input(pixels)
    assert real.dtype == np.float32 and real.shape == pixels.shape
    assert np.array_equal(real * 2**lenet.INPUT_SCALE, lenet.preprocess(pixels))
    assert real.min() == 0 and real.max() == 127 / 128
