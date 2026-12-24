"""Milestone 16: a trained network with no conversion code of its own.

A small MobileNet trained on CIFAR-10, which is mostly depthwise and 1 x 1
convolutions, quantized by `st.quantize` and proved. The quantizer itself is
tested in `test_quantizer.py`; these tests are about the stored model.

CIFAR-10 is read from tinygrad's download cache and never fetched. Where it
is not there, the tests that need real images are skipped and the rest run
on made-up images.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import tinystark as st
from tinystark import ptq

# The stored MobileNet takes longer to read and check than a test of
# continuous integration may. Grouped convolutions are proved, on small
# models, in test_grouped_conv.py. A full run takes these.
pytestmark = pytest.mark.slow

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
mobilenet = load_example("mobilenet_cifar10")


@pytest.fixture(scope="module")
def quantized():
    return st.load_quantized(mobilenet.MODEL_PATH)


@pytest.fixture(scope="module")
def facts():
    return json.loads(mobilenet.FACTS_PATH.read_text())


@pytest.fixture(scope="module")
def cifar():
    data = resnet.load_cifar10()
    if data is None:
        pytest.skip("CIFAR-10 is not in tinygrad's download cache")
    return data


def made_up_images(seed, count):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(count, 3, 32, 32), dtype=np.int64).astype(np.uint8)


def test_the_stored_model_is_a_mobilenet(quantized, facts):
    ops, tensors = quantized.description.ops, quantized.report.tensors
    convs = [op.params for op, t in zip(ops, tensors) if t.kind == "conv2d"]
    depthwise = [c for c in convs if c.groups == c.c_in == c.c_out > 1]
    pointwise = [c for c in convs if c.kernel == (1, 1) and c.groups == 1]
    # The stem and the head, and three convolutions in each of eleven blocks.
    assert len(convs) == 35 and len(depthwise) == 11 and len(pointwise) == 23
    assert [t.kind for t in tensors].count("add") == 6
    assert (tensors[-2].kind, tensors[-1].kind) == ("avg_pool2d", "linear")
    count = sum(
        op.params.weight.size + op.params.bias.size
        for op, t in zip(ops, tensors)
        if t.weight_scale is not None
    )
    assert count == facts["weights_and_biases"]
    assert quantized.description.input_shape == resnet.INPUT_SHAPE
    assert quantized.input_scale == resnet.INPUT_SCALE


def test_the_stored_scales_are_the_ones_the_shifts_call_for(quantized):
    scales = quantized.scales
    for op, t in zip(quantized.description.ops, quantized.report.tensors):
        if t.weight_scale is not None:
            assert op.params.shift == t.weight_scale + scales[op.input] - t.pre_scale >= 1
            # A trained layer uses the int8 range, as the choice of scale makes it.
            assert np.abs(op.params.weight.astype(np.int64)).max() >= 64, op.name
        elif t.kind == "add":
            wanted = ptq.add_shifts(scales[op.inputs[0]], scales[op.inputs[1]], t.pre_scale)
            assert (op.layer.input_shifts, op.layer.shift) == wanted
        else:
            assert t.scale == scales[op.input]


def test_the_record_says_quantizing_cost_at_most_a_point(facts, quantized):
    """The milestone 16 exit test, as it was set before the model was made."""
    assert facts["float_test_accuracy"] > 0.85
    assert facts["float_test_accuracy"] - facts["int8_test_accuracy"] <= 0.01
    assert facts["int8_test_correct"] == round(facts["int8_test_accuracy"] * facts["test_images"])
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert tried[str(facts["quantization"]["percentile"])] == max(tried.values())
    assert {str(p): s for p, s in quantized.report.scores.items()} == tried
    assert quantized.report.percentile == facts["quantization"]["percentile"]


def test_the_stored_model_has_the_accuracy_recorded_for_it(quantized, facts, cifar):
    """The whole test set, in the integer arithmetic the proofs are about.
    This is exact: the model and the data are fixed."""
    predicted = quantized.evaluate(resnet.preprocess(cifar["test_images"])).argmax(axis=1)
    assert int((predicted == cifar["test_labels"]).sum()) == facts["int8_test_correct"]
    assert facts["test_images"] == 10000
    for label in range(10):
        of_label = cifar["test_labels"] == label
        assert (predicted[of_label] == label).mean() > 0.7, resnet.CLASSES[label]


def check_proved(result, images):
    quantized, x = result["quantized"], resnet.preprocess(images)
    assert result["accepted"] == [True] * len(images)
    scores = quantized.evaluate(x)
    for k in range(len(images)):
        # What was proved is the model's scores for this image, and the
        # spec's numpy reference agrees.
        assert np.array_equal(result["inputs"][k], x[k])
        assert np.array_equal(result["outputs"][k], scores[k])
        assert np.array_equal(st.evaluate_ref(quantized.description, x[k])[-1].y, scores[k])
        assert result["classes"][k] == int(scores[k].argmax())
    wrong = result["outputs"][0].copy()
    wrong[result["classes"][0]] -= 1
    assert not st.verify(
        result["commitment"], public_input=x[0], public_output=wrong, proof=result["proofs"][0]
    )
    assert not st.verify(
        result["commitment"],
        public_input=x[1],
        public_output=result["outputs"][0],
        proof=result["proofs"][0],
    )


def test_inferences_of_the_trained_model_on_made_up_images_are_proved(
    prover_binary, tmp_path, monkeypatch
):
    """Needs no dataset: the trained model, on images that are noise."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images = made_up_images(9, 2)
    result = mobilenet.main(tmp_path, images=images)
    check_proved(result, images)
    assert result["labels"] is None


@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_trained_model_is_proved_on_real_images(
    prover_binary, tmp_path, monkeypatch, cifar, parameters
):
    """The milestone 16 exit test: a trained MobileNet, converted by the
    quantizer alone, on images of the test set."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images, labels = cifar["test_images"][:4], cifar["test_labels"][:4]
    result = mobilenet.main(tmp_path, images=images, labels=labels, parameters=parameters)
    check_proved(result, images)
    # The first four test images are a cat, two ships and an airplane.
    assert result["labels"] == [3, 8, 8, 0]
    assert sum(c == label for c, label in zip(result["classes"], result["labels"])) >= 3
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters


@pytest.mark.slow
def test_the_training_script_trains_quantizes_and_measures(monkeypatch, capsys, tmp_path):
    """A short run of the script that made the stored model, on made-up data
    and with nothing written over the stored model. The script has no
    conversion code: what it hands `st.quantize` is the network it trained."""
    trainer = load_example("train_resnet20_cifar10")
    script = load_example("train_mobilenet_cifar10")
    rng = np.random.default_rng(0)
    data = {
        "train_images": made_up_images(1, 900),
        "train_labels": rng.integers(0, 10, 900).astype(np.uint8),
        "test_images": made_up_images(2, 200),
        "test_labels": rng.integers(0, 10, 200).astype(np.uint8),
    }
    stand_in = tmp_path / "archive"
    stand_in.write_bytes(b"made up")
    monkeypatch.setattr(script.resnet, "cifar10_cache_path", lambda: stand_in)
    monkeypatch.setattr(script.resnet, "load_cifar10", lambda download=False: data)
    monkeypatch.setattr(trainer, "BATCH", 64)
    monkeypatch.setattr(script, "EPOCHS", 2)
    monkeypatch.setattr(script, "HELD_OUT", 200)
    monkeypatch.setattr(script, "CALIBRATION", 100)
    monkeypatch.setattr(script, "PERCENTILES", (100.0, 99.9))
    # Fewer blocks, of each kind: a test of the script, not of the network.
    monkeypatch.setattr(script, "BLOCKS", ((1, 16, 1), (4, 24, 2), (4, 24, 1)))
    monkeypatch.setattr(script.mobilenet, "MODEL_PATH", tmp_path / "model")
    monkeypatch.setattr(script.mobilenet, "FACTS_PATH", tmp_path / "model.json")
    facts = script.main()
    assert not (tmp_path / "model").exists() and "wrote" not in capsys.readouterr().out
    assert facts["training"]["images"] == 700 and facts["test_images"] == 200
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert set(tried) == {"100.0", "99.9"}
    assert facts["int8_held_out_accuracy"] == max(tried.values())
    facts = script.main(write=True)
    assert json.loads((tmp_path / "model.json").read_text()) == facts
    stored = st.load_quantized(tmp_path / "model")
    scores = stored.evaluate(resnet.preprocess(data["test_images"]))
    assert int((scores.argmax(axis=1) == data["test_labels"]).sum()) == facts["int8_test_correct"]
