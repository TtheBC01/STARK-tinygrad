"""The exit tests of milestones 19 to 21: trained transformers.

One small vision transformer trained on CIFAR-10 twice, with batch
normalization (milestone 19) and with layer normalization (milestone 20),
quantized by `st.quantize` (milestone 21) and proved. What the quantizer
does with a transformer is tested in `test_quantize_transformers.py`; these
tests are about the stored models and the script that made them.

CIFAR-10 is read from tinygrad's download cache and never fetched. Where it
is not there, the tests that need real images are skipped and the rest run
on made-up images.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from test_trained_mobilenet import load_example, made_up_images, resnet

import tinystark as st
from tinystark import ptq

transformer = load_example("transformer_cifar10")


@pytest.fixture(scope="module", params=["batch normalization", "layer normalization"])
def normalization(request):
    return request.param


@pytest.fixture(scope="module")
def model_path(normalization):
    return {
        "batch normalization": transformer.MODEL_PATH,
        "layer normalization": transformer.LAYER_NORM_MODEL_PATH,
    }[normalization]


@pytest.fixture(scope="module")
def stored(model_path):
    return transformer.load_model(model_path)


@pytest.fixture(scope="module")
def facts(model_path):
    return json.loads(model_path.with_suffix(".json").read_text())


@pytest.fixture(scope="module")
def cifar():
    data = resnet.load_cifar10()
    if data is None:
        pytest.skip("CIFAR-10 is not in tinygrad's download cache")
    return data


def test_the_stored_model_is_a_transformer(stored, facts, normalization):
    description = stored.description
    ops, shapes = description.ops, description.shapes
    kinds = [op.kind for op in ops]
    assert kinds.count("channel_dot") == kinds.count("softmax_average") == transformer.DEPTH
    assert kinds.count("add") == 3 * transformer.DEPTH
    # Two for the stem, seven for each block and one for the mean.
    assert kinds.count("conv2d") == 2 + 7 * transformer.DEPTH + 1 and kinds[-1] == "linear"
    # Two for each block and one before the mean, or none at all.
    norms = 2 * transformer.DEPTH + 1 if normalization == "layer normalization" else 0
    assert kinds.count("layer_norm") == norms
    assert facts["training"]["normalization"] == normalization
    tokens = transformer.GRID**2
    producer = {op.output: op for op in ops}
    for op in ops:
        if op.kind == "channel_dot":
            assert op.params.groups == transformer.HEADS
            assert shapes[op.output] == (transformer.HEADS, tokens, tokens)
            # Queries and keys are two layers of one tensor.
            q, k = (producer[name] for name in op.inputs)
            assert q.kind == k.kind == "conv2d" and q.input == k.input and q is not k
        if op.kind == "softmax_average":
            scores, values = (producer[name] for name in op.inputs)
            assert scores.kind == "channel_dot" and values.kind == "conv2d"
            assert values.input == producer[scores.inputs[0]].input
    trainer = load_example("train_transformer_cifar10")
    assert trainer.weight_count(stored) == facts["weights_and_biases"]
    assert description.input_shape == resnet.INPUT_SHAPE


def test_the_stored_scales_are_the_ones_the_shifts_call_for(stored):
    by_tensor = stored.scales
    assert stored.input_scale == resnet.INPUT_SCALE
    for op in stored.description.ops:
        f = [by_tensor[name] for name in op.inputs]
        if op.kind == "add":
            wanted = ptq.add_shifts(*f, by_tensor[op.output])
            assert (op.layer.input_shifts, op.layer.shift) == wanted
        elif op.kind == "channel_dot":
            assert op.params.shift == f[0] + f[1] - by_tensor[op.output] >= 1
        elif op.kind == "softmax_average":
            # The weights are the exponentials of scores at that scale, over
            # the square root of a head's channels.
            temperature = math.sqrt(transformer.CHANNELS / transformer.HEADS)
            assert np.array_equal(op.params.weights, st.softmax_weights(f[0], temperature))
            assert by_tensor[op.output] == f[1]
        elif op.kind == "layer_norm":
            # A trained normalization has gains near one, whatever the scale
            # of what it reads.
            gain = op.params.gain * 2.0 ** -(by_tensor[op.output] + op.params.shift)
            assert (op.params.scale == 1).all() and 0.1 < np.median(np.abs(gain)) < 3


def test_the_record_says_quantizing_cost_at_most_a_point(facts):
    assert facts["float_test_accuracy"] > 0.85
    assert facts["float_test_accuracy"] - facts["int8_test_accuracy"] <= 0.01
    assert facts["int8_test_correct"] == round(facts["int8_test_accuracy"] * facts["test_images"])
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert tried[str(facts["quantization"]["percentile"])] == max(tried.values())


@pytest.mark.slow
def test_the_stored_model_has_the_accuracy_recorded_for_it(stored, facts, cifar):
    """The whole test set, in the integer arithmetic the proofs are about.
    This is exact: the model and the data are fixed."""
    scores = stored.evaluate(resnet.preprocess(cifar["test_images"]))
    predicted = scores.argmax(axis=1)
    assert int((predicted == cifar["test_labels"]).sum()) == facts["int8_test_correct"]
    assert facts["test_images"] == 10000


def check_proved(result, images):
    description, x = result["description"], resnet.preprocess(images)
    assert result["accepted"] == [True] * len(images)
    scores = st.evaluate_batch(description, x)
    for k in range(len(images)):
        # What was proved is the model's scores for this image, and the
        # spec's numpy reference agrees.
        assert np.array_equal(result["inputs"][k], x[k])
        assert np.array_equal(result["outputs"][k], scores[k])
        assert np.array_equal(st.evaluate_ref(description, x[k])[-1].y, scores[k])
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


def test_inferences_of_the_trained_transformer_on_made_up_images_are_proved(
    prover_binary, tmp_path, monkeypatch, model_path
):
    """Needs no dataset: the trained model, on images that are noise."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images = made_up_images(19, 2)
    result = transformer.main(tmp_path, images=images, path=model_path)
    check_proved(result, images)
    assert result["labels"] is None


@pytest.mark.slow
@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_trained_transformer_is_proved_on_real_images(
    prover_binary, tmp_path, monkeypatch, cifar, model_path, parameters
):
    """The exit tests of milestones 19 and 20, on images of the test set."""
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    images, labels = cifar["test_images"][:4], cifar["test_labels"][:4]
    result = transformer.main(
        tmp_path, images=images, labels=labels, path=model_path, parameters=parameters
    )
    check_proved(result, images)
    # The first four test images are a cat, two ships and an airplane.
    assert result["labels"] == [3, 8, 8, 0]
    assert sum(c == label for c, label in zip(result["classes"], result["labels"])) >= 3
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters


# --------------------------------------------------------------------------
# The training script
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trainer():
    return load_example("train_transformer_cifar10")


def test_the_script_has_no_conversion_of_its_own(trainer):
    """The exit test of milestone 21. It makes no int8 layer and chooses no
    scale: it trains a network and hands it over."""
    source = (Path(trainer.__file__)).read_text()
    assert "st.quantize(" in source
    used = set(re.findall(r"\bst\.(\w+)", source))
    assert used == {"quantize", "Quantized"}
    assert "ptq" not in source


def test_augmentation_blanks_a_square(trainer):
    images = made_up_images(1, 30)
    out = trainer.augment(np.random.default_rng(0), images)
    assert out.shape == images.shape and out.dtype == np.uint8
    blank = (out == 120).all(axis=1).sum(axis=(1, 2))
    assert (blank >= (trainer.BLANK // 2) ** 2).all() and (blank <= trainer.BLANK**2 + 4).all()


@pytest.mark.slow
def test_the_training_script_trains_quantizes_and_measures(
    trainer, monkeypatch, capsys, tmp_path, normalization
):
    """A short run of the script that made the stored model, on made-up data
    and with nothing written over the stored model."""
    rng = np.random.default_rng(0)
    data = {
        "train_images": made_up_images(1, 600),
        "train_labels": rng.integers(0, 10, 600).astype(np.uint8),
        "test_images": made_up_images(2, 100),
        "test_labels": rng.integers(0, 10, 100).astype(np.uint8),
    }
    stand_in = tmp_path / "archive"
    stand_in.write_bytes(b"made up")
    monkeypatch.setattr(trainer.resnet, "cifar10_cache_path", lambda: stand_in)
    monkeypatch.setattr(trainer.resnet, "load_cifar10", lambda download=False: data)
    monkeypatch.setattr(trainer.transformer, "DEPTH", 1)
    for name, value in dict(BATCH=64, EPOCHS=2, HELD_OUT=200, CALIBRATION=100).items():
        monkeypatch.setattr(trainer, name, value)
    monkeypatch.setattr(trainer, "PERCENTILES", (100.0, 99.9))
    for name in ("MODEL_PATH", "LAYER_NORM_MODEL_PATH"):
        monkeypatch.setattr(trainer.transformer, name, tmp_path / "model")
    for name in ("FACTS_PATH", "LAYER_NORM_FACTS_PATH"):
        monkeypatch.setattr(trainer.transformer, name, tmp_path / "model.json")
    facts = trainer.main(write=True, normalization=normalization)
    assert "wrote" in capsys.readouterr().out
    assert json.loads((tmp_path / "model.json").read_text()) == facts
    assert facts["training"]["images"] == 400 and facts["test_images"] == 100
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert set(tried) == {"100.0", "99.9"}
    stored = transformer.load_model(tmp_path / "model")
    scores = stored.evaluate(resnet.preprocess(data["test_images"]))
    assert int((scores.argmax(axis=1) == data["test_labels"]).sum()) == facts["int8_test_correct"]
