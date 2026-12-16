"""Milestone 19's exit test: a trained transformer.

A small vision transformer trained on CIFAR-10 with batch normalization,
quantized and proved. `st.quantize` does not take attention yet, so the
conversion is in the training script, and is tested here with it.

CIFAR-10 is read from tinygrad's download cache and never fetched. Where it
is not there, the tests that need real images are skipped and the rest run
on made-up images.
"""

import json
import math

import numpy as np
import pytest
from test_cnn_proof import export_mod
from test_trained_mobilenet import load_example, made_up_images, resnet

import stark_tinygrad as st
from stark_tinygrad import ptq
from stark_tinygrad.evaluate import model_from_steps

transformer = load_example("transformer_cifar10")


@pytest.fixture(scope="module")
def stored():
    return transformer.load_model()


@pytest.fixture(scope="module")
def facts():
    return json.loads(transformer.FACTS_PATH.read_text())


@pytest.fixture(scope="module")
def cifar():
    data = resnet.load_cifar10()
    if data is None:
        pytest.skip("CIFAR-10 is not in tinygrad's download cache")
    return data


def test_the_stored_model_is_a_transformer(stored, facts):
    _, description = stored
    ops, shapes = description.ops, description.shapes
    kinds = [op.kind for op in ops]
    assert kinds.count("channel_dot") == kinds.count("softmax_average") == transformer.DEPTH
    assert kinds.count("add") == 3 * transformer.DEPTH
    # Two for the stem, seven for each block and one for the mean.
    assert kinds.count("conv2d") == 2 + 7 * transformer.DEPTH + 1 and kinds[-1] == "linear"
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
    assert sum(a.size for a in trainer.weight_arrays(description)) == facts["weights_and_biases"]
    assert description.input_shape == resnet.INPUT_SHAPE


def test_the_stored_scales_are_the_ones_the_shifts_call_for(stored, facts):
    _, description = stored
    scales = facts["quantization"]["scales"]
    by_tensor = dict(zip(description.shapes, scales.values(), strict=True))
    assert scales["input"] == resnet.INPUT_SCALE
    for op in description.ops:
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


def test_the_record_says_quantizing_cost_at_most_a_point(facts):
    assert facts["float_test_accuracy"] > 0.85
    assert facts["float_test_accuracy"] - facts["int8_test_accuracy"] <= 0.01
    assert facts["int8_test_correct"] == round(facts["int8_test_accuracy"] * facts["test_images"])
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert tried[str(facts["quantization"]["percentile"])] == max(tried.values())


def test_the_stored_model_has_the_accuracy_recorded_for_it(stored, facts, cifar):
    """The whole test set, in the integer arithmetic the proofs are about.
    This is exact: the model and the data are fixed."""
    _, description = stored
    scores = st.evaluate_batch(description, resnet.preprocess(cifar["test_images"]))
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
    prover_binary, tmp_path, monkeypatch
):
    """Needs no dataset: the trained model, on images that are noise."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    images = made_up_images(19, 2)
    result = transformer.main(tmp_path, images=images)
    check_proved(result, images)
    assert result["labels"] is None


@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_the_trained_transformer_is_proved_on_real_images(
    prover_binary, tmp_path, monkeypatch, cifar, parameters
):
    """The milestone 19 exit test, on images of the test set."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    images, labels = cifar["test_images"][:4], cifar["test_labels"][:4]
    result = transformer.main(tmp_path, images=images, labels=labels, parameters=parameters)
    check_proved(result, images)
    # The first four test images are a cat, two ships and an airplane.
    assert result["labels"] == [3, 8, 8, 0]
    assert sum(c == label for c, label in zip(result["classes"], result["labels"])) >= 3
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == parameters


# --------------------------------------------------------------------------
# The training script and its conversion
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trainer():
    return load_example("train_transformer_cifar10")


def small_net(trainer, monkeypatch, blocks=1):
    monkeypatch.setattr(trainer.transformer, "DEPTH", blocks)
    return trainer.FloatTransformer()


def test_folding_a_normalization_changes_nothing(trainer, monkeypatch):
    """Into the convolution before it, and into the layer that reads it."""
    from tinygrad import Tensor

    net = small_net(trainer, monkeypatch)
    rng = np.random.default_rng(3)
    for bn in (net.bn1, net.blocks[0].norm1):
        n = bn.weight.shape[0]
        for name, low, high in [("weight", 0.5, 2), ("bias", -1, 1), ("running_mean", -1, 1), ("running_var", 0.2, 3)]:
            getattr(bn, name).assign(Tensor(rng.uniform(low, high, n).astype(np.float32))).realize()
    x = Tensor(rng.normal(size=(2, 3, 32, 32)).astype(np.float32))
    weight, bias = trainer.normalized_after(net.conv1, net.bn1)
    folded = x.conv2d(Tensor(weight.astype(np.float32)), Tensor(bias.astype(np.float32)), stride=2, padding=1)
    assert np.allclose(folded.numpy(), net.bn1(net.conv1(x)).numpy(), atol=1e-4)
    block = net.blocks[0]
    x = Tensor(rng.normal(size=(2, trainer.CHANNELS, 8, 8)).astype(np.float32))
    weight, bias = trainer.normalized_before(block.query, block.norm1)
    folded = x.conv2d(Tensor(weight.astype(np.float32)), Tensor(bias.astype(np.float32)))
    assert np.allclose(folded.numpy(), block.query(block.norm1(x)).numpy(), atol=1e-4)


def test_the_converted_model_follows_the_real_one(trainer, monkeypatch):
    """Every tensor of an untrained network with two blocks, converted: the
    int8 tensors are the real ones to within their rounding and what they
    inherit."""
    from tinygrad import Tensor

    net = small_net(trainer, monkeypatch, blocks=2)
    images = made_up_images(5, 20)
    sizes = trainer.sizes_of(net, images)[100.0]
    c = trainer.convert(net, sizes)
    description = st.export(model_from_steps(c.steps), resnet.INPUT_SHAPE)
    real = {}

    def see(name, value):
        real[name] = value.numpy()[0].reshape(-1)
        return value

    net(Tensor(trainer.resnet_trainer.real_input(images[:1])), see)
    values = export_mod.evaluate_ref(description, resnet.preprocess(images[0]))
    compared = 0
    for name, layer, scale in zip(c.names, values, c.scales[1:], strict=True):
        # A layer with GELU writes what is measured as its GELU's output.
        want = real.get(name.replace(".up", ".gelu"))
        if want is None:
            assert name.endswith(".average"), name
            continue
        got = ptq.dequantize(layer.y, scale)
        spread = want.std() + 2.0**-scale
        assert np.abs(got - want).mean() < 0.25 * spread, name
        compared += 1
    assert compared == len(c.names) - 2


def test_augmentation_blanks_a_square(trainer):
    images = made_up_images(1, 30)
    out = trainer.augment(np.random.default_rng(0), images)
    assert out.shape == images.shape and out.dtype == np.uint8
    blank = (out == 120).all(axis=1).sum(axis=(1, 2))
    assert (blank >= (trainer.BLANK // 2) ** 2).all() and (blank <= trainer.BLANK**2 + 4).all()


def test_the_training_script_trains_quantizes_and_measures(
    trainer, monkeypatch, capsys, tmp_path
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
    monkeypatch.setattr(trainer.transformer, "MODEL_PATH", tmp_path / "model")
    monkeypatch.setattr(trainer.transformer, "FACTS_PATH", tmp_path / "model.json")
    facts = trainer.main(write=True)
    assert "wrote" in capsys.readouterr().out
    assert json.loads((tmp_path / "model.json").read_text()) == facts
    assert facts["training"]["images"] == 400 and facts["test_images"] == 100
    tried = facts["quantization"]["held_out_accuracy_by_percentile"]
    assert set(tried) == {"100.0", "99.9"}
    _, description = transformer.load_model(tmp_path / "model")
    scores = st.evaluate_batch(description, resnet.preprocess(data["test_images"]))
    assert int((scores.argmax(axis=1) == data["test_labels"]).sum()) == facts["int8_test_correct"]
