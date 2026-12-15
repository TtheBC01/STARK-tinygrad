"""Milestone 10: average pooling.

Average pooling is not a new operation. It is a convolution with constant
weights: each output channel reads its own input channel with one weight at
every element of the window. These tests check that the convolution is the
average it claims to be, against a reference written from the definition of
an average with no convolution in it, and that a model with pooling is proved
end to end like any other.
"""

import json
import math

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

# --------------------------------------------------------------------------
# The scale of an average
# --------------------------------------------------------------------------


def test_the_scale_of_a_power_of_two_window_is_exact():
    for k in range(1, 13):
        assert Q.avg_pool_scale(2**k) == (1, k)


def test_the_scale_of_any_window_is_within_one_part_in_127():
    # The values the documentation quotes.
    assert Q.avg_pool_scale(49) == (84, 12)
    assert Q.avg_pool_scale(9) == (114, 10)
    assert Q.avg_pool_scale(3) == (85, 8)
    worst = 0.0
    for window in range(2, 5000):
        m, s = Q.avg_pool_scale(window)
        # The multiplier is a weight, so it is an int8; the shift is one the
        # spec allows.
        assert 1 <= m <= 127 and s >= 1, window
        error = abs(m * window / 2**s - 1)
        assert error < 1 / 127, window
        worst = max(worst, error)
        if window & (window - 1):
            # No larger shift would leave the multiplier an int8.
            assert 2 ** (s + 1) > 127 * window and m >= 64
            # The multiplier is the nearest integer to 2^s / window.
            assert abs(m - 2**s / window) <= 0.5
    assert worst > 1 / 300, "the bound is not far from what happens"
    assert abs(84 * 49 / 4096 - 1) == pytest.approx(0.00488, abs=1e-5)


def test_an_average_is_over_at_least_two_elements():
    for bad in (1, 0, -4, 2.0, True, "4"):
        with pytest.raises(Q.QuantError):
            Q.avg_pool_scale(bad)


# --------------------------------------------------------------------------
# The reference, the convolution and tinygrad
# --------------------------------------------------------------------------

#: (input shape, kernel, stride, padding)
POOL_CASES = [
    ((3, 8, 8), 8, None, 0),  # global, a power of two
    ((2, 7, 7), 7, None, 0),  # global, not a power of two
    ((4, 6, 6), 2, None, 0),
    ((2, 6, 6), 3, None, 0),
    ((3, 7, 9), 3, 2, 1),  # overlapping windows, with padding
    ((1, 5, 5), (2, 3), (1, 2), (1, 0)),
    ((5, 4, 4), (1, 2), None, 0),
]


def true_means(x, kernel, stride, padding):
    """The exact average of every window of the zero-padded input, as
    fractions of the window size, with plain loops."""
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else stride)
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    c, h, w = x.shape
    padded = np.zeros((c, h + 2 * ph, w + 2 * pw), dtype=np.int64)
    padded[:, ph : ph + h, pw : pw + w] = x
    oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
    sums = np.empty((c, oh, ow), dtype=np.int64)
    for ch in range(c):
        for oy in range(oh):
            for ox in range(ow):
                sums[ch, oy, ox] = padded[ch, oy * sh : oy * sh + kh, ox * sw : ox * sw + kw].sum()
    return sums, kh * kw


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_pooling_is_the_average(shape, kernel, stride, padding):
    rng = np.random.default_rng(sum(shape))
    for trial in range(6):
        x = random_image(rng, shape)
        if trial == 4:
            x[:] = 127
        if trial == 5:
            x[:] = -128
        got = Q.avg_pool2d_ref(x, kernel, stride, padding).astype(np.int64)
        sums, window = true_means(x, kernel, stride, padding)
        assert got.shape == sums.shape
        if window & (window - 1) == 0:
            # Exactly the average, rounded half up. An average of int8
            # values is an int8, so nothing saturates.
            assert np.array_equal(got, (2 * sums + window) // (2 * window))
        else:
            # Within one part in 127 of the average, then rounded and
            # saturated: never more than 128/127 + 1/2 from it.
            assert np.abs(got - sums / window).max() <= 128 / 127 + 0.5
        assert got.min() >= -128 and got.max() <= 127


def test_a_window_that_is_not_a_power_of_two_saturates_at_the_extremes():
    """The scale of a 7 by 7 window is 0.49% high, so a window of all 127
    comes to 127.6, which rounds to 128 and saturates; and all -128 comes to
    -128.6, which rounds to -129 and saturates."""
    for value in (127, -128):
        x = np.full((1, 7, 7), value, dtype=np.int8)
        m, s = Q.avg_pool_scale(49)
        unsaturated = (m * 49 * value + (1 << (s - 1))) >> s
        assert unsaturated == (128 if value > 0 else -129)
        assert Q.avg_pool2d_ref(x, 7).tolist() == [[[value]]]
        assert Q.conv2d_ref(x, Q.avg_pool_params(1, 7)).tolist() == [[[value]]]


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_pooling_is_the_convolution_it_is_built_as(shape, kernel, stride, padding):
    rng = np.random.default_rng(100 + sum(shape))
    params = Q.avg_pool_params(shape[0], kernel, stride, padding)
    for _ in range(4):
        x = random_image(rng, shape)
        assert np.array_equal(
            Q.avg_pool2d_ref(x, kernel, stride, padding), Q.conv2d_ref(x, params)
        )


def test_the_convolution_of_a_pooling_has_one_weight_and_no_bias():
    params = Q.avg_pool_params(5, (2, 3), stride=1, padding=(1, 0))
    # A group for each channel: a channel reads only itself, so the weight
    # holds one input channel for each output channel.
    assert params.groups == 5 and (params.c_in, params.c_out) == (5, 5)
    assert params.weight.shape == (5, 1, 2, 3) and params.weight.dtype == np.int8
    m, s = Q.avg_pool_scale(6)
    assert params.shift == s and not params.bias.any()
    assert (params.weight == m).all()
    assert (params.stride, params.padding) == ((1, 1), (1, 0))
    # It is the convolution without groups in which output channel c has
    # the weight on input channel c and zero on every other.
    whole = np.zeros((5, 5, 2, 3), dtype=np.int8)
    for out in range(5):
        for channel in range(5):
            whole[out, channel] = m if out == channel else 0
    whole = st.ConvParams(whole, params.bias, s, (1, 1), (1, 0))
    rng = np.random.default_rng(5)
    for _ in range(3):
        x = random_image(rng, (5, 4, 6))
        assert np.array_equal(Q.conv_accumulate_ref(x, params), Q.conv_accumulate_ref(x, whole))
    # The stride is the kernel unless given.
    assert Q.avg_pool_params(2, (2, 3)).stride == (2, 3)
    # Built twice it is the same convolution, so a run matches its export.
    again = Q.avg_pool_params(5, (2, 3), stride=1, padding=(1, 0))
    assert np.array_equal(again.weight, params.weight) and again.shift == params.shift
    assert again.groups == params.groups


def test_pooling_parameters_are_checked():
    for channels in (0, -1, 2.0, True):
        with pytest.raises(Q.QuantError):
            Q.avg_pool_params(channels, 2)
    with pytest.raises(Q.QuantError):
        Q.avg_pool_params(3, 1)  # a window of one element
    with pytest.raises(Q.QuantError):
        Q.avg_pool_params(3, (1, 1))
    with pytest.raises(Q.QuantError):
        Q.avg_pool_params(3, 0)
    x = np.zeros((2, 4, 4), dtype=np.int8)
    with pytest.raises(Q.QuantError):
        Q.avg_pool2d_ref(x, 5)  # larger than the input
    with pytest.raises(Q.QuantError):
        Q.avg_pool2d_ref(x.astype(np.int16), 2)
    with pytest.raises(Q.QuantError):
        Q.avg_pool2d_ref(x.reshape(-1), 2)
    # The pooling's own refusal, not one from the convolution under it.
    with pytest.raises(Q.QuantError, match="average pooling reads"):
        st.avg_pool2d(Tensor(x.reshape(-1)), 2)
    with pytest.raises(Q.QuantError, match="average pooling reads"):
        st.avg_pool2d(x, 2)  # a numpy array is not a Tensor


@pytest.mark.parametrize("shape, kernel, stride, padding", POOL_CASES)
def test_tinygrad_pooling_matches_the_reference(device, shape, kernel, stride, padding):
    rng = np.random.default_rng(200 + sum(shape))
    for _ in range(2 if device in SLOW_DEVICES else 5):
        x = random_image(rng, shape)
        got = st.avg_pool2d(Tensor(x, device=device), kernel, stride, padding).numpy()
        assert got.dtype == np.int8
        assert np.array_equal(got, Q.avg_pool2d_ref(x, kernel, stride, padding))


def test_tinygrads_own_average_pooling_agrees_where_the_window_is_a_power_of_two():
    """tinygrad's float average, rounded half up, is what the integer
    pooling gives when the window is a power of two."""
    rng = np.random.default_rng(7)
    for shape, kernel in (((3, 8, 8), 2), ((2, 8, 8), 8), ((4, 6, 8), (2, 4))):
        x = random_image(rng, shape)
        ours = st.avg_pool2d(Tensor(x), kernel).numpy().astype(np.int64)
        floats = Tensor(x.astype(np.float32)).avg_pool2d(kernel).numpy().astype(np.float64)
        assert np.array_equal(ours, np.floor(floats + 0.5).astype(np.int64))


# --------------------------------------------------------------------------
# A model with pooling, proved
# --------------------------------------------------------------------------

POOLED_INPUT = (1, 12, 12)


def pooled_layers(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "stem": random_conv(rng, 4, 1, shift=8),
        "body": random_conv(rng, 4, 4, shift=10),
        "fc": st.LinearParams(
            rng.integers(-128, 128, size=(5, 4), dtype=np.int64).astype(np.int8),
            rng.integers(-1000, 1001, size=5, dtype=np.int64).astype(np.int32),
            7,
        ),
    }


def make_pooled(layers):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)  # (4, 12, 12)
        h = st.avg_pool2d(h, 3)  # (4, 4, 4): nine elements, not a power of two
        h = st.activation(st.conv2d(h, layers["body"]), relu)  # (4, 4, 4)
        h = st.avg_pool2d(h, 4)  # (4, 1, 1): global, sixteen elements
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Pooled:
    """A small CNN with two average poolings, exported and committed, with
    one honest run on disk."""

    def __init__(self, prover, tmp_path, *, seed=3, device=None):
        self.prover = prover
        self.layers = pooled_layers(seed)
        self.model = make_pooled(self.layers)
        self.x = random_image(np.random.default_rng(seed + 1), POOLED_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=POOLED_INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"

    def outcome(self):
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def pooled(prover, tmp_path):
    return Pooled(prover, tmp_path)


def test_a_model_with_pooling_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    p = Pooled(prover, tmp_path, device=device)
    assert p.outcome() == "accepted"


def test_the_proved_tensors_are_the_averages(pooled):
    """The tensors the proof is about, read back from the witness file, are
    what the reference written from the definition gives: pooling in the
    proof is pooling."""
    assert pooled.outcome() == "accepted"
    tensors = load_npz(pooled.run_dir / "witness.npz")
    shapes = {name: tuple(shape) for name, shape in pooled.description.shapes.items()}
    assert [shapes[f"t{k}"] for k in range(6)] == [
        (1, 12, 12),
        (4, 12, 12),
        (4, 4, 4),
        (4, 4, 4),
        (4, 1, 1),
        (5,),
    ]

    def tensor(k):
        return tensors[f"t{k}"].reshape(shapes[f"t{k}"])

    assert np.array_equal(tensor(2), Q.avg_pool2d_ref(tensor(1), 3))
    assert np.array_equal(tensor(4), Q.avg_pool2d_ref(tensor(3), 4))
    # The first pooling is worth proving: the averages are not all alike,
    # and the model's output depends on them.
    assert len(set(tensor(2).reshape(-1).tolist())) > 5
    assert len(set(pooled.y.numpy().tolist())) > 2
    # A pooling is a convolution to the prover, and its weights are the
    # model's.
    commitment = json.loads(pooled.commitment.read_text())
    assert [info["kind"] for info in commitment["info"]] == ["conv2d"] * 4 + ["linear"]
    weights = load_npz(pooled.model_dir / "weights.npz")
    assert np.array_equal(weights["op1.weight"], Q.avg_pool_params(4, 3).weight)
    assert np.array_equal(weights["op3.weight"], Q.avg_pool_params(4, 4).weight)
    assert not weights["op1.bias"].any()


@pytest.mark.parametrize("key", ["t2", "t4", "op1.acc", "op1.q", "op3.acc", "op3.pre"])
def test_an_altered_pooled_value_is_not_accepted(pooled, key):
    def edit(array):
        array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(pooled.run_dir / "witness.npz", key, edit)
    assert pooled.outcome() != "accepted"


def test_an_average_that_is_off_by_one_everywhere_is_not_accepted(pooled):
    """A prover that rounds the other way: every pooled value one too low,
    with the rescale hints to match, and everything after it honest."""
    witness = load_npz(pooled.run_dir / "witness.npz")
    shift = pooled.description.ops[1].params.shift
    for part in ("q", "pre"):
        witness[f"op1.{part}"] = witness[f"op1.{part}"] - 1
    witness["op1.r"] = witness["op1.r"] + (1 << shift)
    witness["t2"] = (witness["t2"].astype(np.int64) - 1).clip(-128, 127).astype(np.int8)
    np.savez(pooled.run_dir / "witness.npz", **witness)
    assert pooled.outcome() != "accepted"


def test_a_proof_for_another_pooling_fails_against_the_commitment(prover, tmp_path, pooled):
    """The pooling's weights are under the root like any others: a model
    that pools with another multiplier, or over another window, is another
    commitment."""
    assert pooled.outcome() == "accepted"
    weights = load_npz(pooled.model_dir / "weights.npz")
    m = int(weights["op1.weight"][0, 0, 0, 0])
    assert m == Q.avg_pool_scale(9)[0]
    other_dir = tmp_path / "other"
    import shutil

    shutil.copytree(pooled.model_dir, other_dir)
    rewrite_npz(
        other_dir / "weights.npz", "op1.weight", lambda w: w.__setitem__(w != 0, m + 1)
    )
    assert prover.setup(other_dir).returncode == 0
    roots = [
        json.loads((d / "commitment.json").read_text())["preprocessed_root"]
        for d in (pooled.model_dir, other_dir)
    ]
    assert roots[0] != roots[1]
    # The honest proof is not accepted under the other commitment.
    result = prover.verify(other_dir / "commitment.json", pooled.io, pooled.proof)
    assert result.returncode == NOT_ACCEPTED


def test_the_reference_error_bound_is_about_the_scale_and_nothing_else():
    """For a 7 by 7 window the scale is 0.488% high, so the result is the
    average times 1.00488, rounded: at most 0.63 + 0.5 from the average."""
    rng = np.random.default_rng(49)
    worst = 0.0
    for _ in range(200):
        x = random_image(rng, (1, 7, 7))
        got = int(Q.avg_pool2d_ref(x, 7)[0, 0, 0])
        mean = int(x.astype(np.int64).sum()) / 49
        scaled = mean * 84 * 49 / 4096
        if -128 <= math.floor(scaled + 0.5) <= 127:
            assert got == math.floor(scaled + 0.5)
        worst = max(worst, abs(got - mean))
    assert worst <= 128 * 0.00489 + 0.5


# --------------------------------------------------------------------------
# The exit test: the layers of ResNet-20, from a script
# --------------------------------------------------------------------------


def load_resnet20():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "resnet20.py"
    spec = importlib.util.spec_from_file_location("resnet20", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_resnet(result, *, blocks, width, size):
    assert result["accepted"] is True
    description = result["description"]
    kinds = [op.kind for op in description.ops]
    # A stem, three stages of blocks (two convolutions and an add each, and
    # a shortcut convolution where a stage changes shape), the pooling, and
    # the dense layer.
    assert len(kinds) == 1 + 3 * blocks * 3 + 2 + 1 + 1
    assert kinds.count("add") == 3 * blocks and kinds[-1] == "linear"
    assert kinds[-2] == "conv2d"
    shapes = list(description.shapes.values())
    last = size // 4
    assert shapes[0] == (3, size, size)
    assert shapes[-3:] == [(4 * width, last, last), (4 * width, 1, 1), (10,)]
    # The pooling in the proof is the average: the tensors the proof is
    # about, read back from disk, against the reference from the definition.
    tensors = load_npz(result["run_dir"] / "witness.npz")
    names = list(description.shapes)
    before = tensors[names[-3]].reshape(shapes[-3])
    pooled = tensors[names[-2]].reshape(shapes[-2])
    assert np.array_equal(pooled, Q.avg_pool2d_ref(before, last))
    # The feature map holds a power-of-two number of elements here, so that
    # is the average exactly, rounded half up.
    window = last * last
    assert window & (window - 1) == 0
    sums = before.astype(np.int64).reshape(4 * width, -1).sum(axis=1)
    assert np.array_equal(pooled.reshape(-1), (2 * sums + window) // (2 * window))
    assert len(set(pooled.reshape(-1).tolist())) > 2
    # The pooling is a convolution with a group for each channel: it holds
    # a weight for each element of each channel's window, and no zeros.
    pooling = description.ops[-2]
    assert pooling.params.groups == 4 * width
    weights = load_npz(result["model_dir"] / "weights.npz")
    assert weights[f"{pooling.name}.weight"].shape == (4 * width, 1, last, last)
    assert (weights[f"{pooling.name}.weight"] == 1).all()
    # A false output is not accepted.
    wrong = result["output"].copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(
        result["commitment"],
        public_input=result["input"],
        public_output=wrong,
        proof=result["proof"],
    )


def test_a_small_network_of_the_resnet_shape_is_proved_from_a_script(
    prover_binary, tmp_path, monkeypatch
):
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    example = load_resnet20()
    result = example.main(tmp_path, blocks=1, width=4, size=8)
    check_resnet(result, blocks=1, width=4, size=8)


def test_the_layers_of_resnet20_are_proved_from_a_script(prover_binary, tmp_path, monkeypatch):
    """The milestone 10 exit test: the layers of ResNet-20 on a 3 x 32 x 32
    image, 32 operations and 41 million multiplies, under the draft
    parameters, with nothing hand-written. It runs on tinygrad's default
    backend, as the other example scripts do."""
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))
    example = load_resnet20()
    result = example.main(tmp_path, parameters="unreviewed-draft-1")
    check_resnet(result, blocks=3, width=16, size=32)
    assert len(result["description"].ops) == 32
    commitment = json.loads(result["commitment"].read_text())
    assert commitment["parameters"] == "unreviewed-draft-1"
    # Shared tables: far fewer than three for each layer.
    assert len(commitment["tables"]) < 40
    assert result["proof_bytes"] > 500_000
