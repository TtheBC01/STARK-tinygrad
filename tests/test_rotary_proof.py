"""Milestone 24, step 5: rotary position encoding, proved.

A small block as a text encoder has it: a convolution to two heads of four
channels at six positions, each turned by a rotary with real angles at the
scale the quantizer uses, then a dense layer. Set up, proved and verified on
the command line, against what the description computes. The rotary's
integers are model data, written beside the weights; another set is another
model. The constraints themselves are tested in the prover's own tests.
"""

import json

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

ROTARY_INPUT = (8, 1, 6)
HALF = 2
SCALE = 14


def rotary_integers(base=10000.0, sign=1):
    """cos and sin of the angles rotary encoding gives each pair of a head
    of 2 * HALF channels at each of 6 positions, as int32 at 2**SCALE, with
    the sine's sign folded in: minus for the first of a pair."""
    channels, positions = ROTARY_INPUT[0], ROTARY_INPUT[2]
    cos = np.empty(ROTARY_INPUT)
    sin = np.empty(ROTARY_INPUT)
    for c in range(channels):
        i = c % (2 * HALF) % HALF
        angle = np.arange(positions) / base ** (i / HALF)
        cos[c, 0] = np.cos(angle)
        sin[c, 0] = np.sin(angle) * (-sign if c % (2 * HALF) < HALF else sign)
    return [np.rint(a * 2.0**SCALE).astype(np.int32) for a in (cos, sin)]


def rotary_layers(seed=25):
    rng = np.random.default_rng(seed)
    weight = rng.integers(-128, 128, size=(3, 48)).astype(np.int8)
    return dict(
        q=random_conv(rng, 8, 8, kernel=(1, 1), shift=8, padding=0),
        fc=st.LinearParams(weight, np.zeros(3, np.int32), 10),
    )


def make_rotary(layers, integers):
    cos, sin = integers

    def model(x):
        q = st.conv2d(x, layers["q"])
        return st.linear(st.flatten(st.rotary(q, cos, sin, shift=SCALE, half=HALF)), layers["fc"])

    return model


class Rotated:
    """The rotary model, exported and committed, with one honest run on
    disk."""

    def __init__(self, prover, tmp_path, *, integers=None, seed=25, device=None):
        self.prover = prover
        self.integers = rotary_integers() if integers is None else integers
        self.model = make_rotary(rotary_layers(seed), self.integers)
        self.x = random_image(np.random.default_rng(seed + 1), ROTARY_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=ROTARY_INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"
        (self.index,) = [k for k, op in enumerate(self.description.ops) if op.kind == "rotary"]
        self.op = self.description.ops[self.index]

    def outcome(self, commitment=None):
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(commitment or self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def rotated(prover, tmp_path):
    return Rotated(prover, tmp_path)


def test_a_rotary_model_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    r = Rotated(prover, tmp_path, device=device)
    assert r.outcome() == "accepted"
    y = r.y.numpy()
    assert y.tolist() == st.evaluate_batch(r.description, r.x[None])[0].tolist()
    assert st.verify(r.commitment, public_input=r.x, public_output=y, proof=r.proof)
    wrong = y.copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(r.commitment, public_input=r.x, public_output=wrong, proof=r.proof)


def test_the_proved_sums_are_the_rotation(rotated):
    witness = load_npz(rotated.run_dir / "witness.npz")
    x = witness[rotated.op.input].astype(np.int64).reshape(ROTARY_INPUT)
    cos, sin = (a.astype(np.int64) for a in rotated.integers)
    partners = Q.rotary_partners(ROTARY_INPUT[0], HALF)
    assert partners.tolist() == [2, 3, 0, 1, 6, 7, 4, 5]
    want = cos * x + sin * x[partners]
    assert np.array_equal(witness[f"{rotated.op.name}.acc"], want.reshape(-1))
    # The first position has angle 0: each element is itself, up to the
    # rounding of 2**14.
    pre = witness[f"{rotated.op.name}.pre"].reshape(ROTARY_INPUT)
    assert np.array_equal(pre[:, 0, 0], np.clip(x[:, 0, 0], -128, 127))


def test_what_setup_writes_for_a_rotary(rotated):
    commitment = json.loads(rotated.commitment.read_text())
    assert {"kind": "rotary", "ops": [rotated.index], "log_size": 6} in commitment["tables"]
    assert commitment["info"][rotated.index]["kind"] == "rotary"
    model = json.loads((rotated.model_dir / "model.json").read_text())
    entry = model["operations"][rotated.index]
    assert (entry["type"], entry["shift"], entry["half"]) == ("rotary", SCALE, HALF)
    weights = load_npz(rotated.model_dir / "weights.npz")
    for name, want in zip(("cos", "sin"), rotated.integers):
        got = weights[f"{rotated.op.name}.{name}"]
        assert got.dtype == np.int32 and np.array_equal(got, want)


@pytest.mark.parametrize("part", ["acc", "q", "r", "pre", "output"])
def test_an_altered_value_of_a_rotary_is_not_accepted(rotated, part):
    key = rotated.op.output if part == "output" else f"{rotated.op.name}.{part}"

    def edit(array):
        array[9] += 1 if array[9] < 100 else -1

    rewrite_npz(rotated.run_dir / "witness.npz", key, edit)
    assert rotated.outcome() != "accepted"


def test_other_integers_are_another_model(prover, tmp_path, rotated):
    other = Rotated(prover, tmp_path / "other", integers=rotary_integers(sign=-1))
    first = json.loads(rotated.commitment.read_text())
    second = json.loads(other.commitment.read_text())
    assert first["tables"] == second["tables"]
    assert first["preprocessed_root"] != second["preprocessed_root"]
    assert rotated.outcome(commitment=other.commitment) == "rejected by verifier"
    assert other.outcome(commitment=rotated.commitment) == "rejected by verifier"


def test_setup_refuses_a_rotary_it_cannot_prove(rotated, prover):
    """Descriptions written by hand: integers too large, integers of another
    shape or type or missing, pairs that do not fill the channels, and no
    rescale."""
    path = rotated.model_dir / "weights.npz"
    honest = load_npz(path)
    model_path = rotated.model_dir / "model.json"
    honest_model = model_path.read_text()
    cos = f"{rotated.op.name}.cos"

    def refused(why, arrays=None, entry=None):
        np.savez(path, **(honest if arrays is None else arrays))
        model = json.loads(honest_model)
        if entry is not None:
            entry(model["operations"][rotated.index])
        model_path.write_text(json.dumps(model))
        result = prover.setup(rotated.model_dir)
        assert result.returncode != 0 and why in result.stderr, (why, result.stderr)

    large = honest[cos].copy()
    large[0, 0, 3] = Q.ROTARY_MAX + 1
    refused("at most", {**honest, cos: large})
    large[0, 0, 3] = -Q.ROTARY_MAX - 1
    refused("at most", {**honest, cos: large})
    refused("shape", {**honest, cos: honest[cos].reshape(8, 6, 1)})
    refused("expected I32", {**honest, cos: honest[cos].astype(np.int64)})
    refused("expected arrays", {k: v for k, v in honest.items() if k != cos})
    refused("pairs runs", entry=lambda op: op.update(half=3))
    refused("pairs runs", entry=lambda op: op.update(half=0))
    refused("at least 1", entry=lambda op: op.update(shift=0))
    # The honest files, written back, are set up again.
    np.savez(path, **honest)
    model_path.write_text(honest_model)
    assert prover.setup(rotated.model_dir).returncode == 0
