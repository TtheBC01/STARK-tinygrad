"""Milestone 24, step 4: attention to the keys a mask keeps, proved.

The attention block of `test_softmax.py`, with a mask: each of the 20
queries takes two of the 4 keys. Set up, proved and verified on the command
line, against what the description computes. A mask is model data: it is
written beside the weights, it changes the commitment, and the prover refuses
one that leaves a query with no key. The constraints themselves are tested in
the prover's own tests.
"""

import json

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import load_npz, random_image, rewrite_npz
from test_softmax import FALLING, INPUT, SOFTMAX, attention_layers
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

QUERIES, KEYS = 20, 4


def two_keys_each():
    mask = np.zeros((QUERIES, KEYS), np.uint8)
    for i in range(QUERIES):
        mask[i, [i % KEYS, (i + 1) % KEYS]] = 1
    return mask


def make_masked(layers, mask):
    relu = st.relu_table()

    def model(x):
        h = st.activation(st.conv2d(x, layers["stem"]), relu)  # (6, 4, 5)
        q, k, v = (st.conv2d(h, layers[name]) for name in ("query", "key", "value"))
        s = st.channel_dot(q, k, shift=7, groups=3)  # (3, 20, 4)
        a = st.softmax_average(s, v, FALLING, shape=(4, 5), mask=mask)
        return st.linear(st.flatten(st.add(st.conv2d(a, layers["out"]), h)), layers["fc"])

    return model


class Masked:
    """The masked model, exported and committed, with one honest run on
    disk."""

    def __init__(self, prover, tmp_path, *, mask=None, seed=41, device=None):
        self.prover = prover
        self.mask = two_keys_each() if mask is None else mask
        self.model = make_masked(attention_layers(seed), self.mask)
        self.x = random_image(np.random.default_rng(seed + 1), INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"
        self.op = self.description.ops[SOFTMAX]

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
def masked(prover, tmp_path):
    return Masked(prover, tmp_path)


def test_a_masked_model_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    m = Masked(prover, tmp_path, device=device)
    assert m.outcome() == "accepted"
    y = m.y.numpy()
    assert y.tolist() == st.evaluate_batch(m.description, m.x[None])[0].tolist()
    assert st.verify(m.commitment, public_input=m.x, public_output=y, proof=m.proof)
    wrong = y.copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(m.commitment, public_input=m.x, public_output=wrong, proof=m.proof)


def test_what_is_proved_is_the_masked_average(masked):
    witness = load_npz(masked.run_dir / "witness.npz")
    weight = witness[f"{masked.op.name}.weight"].reshape(3, QUERIES, KEYS)
    assert (weight[:, masked.mask == 0] == 0).all()
    assert (weight[:, masked.mask == 1] > 0).all()
    # Without the mask the model computes something else.
    plain = st.export(
        make_masked(attention_layers(41), None), input_shape=INPUT
    )
    assert plain.ops[SOFTMAX].params.mask is None
    masked_y = st.evaluate_batch(masked.description, masked.x[None])[0]
    assert masked_y.tolist() != st.evaluate_batch(plain, masked.x[None])[0].tolist()


def test_what_setup_writes_for_a_mask(masked):
    model = json.loads((masked.model_dir / "model.json").read_text())
    assert model["operations"][SOFTMAX]["mask"] is True
    weights = load_npz(masked.model_dir / "weights.npz")
    mask = weights[f"{masked.op.name}.mask"]
    assert mask.dtype == np.uint8 and np.array_equal(mask, masked.mask)


def test_a_dropped_keys_weight_is_not_read_and_not_totalled(masked):
    """The weight the witness gives a dropped key is in a cell the proof
    does not read, like a table's spare cells: alone, it changes nothing that
    is proved. A total that counts it is not accepted. The full claim, with
    the average and every later layer consistent, is in the prover's
    tests."""
    witness = masked.run_dir / "witness.npz"
    honest = load_npz(witness)
    dropped = int(np.flatnonzero(np.tile(masked.mask, (3, 1, 1)).reshape(-1) == 0)[0])

    def give(weight):
        weight[dropped] = 9

    rewrite_npz(witness, f"{masked.op.name}.weight", give)
    assert masked.outcome() == "accepted"

    def count(total):
        total[dropped // KEYS] += 9

    rewrite_npz(witness, f"{masked.op.name}.total", count)
    assert masked.outcome() != "accepted"
    np.savez(witness, **honest)
    assert masked.outcome() == "accepted"


def test_another_mask_is_another_model(prover, tmp_path, masked):
    other_mask = two_keys_each()
    other_mask[0] = 1
    other = Masked(prover, tmp_path / "other", mask=other_mask)
    first = json.loads(masked.commitment.read_text())
    second = json.loads(other.commitment.read_text())
    assert first["tables"] == second["tables"]
    assert first["preprocessed_root"] != second["preprocessed_root"]
    # Each run's proof, checked against the other's commitment.
    assert masked.outcome(commitment=other.commitment) == "rejected by verifier"
    assert other.outcome(commitment=masked.commitment) == "rejected by verifier"


def test_setup_refuses_a_mask_it_cannot_prove(masked, prover):
    """Descriptions written by hand: a mask that leaves a query with no key,
    one of another shape, one of other numbers, a mask announced and not
    there, and one there and not announced."""
    path = masked.model_dir / "weights.npz"
    honest = load_npz(path)
    model_path = masked.model_dir / "model.json"
    honest_model = model_path.read_text()
    key = f"{masked.op.name}.mask"

    def refused(why, arrays=None, entry=None):
        np.savez(path, **(honest if arrays is None else arrays))
        model = json.loads(honest_model)
        if entry is not None:
            entry(model["operations"][SOFTMAX])
        model_path.write_text(json.dumps(model))
        result = prover.setup(masked.model_dir)
        assert result.returncode != 0 and why in result.stderr, (why, result.stderr)

    empty = honest[key].copy()
    empty[3] = 0
    refused("at least one key", {**honest, key: empty})
    refused("shape", {**honest, key: honest[key][:, :3].copy()})
    # As many entries, keys by queries: only the shape tells it apart.
    refused("shape", {**honest, key: honest[key].T.copy()})
    two = honest[key].copy()
    two[0, 0] = 2
    refused("only 0 and 1", {**honest, key: two})
    refused("expected arrays", {k: v for k, v in honest.items() if k != key})
    refused("expected arrays", entry=lambda op: op.pop("mask"))
    # The honest files, written back, are set up again.
    np.savez(path, **honest)
    model_path.write_text(honest_model)
    assert prover.setup(masked.model_dir).returncode == 0
