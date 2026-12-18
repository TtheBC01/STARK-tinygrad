"""Milestone 24, step 3: the product of two tensors, proved.

A gated layer, as a text encoder's feed-forward layer has it: two
convolutions from one input, one through a GELU table, and their product. A
second product of another shift, with a rescale table of its own. Set up,
proved and verified on the command line, against what the description
computes. The constraints themselves are tested
in the prover's own tests, where a dishonest prover can be modelled column by
column.
"""

import json
import math

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import load_npz, random_conv, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

GATED_INPUT = (8, 1, 6)


def gelu(x):
    return 0.5 * x * (1 + math.erf(x / math.sqrt(2)))


def gated_layers(seed=24):
    rng = np.random.default_rng(seed)

    def conv(shift):
        return random_conv(rng, 8, 8, kernel=(1, 1), shift=shift, padding=0)

    weight = rng.integers(-128, 128, size=(3, 48)).astype(np.int8)
    return dict(
        up=conv(9),
        gate=conv(9),
        down=conv(9),
        fc=st.LinearParams(weight, np.zeros(3, np.int32), 10),
    )


def make_gated(layers):
    table = st.table_from_function(gelu, 4, 5)

    def model(x):
        up = st.activation(st.conv2d(x, layers["up"]), table)
        g = st.product(up, st.conv2d(x, layers["gate"]), shift=5)
        # Another product, of another shift.
        h = st.add(st.product(g, up, shift=6), x)
        h = st.add(st.conv2d(h, layers["down"]), x)
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Gated:
    """The gated model, exported and committed, with one honest run on
    disk."""

    def __init__(self, prover, tmp_path, *, seed=24, device=None):
        self.prover = prover
        self.model = make_gated(gated_layers(seed))
        self.x = random_image(np.random.default_rng(seed + 1), GATED_INPUT)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, input_shape=GATED_INPUT, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(self.model, Tensor(self.x, device=device), self.description)
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"

    def products(self):
        return [op for op in self.description.ops if op.kind == "product"]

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
def gated(prover, tmp_path):
    return Gated(prover, tmp_path)


def test_a_gated_model_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    g = Gated(prover, tmp_path, device=device)
    assert g.outcome() == "accepted"
    y = g.y.numpy()
    assert y.tolist() == st.evaluate_batch(g.description, g.x[None])[0].tolist()
    assert st.verify(g.commitment, public_input=g.x, public_output=y, proof=g.proof)
    wrong = y.copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not st.verify(g.commitment, public_input=g.x, public_output=wrong, proof=g.proof)


def test_the_proved_products_are_the_spec(gated):
    witness = load_npz(gated.run_dir / "witness.npz")
    for op in gated.products():
        a, b = (witness[name].astype(np.int64) for name in op.inputs)
        shift = op.params.shift
        assert np.array_equal(witness[f"{op.name}.acc"], a * b)
        q = (a * b + (1 << shift - 1)) >> shift
        assert np.array_equal(witness[f"{op.name}.pre"], np.clip(q, -128, 127))
    # Both rescale, and the second saturates somewhere, so the proof covers
    # both branches of the saturation.
    q = np.concatenate([witness[f"{op.name}.q"] for op in gated.products()])
    assert (np.abs(q) > 128).any() and (np.abs(q) < 100).any()


def test_what_setup_writes_for_products(gated):
    commitment = json.loads(gated.commitment.read_text())
    first, second = (gated.description.ops.index(op) for op in gated.products())
    tables = commitment["tables"]
    # Each in one product table. Whether the two share one is the prover's
    # choice, by how tall a shared table may grow.
    products = [t for t in tables if t["kind"] == "product"]
    assert sorted(op for t in products for op in t["ops"]) == [first, second]
    assert all(t["log_size"] >= 6 for t in products)
    rescales = [t for t in tables if t["kind"] == "rescale" and first in t["ops"]]
    assert [t["shift"] for t in rescales] == [5] and rescales[0]["matmul"] == "rows"
    rescales = [t for t in tables if t["kind"] == "rescale" and second in t["ops"]]
    assert [t["shift"] for t in rescales] == [6] and rescales[0]["matmul"] == "rows"
    kinds = [info["kind"] for info in commitment["info"]]
    assert kinds[first] == kinds[second] == "product"
    model = json.loads((gated.model_dir / "model.json").read_text())
    entry = model["operations"][first]
    assert entry["type"] == "product" and entry["shift"] == 5 and len(entry["inputs"]) == 2


@pytest.mark.parametrize("part", ["acc", "q", "r", "pre", "output"])
def test_an_altered_value_of_a_product_is_not_accepted(gated, part):
    op = gated.products()[0]
    key = op.output if part == "output" else f"{op.name}.{part}"

    def edit(array):
        array[5] += 1 if array[5] < 100 else -1

    rewrite_npz(gated.run_dir / "witness.npz", key, edit)
    assert gated.outcome() != "accepted"


def test_a_product_the_spec_cannot_prove_is_refused_at_setup(gated, prover):
    """A shift the quotient's bits do not fit beside, and a shift of 0, in a
    description written by hand."""
    path = gated.model_dir / "model.json"
    honest = path.read_text()
    first = gated.description.ops.index(gated.products()[0])
    for shift, why in [(29, "cannot be proved"), (0, "at least 1")]:
        model = json.loads(honest)
        model["operations"][first]["shift"] = shift
        path.write_text(json.dumps(model))
        result = prover.setup(gated.model_dir)
        assert result.returncode != 0 and why in result.stderr, (shift, result.stderr)
    # A product of two tensors of different shapes.
    model = json.loads(honest)
    model["operations"][first]["inputs"][1] = model["tensors"][-1]["name"]
    path.write_text(json.dumps(model))
    result = prover.setup(gated.model_dir)
    assert result.returncode != 0 and "same shape" in result.stderr, result.stderr
