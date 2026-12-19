"""Milestone 24, step 6: an embedding, and token ids as a model's input,
proved.

A model whose input is six token ids of a vocabulary of 500: an embedding of
eight channels, a convolution and a dense layer. Set up, proved and verified
on the command line, against what the description computes. The statement is
then "the committed model, on these token ids, produces this output": the
commitment states the vocabulary's size, and the verifier accepts each id
only from 0 to one less. The constraints themselves are tested in the
prover's own tests.
"""

import json

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from test_cnn_proof import load_npz, random_conv, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, Prover

VOCAB, CHANNELS, TOKENS = 500, 8, 6


def embedding_layers(seed=26):
    rng = np.random.default_rng(seed)
    return dict(
        rows=rng.integers(-128, 128, (VOCAB, CHANNELS)).astype(np.int8),
        mix=random_conv(rng, 8, 8, kernel=(1, 1), shift=8, padding=0),
        fc=st.LinearParams(
            rng.integers(-128, 128, (3, CHANNELS * TOKENS)).astype(np.int8),
            np.zeros(3, np.int32),
            10,
        ),
    )


def make_embedded(layers):
    def model(ids):
        h = st.conv2d(st.embedding(ids, layers["rows"]), layers["mix"])
        return st.linear(st.flatten(h), layers["fc"])

    return model


class Embedded:
    """The model, exported and committed, with one honest run on disk."""

    def __init__(self, prover, tmp_path, *, ids=None, seed=26, device=None):
        self.prover = prover
        self.layers = embedding_layers(seed)
        self.model = make_embedded(self.layers)
        self.ids = np.array([0, VOCAB - 1, 300, 300, 7, 128] if ids is None else ids, np.int32)
        self.model_dir, self.run_dir = tmp_path / "model", tmp_path / "run"
        self.description = st.export(self.model, (TOKENS,), vocab=VOCAB, device=device)
        self.commitment = st.setup(self.description, self.model_dir, prover=prover)
        self.y, self.witness = st.run(
            self.model, Tensor(self.ids, device=device), self.description
        )
        self.witness.write(self.run_dir, self.description)
        self.io, self.proof = self.run_dir / "io.npz", self.run_dir / "proof.bin"
        self.op = self.description.ops[0]

    def outcome(self):
        self.proof.unlink(missing_ok=True)
        proved = self.prover.prove(self.model_dir, self.run_dir)
        if proved.returncode != 0:
            assert proved.returncode == 1 and "panicked" not in proved.stderr, proved.stderr
            return "refused by prover"
        verified = self.prover.verify(self.commitment, self.io, self.proof)
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"

    def accepts(self, ids, output=None):
        output = self.y.numpy() if output is None else output
        return st.verify(self.commitment, public_input=ids, public_output=output, proof=self.proof)


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def embedded(prover, tmp_path):
    e = Embedded(prover, tmp_path)
    assert e.outcome() == "accepted"
    return e


def test_a_model_of_token_ids_proves_and_verifies(prover, tmp_path, device):
    if device in SLOW_DEVICES:
        pytest.skip("too slow on the emulator")
    e = Embedded(prover, tmp_path, device=device)
    assert e.outcome() == "accepted"
    y = e.y.numpy()
    assert y.tolist() == st.evaluate_batch(e.description, e.ids[None])[0].tolist()
    assert e.accepts(e.ids)
    # Ids as numpy makes them, int64, are the same statement.
    assert e.accepts(e.ids.astype(np.int64))
    wrong = y.copy()
    wrong[0] += 1 if wrong[0] < 100 else -1
    assert not e.accepts(e.ids, wrong)


def test_the_proved_tensor_is_the_rows_the_ids_name(embedded):
    witness = load_npz(embedded.run_dir / "witness.npz")
    ids = witness[embedded.description.input_name]
    assert ids.dtype == np.int32 and ids.tolist() == embedded.ids.tolist()
    want = embedded.layers["rows"][embedded.ids].T.reshape(-1)
    assert np.array_equal(witness[embedded.op.output], want)


def test_what_setup_writes_for_token_ids(embedded):
    commitment = json.loads(embedded.commitment.read_text())
    assert commitment["public_input"]["vocab"] == VOCAB
    assert "vocab" not in commitment["public_output"]
    kinds = [table["kind"] for table in commitment["tables"]]
    assert kinds.count("embedding") == 1 and kinds.count("entries") == 1
    # 4,000 entries are one part, a table of 2^12 rows.
    entries = commitment["tables"][kinds.index("entries")]
    assert entries == {"kind": "entries", "op": 0, "part": 0, "log_size": 12}
    assert commitment["info"][0]["kind"] == "embedding"
    model = json.loads((embedded.model_dir / "model.json").read_text())
    assert model["tensors"][0]["vocab"] == VOCAB
    assert all("vocab" not in tensor for tensor in model["tensors"][1:])
    assert model["operations"][0] == {
        "name": embedded.op.name,
        "type": "embedding",
        "input": embedded.op.input,
        "output": embedded.op.output,
    }
    rows = load_npz(embedded.model_dir / "weights.npz")[f"{embedded.op.name}.rows"]
    assert rows.dtype == np.int8 and np.array_equal(rows, embedded.layers["rows"])


def test_ids_outside_the_vocabulary_are_refused(embedded):
    # The last wraps round to the proved id 300 in int32: a cast that wrapped
    # would accept it.
    assert embedded.ids[2] == 300
    for bad in (VOCAB, VOCAB + 300, -1, 2**31 - 1, 2**40, 2**32 + 300):
        ids = embedded.ids.astype(np.int64)
        ids[2] = bad
        assert not embedded.accepts(ids), bad
    # Written to io.npz by hand, the verifier says why. Its reader refuses
    # the file before the verifier's own check of the range, which the
    # prover's tests reach.
    io = load_npz(embedded.io)
    io[embedded.description.input_name][2] = VOCAB
    np.savez(embedded.io, **io)
    result = embedded.prover.verify(embedded.commitment, embedded.io, embedded.proof)
    assert result.returncode == NOT_ACCEPTED and "outside the vocabulary" in result.stdout


def test_ids_changed_after_proving_are_rejected(embedded):
    for at, id in [(0, 1), (2, 301), (5, VOCAB - 1)]:
        ids = embedded.ids.copy()
        ids[at] = id
        assert not embedded.accepts(ids), (at, id)
    assert embedded.accepts(embedded.ids)


@pytest.mark.parametrize("key", ["ids", "rows"])
def test_an_altered_value_of_an_embedding_is_not_accepted(embedded, key):
    name = embedded.description.input_name if key == "ids" else embedded.op.output

    def edit(array):
        array[3] = array[3] + 1 if array[3] < 100 else array[3] - 1

    rewrite_npz(embedded.run_dir / "witness.npz", name, edit)
    assert embedded.outcome() != "accepted"


def test_ids_and_int8_are_not_each_other(prover, tmp_path, embedded):
    """int8 given for ids, and ids given to a model of int8."""
    io = load_npz(embedded.io)
    name = embedded.description.input_name
    io[name] = io[name].astype(np.int8)
    np.savez(embedded.io, **io)
    result = prover.verify(embedded.commitment, embedded.io, embedded.proof)
    assert result.returncode == NOT_ACCEPTED and "expected I32" in result.stdout
    layer = embedding_layers()["fc"]
    description = st.export(lambda x: st.linear(x, layer), CHANNELS * TOKENS)
    commitment = st.setup(description, tmp_path / "int8", prover=prover)
    x = np.zeros(CHANNELS * TOKENS, np.int8)
    y, witness = st.run(lambda x: st.linear(x, layer), Tensor(x), description)
    proof = st.prove(description, witness, tmp_path / "int8", tmp_path / "int8-run", prover=prover)
    assert st.verify(commitment, public_input=x, public_output=y.numpy(), proof=proof)
    ids = x.astype(np.int32)
    assert not st.verify(commitment, public_input=ids, public_output=y.numpy(), proof=proof)


def test_setup_refuses_token_ids_it_cannot_prove(embedded, prover):
    """Descriptions written by hand: no vocabulary on the ids, one on another
    tensor, one other than the rows', rows of another type or shape, and
    ids of more than one dimension."""
    model_path = embedded.model_dir / "model.json"
    honest_model = model_path.read_text()
    weights_path = embedded.model_dir / "weights.npz"
    honest_weights = load_npz(weights_path)
    rows = f"{embedded.op.name}.rows"

    def refused(why, model=None, weights=None):
        edited = json.loads(honest_model)
        if model is not None:
            model(edited)
        model_path.write_text(json.dumps(edited))
        np.savez(weights_path, **(honest_weights if weights is None else weights))
        result = prover.setup(embedded.model_dir)
        assert result.returncode != 0 and why in result.stderr, (why, result.stderr)

    refused("must declare a vocabulary", lambda m: m["tensors"][0].pop("vocab"))
    refused("must declare a vocabulary", lambda m: m["tensors"][1].update(vocab=VOCAB))
    refused("must declare a vocabulary", lambda m: m["tensors"][0].update(vocab=VOCAB - 1))
    refused("expected I8", weights={**honest_weights, rows: honest_weights[rows].astype(np.int32)})
    refused("shape", weights={**honest_weights, rows: honest_weights[rows].reshape(-1)})
    refused("shape (tokens,)", lambda m: m["tensors"][0].update(shape=[TOKENS, 1, 1]))
    # Another operation reading the ids is refused by its own shape here;
    # the prover's tests refuse one whose shape fits.
    refused("reads a (channels", lambda m: m["operations"][1].update(input=m["tensors"][0]["name"]))
    model_path.write_text(honest_model)
    np.savez(weights_path, **honest_weights)
    assert prover.setup(embedded.model_dir).returncode == 0
