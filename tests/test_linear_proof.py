"""Milestone 2, end to end: one linear layer, described and run in Python,
proved and verified by the Rust binary.

A milestone 2 proof is a partial statement. It says the accumulate and rescale
equations hold for the committed layer; it does not yet bind a public input or
output. Every verify call here therefore passes the flag that says so.
"""

import json
import shutil

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor

from stark_tinygrad import bridge
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, USAGE_ERROR, Prover
from stark_tinygrad.quant import LinearParams

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def random_layer(rng, n_in, n_out, shift):
    weight = rng.integers(-128, 128, size=(n_out, n_in), dtype=np.int64)
    weight[rng.random(weight.shape) < 0.1] = -128
    bias = rng.integers(-5000, 5001, size=n_out, dtype=np.int64).astype(np.int32)
    return LinearParams(weight=weight.astype(np.int8), bias=bias, shift=shift)


def random_input(rng, n_in):
    x = rng.integers(-128, 128, size=n_in, dtype=np.int64)
    x[rng.random(n_in) < 0.1] = -128
    return x.astype(np.int8)


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


class Case:
    """A model directory with its commitment, and a run directory with an
    honest witness."""

    def __init__(self, prover, tmp_path, *, seed=7, n_in=7, n_out=5, shift=4):
        rng = np.random.default_rng(seed)
        self.prover = prover
        self.params = random_layer(rng, n_in, n_out, shift)
        self.x = random_input(rng, n_in)
        self.model_dir = tmp_path / "model"
        self.run_dir = tmp_path / "run"
        bridge.write_linear_model(self.model_dir, self.params)
        result = prover.setup(self.model_dir)
        assert result.returncode == 0, result.stderr
        self.commitment = self.model_dir / "commitment.json"
        self.witness = bridge.linear_witness_ref(self.params, self.x)
        bridge.write_linear_run(self.run_dir, self.witness)
        self.proof = self.run_dir / "proof.json"

    def prove(self, **kwargs):
        return self.prover.prove(self.model_dir, self.run_dir, **kwargs)

    def verify(self, commitment=None, proof=None):
        return self.prover.verify(
            commitment or self.commitment, proof or self.proof, unsound_partial_statement=True
        )

    def prove_and_verify(self):
        result = self.prove()
        assert result.returncode == 0, result.stderr
        return self.verify()

    def rewrite_witness(self, part, edit):
        """Alters one witness array on disk."""
        name = "x" if part == "x" else f"fc0.{part}"
        path = self.run_dir / "witness" / f"{name}.npy"
        array = np.load(path)
        edit(array)
        np.save(path, array)

    def outcome(self):
        """'accepted', 'refused by prover' or 'rejected by verifier'."""
        self.proof.unlink(missing_ok=True)
        proved = self.prove()
        if proved.returncode != 0:
            assert proved.returncode == 1
            assert not self.proof.exists()
            return "refused by prover"
        verified = self.verify()
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def case(prover, tmp_path):
    return Case(prover, tmp_path)


# --------------------------------------------------------------------------
# The honest path
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_in, n_out, shift",
    [(7, 5, 4), (8, 4, 3), (4, 16, 1), (1, 1, 1), (1, 20, 2), (33, 17, 6), (784, 16, 9)],
)
def test_linear_layer_proves_and_verifies(prover, tmp_path, n_in, n_out, shift):
    c = Case(prover, tmp_path, seed=n_in * 1000 + n_out, n_in=n_in, n_out=n_out, shift=shift)
    result = c.prove_and_verify()
    assert result.returncode == ACCEPTED, result.stdout + result.stderr
    assert result.stdout.startswith("ACCEPTED (partial statement, milestone 2")
    assert "not a statement about a public input or output" in result.stdout


def test_witness_computed_by_tinygrad_proves_and_verifies(prover, tmp_path, device):
    """The differential test: the witness is tinygrad's own execution of the
    layer, on each working backend."""
    n_in, n_out = (9, 4) if device in SLOW_DEVICES else (200, 12)
    c = Case(prover, tmp_path, seed=31, n_in=n_in, n_out=n_out, shift=7)
    witness = bridge.linear_witness(c.params, Tensor(c.x, device=device))
    # tinygrad and the reference agree, so the files are identical too.
    for part in ("x", "acc", "q", "r"):
        assert np.array_equal(getattr(witness, part), getattr(c.witness, part)), part
    shutil.rmtree(c.run_dir)
    bridge.write_linear_run(c.run_dir, witness)
    assert c.prove_and_verify().returncode == ACCEPTED


def test_layer_at_the_accumulator_bound_proves_and_verifies(prover, tmp_path):
    n_in = 4000
    params = LinearParams(
        weight=np.full((1, n_in), -128, dtype=np.int8),
        bias=np.array([(1 << 28) - 64_000_000], dtype=np.int32),
        shift=6,
    )
    assert params.bound.q_bits + params.shift >= 29
    x = np.full(n_in, -128, dtype=np.int8)
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    bridge.write_linear_model(model_dir, params)
    assert prover.setup(model_dir).returncode == 0
    witness = bridge.linear_witness_ref(params, x)
    assert int(witness.acc[0]) > 1 << 28
    bridge.write_linear_run(run_dir, witness)
    assert prover.prove(model_dir, run_dir).returncode == 0
    result = prover.verify(
        model_dir / "commitment.json", run_dir / "proof.json", unsound_partial_statement=True
    )
    assert result.returncode == ACCEPTED


def test_setup_is_deterministic_and_describes_the_layer(case):
    first = case.commitment.read_bytes()
    assert case.prover.setup(case.model_dir).returncode == 0
    assert case.commitment.read_bytes() == first

    commitment = json.loads(first)
    assert commitment["statement"] == "partial-m2"
    assert commitment["parameters"] == "insecure-test"
    assert commitment["field"] == "m31" and commitment["hash"] == "blake2s"
    assert len(commitment["preprocessed_root"]) == 64
    assert [t["kind"] for t in commitment["tables"]] == ["mac", "rescale"]
    # 35 multiply rows pad to 64; 5 outputs pad to 16.
    assert [t["log_size"] for t in commitment["tables"]] == [6, 4]
    assert commitment["info"] == [
        {"name": "fc0", "n_in": 7, "n_out": 5, "shift": 4, "q_bits": case.params.bound.q_bits}
    ]


def test_rust_and_python_compute_the_same_bound(prover, tmp_path):
    """The accumulator bound is implemented twice. They must agree."""
    rng = np.random.default_rng(11)
    for i in range(12):
        n_in = int(rng.integers(1, 400))
        n_out = int(rng.integers(1, 6))
        shift = int(rng.integers(1, 12))
        params = random_layer(rng, n_in, n_out, shift)
        model_dir = tmp_path / f"model{i}"
        bridge.write_linear_model(model_dir, params)
        assert prover.setup(model_dir).returncode == 0
        info = json.loads((model_dir / "commitment.json").read_text())["info"][0]
        assert info["q_bits"] == params.bound.q_bits, (n_in, n_out, shift)


def test_commitment_changes_with_any_part_of_the_description(prover, tmp_path):
    base = Case(prover, tmp_path / "base")
    root = json.loads(base.commitment.read_text())["preprocessed_root"]

    def root_after(name, edit):
        c = Case(prover, tmp_path / name)
        edit(c)
        assert prover.setup(c.model_dir).returncode == 0
        return json.loads(c.commitment.read_text())["preprocessed_root"]

    def edit_array(relative, change):
        def edit(c):
            path = c.model_dir / relative
            array = np.load(path)
            change(array)
            np.save(path, array)

        return edit

    def bump_weight(a):
        a[2, 3] += 1 if a[2, 3] < 127 else -1

    def bump_bias(a):
        a[1] += 1

    def bump_shift(c):
        path = c.model_dir / "model.json"
        description = json.loads(path.read_text())
        description["operations"][0]["shift"] += 1
        path.write_text(json.dumps(description))

    assert root_after("same", lambda c: None) == root
    assert root_after("weight", edit_array("weights/fc0.weight.npy", bump_weight)) != root
    assert root_after("bias", edit_array("weights/fc0.bias.npy", bump_bias)) != root
    assert root_after("shift", bump_shift) != root


# --------------------------------------------------------------------------
# A witness with one altered value, and one altered hint
# --------------------------------------------------------------------------


def bump(index):
    def edit(array):
        array[index] += 1 if array[index] < 100 else -1

    return edit


@pytest.mark.parametrize("index", [0, 3, 6])
def test_altered_input_value_is_not_accepted(case, index):
    """The multiply table then accumulates something else, and the rescale
    table still holds the honest accumulator: the two tables disagree."""
    assert case.params.weight[:, index].any()
    case.rewrite_witness("x", bump(index))
    assert case.outcome() == "rejected by verifier"


@pytest.mark.parametrize("part", ["acc", "q", "r"])
@pytest.mark.parametrize("index", [0, 2, 4])
def test_altered_accumulator_or_hint_is_not_accepted(case, part, index):
    """One altered value breaks the rescale equation on that row. The prover
    cannot produce a proof at all."""
    case.rewrite_witness(part, bump(index))
    assert case.outcome() == "refused by prover"


def test_rescaling_a_different_accumulator_is_not_accepted(case):
    """acc + 2^s with q + 1 satisfies the rescale equation, so the proof is
    produced. The link between the tables rejects it."""
    shift = case.params.shift

    def add(amount):
        def edit(array):
            array[2] += amount

        return edit

    case.rewrite_witness("acc", add(1 << shift))
    case.rewrite_witness("q", add(1))
    assert case.outcome() == "rejected by verifier"


def test_unaltered_witness_is_accepted(case):
    """The control for the tests above."""
    assert case.outcome() == "accepted"


@pytest.mark.parametrize(
    "part, make",
    [
        ("x", lambda a: a.astype(np.int16)),  # wrong element type
        ("acc", lambda a: a.astype(np.int32)),
        ("q", lambda a: a[:-1]),  # wrong length
        ("r", lambda a: a.reshape(1, -1)),  # wrong rank
        ("x", lambda a: a.astype(np.float32)),
    ],
)
def test_malformed_witness_files_are_refused(case, part, make):
    name = "x" if part == "x" else f"fc0.{part}"
    path = case.run_dir / "witness" / f"{name}.npy"
    np.save(path, make(np.load(path)))
    result = case.prove()
    assert result.returncode == 1 and not case.proof.exists()
    assert "panicked" not in result.stderr


# --------------------------------------------------------------------------
# An altered description, without running setup again
# --------------------------------------------------------------------------


def alter_weight(c):
    path = c.model_dir / "weights" / "fc0.weight.npy"
    array = np.load(path)
    array[1, 2] += 1 if array[1, 2] < 127 else -1
    np.save(path, array)


def alter_bias(c):
    path = c.model_dir / "weights" / "fc0.bias.npy"
    array = np.load(path)
    array[3] += 1
    np.save(path, array)


def alter_shift(c):
    path = c.model_dir / "model.json"
    description = json.loads(path.read_text())
    description["operations"][0]["shift"] += 1
    path.write_text(json.dumps(description))


def alter_wiring(c):
    """Swap the order in which output 0 reads inputs 0 and 1. Still a dense
    layer computing the same function, but a different table."""
    for part in ("weight_index", "input_index"):
        path = c.model_dir / "wiring" / f"fc0.{part}.npy"
        array = np.load(path)
        array[[0, 1]] = array[[1, 0]]
        np.save(path, array)


@pytest.mark.parametrize("alter", [alter_weight, alter_bias, alter_shift, alter_wiring])
def test_proof_for_an_altered_description_fails_against_the_original_commitment(case, alter):
    original = case.commitment.read_bytes()
    alter(case)
    # The witness is honest for the altered model.
    params = case.params
    if alter is alter_weight:
        params = LinearParams(
            np.load(case.model_dir / "weights" / "fc0.weight.npy"), params.bias, params.shift
        )
    elif alter is alter_bias:
        params = LinearParams(
            params.weight, np.load(case.model_dir / "weights" / "fc0.bias.npy"), params.shift
        )
    elif alter is alter_shift:
        params = LinearParams(params.weight, params.bias, params.shift + 1)
    shutil.rmtree(case.run_dir)
    bridge.write_linear_run(case.run_dir, bridge.linear_witness_ref(params, case.x))

    # An honest prover is told its files no longer match.
    refused = case.prove()
    assert refused.returncode == 1 and "do not match commitment.json" in refused.stderr
    assert not case.proof.exists()

    # A dishonest one proves anyway. The proof is a good one for the altered
    # model, and is rejected against the original commitment.
    forced = case.prove(allow_commitment_mismatch=True)
    assert forced.returncode == 0, forced.stderr
    assert case.commitment.read_bytes() == original
    result = case.verify()
    assert result.returncode == NOT_ACCEPTED
    assert "different preprocessed columns" in result.stdout

    # Sanity: against its own commitment the same proof is accepted.
    assert case.prover.setup(case.model_dir).returncode == 0
    assert case.verify().returncode == ACCEPTED


# --------------------------------------------------------------------------
# The verify command's verdicts
# --------------------------------------------------------------------------


def test_verify_refuses_to_run_without_the_partial_statement_flag(case):
    assert case.prove().returncode == 0
    result = case.prover.verify(case.commitment, case.proof)
    assert result.returncode == USAGE_ERROR
    assert "ACCEPTED" not in result.stdout and "REJECTED" not in result.stdout
    assert "--unsound-partial-statement" in result.stderr
    assert "not tied to any public input" in result.stderr


def test_unreadable_proofs_are_rejected_not_crashed_on(case):
    assert case.prove().returncode == 0
    good = case.proof.read_bytes()
    assert case.verify().returncode == ACCEPTED

    candidates = {
        "empty": b"",
        "not json": b"\x00\x01\x02 this is not a proof",
        "truncated": good[: len(good) // 2],
        "wrong json": b'{"claimed_sums": [], "stark_proof": 5}',
        "extra field": good[:-1] + b', "extra": 1}',
    }
    for name, content in candidates.items():
        bad = case.run_dir / "bad.json"
        bad.write_bytes(content)
        result = case.verify(proof=bad)
        assert result.returncode == NOT_ACCEPTED, name
        assert result.stdout.startswith("REJECTED"), name

    missing = case.verify(proof=case.run_dir / "no-such-file.json")
    assert missing.returncode == NOT_ACCEPTED


def test_structurally_damaged_proofs_are_rejected(case):
    """Valid JSON of the right type, altered. One of these makes the proof
    library panic; the exit status must still be 1."""
    assert case.prove().returncode == 0
    good = json.loads(case.proof.read_text())

    def damaged(edit):
        proof = json.loads(json.dumps(good))
        edit(proof)
        path = case.run_dir / "damaged.json"
        path.write_text(json.dumps(proof))
        return case.verify(proof=path)

    inner = lambda proof: proof["stark_proof"]  # noqa: E731

    def drop_decommitment(proof):
        inner(proof)["decommitments"].pop()

    def drop_commitment(proof):
        inner(proof)["commitments"].pop()

    def drop_claimed_sum(proof):
        proof["claimed_sums"].pop()

    def weaken_config(proof):
        inner(proof)["config"]["pow_bits"] = 0

    def change_proof_of_work(proof):
        inner(proof)["proof_of_work"] += 1

    def swap_claimed_sums(proof):
        proof["claimed_sums"].reverse()

    panicked = damaged(drop_decommitment)
    assert panicked.returncode == NOT_ACCEPTED
    assert "panicked" in panicked.stdout

    for edit in (drop_commitment, drop_claimed_sum, weaken_config, change_proof_of_work, swap_claimed_sums):
        result = damaged(edit)
        assert result.returncode == NOT_ACCEPTED, edit.__name__
        assert result.stdout.startswith("REJECTED"), edit.__name__

    assert damaged(lambda proof: None).returncode == ACCEPTED


def test_altered_commitments_are_rejected(case):
    assert case.prove().returncode == 0
    good = json.loads(case.commitment.read_text())

    def with_commitment(edit):
        commitment = json.loads(json.dumps(good))
        edit(commitment)
        path = case.run_dir / "commitment.json"
        path.write_text(json.dumps(commitment))
        return case.verify(commitment=path)

    def flip_root(c):
        root = c["preprocessed_root"]
        c["preprocessed_root"] = ("0" if root[0] != "0" else "1") + root[1:]

    edits = {
        "root": flip_root,
        "parameters": lambda c: c.__setitem__("parameters", "production"),
        "config": lambda c: c["config"].__setitem__("pow_bits", 0),
        "statement": lambda c: c.__setitem__("statement", "full"),
        "arithmetizer": lambda c: c.__setitem__("arithmetizer", "other"),
        "mac height": lambda c: c["tables"][0].__setitem__("log_size", 7),
        "rescale height": lambda c: c["tables"][1].__setitem__("log_size", 5),
        "table order": lambda c: c["tables"].reverse(),
        "unknown field": lambda c: c.__setitem__("extra", 1),
    }
    for name, edit in edits.items():
        result = with_commitment(edit)
        assert result.returncode == NOT_ACCEPTED, name
        assert result.stdout.startswith("REJECTED"), name
    # The informational block is not part of what is verified.
    assert with_commitment(lambda c: c["info"][0].__setitem__("q_bits", 1)).returncode == ACCEPTED
    assert with_commitment(lambda c: None).returncode == ACCEPTED


# --------------------------------------------------------------------------
# Setup refuses descriptions outside the spec
# --------------------------------------------------------------------------


def test_setup_refuses_a_layer_that_violates_the_accumulator_bound(prover, tmp_path):
    """Python refuses to construct such a layer, so the files are written by
    hand. Rust must refuse it too: the bound is what makes a proof mean
    anything, and anyone must be able to rely on setup enforcing it."""
    n_in = 40000
    model_dir = tmp_path / "model"
    ok = LinearParams(np.ones((1, n_in), dtype=np.int8), np.zeros(1, dtype=np.int32), 4)
    bridge.write_linear_model(model_dir, ok)
    assert prover.setup(model_dir).returncode == 0

    np.save(model_dir / "weights" / "fc0.weight.npy", np.full((1, n_in), 127, dtype=np.int8))
    result = prover.setup(model_dir)
    assert result.returncode == 1
    assert "cannot be proved" in result.stderr


def test_setup_refuses_malformed_descriptions(prover, tmp_path):
    def attempt(name, edit):
        c_dir = tmp_path / name
        params = random_layer(np.random.default_rng(5), 6, 3, 3)
        bridge.write_linear_model(c_dir, params)
        edit(c_dir)
        result = prover.setup(c_dir)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name
        assert not (c_dir / "commitment.json").exists(), name

    def resave(relative, make):
        def edit(model_dir):
            path = model_dir / relative
            np.save(path, make(np.load(path)))

        return edit

    def edit_json(change):
        def edit(model_dir):
            path = model_dir / "model.json"
            description = json.loads(path.read_text())
            change(description)
            path.write_text(json.dumps(description))

        return edit

    def reads_twice(a):
        a[1] = a[0]
        return a

    def bad_reset(a):
        a[1] = 1
        return a

    attempt("weight int16", resave("weights/fc0.weight.npy", lambda a: a.astype(np.int16)))
    attempt("bias int64", resave("weights/fc0.bias.npy", lambda a: a.astype(np.int64)))
    attempt("bias length", resave("weights/fc0.bias.npy", lambda a: a[:-1]))
    attempt("index dtype", resave("wiring/fc0.input_index.npy", lambda a: a.astype(np.int32)))
    attempt("reads twice", resave("wiring/fc0.input_index.npy", reads_twice))
    attempt("extra reset", resave("wiring/fc0.reset.npy", bad_reset))
    attempt("reset value", resave("wiring/fc0.reset.npy", lambda a: a * 2))
    attempt("index range", resave("wiring/fc0.weight_index.npy", lambda a: a + 1))
    attempt("negative index", resave("wiring/fc0.weight_index.npy", lambda a: a - 1))
    attempt("missing weights", lambda d: (d / "weights" / "fc0.weight.npy").unlink())
    attempt("shift zero", edit_json(lambda j: j["operations"][0].__setitem__("shift", 0)))
    attempt("op type", edit_json(lambda j: j["operations"][0].__setitem__("type", "conv")))
    attempt("op name", edit_json(lambda j: j["operations"][0].__setitem__("name", "../evil")))
    attempt("two ops", edit_json(lambda j: j["operations"].append(j["operations"][0])))
    attempt("unknown field", edit_json(lambda j: j.__setitem__("extra", 1)))
    attempt("schema", edit_json(lambda j: j.__setitem__("schema_version", 2)))
    attempt("field", edit_json(lambda j: j.__setitem__("field", "goldilocks")))
    attempt("tensor shape", edit_json(lambda j: j["tensors"][0].__setitem__("shape", [5])))
    attempt("not json", lambda d: (d / "model.json").write_text("{"))


def test_setup_refuses_unknown_parameters(prover, tmp_path):
    model_dir = tmp_path / "model"
    bridge.write_linear_model(model_dir, random_layer(np.random.default_rng(6), 4, 2, 2))
    result = prover.setup(model_dir, parameters="production")
    assert result.returncode == 1 and "unknown proof parameters" in result.stderr
    assert not (model_dir / "commitment.json").exists()


def test_prove_needs_a_commitment(prover, tmp_path):
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    params = random_layer(np.random.default_rng(8), 4, 2, 2)
    bridge.write_linear_model(model_dir, params)
    bridge.write_linear_run(run_dir, bridge.linear_witness_ref(params, np.zeros(4, dtype=np.int8)))
    result = prover.prove(model_dir, run_dir)
    assert result.returncode == 1 and "run setup first" in result.stderr
