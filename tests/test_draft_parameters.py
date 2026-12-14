"""Milestone 7: the draft of real proof parameters, end to end.

`unreviewed-draft-1` is the first parameter set that is not for tests. No
security level is claimed for it. These tests check that it is a working
parameter set, and that it and the test set cannot stand in for each other.
"""

import json

import numpy as np
import pytest
from test_cnn_proof import Cnn, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.bridge import (
    ACCEPTED,
    INSECURE_TEST_PARAMETERS,
    NOT_ACCEPTED,
    UNREVIEWED_DRAFT_1_PARAMETERS,
    Prover,
)


class DraftCnn(Cnn):
    """The small CNN of the convolution tests, committed under a named
    parameter set."""

    def __init__(self, prover, tmp_path, parameters):
        super().__init__(prover, tmp_path)
        self.commitment = st.setup(
            self.description, self.model_dir, parameters=parameters, prover=prover
        )


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def draft(prover, tmp_path):
    return DraftCnn(prover, tmp_path / "draft", UNREVIEWED_DRAFT_1_PARAMETERS)


def test_a_cnn_proves_and_verifies_under_the_draft_parameters(draft):
    assert draft.outcome() == "accepted"
    result = draft.prover.verify(draft.commitment, draft.io, draft.proof)
    assert result.stdout.startswith("ACCEPTED (parameters: unreviewed-draft-1)")

    commitment = json.loads(draft.commitment.read_text())
    assert commitment["parameters"] == "unreviewed-draft-1"
    # The numbers the name stands for. docs/MEASUREMENTS.md derives them.
    assert commitment["config"]["pow_bits"] == 22
    fri = commitment["config"]["fri_config"]
    assert (fri["log_blowup_factor"], fri["n_queries"]) == (2, 116)
    assert (fri["fold_step"], fri["log_last_layer_degree_bound"]) == (1, 0)


def test_false_statements_are_not_accepted_under_the_draft_parameters(draft):
    proof = st.prove(
        draft.description, draft.witness, draft.model_dir, draft.run_dir, prover=draft.prover
    )
    y = draft.y.numpy()

    def verify(x, out):
        return st.verify(
            draft.commitment, public_input=x, public_output=out, proof=proof, prover=draft.prover
        )

    assert verify(draft.x, y)
    wrong_y = y.copy()
    wrong_y[0] += 1 if wrong_y[0] < 100 else -1
    assert not verify(draft.x, wrong_y)
    wrong_x = draft.x.copy()
    wrong_x[0, 3, 4] += 1 if wrong_x[0, 3, 4] < 100 else -1
    assert not verify(wrong_x, y)


@pytest.mark.parametrize("key", ["t1", "op1.acc", "op2.pre", "op4.q"])
def test_an_altered_witness_is_not_accepted_under_the_draft_parameters(draft, key):
    def edit(array):
        array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(draft.run_dir / "witness.npz", key, edit)
    assert draft.outcome() != "accepted"


def test_the_two_parameter_sets_do_not_stand_in_for_each_other(prover, tmp_path, draft):
    """A proof made under one set is not a proof under the other, and a
    commitment's name and numbers must agree."""
    test = DraftCnn(prover, tmp_path / "test", INSECURE_TEST_PARAMETERS)
    assert draft.outcome() == "accepted" and test.outcome() == "accepted"
    # Same model, same input, same output: only the parameters differ.
    assert np.array_equal(draft.x, test.x) and np.array_equal(draft.y.numpy(), test.y.numpy())
    roots = [
        json.loads(c.commitment.read_text())["preprocessed_root"] for c in (draft, test)
    ]
    assert roots[0] != roots[1]

    for commitment, other in ((draft, test), (test, draft)):
        result = prover.verify(commitment.commitment, commitment.io, other.proof)
        assert result.returncode == NOT_ACCEPTED, result.stdout + result.stderr
        assert "ACCEPTED" not in result.stdout.replace("NOT ACCEPTED", "")

    # The draft's proof is the larger: many more queries.
    assert draft.proof.stat().st_size > 5 * test.proof.stat().st_size

    # A commitment that names one set and carries the other's numbers is not
    # one the verifier reads, whichever proof comes with it.
    draft_json = json.loads(draft.commitment.read_text())
    test_json = json.loads(test.commitment.read_text())
    for name_from, config_from in ((draft_json, test_json), (test_json, draft_json)):
        mixed = dict(name_from, config=config_from["config"])
        path = tmp_path / "mixed.json"
        path.write_text(json.dumps(mixed))
        for run in (draft, test):
            result = prover.verify(path, run.io, run.proof)
            assert result.returncode == NOT_ACCEPTED, result.stdout + result.stderr


def test_setup_takes_only_the_exact_names(prover, tmp_path, draft):
    for name in ("unreviewed-draft", "unreviewed-draft-2", "Unreviewed-Draft-1", "draft", ""):
        result = prover.setup(draft.model_dir, parameters=name)
        assert result.returncode != ACCEPTED, name
        assert "unknown proof parameters" in result.stderr or "usage:" in result.stderr, (
            name,
            result.stderr,
        )


def test_the_prover_follows_the_commitment_not_a_flag(draft):
    """`prove` takes its parameters from the commitment. There is no way to
    ask it for others."""
    result = draft.prover._run(
        "prove", str(draft.model_dir), str(draft.run_dir), "--params", "insecure-test"
    )
    assert result.returncode == 2 and "usage:" in result.stderr


def test_one_run_can_be_proved_twice_to_the_same_bytes(draft):
    """Proving is deterministic under the draft set too, proof of work
    included."""
    assert draft.outcome() == "accepted"
    first = draft.proof.read_bytes()
    assert draft.outcome() == "accepted"
    assert draft.proof.read_bytes() == first
    # And the tensors the proof is about are the ones tinygrad computed.
    assert np.array_equal(
        st.run(draft.model, Tensor(draft.x), draft.description)[0].numpy(), draft.y.numpy()
    )
