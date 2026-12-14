"""Milestone 8: one call of the prover for several runs of one model.

The prover prepares a model once, which is the part of proving that depends
on the model alone, and proves each run from it. These tests check that
proving runs together gives exactly the proofs that proving them one at a
time gives, and what happens when one of them cannot be proved.
"""

import shutil

import numpy as np
import pytest
from test_cnn_proof import CNN_INPUT, Cnn, random_image, rewrite_npz
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, USAGE_ERROR, Prover


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


class Runs:
    """The small CNN of the convolution tests with three honest runs on
    disk, each of a different image."""

    def __init__(self, prover, tmp_path, matmul):
        self.cnn = Cnn(prover, tmp_path, matmul=matmul)
        self.prover = prover
        self.model_dir = self.cnn.model_dir
        self.commitment = self.cnn.commitment
        self.dirs = [self.cnn.run_dir]
        self.images = [self.cnn.x]
        for k in (1, 2):
            x = random_image(np.random.default_rng(100 + k), CNN_INPUT)
            _, witness = st.run(self.cnn.model, Tensor(x), self.cnn.description)
            run_dir = tmp_path / f"run{k}"
            witness.write(run_dir, self.cnn.description)
            self.dirs.append(run_dir)
            self.images.append(x)

    def proofs(self):
        return [d / "proof.bin" for d in self.dirs]

    def clear(self):
        for proof in self.proofs():
            proof.unlink(missing_ok=True)

    def verdict(self, k, proof=None):
        result = self.prover.verify(
            self.commitment, self.dirs[k] / "io.npz", proof or self.proofs()[k]
        )
        assert result.returncode in (ACCEPTED, NOT_ACCEPTED), result.stderr
        return result.returncode


@pytest.fixture
def runs(prover, tmp_path, matmul):
    return Runs(prover, tmp_path, matmul)


def test_runs_proved_together_get_the_proofs_they_get_alone(runs):
    alone = []
    for run_dir in runs.dirs:
        assert runs.prover.prove(runs.model_dir, run_dir).returncode == 0
        alone.append((run_dir / "proof.bin").read_bytes())
    assert len(set(alone)) == 3, "three images, three proofs"

    runs.clear()
    result = runs.prover.prove(runs.model_dir, *runs.dirs)
    assert result.returncode == 0, result.stderr
    assert [p.read_bytes() for p in runs.proofs()] == alone
    for k in range(3):
        assert runs.verdict(k) == ACCEPTED

    # A proof is of its own run and no other.
    assert runs.verdict(0, runs.proofs()[1]) == NOT_ACCEPTED
    assert runs.verdict(2, runs.proofs()[0]) == NOT_ACCEPTED

    # The order given is the order proved, and a run may be given twice.
    runs.clear()
    assert runs.prover.prove(runs.model_dir, runs.dirs[2], runs.dirs[0], runs.dirs[2]).returncode == 0
    assert runs.proofs()[2].read_bytes() == alone[2]
    assert runs.proofs()[0].read_bytes() == alone[0]
    assert not runs.proofs()[1].exists()


@pytest.mark.parametrize("bad", [0, 1, 2])
def test_proving_stops_at_the_first_run_that_cannot_be_proved(runs, bad):
    def edit(array):
        array[1] += 1 if array[1] < 100 else -1

    rewrite_npz(runs.dirs[bad] / "witness.npz", "op1.acc", edit)
    result = runs.prover.prove(runs.model_dir, *runs.dirs)
    assert result.returncode == 1 and "panicked" not in result.stderr, result.stderr
    # The message says which run.
    assert str(runs.dirs[bad]) in result.stderr
    assert "does not satisfy the constraints" in result.stderr
    for k, proof in enumerate(runs.proofs()):
        assert proof.exists() == (k < bad), k
        if k < bad:
            assert runs.verdict(k) == ACCEPTED


def test_a_missing_or_unreadable_run_is_named_and_stops_the_rest(runs, tmp_path):
    missing = tmp_path / "nowhere"
    result = runs.prover.prove(runs.model_dir, runs.dirs[0], missing, runs.dirs[1])
    assert result.returncode == 1 and "panicked" not in result.stderr
    assert str(missing) in result.stderr
    assert runs.proofs()[0].exists() and not runs.proofs()[1].exists()

    # A run whose statement does not match its witness is still proved: the
    # proof just does not verify. The runs after it are proved as usual.
    runs.clear()
    rewrite_npz(runs.dirs[0] / "io.npz", "t5", lambda a: a.__setitem__(0, a[0] ^ 1))
    result = runs.prover.prove(runs.model_dir, *runs.dirs)
    assert result.returncode == 0, result.stderr
    assert runs.verdict(0) == NOT_ACCEPTED
    assert runs.verdict(1) == ACCEPTED and runs.verdict(2) == ACCEPTED


def test_model_files_that_do_not_match_the_commitment_stop_every_run(runs):
    """The check that the model is the committed one is made once, before
    any run is proved."""
    rewrite_npz(runs.model_dir / "weights.npz", "op0.weight", lambda a: a.__setitem__((0, 0, 0, 0), a[0, 0, 0, 0] ^ 1))
    result = runs.prover.prove(runs.model_dir, *runs.dirs)
    assert result.returncode == 1 and "do not match commitment.json" in result.stderr
    assert not any(proof.exists() for proof in runs.proofs())

    # Proving anyway gives proofs of another model: none verifies against the
    # commitment.
    result = runs.prover.prove(runs.model_dir, *runs.dirs, allow_commitment_mismatch=True)
    for k, proof in enumerate(runs.proofs()):
        if proof.exists():
            assert runs.verdict(k) == NOT_ACCEPTED
    assert result.returncode in (0, 1) and "panicked" not in result.stderr


def test_prove_needs_a_run(runs):
    result = runs.prover._run("prove", str(runs.model_dir))
    assert result.returncode == USAGE_ERROR and "usage:" in result.stderr
    with pytest.raises(ValueError, match="at least one run"):
        runs.prover.prove(runs.model_dir)
    # A single run's failure message is as it always was: not prefixed.
    broken = runs.dirs[0].parent / "broken"
    shutil.copytree(runs.dirs[0], broken)
    (broken / "witness.npz").unlink()
    result = runs.prover.prove(runs.model_dir, broken)
    assert result.returncode == 1
    assert not result.stderr.startswith(f"stark-tinygrad-prover: {broken}: ")
