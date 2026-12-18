"""Milestone 23, step 4: the prover's setup and prove for a chain.

A chain's model directory holds ``segments/000``, ``segments/001`` and so on,
each a model directory, and a run directory the same for the runs. ``setup``
writes each segment's commitment and the chain's; ``prove`` proves each
segment of every run in turn and writes each run's chain proof; ``verify``
reads it. These tests drive the binary itself.
"""

import json
import shutil

import numpy as np
import pytest
from test_chain import random_stack
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad.chain import segment_dir


@pytest.fixture(scope="module")
def made(prover_binary, tmp_path_factory):
    """A random transformer cut in three, written out, set up, and run on
    two inputs. Nothing is proved yet."""
    root = tmp_path_factory.mktemp("chain")
    rng = np.random.default_rng(6)
    model, shape = random_stack(rng)
    description = st.export(model, shape)
    places = st.cuts(description)
    chain = st.segment(description, cuts=places[2::3][:2])
    assert len(chain.segments) == 3
    chain.write(root / "model")
    prover = st.Prover(prover_binary)
    setup = prover.setup(root / "model", "insecure-test")
    assert setup.returncode == 0, setup.stderr
    runs = []
    for k in range(2):
        x = rng.integers(-128, 128, size=shape).astype(np.int8)
        run_dir = root / f"run{k}"
        y = st.run_chain(chain, Tensor(x), run_dir)
        np.savez(
            run_dir / "io.npz",
            **{description.input_name: x.reshape(-1), description.output_name: y.numpy()},
        )
        runs.append(run_dir)
    return root, prover, chain, setup.stdout, runs


def copy(made, tmp_path):
    """The model and runs, copied to be changed."""
    root = made[0]
    shutil.copytree(root / "model", tmp_path / "model")
    for run in made[4]:
        shutil.copytree(run, tmp_path / run.name)
    return tmp_path / "model", [tmp_path / run.name for run in made[4]]


def verify(prover, model_dir, run_dir):
    result = prover.verify(model_dir / "commitment.json", run_dir / "io.npz", run_dir / "proof.bin")
    return result.returncode, result.stdout


def test_setup_writes_each_segments_commitment_and_the_chains(made):
    root, _, chain, stdout, _ = made
    whole = json.loads((root / "model" / "commitment.json").read_text())
    assert whole["schema_version"] == 2
    assert whole["statement"] == "inference-chain"
    assert whole["parameters"] == "insecure-test"
    for index, part in enumerate(chain.segments):
        own = json.loads((segment_dir(root / "model", index) / "commitment.json").read_text())
        assert whole["segments"][index] == own
        assert own["public_input"]["name"] == part.input_name
        assert own["public_output"]["name"] == part.output_name
        assert f"segment {index:03d}: {len(part.ops)} operations" in stdout
    assert whole["segments"][0]["public_input"]["name"] == chain.description.input_name
    assert whole["segments"][-1]["public_output"]["name"] == chain.description.output_name


def test_a_chain_is_proved_and_verified_for_each_run(made, tmp_path):
    _, prover, chain, _, _ = made
    model_dir, runs = copy(made, tmp_path)
    result = prover.prove(model_dir, *runs)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"segment {i:03d} of 3 proved" for i in range(3)]
    for run_dir in runs:
        code, stdout = verify(prover, model_dir, run_dir)
        assert code == 0, stdout
        assert "The committed chain of 3 segments" in stdout
        for index in range(3):
            assert (segment_dir(run_dir, index) / "proof.bin").exists()
    # Each run proved by itself gives the same chain proof.
    alone = tmp_path / "alone"
    shutil.copytree(made[4][1], alone)
    assert prover.prove(model_dir, alone).returncode == 0
    assert (alone / "proof.bin").read_bytes() == (runs[1] / "proof.bin").read_bytes()
    # And the chain proof is not another run's.
    with np.load(runs[1] / "io.npz") as io:
        arrays = {name: io[name] for name in io.files}
    np.savez(runs[0] / "other.npz", **arrays)
    result = prover.verify(model_dir / "commitment.json", runs[0] / "other.npz", runs[0] / "proof.bin")
    assert result.returncode == 1 and result.stdout.startswith("REJECTED: segment 0"), result.stdout


def test_a_stopped_run_goes_on_from_where_it_stopped(made, tmp_path):
    _, prover, _, _, _ = made
    model_dir, runs = copy(made, tmp_path)
    run = runs[0]
    assert prover.prove(model_dir, *runs).returncode == 0
    first = (run / "proof.bin").read_bytes()
    kept = segment_dir(run, 0) / "proof.bin"
    stamp = kept.stat().st_mtime_ns
    # One segment's proof lost, and another's the other run's, which reads
    # well and is not accepted for this run: those two are proved again, and
    # the one that is still accepted is left as it is.
    (segment_dir(run, 1) / "proof.bin").unlink()
    shutil.copy(segment_dir(runs[1], 2) / "proof.bin", segment_dir(run, 2) / "proof.bin")
    (run / "proof.bin").unlink()
    assert prover.prove(model_dir, run).returncode == 0
    assert kept.stat().st_mtime_ns == stamp
    assert (run / "proof.bin").read_bytes() == first
    assert verify(prover, model_dir, run)[0] == 0


def test_a_run_whose_segments_do_not_meet_is_not_assembled(made, tmp_path):
    _, prover, chain, _, _ = made
    model_dir, runs = copy(made, tmp_path)
    run = runs[0]
    path = segment_dir(run, 1) / "io.npz"
    with np.load(path) as io:
        arrays = {name: io[name] for name in io.files}
    arrays[chain.segments[1].input_name][0] ^= 1
    np.savez(path, **arrays)
    result = prover.prove(model_dir, run)
    assert result.returncode == 1
    assert "segment 001's input is not segment 000's output" in result.stderr, result.stderr


def test_a_segment_whose_files_are_not_its_commitments_is_refused(made, tmp_path):
    _, prover, chain, _, _ = made
    model_dir, runs = copy(made, tmp_path)
    run = runs[0]
    # Another weight in segment 1, after setup.
    weights = segment_dir(model_dir, 1) / "weights.npz"
    with np.load(weights) as w:
        arrays = {name: w[name] for name in w.files}
    name = next(k for k in arrays if k.endswith(".weight"))
    arrays[name] = arrays[name].copy()
    arrays[name].flat[0] ^= 1
    np.savez(weights, **arrays)
    result = prover.prove(model_dir, run)
    assert result.returncode == 1
    assert "segment 001: the model files do not match commitment.json" in result.stderr
    # A dishonest prover proves anyway, and the proof is refused.
    result = prover.prove(model_dir, run, allow_commitment_mismatch=True)
    assert result.returncode == 0, result.stderr
    code, stdout = verify(prover, model_dir, run)
    assert code == 1 and stdout.startswith("REJECTED: segment 1:"), stdout


def test_a_chains_layout_is_held_to(made, tmp_path, prover_binary):
    prover = st.Prover(prover_binary)
    model_dir, runs = copy(made, tmp_path)
    segments = model_dir / "segments"

    def setup():
        return prover.setup(model_dir, "insecure-test")

    def refused(result, message):
        assert result.returncode == 1 and message in result.stderr, result.stderr

    # A stray file, a gap, one segment alone, a model.json beside them.
    (segments / "notes.txt").write_text("")
    refused(setup(), "something other than segments numbered from 000")
    (segments / "notes.txt").unlink()
    (segments / "002").rename(segments / "003")
    refused(setup(), "something other than segments numbered from 000")
    shutil.rmtree(segments / "003")
    shutil.rmtree(segments / "001")
    refused(setup(), "fewer than two segments")
    shutil.copytree(segment_dir(made[0] / "model", 1), segments / "001")
    shutil.copy(segments / "000" / "model.json", model_dir / "model.json")
    refused(setup(), "holds both a model.json and segments")
    (model_dir / "model.json").unlink()
    # Segments that do not meet: segment 2 is gone, so 1 is last; then the
    # first segment twice.
    assert setup().returncode == 0
    shutil.rmtree(segments / "001")
    shutil.copytree(segments / "000", segments / "001")
    refused(setup(), "the segments do not form a chain")

    # A chain's commitment over a directory of another number of segments,
    # or none; a single model's commitment over segments.
    model_dir, runs = copy(made, tmp_path / "again")
    commitment = (model_dir / "commitment.json").read_text()
    shutil.rmtree(model_dir / "segments" / "002")
    refused(prover.prove(model_dir, runs[0]), "a chain of 3 segments, and the model directory holds 2")
    shutil.rmtree(model_dir / "segments")
    refused(prover.prove(model_dir, runs[0]), "holds no segments")
    model_dir, runs = copy(made, tmp_path / "third")
    single = (segment_dir(model_dir, 0) / "commitment.json").read_text()
    (model_dir / "commitment.json").write_text(single)
    refused(prover.prove(model_dir, runs[0]), "commitment.json is a single model's")
    assert commitment
