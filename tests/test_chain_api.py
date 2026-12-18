"""Milestone 23, step 5: a chain through the package's own functions.

``st.setup`` takes a chain, ``st.run_chain`` runs it, ``st.prove_chain``
proves it, ``st.verify`` verifies the chain's proof, and
``st.check_commitment`` recomputes a chain's commitment from its segments'
files and says which segment differs.
"""

import json
import warnings

import numpy as np
import pytest
from test_chain import random_stack
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import bridge
from stark_tinygrad.__main__ import main
from stark_tinygrad.chain import segment_dir


def chained(tmp_path, prover, seed=7, matmul=st.MATMUL_CHECK):
    rng = np.random.default_rng(seed)
    model, shape = random_stack(rng)
    description = st.export(model, shape)
    total = sum(int(np.prod(s)) for s in description.shapes.values())
    chain = st.segment(description, max_elements=total // 3 + 1)
    assert len(chain.segments) >= 3
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    commitment = st.setup(
        chain, model_dir, parameters="insecure-test", matmul=matmul, prover=prover
    )
    x = rng.integers(-128, 128, size=shape).astype(np.int8)
    y = st.run_chain(chain, Tensor(x), run_dir)
    return chain, commitment, model_dir, run_dir, x, y.numpy()


def test_a_chain_is_set_up_proved_and_verified(prover_binary, tmp_path):
    prover = st.Prover(prover_binary)
    chain, commitment, model_dir, run_dir, x, y = chained(tmp_path, prover)
    assert json.loads(commitment.read_text())["schema_version"] == 2
    # run_chain wrote the chain's statement beside the segments.
    with np.load(run_dir / "io.npz") as io:
        assert sorted(io.files) == sorted([chain.description.input_name, chain.description.output_name])
        assert np.array_equal(io[chain.description.input_name], x.reshape(-1))
        assert np.array_equal(io[chain.description.output_name], y)
    proof = st.prove_chain(model_dir, run_dir, prover=prover)
    assert proof == run_dir / "proof.bin"
    assert np.array_equal(y, st.evaluate_batch(chain.description, x[None])[0])
    with pytest.warns(st.InsecureParametersWarning):
        assert st.verify(commitment, public_input=x, public_output=y, proof=proof, prover=prover)
    for changed in ("input", "output"):
        given = {"input": x.copy(), "output": y.copy()}
        given[changed].flat[0] ^= 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            accepted = st.verify(
                commitment,
                public_input=given["input"],
                public_output=given["output"],
                proof=proof,
                prover=prover,
            )
        assert accepted is False, changed


def test_a_chains_commitment_is_checked_against_its_segments(prover_binary, tmp_path, capsys):
    prover = st.Prover(prover_binary)
    for matmul in (st.MATMUL_CHECK, st.MATMUL_ROWS):
        directory = tmp_path / matmul
        _, commitment, model_dir, _, _, _ = chained(directory, prover, matmul=matmul)
        assert st.check_commitment(commitment, model_dir, prover=prover)
    capsys.readouterr()
    assert main(["check-commitment", str(commitment), str(model_dir)]) == 0
    assert capsys.readouterr().out.startswith("SAME")

    # One weight of segment 1 changed: that segment's root differs, and
    # nothing else.
    weights = segment_dir(model_dir, 1) / "weights.npz"
    with np.load(weights) as w:
        arrays = {name: w[name] for name in w.files}
    name = next(k for k in arrays if k.endswith(".weight"))
    arrays[name] = arrays[name].copy()
    arrays[name].flat[0] ^= 1
    np.savez(weights, **arrays)
    assert bridge.commitment_differences(commitment, model_dir, prover=prover) == [
        "segments[1].preprocessed_root"
    ]
    assert not st.check_commitment(commitment, model_dir, prover=prover)
    assert main(["check-commitment", str(commitment), str(model_dir)]) == 1

    # A segment left out of the stated commitment: the lists differ.
    stated = json.loads(commitment.read_text())
    stated["segments"].pop()
    shorter = tmp_path / "shorter.json"
    shorter.write_text(json.dumps(stated))
    assert "segments" in bridge.commitment_differences(shorter, model_dir, prover=prover)


def test_a_chains_commitment_without_segments_is_not_read(tmp_path):
    path = tmp_path / "commitment.json"
    path.write_text(json.dumps({"schema_version": 2, "segments": []}))
    with pytest.raises(ValueError, match="no segments"):
        st.verify(path, public_input=np.zeros(1, np.int8), public_output=np.zeros(1, np.int8), proof=path)
    with pytest.raises(ValueError, match="not a model commitment"):
        bridge.commitment_differences(path, tmp_path)


def test_a_chain_of_one_segment_is_a_model(prover_binary, tmp_path):
    """Too small to cut, or not cut: the same calls set it up, run, prove
    and verify it, as a model."""
    prover = st.Prover(prover_binary)
    rng = np.random.default_rng(8)
    model, shape = random_stack(rng)
    description = st.export(model, shape)
    chain = st.segment(description, max_elements=10**9)
    assert len(chain.segments) == 1
    commitment = st.setup(chain, tmp_path / "model", parameters="insecure-test", prover=prover)
    assert json.loads(commitment.read_text())["schema_version"] == 1
    assert (tmp_path / "model" / "model.json").is_file()
    x = rng.integers(-128, 128, size=shape).astype(np.int8)
    y = st.run_chain(chain, Tensor(x), tmp_path / "run").numpy()
    proof = st.prove_chain(tmp_path / "model", tmp_path / "run", prover=prover)
    with pytest.warns(st.InsecureParametersWarning):
        assert st.verify(commitment, public_input=x, public_output=y, proof=proof, prover=prover)
    assert st.check_commitment(commitment, tmp_path / "model", prover=prover)
