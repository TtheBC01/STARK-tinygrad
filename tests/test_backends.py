"""Which of the proof library's backends the prover makes a proof on.

`TINYSTARK_BACKEND` chooses: the SIMD backend, which is what the prover has
always used and uses when nothing is said, or the tinygrad backend of
`docs/TINYGRAD_BACKEND.md`, where the prover was built with it. A backend is
how a proof is computed. The commitment and the proof are the same bytes
whichever makes them, and the verifier has no backend to choose.
"""

import json

import numpy as np
import pytest
from tinygrad import Tensor

import tinystark as st
from tinystark import quant as Q


def a_model():
    rng = np.random.default_rng(3)
    hidden = Q.LinearParams(rng.integers(-128, 128, size=(6, 9)).astype(np.int8), np.zeros(6, np.int32), 8)
    last = Q.LinearParams(rng.integers(-128, 128, size=(4, 6)).astype(np.int8), np.zeros(4, np.int32), 7)
    x = rng.integers(-128, 128, size=9).astype(np.int8)
    return (lambda h: st.linear(st.activation(st.linear(h, hidden), st.relu_table()), last)), x


def has_tinygrad(prover, directory, monkeypatch) -> bool:
    """Whether this prover was built with the tinygrad backend: it says so
    when asked to use it."""
    monkeypatch.setenv("TINYSTARK_BACKEND", "tinygrad")
    result = prover.setup(directory, "insecure-test")
    monkeypatch.delenv("TINYSTARK_BACKEND")
    if result.returncode != 0:
        assert "built without the tinygrad backend" in result.stderr, result.stderr
    return result.returncode == 0


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_backend_is_chosen_by_the_environment_and_changes_no_byte(prover_binary, tmp_path, monkeypatch):
    model, x = a_model()
    prover = st.Prover(prover_binary)
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)

    made = {}
    names = ["simd", None]
    description.write(tmp_path / "probe")
    if has_tinygrad(prover, tmp_path / "probe", monkeypatch):
        names.append("tinygrad")
    for name in names:
        if name is None:
            monkeypatch.delenv("TINYSTARK_BACKEND", raising=False)
        else:
            monkeypatch.setenv("TINYSTARK_BACKEND", name)
        where = tmp_path / str(name)
        commitment = st.setup(description, where / "model", parameters="insecure-test", prover=prover)
        proof = st.prove(description, witness, where / "model", where / "run", prover=prover)
        made[name] = (json.loads(commitment.read_text()), proof.read_bytes(), commitment, proof)
    # Unasked is the SIMD backend, and each other backend's commitment and
    # proof are its own, byte for byte.
    for name in names:
        assert made[name][0] == made["simd"][0], name
        assert made[name][1] == made["simd"][1], name
    # A proof made on one is checked with no backend named, and with any.
    with np.load(tmp_path / "simd" / "run" / "io.npz") as arrays:
        output = arrays[made["simd"][0]["public_output"]["name"]]
    for name in names:
        _, _, commitment, proof = made[names[-1]]
        if name is None:
            monkeypatch.delenv("TINYSTARK_BACKEND", raising=False)
        else:
            monkeypatch.setenv("TINYSTARK_BACKEND", name)
        assert st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)


def test_a_backend_the_prover_does_not_have_is_refused(prover_binary, tmp_path, monkeypatch):
    model, _ = a_model()
    prover = st.Prover(prover_binary)
    st.export(model, (9,)).write(tmp_path)
    for name in ("cuda", "SIMD", ""):
        monkeypatch.setenv("TINYSTARK_BACKEND", name)
        result = prover.setup(tmp_path, "insecure-test")
        assert result.returncode != 0 and "unknown backend" in result.stderr, (name, result.stderr)
        assert "TINYSTARK_BACKEND" in result.stderr
    monkeypatch.setenv("TINYSTARK_BACKEND", "simd")
    assert prover.setup(tmp_path, "insecure-test").returncode == 0
