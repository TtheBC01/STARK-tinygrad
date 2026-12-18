"""Milestone 17: the package installs without the repository.

That a wheel installs on a clean machine and proves is checked in CI, in a
job with no copy of the repository. These tests cover the parts that can go
wrong without one: where the prover is looked for, what is said when it is
missing or cannot run, the warning about the default parameters, and the
licenses the wheel carries.
"""

import json
import stat
import subprocess
import sys
import tomllib
import warnings

import numpy as np
import pytest
from conftest import REPO_ROOT
from tinygrad import Tensor

import stark_tinygrad as st
from stark_tinygrad import bridge
from stark_tinygrad.__main__ import main


def program(path, script="exit 0"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """Makes the package believe it is somewhere else, with no prover in
    this Python's own scripts."""
    monkeypatch.delenv("STARK_TINYGRAD_PROVER", raising=False)
    scripts = tmp_path / "scripts"
    monkeypatch.setattr(bridge.sysconfig, "get_path", lambda name: str(scripts))

    def at(package):
        monkeypatch.setattr(bridge, "__file__", str(tmp_path / package / "bridge.py"))

    return at


SITE = "env/lib/python3.12/site-packages/stark_tinygrad"


def test_an_installed_prover_is_found_wherever_an_installer_puts_it(installed, tmp_path):
    installed(SITE)
    with pytest.raises(st.ProverError, match="not installed with this package"):
        st.Prover()
    # This Python's scripts, then the environment the package itself is in.
    scripts = program(tmp_path / "scripts" / "stark-tinygrad-prover")
    assert st.Prover().binary == scripts
    beside = program(tmp_path / "env/bin/stark-tinygrad-prover")
    assert st.Prover().binary == beside
    # pip install --target.
    installed("target/stark_tinygrad")
    assert st.Prover().binary == scripts
    target = program(tmp_path / "target/bin/stark-tinygrad-prover")
    assert st.Prover().binary == target


def test_a_copy_of_the_repository_uses_its_own_build(installed, tmp_path, monkeypatch):
    program(tmp_path / "scripts" / "stark-tinygrad-prover")
    installed("repo/python/stark_tinygrad")
    crate = tmp_path / "repo" / "prover"
    crate.mkdir(parents=True)
    (crate / "Cargo.toml").touch()
    # It does not fall back to an installed one, which may be of another version.
    with pytest.raises(st.ProverError, match="cargo build --release"):
        st.Prover()
    built = program(crate / "target/release/stark-tinygrad-prover")
    assert st.Prover().binary == built
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", "/somewhere/else")
    assert str(st.Prover().binary) == "/somewhere/else"


def test_a_processor_that_cannot_run_the_prover_is_an_error_and_not_a_verdict(tmp_path):
    """A program that uses instructions the processor lacks is stopped by
    the signal SIGILL. Taken for an exit status, that would have `verify`
    say a good proof is not accepted."""
    prover = st.Prover(program(tmp_path / "prover", "kill -ILL $$"))
    commitment = tmp_path / "commitment.json"
    commitment.write_text('{"public_input": {"name": "x"}, "public_output": {"name": "y"}}')
    x = np.zeros(1, dtype=np.int8)
    with pytest.raises(st.ProverError, match="this processor cannot run"):
        st.verify(commitment, public_input=x, public_output=x, proof=commitment, prover=prover)


def test_setting_up_without_naming_the_parameters_warns(prover_binary, tmp_path):
    layer = st.LinearParams(np.ones((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), 1)
    description = st.export(lambda x: st.linear(x, layer), 3)
    prover = st.Prover(prover_binary)
    with pytest.warns(st.InsecureParametersWarning, match="can be forged") as caught:
        unnamed = st.setup(description, tmp_path / "a", prover=prover).read_bytes()
    # It points at the caller's line.
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        named = st.setup(description, tmp_path / "b", prover=prover, parameters="insecure-test")
        st.setup(description, tmp_path / "c", prover=prover, parameters="unreviewed-draft-1")
    assert named.read_bytes() == unnamed


@pytest.fixture(scope="module")
def proved(prover_binary, tmp_path_factory):
    """A small model set up and proved under each parameter set."""
    root = tmp_path_factory.mktemp("proved")
    prover = st.Prover(prover_binary)
    layer = st.LinearParams(np.ones((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32), 1)

    def model(x):
        return st.linear(x, layer)

    description = st.export(model, 3)
    x = Tensor(np.array([1, -2, 30], dtype=np.int8))
    out = {}
    for parameters in ("insecure-test", "unreviewed-draft-1"):
        model_dir, run_dir = root / parameters / "model", root / parameters / "run"
        commitment = st.setup(description, model_dir, prover=prover, parameters=parameters)
        y, witness = st.run(model, x, description)
        proof = st.prove(description, witness, model_dir, run_dir, prover=prover)
        out[parameters] = commitment, x.numpy(), y.numpy(), proof
    return prover, out


def test_accepting_a_proof_that_anyone_could_forge_warns(proved):
    prover, made = proved
    commitment, x, y, proof = made["insecure-test"]
    with pytest.warns(st.InsecureParametersWarning, match="Anyone can forge") as caught:
        assert st.verify(commitment, public_input=x, public_output=y, proof=proof, prover=prover)
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A proof that is not accepted misleads nobody, and the other
        # parameters are not known to be forgeable.
        assert not st.verify(
            commitment, public_input=x, public_output=y ^ 1, proof=proof, prover=prover
        )
        commitment, x, y, proof = made["unreviewed-draft-1"]
        assert st.verify(commitment, public_input=x, public_output=y, proof=proof, prover=prover)


@pytest.mark.parametrize("matmul", st.bridge.MATMUL_CHOICES)
@pytest.mark.parametrize("parameters", ["insecure-test", "unreviewed-draft-1"])
def test_a_commitment_is_checked_against_a_models_files(
    prover_binary, tmp_path, monkeypatch, capsys, matmul, parameters
):
    monkeypatch.setenv("STARK_TINYGRAD_PROVER", str(prover_binary))

    def files(name, corner=1, shift=1):
        weight = np.ones((2, 3), dtype=np.int8)
        weight[0, 0] = corner
        layer = st.LinearParams(weight, np.zeros(2, dtype=np.int32), shift)
        description = st.export(lambda x: st.linear(x, layer), 3)
        return st.setup(description, tmp_path / name, parameters=parameters, matmul=matmul)

    def command(commitment, model_dir):
        status = main(["check-commitment", str(commitment), str(model_dir)])
        return status, capsys.readouterr()

    commitment = files("model")
    published = tmp_path / "published.json"
    published.write_bytes(commitment.read_bytes())
    # The answer comes from the model's files: not from a commitment beside
    # them, which is left alone.
    commitment.write_text("not this one")
    assert st.check_commitment(published, tmp_path / "model")
    assert commitment.read_text() == "not this one"
    assert command(published, tmp_path / "model")[0] == 0

    # One weight changed in the files, then the shift.
    for name, changed in [("weight", {"corner": 2}), ("shift", {"shift": 2})]:
        files(name, **changed)
        assert not st.check_commitment(published, tmp_path / name)
        status, printed = command(published, tmp_path / name)
        assert status == 1 and printed.out.startswith("DIFFERENT")
    # Any field of the commitment changed. Two are read before anything is
    # computed: other tables may ask for the other way of proving products,
    # and other parameters for another setup.
    good = json.loads(published.read_text())
    for key in good:
        altered = tmp_path / "altered.json"
        altered.write_text(json.dumps({**good, key: None}))
        if key in ("parameters", "tables"):
            with pytest.raises((ValueError, st.ProverError)):
                st.check_commitment(altered, tmp_path / "model")
            assert command(altered, tmp_path / "model")[0] == 2
        else:
            assert not st.check_commitment(altered, tmp_path / "model"), key
        altered.write_text(json.dumps({k: v for k, v in good.items() if k != key}))
        if key not in ("parameters", "tables"):
            assert not st.check_commitment(altered, tmp_path / "model"), key
    altered.write_text(json.dumps({**good, "tables": good["tables"][:-1]}))
    assert not st.check_commitment(altered, tmp_path / "model")
    altered.write_text(json.dumps({**good, "extra": 1}))
    assert not st.check_commitment(altered, tmp_path / "model")

    # Files that are missing give no answer, which is not "different".
    (tmp_path / "model" / "weights.npz").unlink()
    with pytest.raises(OSError):
        st.check_commitment(published, tmp_path / "model")
    assert command(published, tmp_path / "model")[0] == 2


def test_the_wheel_carries_the_licenses_of_what_is_compiled_into_the_prover(
    prover_binary, monkeypatch
):
    """The file is written from what cargo says the prover links. A library
    added or updated without writing it again fails here."""
    # As CI sets it. The colors once got into what the script read.
    monkeypatch.setenv("CARGO_TERM_COLOR", "always")
    result = subprocess.run(
        [sys.executable, REPO_ROOT / "tools" / "third_party_licenses.py", "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "run `uv run python tools/third_party_licenses.py`\n" + result.stderr
    )
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert "LICENSES-THIRD-PARTY" in project["license-files"]


def test_the_dependencies_are_ones_pypi_takes():
    """PyPI refuses a package that depends on a URL. tinygrad is named by
    its release, and the repository's own environment takes the same release
    from its commit."""
    settings = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = settings["project"]["dependencies"]
    assert not [d for d in dependencies if "@" in d or "pytest" in d]
    assert "tinygrad==0.14.0" in dependencies
