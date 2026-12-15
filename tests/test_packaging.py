"""Milestone 17: the package installs without the repository.

That a wheel installs on a clean machine and proves is checked in CI, in a
job with no copy of the repository. These tests cover the parts that can go
wrong without one: where the prover is looked for, what is said when it is
missing or cannot run, the warning about the default parameters, and the
licenses the wheel carries.
"""

import stat
import subprocess
import sys
import tomllib
import warnings

import numpy as np
import pytest
from conftest import REPO_ROOT

import stark_tinygrad as st
from stark_tinygrad import bridge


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
