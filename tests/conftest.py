"""Shared fixtures: locating cargo and building the Rust prover."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PROVER_DIR = REPO_ROOT / "prover"


def _cargo() -> str:
    """Finds cargo on PATH or in rustup's default location.

    rustup was installed without editing the shell profile, so ~/.cargo/bin is
    not necessarily on PATH.
    """
    found = shutil.which("cargo")
    if found:
        return found
    fallback = Path.home() / ".cargo" / "bin" / "cargo"
    if fallback.exists():
        return str(fallback)
    pytest.fail(
        "cargo not found. Install rustup (https://rustup.rs); the pinned "
        "toolchain in prover/rust-toolchain.toml installs itself on first use."
    )


def run_cargo(*args: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    """Runs cargo in the prover crate and returns the completed process."""
    cargo = _cargo()
    env = dict(os.environ)
    # rustup's proxies must be able to find each other.
    env["PATH"] = str(Path(cargo).parent) + os.pathsep + env.get("PATH", "")
    return subprocess.run(
        [cargo, *args],
        cwd=PROVER_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture(scope="session")
def cargo():
    return run_cargo


@pytest.fixture(scope="session")
def prover_binary() -> Path:
    """Builds the prover in release mode once per session and returns its path."""
    result = run_cargo("build", "--release", "--bin", "stark-tinygrad-prover")
    assert result.returncode == 0, result.stderr[-4000:]
    binary = PROVER_DIR / "target" / "release" / "stark-tinygrad-prover"
    assert binary.exists()
    return binary
