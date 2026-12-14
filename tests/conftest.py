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


# ---------------------------------------------------------------------------
# tinygrad backends
# ---------------------------------------------------------------------------

# Backends worth testing, fastest first. PYTHON is tinygrad's pure-Python
# emulator: slow, but always present, so there is always at least one.
_CANDIDATE_DEVICES = ("CPU", "NV", "CUDA", "CL", "METAL", "WEBGPU", "PYTHON")
#: Backends on which tests should keep their tensors small.
SLOW_DEVICES = frozenset({"PYTHON"})


def _device_works(name: str) -> bool:
    import numpy as np
    from tinygrad import Tensor

    try:
        probe = Tensor(np.array([-7, 5], dtype=np.int32), device=name)
        return ((probe >> 1) * 3).tolist() == [-12, 6]
    except BaseException:  # noqa: BLE001 - backends fail in every way imaginable
        return False


def available_devices() -> list[str]:
    """tinygrad backends that work on this machine.

    Set STARK_TINYGRAD_DEVICES to a comma-separated list to choose explicitly;
    a backend named there that does not work is an error, not a skip.
    """
    chosen = os.environ.get("STARK_TINYGRAD_DEVICES")
    if chosen:
        names = [n.strip().upper() for n in chosen.split(",") if n.strip()]
        broken = [n for n in names if not _device_works(n)]
        if broken:
            raise RuntimeError(f"STARK_TINYGRAD_DEVICES names backends that do not work: {broken}")
        return names
    return [n for n in _CANDIDATE_DEVICES if _device_works(n)]


_DEVICES: list[str] | None = None


def pytest_generate_tests(metafunc):
    """Runs every test that takes a `device` argument once per working backend."""
    global _DEVICES
    if "device" in metafunc.fixturenames:
        if _DEVICES is None:
            _DEVICES = available_devices()
        assert _DEVICES, "no tinygrad backend works on this machine"
        metafunc.parametrize("device", _DEVICES)


@pytest.fixture(params=["rows", "check"])
def matmul(request):
    """Each way of proving a layer's products. A test that takes a model
    fixture built on this one runs once for each."""
    return request.param
