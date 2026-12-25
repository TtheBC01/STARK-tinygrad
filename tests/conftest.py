"""Shared fixtures: locating cargo and building the Rust prover; and what a
test of continuous integration may do.

Continuous integration runs the tests that are not marked ``slow``. Those are
the regression tests of the package and the prover: the integer functions
against their reference, the files, and proofs of small integer models, made
by hand or stored in the repository. They are meant to be light. So a test
that is not marked ``slow``

* does not backpropagate: nothing in continuous integration trains a model;
* takes no longer, in its setup or in its body, than
  ``TINYSTARK_TEST_SECONDS``, where that is set, as continuous integration
  sets it.

Both are enforced below. A test that trains, that calibrates a network of real
numbers at length, or that proves a model of millions of weights is marked
``slow``, and a full run of the tests on a development machine takes it.
"""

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
        "toolchain in rust-toolchain.toml installs itself on first use."
    )


def run_cargo(*args: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    """Runs cargo in the prover crate and returns the completed process.

    ``TINYSTARK_CARGO_FEATURES`` names Cargo features to build with, such as
    ``tinygrad-backend``: with ``TINYSTARK_BACKEND=tinygrad`` beside it, and
    ``TINYSTARK_KERNEL_PACK`` naming a kernel pack that
    ``python -m tinystark kernels <directory>`` wrote, every proof of the
    suite is made on that backend."""
    cargo = _cargo()
    features = os.environ.get("TINYSTARK_CARGO_FEATURES", "").strip()
    if features and args and args[0] in ("build", "run", "test"):
        args = (args[0], "--features", features, *args[1:])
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


# ---------------------------------------------------------------------------
# What a test that is not marked slow may do
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_backpropagation_unless_slow(request, monkeypatch):
    """Continuous integration trains nothing. A test that calls
    ``Tensor.backward`` and is not marked ``slow`` fails here, on any
    machine, and not only when someone notices how long it takes."""
    if "slow" in request.keywords:
        return
    from tinygrad import Tensor

    def refused(*args, **kwargs):
        pytest.fail(
            f"{request.node.nodeid} backpropagates and is not marked slow: tests of continuous "
            "integration train nothing. Mark it slow, or test what it tests without training."
        )

    monkeypatch.setattr(Tensor, "backward", refused)


def _seconds_allowed() -> float | None:
    limit = os.environ.get("TINYSTARK_TEST_SECONDS")
    return float(limit) if limit else None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Fails a test that is not marked ``slow`` and whose setup or body took
    longer than ``TINYSTARK_TEST_SECONDS``. A fixture's time counts for the
    first test that asks for it."""
    outcome = yield
    report = outcome.get_result()
    limit = _seconds_allowed()
    if (
        limit is not None
        and report.when in ("setup", "call")
        and report.passed
        and "slow" not in item.keywords
        and call.duration > limit
    ):
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid} took {call.duration:.0f} s in its {report.when}, and a test that is not "
            f"marked slow may take {limit:.0f} s (TINYSTARK_TEST_SECONDS). Make it lighter, "
            "or mark it slow."
        )


@pytest.fixture(scope="session")
def prover_binary() -> Path:
    """Builds the prover in release mode once per session and returns its path."""
    result = run_cargo("build", "--release", "--bin", "tinystark-prover")
    assert result.returncode == 0, result.stderr[-4000:]
    binary = PROVER_DIR / "target" / "release" / "tinystark-prover"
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

    Set TINYSTARK_DEVICES to a comma-separated list to choose explicitly;
    a backend named there that does not work is an error, not a skip.
    """
    chosen = os.environ.get("TINYSTARK_DEVICES")
    if chosen:
        names = [n.strip().upper() for n in chosen.split(",") if n.strip()]
        broken = [n for n in names if not _device_works(n)]
        if broken:
            raise RuntimeError(f"TINYSTARK_DEVICES names backends that do not work: {broken}")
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
