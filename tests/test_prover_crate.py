"""Drives the Rust side from pytest, so that `pytest` runs every test."""

import re
import subprocess


def test_rust_tests_pass(cargo):
    """Runs the crate's own tests, which hold the milestone 0 library probes
    and their negative tests."""
    result = cargo("test", "--release")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-6000:]

    # Guard against a silently empty run: the probes must actually have run.
    passed = sum(int(n) for n in re.findall(r"test result: ok\. (\d+) passed", output))
    assert passed >= 30, f"expected at least 30 Rust tests, saw {passed}\n{output[-2000:]}"
    assert "0 failed" in output
    for probe in (
        "two_tables::tests::honest_proof_verifies",
        "two_tables::tests::proof_for_different_wiring_is_rejected_by_the_root_check",
        "challenge_column::tests::honest_proof_verifies_with_logup_in_the_same_component",
        "challenge_column::tests::column_differing_from_public_vector_cannot_be_proved",
    ):
        assert re.search(rf"{re.escape(probe)} \.\.\. ok", output), f"{probe} did not run"


def test_verifier_builds_without_prover_code(cargo):
    """The verifier must be usable without the prover: the library has to
    compile with the `prover` feature off."""
    result = cargo("check", "--no-default-features", "--lib")
    assert result.returncode == 0, result.stderr[-4000:]


def test_rust_code_is_formatted_and_lint_clean(cargo):
    fmt = cargo("fmt", "--check")
    assert fmt.returncode == 0, fmt.stdout[-4000:]
    clippy = cargo("clippy", "--all-targets", "--", "-D", "warnings")
    assert clippy.returncode == 0, clippy.stderr[-4000:]


def test_cli_subcommands_report_not_implemented(prover_binary):
    """Until milestone 2 the three entry points exist but do nothing. They must
    exit with status 2, never 0 (accepted) or 1 (rejected)."""
    for subcommand in ("setup", "prove", "verify"):
        result = subprocess.run(
            [str(prover_binary), subcommand], capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 2, (subcommand, result.returncode, result.stderr)
        assert "not implemented" in result.stderr

    usage = subprocess.run([str(prover_binary)], capture_output=True, text=True, timeout=60)
    assert usage.returncode == 2
    assert "usage:" in usage.stderr
