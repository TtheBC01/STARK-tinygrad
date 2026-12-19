"""Drives the Rust side from pytest, so that `pytest` runs every test.

Continuous integration runs the crate's tests and its lint in a job of its
own, and sets STARK_TINYGRAD_RUST_TESTED_ELSEWHERE so that the Python job
does not run them a second time.
"""

import os
import re
import subprocess

import pytest

rust_job_runs_it = pytest.mark.skipif(
    bool(os.environ.get("STARK_TINYGRAD_RUST_TESTED_ELSEWHERE")),
    reason="the Rust job of continuous integration runs this",
)


@rust_job_runs_it
def test_rust_tests_pass(cargo):
    """Runs the crate's own tests, which hold the milestone 0 library probes
    and their negative tests."""
    result = cargo("test", "--release")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-6000:]

    # Guard against a silently empty run: the probes must actually have run.
    passed = sum(int(n) for n in re.findall(r"test result: ok\. (\d+) passed", output))
    assert passed >= 240, f"expected at least 240 Rust tests, saw {passed}\n{output[-2000:]}"
    assert "0 failed" in output
    for probe in (
        "two_tables::tests::honest_proof_verifies",
        "two_tables::tests::proof_for_different_wiring_is_rejected_by_the_root_check",
        "challenge_column::tests::honest_proof_verifies_with_logup_in_the_same_component",
        "challenge_column::tests::column_differing_from_public_vector_cannot_be_proved",
        "prove::tests::honest_proofs_verify_across_shapes",
        "prove::tests::quotient_and_remainder_shifted_together_are_rejected",
        "prove::tests::one_output_computed_from_a_different_input_is_rejected",
        "prove::tests::selector_bit_set_while_in_range_is_rejected",
        "prove::tests::altered_activation_output_is_rejected",
        "prove::tests::claiming_a_false_output_is_rejected",
        "prove::tests::non_canonical_field_elements_are_refused",
        "prove::tests::a_false_product_is_rejected",
        "prove::tests::no_forged_running_sum_rescues_a_false_product",
        "prove::tests::a_layers_two_sums_must_meet_on_the_bus",
        "prove::tests::sums_of_different_layers_cannot_be_exchanged",
        "prove::tests::honest_convolutions_verify_across_shapes",
        "prove::tests::no_forged_running_column_rescues_a_false_convolution",
        "prove::tests::layers_and_adds_that_share_tables_prove_and_verify",
        "prove::tests::errors_that_cancel_between_two_layers_of_a_table_are_rejected",
        "prove::tests::two_layers_of_a_table_cannot_exchange_their_products",
        "prove::tests::a_layers_sum_goes_on_the_bus_whole",
        "prove::tests::taller_tables_are_taken_only_where_they_save_columns",
        "prove::tests::commitment_with_other_operations_in_its_tables_is_refused",
        "prove::tests::a_layer_of_a_shared_table_cannot_read_another_layers_tensor",
        "prove::tests::an_add_of_a_shared_table_cannot_read_another_adds_tensors",
        "prove::tests::an_operation_of_a_shared_table_cannot_use_another_operations_activation",
        "prove::tests::a_table_that_would_grow_too_tall_is_split",
        "prove::tests::a_proof_for_another_wiring_of_the_graph_is_refused",
        "commitment::tests::table_lists_with_shared_tables",
        "prove::tests::an_adds_selector_that_is_not_a_bit_is_refused",
        "prove::tests::a_small_cnn_with_a_residual_connection_proves_and_verifies",
        "prove::tests::two_readers_of_a_tensor_must_read_the_same_tensor",
        "a_proof_that_makes_the_library_panic_is_rejected_not_crashed_on",
        "prove::tests::proofs_under_the_draft_parameters_verify",
        "prove::tests::false_statements_are_rejected_under_the_draft_parameters",
        "prove::tests::the_parameter_sets_do_not_stand_in_for_each_other",
        "prove::tests::the_timed_prover_gives_the_same_proof_and_accounts_for_its_time",
        "commitment::tests::every_parameter_set_has_a_name_and_no_two_are_the_same",
        "prove::tests::a_prepared_model_gives_the_proof_prove_gives_for_every_input",
        "prove::tests::the_number_of_threads_does_not_change_a_proof",
        "prove::tests::a_prepared_model_commits_to_what_setup_commits_to",
        "prove::tests::a_refused_proof_does_not_spoil_a_prepared_model",
        "prove::tests::a_prepared_model_is_for_its_own_model_and_parameters",
        "util::threads::tests::results_come_back_in_order_whatever_the_threads_and_weights",
        "util::threads::tests::a_panic_in_a_job_reaches_the_caller_with_its_message",
        "prove::tests::honest_max_poolings_verify",
        "prove::tests::a_maximum_that_is_no_element_of_the_window_is_refused",
        "prove::tests::a_maximum_smaller_than_an_element_is_rejected",
        "prove::tests::a_max_poolings_selector_that_is_not_a_bit_is_refused",
        "prove::tests::a_max_pooling_run_on_a_different_tensor_is_rejected",
        "prove::tests::poolings_that_share_a_table_cannot_exchange_their_rows",
        "commitment::tests::table_lists_with_max_poolings",
        "model::tests::a_grouped_convolution_is_the_convolution_with_zeros_outside_its_groups",
        "prove::tests::honest_grouped_convolutions_verify_across_shapes",
        "prove::tests::a_false_product_in_any_group_is_rejected",
        "prove::tests::groups_cannot_exchange_their_products",
        "prove::tests::a_running_sum_that_mistreats_a_groups_step_is_refused",
        "prove::tests::a_grouped_convolution_shares_a_table_with_layers_of_its_groups_shape",
        "prove::tests::honest_scaled_adds_verify",
        "prove::tests::a_false_scaled_sum_is_rejected",
        "prove::tests::a_scaled_add_reads_each_tensor_with_its_own_shift",
        "prove::tests::a_scaled_add_run_on_a_different_tensor_is_rejected",
        "prove::tests::scaled_adds_share_tables_by_their_shifts",
        "prove::tests::a_commitment_with_other_shifts_for_a_scaled_add_is_refused",
        "commitment::tests::table_lists_with_scaled_adds",
    ):
        assert re.search(rf"{re.escape(probe)} \.\.\. ok", output), f"{probe} did not run"


def test_verifier_builds_without_prover_code(cargo):
    """The verifier must be usable without the prover: the library has to
    compile with the `prover` feature off."""
    result = cargo("check", "--no-default-features", "--lib")
    assert result.returncode == 0, result.stderr[-4000:]


@rust_job_runs_it
def test_rust_code_is_formatted_and_lint_clean(cargo):
    fmt = cargo("fmt", "--check")
    assert fmt.returncode == 0, fmt.stdout[-4000:]
    clippy = cargo("clippy", "--all-targets", "--", "-D", "warnings")
    assert clippy.returncode == 0, clippy.stderr[-4000:]


def test_cli_usage_errors_exit_with_status_2(prover_binary):
    """A command line the binary does not understand is a usage error, status
    2, and never a verdict (0 accepted, 1 not accepted)."""
    for args in (
        [],
        ["frobnicate"],
        ["setup"],
        ["prove"],
        ["verify"],
        ["setup", "a", "b"],
        ["setup", "a", "--params", "insecure-test", "--matmul"],
        ["setup", "a", "--params", "insecure-test", "--matmul", "sideways"],
        ["setup", "a", "--params", "unreviewed-draft-1", "--matmul"],
        ["setup", "a", "--params"],
        ["prove", "a", "b", "--matmul", "check"],
        ["prove", "a"],
        ["prove", "a", "b", "c", "--params", "insecure-test"],
        ["prove", "a", "b", "c", "--frobnicate"],
        ["verify", "a", "b", "c", "--matmul", "check"],
    ):
        result = subprocess.run(
            [str(prover_binary), *args], capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 2, (args, result.returncode, result.stderr)
        assert "usage:" in result.stderr
        assert "ACCEPTED" not in result.stdout and "REJECTED" not in result.stdout
