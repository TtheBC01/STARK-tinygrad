"""Milestone 7: the arithmetic behind the draft proof parameters.

`tools/soundness_model.py` evaluates a published model of FRI soundness. These
tests check that the formulas were transcribed correctly, by reproducing a
report the model's authors publish, and that the draft parameter set is the
one the arithmetic gives. They do not check that the model is right, or that
it describes the proof library.
"""

import json
import math
import sys

import pytest
from conftest import PROVER_DIR, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tools"))

import soundness_model as sm  # noqa: E402

from stark_tinygrad.bridge import UNREVIEWED_DRAFT_1_PARAMETERS  # noqa: E402

UNIQUE, JOHNSON = sm.REGIMES

#: ZKsync Airbender as the Ethereum Foundation's soundness calculator
#: describes it (reports/airbender.md, read 2026-12-14): the same field as
#: this project, rate 1/2, 2^24 rows, 1225 functions batched with powers.
AIRBENDER = sm.Shape(
    log_dimension=24,
    log_blowup=1,
    n_queries=87,
    pow_bits=28,
    opened_values=1225,
    n_constraints=928,
    constraint_degree=3,
    mask_points=1,
    grinding_deep=12,
    grinding_commit=5,
    folding_factors=(16, 16, 16, 8, 8),
)
#: The bits that report gives, per round: unique decoding, then Johnson.
AIRBENDER_REPORT = {
    "constraints": (114, 109),
    "out-of-domain point": (110, 105),
    "batching": (90, 68),
    "folding rounds (worst)": (106, 83),
    "queries": (64, 67),
}


def test_the_field_is_the_degree_four_extension_of_m31():
    assert sm.QM31 == (2**31 - 1) ** 4
    assert 123.99 < math.log2(sm.QM31) < 124


@pytest.mark.parametrize("round_name", AIRBENDER_REPORT)
def test_the_transcription_reproduces_a_published_report(round_name):
    for regime, published in zip(sm.REGIMES, AIRBENDER_REPORT[round_name]):
        ours = sm.round_bits(AIRBENDER, regime)[round_name]
        assert math.floor(ours) == published, (regime.name, round_name, ours)


def test_the_published_totals_follow():
    assert math.floor(sm.total_bits(AIRBENDER, UNIQUE)) == 64
    assert math.floor(sm.total_bits(AIRBENDER, JOHNSON)) == 67


def test_bits_per_query_under_unique_decoding():
    # 1 - (1 - rate) / 2 survives each query.
    for log_blowup, per_query in ((1, 0.41504), (2, 0.67807), (3, 0.83007), (4, 0.91254)):
        shape = sm.Shape(10, log_blowup, 1000, 0, 2, 1)
        assert sm.round_bits(shape, UNIQUE)["queries"] == pytest.approx(1000 * per_query, abs=0.01)
    # Proof of work adds bit for bit, to this round and no other.
    plain = sm.round_bits(sm.Shape(10, 1, 50, 0, 100, 10), UNIQUE)
    ground = sm.round_bits(sm.Shape(10, 1, 50, 20, 100, 10), UNIQUE)
    assert ground["queries"] == pytest.approx(plain["queries"] + 20)
    assert {k: v for k, v in ground.items() if k != "queries"} == {
        k: v for k, v in plain.items() if k != "queries"
    }


def test_queries_for_a_target():
    assert sm.queries_for(100, 22, 2, UNIQUE) == 116
    assert sm.queries_for(100, 22, 1, UNIQUE) == 188
    assert sm.queries_for(100, 22, 4, UNIQUE) == 86
    # The fewest: one less falls short.
    for log_blowup in (1, 2, 3, 4):
        n = sm.queries_for(100, 22, log_blowup, UNIQUE)
        at = lambda q: sm.round_bits(sm.Shape(10, log_blowup, q, 22, 2, 1), UNIQUE)["queries"]  # noqa: E731
        assert at(n) >= 100 > at(n - 1)


def test_no_number_of_queries_lifts_the_other_rounds():
    """The rounds before the queries are capped by the size of the field
    challenges come from. More queries, more blowup or more proof of work do
    not help them: only a narrower or shorter proof does."""
    wide = dict(log_dimension=17, opened_values=4221, n_constraints=3000, lookup_entries=50_000_000)
    few = sm.round_bits(sm.Shape(log_blowup=2, n_queries=116, pow_bits=22, **wide), UNIQUE)
    many = sm.round_bits(sm.Shape(log_blowup=2, n_queries=5000, pow_bits=32, **wide), UNIQUE)
    assert many["queries"] > 1000
    for name in ("lookups and matmul", "constraints", "out-of-domain point", "batching"):
        assert many[name] == few[name]
    assert sm.total_bits(sm.Shape(log_blowup=2, n_queries=5000, pow_bits=32, **wide), UNIQUE) < 100
    # Batching: half the opened values, or half the rows, is one more bit.
    def batching(**changes):
        return sm.round_bits(
            sm.Shape(log_blowup=2, n_queries=116, pow_bits=22, **{**wide, **changes}), UNIQUE
        )["batching"]

    assert batching(opened_values=2111) == pytest.approx(batching() + 1, abs=0.01)
    assert batching(log_dimension=16) == pytest.approx(batching() + 1, abs=0.01)
    # Lookups: half the entries is one more bit.
    def lookups(entries):
        return sm.round_bits(
            sm.Shape(log_blowup=2, n_queries=116, pow_bits=22, **{**wide, "lookup_entries": entries}),
            UNIQUE,
        )["lookups and matmul"]

    assert lookups(25_000_000) == pytest.approx(lookups(50_000_000) + 1, abs=0.01)
    # A larger blowup makes the batching round worse, not better.
    more_blowup = sm.round_bits(sm.Shape(log_blowup=4, n_queries=116, pow_bits=22, **wide), UNIQUE)
    assert more_blowup["batching"] < few["batching"]


def test_unique_decoding_is_the_better_regime_for_this_field():
    """With a 124-bit field the Johnson regime saves queries and loses more
    than it saves in the batching round."""
    shape = sm.Shape(14, 2, 116, 22, 4221, 3000, lookup_entries=7_000_000)
    assert sm.total_bits(shape, UNIQUE) > sm.total_bits(shape, JOHNSON) + 20
    johnson = sm.round_bits(shape, JOHNSON)
    assert min(johnson, key=johnson.get) == "batching"


def measure(cargo, tmp_path, *args):
    out = tmp_path / "measured.jsonl"
    result = cargo("run", "--release", "--example", "measure", "--", *args, "--out", str(out))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "failed" not in result.stdout, result.stdout
    return out, [json.loads(line) for line in out.read_text().splitlines()]


def test_the_draft_parameters_are_what_the_arithmetic_gives(cargo, tmp_path):
    """Measures a small model under the draft set with the measurement
    program, and puts the measured proof through the arithmetic."""
    out, rows = measure(
        cargo, tmp_path, "--specs", "mlp,cnn:16:8", "--params", UNREVIEWED_DRAFT_1_PARAMETERS
    )
    assert [row["spec"] for row in rows] == ["mlp", "cnn:16:8"]
    for row in rows:
        assert row["verified"] is True and row["parameters_name"] == "unreviewed-draft-1"
        assert (row["pow_bits"], row["log_blowup"], row["n_queries"]) == (22, 2, 116)
        assert (row["fold_step"], row["log_last_layer"]) == (1, 0)
        # What the proof library's own formula would call these parameters.
        assert row["pow_bits"] + row["log_blowup"] * row["n_queries"] == 254

        shape = sm.shape_of(row)
        rounds = sm.round_bits(shape, UNIQUE)
        # The query round is sized to 100 bits, with nothing to spare.
        assert 100 <= rounds["queries"] < 100 + 0.68
        assert sm.queries_for(100, shape.pow_bits, shape.log_blowup, UNIQUE) == shape.n_queries
        # These two models are small enough that every other round clears it.
        assert min(rounds, key=rounds.get) == "queries", rounds
        # The counts the arithmetic takes are the proof's own.
        assert shape.opened_values >= sum(row["columns"])
        assert shape.lookup_entries * 2 == row["cells"][2]
        assert row["prove_ms"] > 0 and row["proof_bytes"] > 100_000
        assert row["prove_peak_mb"] is None or row["prove_peak_mb"] > 1
    text = sm.report(str(out))
    assert text.count("unique decoding") == 2 and "weakest: queries" in text


def test_the_measurement_program_takes_raw_settings_without_verifying(cargo, tmp_path):
    _, rows = measure(cargo, tmp_path, "--specs", "dense:16:8", "--raw", "10:1:3,12:2:5:2:1")
    assert [row["parameters_name"] for row in rows] == ["raw 10:1:3", "raw 12:2:5:2:1"]
    for row in rows:
        assert row["verified"] is False and row["verify_ms"] is None and row["setup_ms"] is None
    assert (rows[1]["pow_bits"], rows[1]["log_blowup"], rows[1]["n_queries"]) == (12, 2, 5)
    assert (rows[1]["fold_step"], rows[1]["log_last_layer"]) == (2, 1)


def test_the_measurement_program_reports_a_bad_request(cargo):
    for args in (["--specs", "transformer:1"], ["--specs", "mlp", "--params", "production"]):
        result = cargo("run", "--release", "--example", "measure", "--", *args)
        assert result.returncode == 0
        assert "failed" in result.stdout, result.stdout


def test_the_committed_measurements_are_of_this_prover():
    """docs/measurements/m7.jsonl is what docs/MEASUREMENTS.md quotes."""
    path = REPO_ROOT / "docs" / "measurements" / "m7.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) >= 20
    named = [row for row in rows if row["verified"]]
    assert {row["parameters_name"] for row in named} == {"insecure-test", "unreviewed-draft-1"}
    for row in named:
        if row["parameters_name"] == "unreviewed-draft-1":
            assert (row["pow_bits"], row["log_blowup"], row["n_queries"]) == (22, 2, 116)
        sm.round_bits(sm.shape_of(row), UNIQUE)
    assert PROVER_DIR.is_dir()


def test_the_milestone_8_measurements_record_one_proof_per_model_and_parameters():
    """docs/measurements/m8.jsonl is what docs/NOTES.md quotes for milestone
    8. Its point is that a faster prover makes the same proofs: on any number
    of threads, and on a build for the host CPU or for any x86-64."""
    path = REPO_ROOT / "docs" / "measurements" / "m8.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {row["group"] for row in rows} == {"sizes", "threads", "generic-cpu"}
    checksums = {}
    for row in rows:
        assert row["verified"] is True
        assert row["prove_prepared_ms"] <= row["prove_ms"]
        key = (row["spec"], row["parameters_name"])
        checksums.setdefault(key, set()).add(row["proof_checksum"])
    assert len(checksums) == 26
    assert all(len(seen) == 1 for seen in checksums.values()), checksums
    # The comparison means something: models were measured more than once.
    threads = {row["threads"] for row in rows if row["group"] == "threads"}
    assert threads == {1, 2, 4, 8, 16}
    generic = {(r["spec"], r["parameters_name"]) for r in rows if r["group"] == "generic-cpu"}
    sizes = {(r["spec"], r["parameters_name"]) for r in rows if r["group"] == "sizes"}
    assert len(generic) == 6 and generic <= sizes
    # Different models have different proofs, so a checksum is not a constant.
    assert len({next(iter(seen)) for seen in checksums.values()}) == 26


def test_the_milestone_9_measurements_are_of_shared_tables():
    """docs/measurements/m9.jsonl is what docs/DESIGN.md and docs/NOTES.md
    quote for milestone 9: far fewer columns for the deep models, and models
    of more than 64 operations."""
    path = REPO_ROOT / "docs" / "measurements" / "m9.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    before = {
        (row["spec"], row["parameters_name"]): row
        for line in (REPO_ROOT / "docs" / "measurements" / "m8.jsonl").read_text().splitlines()
        for row in [json.loads(line)]
        if row["group"] == "sizes"
    }
    sizes = [row for row in rows if row["group"] == "sizes"]
    assert len(sizes) == 30 and all(row["verified"] for row in rows)
    compared = 0
    for row in sizes:
        key = (row["spec"], row["parameters_name"])
        assert row["tables"] <= 2 + 3 * row["ops"]
        sm.round_bits(sm.shape_of(row), UNIQUE)
        if key in before:
            compared += 1
            # The same model: the same operations and multiplies, in no more
            # tables than it had.
            assert (row["ops"], row["multiplies"]) == (before[key]["ops"], before[key]["multiplies"])
            assert row["tables"] <= before[key]["tables"]
            if row["ops"] >= 31:
                assert sum(row["columns"]) < 0.4 * sum(before[key]["columns"])
                assert row["proof_bytes"] < 0.5 * before[key]["proof_bytes"]
    assert compared == 26
    # Models that could not be built before: more than 64 operations.
    deep = {row["spec"]: row["ops"] for row in sizes if row["ops"] > 64}
    assert deep == {"resnet:9:16:32": 85, "resnet:18:16:32": 166}
