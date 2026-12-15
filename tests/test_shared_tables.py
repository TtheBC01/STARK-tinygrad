"""Milestone 9: operations with the same table parameters share a table.

A model of many layers of one shape has a handful of tables, where it used to
have three for every layer. These tests check, from Python and through the
binary, that such a model is proved end to end, that every layer of a shared
table is still bound, and that the commitment says which operations share.
"""

import json

import numpy as np
import pytest
from test_mlp_proof import Mlp, load_npz, rewrite_npz

from stark_tinygrad.bridge import NOT_ACCEPTED, Prover

#: Ten layers of one shape. The shifts are equal; the quotient widths, which
#: come from the weights, are whatever they are.
DEEP = dict(widths=(12,) * 11, shifts=(8,) * 10, tables=("relu", None) * 5)
N_LAYERS = 10


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


@pytest.fixture
def deep(prover, tmp_path, matmul):
    return Mlp(prover, tmp_path, matmul=matmul, seed=21, **DEEP)


def tables_of(mlp):
    return json.loads(mlp.commitment.read_text())["tables"]


def test_a_deep_model_has_few_tables_and_proves(deep):
    tables = tables_of(deep)

    def of_kind(kind):
        return [t for t in tables if t["kind"] == kind]

    # Every layer is in one rescale table, and with the check in one matmul
    # check table; by rows each has a multiply table of its own.
    rescaled = sorted(op for t in of_kind("rescale") for op in t["ops"])
    assert rescaled == list(range(N_LAYERS))
    if deep.matmul == "check":
        checked = sorted(op for t in of_kind("matmul_check") for op in t["ops"])
        assert checked == list(range(N_LAYERS))
        # One shape, so the layers share: two to a table, since a table of
        # three would be taller than twice a single layer's.
        assert [t["ops"] for t in of_kind("matmul_check")] == [
            [k, k + 1] for k in range(0, N_LAYERS, 2)
        ]
        assert len({(t["c_out"], t["positions"]) for t in of_kind("matmul_check")}) == 1
        assert not of_kind("mac")
    else:
        assert [t["op"] for t in of_kind("mac")] == list(range(N_LAYERS))
    assert len(of_kind("rescale")) < N_LAYERS
    # ReLU and the identity, whatever the number of layers.
    assert [t["id"] for t in of_kind("activation")] == [0, 1]
    assert len(tables) < 2 + 3 * N_LAYERS
    # A table lists its operations in order, and no shared table is more
    # than twice as tall as the tallest table one layer has on its own: 16
    # rows with the check, and the 256 of a multiply table by rows.
    limit = {"check": 5, "rows": 9}[deep.matmul]
    for t in tables:
        if "ops" in t:
            assert t["ops"] == sorted(t["ops"]) and t["log_size"] <= limit, t
    assert deep.outcome() == "accepted"


@pytest.mark.parametrize("layer", [0, 3, 6, 9])
@pytest.mark.parametrize("part", ["acc", "q", "y"])
def test_every_layer_of_a_shared_table_is_bound(deep, layer, part):
    """One value of one layer altered, wherever in a shared table its rows
    are: first, in the middle, or last, where the padding follows."""
    key = f"t{layer + 1}" if part == "y" else f"op{layer}.{part}"

    def edit(array):
        array[2] += 1 if array[2] < 100 else -1

    rewrite_npz(deep.run_dir / "witness.npz", key, edit)
    assert deep.outcome() != "accepted"


def test_two_layers_of_a_shared_table_cannot_trade_their_rows(deep):
    """Two layers that share a rescale table are given each other's
    accumulators and rescale hints. Every row is still a right rescale of
    its accumulator; neither layer's accumulators are its own products."""
    tables = tables_of(deep)
    shared = next(t["ops"] for t in tables if t["kind"] == "rescale" and len(t["ops"]) >= 2)
    a, b = shared[0], shared[1]
    witness = load_npz(deep.run_dir / "witness.npz")
    parts = ("acc", "q", "r", "b_lo", "b_hi", "d", "pre")
    assert any(not np.array_equal(witness[f"op{a}.{p}"], witness[f"op{b}.{p}"]) for p in parts)
    for part in parts:
        witness[f"op{a}.{part}"], witness[f"op{b}.{part}"] = (
            witness[f"op{b}.{part}"],
            witness[f"op{a}.{part}"],
        )
    np.savez(deep.run_dir / "witness.npz", **witness)
    assert deep.outcome() != "accepted"


def test_a_commitment_that_lists_other_operations_is_not_this_models(deep):
    """Which operations share a table is in the commitment. A list that says
    otherwise is refused, or is a commitment to something else."""
    assert deep.outcome() == "accepted"
    commitment = json.loads(deep.commitment.read_text())
    index, table = next(
        (i, t) for i, t in enumerate(commitment["tables"]) if len(t.get("ops", [])) >= 2
    )
    edits = {
        "one operation fewer": table["ops"][:-1],
        "the operations in another order": table["ops"][::-1],
        "an operation twice": table["ops"] + table["ops"][-1:],
        "another operation": table["ops"][:-1] + [N_LAYERS + 3],
        "no operations": [],
    }
    for what, ops in edits.items():
        altered = json.loads(json.dumps(commitment))
        altered["tables"][index]["ops"] = ops
        path = deep.run_dir / "altered.json"
        path.write_text(json.dumps(altered))
        result = deep.prover.verify(path, deep.io, deep.proof)
        assert result.returncode == NOT_ACCEPTED, (what, result.stdout)
        assert result.stdout.startswith("REJECTED"), (what, result.stdout)
    # The table list in the shape it had before tables were shared is not
    # one this verifier reads.
    altered = json.loads(json.dumps(commitment))
    old = dict(altered["tables"][index], op=table["ops"][0])
    del old["ops"]
    altered["tables"][index] = old
    path = deep.run_dir / "altered.json"
    path.write_text(json.dumps(altered))
    result = deep.prover.verify(path, deep.io, deep.proof)
    assert result.returncode == NOT_ACCEPTED and result.stdout.startswith("REJECTED")


def test_twice_the_layers_is_fewer_than_twice_the_tables(prover, tmp_path):
    """Twenty layers of one shape have well under half the tables that three
    for each layer would be, and both models are proved."""
    counts = {}
    for n in (10, 20):
        shape = dict(widths=(12,) * (n + 1), shifts=(8,) * n, tables=("relu", None) * (n // 2))
        mlp = Mlp(prover, tmp_path / str(n), seed=21, **shape)
        assert mlp.outcome() == "accepted"
        counts[n] = len(tables_of(mlp))
        assert counts[n] < (2 + 3 * n) / 2, counts
    assert counts[20] < 2 * counts[10], counts
