"""Milestone 3, end to end: a dense layer with a table activation, described
and run in Python, proved and verified by the Rust binary.

An accepted proof states: the committed model, on the public input, produces
the public output. The verifier sees only the commitment, the public input
and output, and the proof.
"""

import json
import math
import shutil

import numpy as np
import pytest
from conftest import SLOW_DEVICES
from tinygrad import Tensor

from stark_tinygrad import bridge
from stark_tinygrad import quant as Q
from stark_tinygrad.bridge import ACCEPTED, NOT_ACCEPTED, USAGE_ERROR, Prover
from stark_tinygrad.quant import DenseLayer, LinearParams

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load_npz(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def rewrite_npz(path, key, make):
    """Replaces one array of an .npz archive with make(array)."""
    arrays = load_npz(path)
    arrays[key] = make(arrays[key])
    np.savez(path, **arrays)


def in_place(edit):
    """Turns a function that mutates an array into one that returns it."""

    def make(array):
        edit(array)
        return array

    return make


def random_layer(rng, n_in, n_out, shift, table="relu"):
    weight = rng.integers(-128, 128, size=(n_out, n_in), dtype=np.int64)
    weight[rng.random(weight.shape) < 0.1] = -128
    bias = rng.integers(-5000, 5001, size=n_out, dtype=np.int64).astype(np.int32)
    tables = {
        "relu": Q.relu_table(),
        "tanh": Q.table_from_function(math.tanh, f_in=5, f_out=7),
        "random": rng.integers(-128, 128, size=256, dtype=np.int64).astype(np.int8),
        "none": None,
    }
    return DenseLayer(
        linear=LinearParams(weight=weight.astype(np.int8), bias=bias, shift=shift),
        table=tables[table],
    )


def random_input(rng, n_in):
    x = rng.integers(-128, 128, size=n_in, dtype=np.int64)
    x[rng.random(n_in) < 0.1] = -128
    return x.astype(np.int8)


@pytest.fixture
def prover(prover_binary):
    return Prover(prover_binary)


class Case:
    """A model directory with its commitment, and a run directory with an
    honest witness and the statement it supports."""

    def __init__(
        self, prover, tmp_path, *, seed=7, n_in=7, n_out=9, shift=7, table="relu", matmul=None
    ):
        rng = np.random.default_rng(seed)
        self.prover = prover
        self.matmul = matmul
        self.layer = random_layer(rng, n_in, n_out, shift, table)
        self.x = random_input(rng, n_in)
        self.model_dir = tmp_path / "model"
        self.run_dir = tmp_path / "run"
        bridge.write_model(self.model_dir, self.layer)
        result = prover.setup(self.model_dir, matmul=matmul)
        assert result.returncode == 0, result.stderr
        self.commitment = self.model_dir / "commitment.json"
        self.witness = bridge.dense_witness_ref(self.layer, self.x)
        bridge.write_run(self.run_dir, self.witness)
        self.io = self.run_dir / "io.npz"
        self.proof = self.run_dir / "proof.bin"

    def prove(self, **kwargs):
        return self.prover.prove(self.model_dir, self.run_dir, **kwargs)

    def verify(self, commitment=None, io=None, proof=None):
        return self.prover.verify(
            commitment or self.commitment, io or self.io, proof or self.proof
        )

    def prove_and_verify(self):
        result = self.prove()
        assert result.returncode == 0, result.stderr
        return self.verify()

    def witness_key(self, part):
        return {"x": "x", "y": "y"}.get(part, f"fc0.{part}")

    def rewrite_witness(self, part, edit):
        """Alters one witness array on disk. The statement is left alone."""
        rewrite_npz(self.run_dir / "witness.npz", self.witness_key(part), in_place(edit))

    def rewrite_io(self, name, edit):
        rewrite_npz(self.io, name, in_place(edit))

    def outcome(self):
        """'accepted', 'refused by prover' or 'rejected by verifier'."""
        self.proof.unlink(missing_ok=True)
        proved = self.prove()
        if proved.returncode != 0:
            assert proved.returncode == 1
            assert "panicked" not in proved.stderr
            assert not self.proof.exists()
            return "refused by prover"
        verified = self.verify()
        assert verified.returncode in (ACCEPTED, NOT_ACCEPTED), verified.stderr
        return "accepted" if verified.returncode == ACCEPTED else "rejected by verifier"


@pytest.fixture
def case(prover, tmp_path, matmul):
    return Case(prover, tmp_path, matmul=matmul)


def bump(index):
    def edit(array):
        array[index] += 1 if array[index] < 100 else -1

    return edit


# --------------------------------------------------------------------------
# The honest path
# --------------------------------------------------------------------------


def test_linear_layer_plus_relu_proves_and_verifies(case):
    """The milestone 3 exit test, honest half."""
    result = case.prove_and_verify()
    assert result.returncode == ACCEPTED, result.stdout + result.stderr
    assert result.stdout.startswith("ACCEPTED (parameters: insecure-test)")
    assert "The committed model, on the given x, produces the given y." in result.stdout
    # The fixture is worth proving: it saturates both ways and ReLU zeroes something.
    w = case.witness
    assert w.b_hi.any() and w.b_lo.any() and (w.b_hi + w.b_lo == 0).any()
    assert ((w.pre < 0) & (w.y == 0)).any() and ((w.pre > 0) & (w.y == w.pre)).any()


@pytest.mark.parametrize(
    "n_in, n_out, shift, table",
    [
        (8, 4, 3, "relu"),
        (4, 16, 1, "tanh"),
        (16, 3, 8, "random"),
        (1, 1, 1, "relu"),
        (1, 20, 2, "none"),
        (33, 17, 6, "tanh"),
        (50, 5, 16, "relu"),
        (784, 16, 9, "relu"),
    ],
)
def test_dense_layers_prove_and_verify(prover, tmp_path, matmul, n_in, n_out, shift, table):
    c = Case(
        prover,
        tmp_path,
        seed=n_in * 1000 + n_out,
        n_in=n_in,
        n_out=n_out,
        shift=shift,
        table=table,
        matmul=matmul,
    )
    result = c.prove_and_verify()
    assert result.returncode == ACCEPTED, result.stdout + result.stderr


def test_witness_computed_by_tinygrad_proves_and_verifies(prover, tmp_path, device, matmul):
    """The differential test: the witness is tinygrad's own execution of the
    layer, on each working backend."""
    n_in, n_out = (9, 4) if device in SLOW_DEVICES else (200, 12)
    c = Case(prover, tmp_path, seed=31, n_in=n_in, n_out=n_out, shift=9, table="tanh", matmul=matmul)
    witness = bridge.dense_witness(c.layer, Tensor(c.x, device=device))
    for part in bridge.TENSOR_PARTS + bridge.HINT_PARTS:
        assert np.array_equal(getattr(witness, part), getattr(c.witness, part)), part
    shutil.rmtree(c.run_dir)
    bridge.write_run(c.run_dir, witness)
    assert c.prove_and_verify().returncode == ACCEPTED


def test_layer_at_the_accumulator_bound_proves_and_verifies(prover, tmp_path):
    n_in = 4000
    layer = DenseLayer(
        linear=LinearParams(
            weight=np.full((1, n_in), -128, dtype=np.int8),
            bias=np.array([(1 << 28) - 64_000_000], dtype=np.int32),
            shift=6,
        ),
        table=Q.relu_table(),
    )
    assert layer.linear.bound.q_bits + layer.linear.shift >= 29
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    bridge.write_model(model_dir, layer)
    assert prover.setup(model_dir).returncode == 0
    witness = bridge.dense_witness_ref(layer, np.full(n_in, -128, dtype=np.int8))
    assert int(witness.acc[0]) > 1 << 28
    bridge.write_run(run_dir, witness)
    assert prover.prove(model_dir, run_dir).returncode == 0
    result = prover.verify(model_dir / "commitment.json", run_dir / "io.npz", run_dir / "proof.bin")
    assert result.returncode == ACCEPTED


def test_setup_is_deterministic_and_describes_the_layer(case):
    first = case.commitment.read_bytes()
    assert case.prover.setup(case.model_dir, matmul=case.matmul).returncode == 0
    assert case.commitment.read_bytes() == first

    commitment = json.loads(first)
    assert commitment["statement"] == "inference"
    assert commitment["parameters"] == "insecure-test"
    assert commitment["field"] == "m31" and commitment["hash"] == "blake2s"
    assert len(commitment["preprocessed_root"]) == 64
    assert commitment["public_input"] == {"name": "x", "len": 7}
    assert commitment["public_output"] == {"name": "y", "len": 9}
    bound = case.layer.linear.bound
    # 7 inputs and 9 outputs: 63 multiplies by rows, 7 rows and 9 weight
    # columns with the check.
    first_table = {
        "rows": {"kind": "mac", "op": 0, "input": 0, "log_size": 6},
        "check": {
            "kind": "matmul_check",
            "ops": [0],
            "log_size": 4,
            "c_out": 9,
            "positions": 1,
            "w_cols": 9,
            "x_cols": 1,
        },
    }[case.matmul]
    assert commitment["tables"] == [
        {"kind": "input", "log_size": 4},
        first_table,
        {
            "kind": "rescale",
            "ops": [0],
            "log_size": 4,
            "shift": 7,
            "q_bits": bound.q_bits,
            "matmul": case.matmul,
        },
        {"kind": "activation", "id": 0},
        {"kind": "range"},
    ]


def test_rust_and_python_compute_the_same_bound(prover, tmp_path):
    """The accumulator bound is implemented twice. They must agree."""
    rng = np.random.default_rng(11)
    for i in range(12):
        n_in = int(rng.integers(1, 400))
        n_out = int(rng.integers(1, 6))
        shift = int(rng.integers(1, 12))
        layer = random_layer(rng, n_in, n_out, shift)
        model_dir = tmp_path / f"model{i}"
        bridge.write_model(model_dir, layer)
        assert prover.setup(model_dir).returncode == 0
        info = json.loads((model_dir / "commitment.json").read_text())["info"][0]
        assert info["q_bits"] == layer.linear.bound.q_bits, (n_in, n_out, shift)


# --------------------------------------------------------------------------
# Altering the description
# --------------------------------------------------------------------------


def alter_weight(c):
    def edit(array):
        array[1, 2] += 1 if array[1, 2] < 127 else -1

    rewrite_npz(c.model_dir / "weights.npz", "fc0.weight", in_place(edit))


def alter_bias(c):
    def edit(array):
        array[3] += 1

    rewrite_npz(c.model_dir / "weights.npz", "fc0.bias", in_place(edit))


def edit_model_json(c, change):
    path = c.model_dir / "model.json"
    description = json.loads(path.read_text())
    change(description["operations"][0])
    path.write_text(json.dumps(description))


def alter_shift(c):
    edit_model_json(c, lambda op: op.__setitem__("shift", op["shift"] + 1))


def alter_table(c):
    def change(op):
        op["table"][200] += 1 if op["table"][200] < 127 else -1

    edit_model_json(c, change)


def alter_wiring(c):
    """Swap the order in which output 0 reads inputs 0 and 1. Still a dense
    layer computing the same function, but a different table."""

    def swap(array):
        array[[0, 1]] = array[[1, 0]]

    for part in ("weight_index", "input_index"):
        rewrite_npz(c.model_dir / "wiring.npz", f"fc0.{part}", in_place(swap))


def layer_on_disk(c):
    """The layer the model directory now describes."""
    weights = load_npz(c.model_dir / "weights.npz")
    op = json.loads((c.model_dir / "model.json").read_text())["operations"][0]
    return DenseLayer(
        linear=LinearParams(weights["fc0.weight"], weights["fc0.bias"], op["shift"]),
        table=np.array(op["table"], dtype=np.int8),
    )


ALTERATIONS = [alter_weight, alter_bias, alter_shift, alter_table, alter_wiring]


def changes_the_commitment(case, alter):
    """Whether an alteration is one the commitment can see.

    The order of a layer's multiply rows is part of the tables when there is
    a row per multiply. The matmul check's table is built from the weights
    alone, so reordering the rows describes the same committed model."""
    return not (case.matmul == "check" and alter is alter_wiring)


@pytest.mark.parametrize("alter", ALTERATIONS)
def test_commitment_changes_with_any_part_of_the_description(case, alter):
    before = json.loads(case.commitment.read_text())
    alter(case)
    assert case.prover.setup(case.model_dir, matmul=case.matmul).returncode == 0
    after = json.loads(case.commitment.read_text())
    if not changes_the_commitment(case, alter):
        assert after == before
    elif alter is alter_shift:
        # The shift is a parameter of the rescale table, not a preprocessed column.
        assert after["tables"] != before["tables"]
    else:
        assert after["preprocessed_root"] != before["preprocessed_root"]


@pytest.mark.parametrize("alter", ALTERATIONS)
def test_proof_for_an_altered_description_fails_against_the_original_commitment(case, alter):
    """The exit test's last clause: an altered weight or index (and bias,
    shift and activation table), checked against the original commitment."""
    original = case.commitment.read_bytes()
    alter(case)
    # The witness and the statement are honest for the altered model.
    shutil.rmtree(case.run_dir)
    bridge.write_run(case.run_dir, bridge.dense_witness_ref(layer_on_disk(case), case.x))

    if not changes_the_commitment(case, alter):
        # Still the committed model: nothing is refused and the proof holds.
        assert case.prove_and_verify().returncode == ACCEPTED
        assert case.commitment.read_bytes() == original
        return

    # An honest prover is told its files no longer match.
    refused = case.prove()
    assert refused.returncode == 1 and "do not match commitment.json" in refused.stderr
    assert not case.proof.exists()

    # A dishonest one proves anyway. The proof is a good one for the altered
    # model, and is rejected against the original commitment.
    forced = case.prove(allow_commitment_mismatch=True)
    assert forced.returncode == 0, forced.stderr
    assert case.commitment.read_bytes() == original
    result = case.verify()
    assert result.returncode == NOT_ACCEPTED
    assert result.stdout.startswith("REJECTED")

    # Sanity: against its own commitment the same proof is accepted.
    assert case.prover.setup(case.model_dir, matmul=case.matmul).returncode == 0
    assert case.verify().returncode == ACCEPTED


# --------------------------------------------------------------------------
# Altering the witness
# --------------------------------------------------------------------------


def test_unaltered_witness_is_accepted(case):
    """The control for the tests below."""
    assert case.outcome() == "accepted"


@pytest.mark.parametrize("part", bridge.TENSOR_PARTS + bridge.HINT_PARTS)
@pytest.mark.parametrize("index", [0, 4, 8])
def test_any_altered_witness_value_is_not_accepted(case, part, index):
    """The exit test: any altered witness value. The statement in io.npz is
    untouched, so this is a prover trying to prove the true statement with one
    wrong value somewhere."""
    if part == "x":
        index = min(index, 6)
    if part in ("b_lo", "b_hi"):
        case.rewrite_witness(part, lambda a: a.__setitem__(index, 1 - a[index]))
    else:
        case.rewrite_witness(part, bump(index))
    assert case.outcome() != "accepted"


def test_altered_activation_output_is_not_accepted_even_when_claimed(case):
    """The exit test: an altered activation output. The prover claims the
    altered output as the public output as well, so the statement and the
    trace agree; only the activation table stands in the way."""
    for index in (0, 4, 8):
        fresh = Case(case.prover, case.model_dir.parent / f"fresh{index}", matmul=case.matmul)
        fresh.rewrite_witness("y", bump(index))
        altered = load_npz(fresh.run_dir / "witness.npz")["y"]
        assert altered[index] != fresh.witness.y[index]
        fresh.rewrite_io("y", lambda a: a.__setitem__(index, altered[index]))
        assert fresh.outcome() == "rejected by verifier"


def test_false_product_with_everything_after_it_consistent_is_not_accepted(case):
    """The milestone 5 exit test's last clause. One accumulator is 2^shift
    too large. Its quotient, pre-activation value and output follow, and the
    false output is claimed as the public output. The rescale row is right
    for its accumulator, the activation lookup is satisfied, and the
    statement agrees with the trace. Only the product itself is false."""
    w = case.witness
    shift = case.layer.linear.shift
    # An output that is in range and positive, so ReLU passes it through.
    j = next(i for i in range(len(w.q)) if 2 <= w.q[i] < 100)
    assert w.pre[j] == w.q[j] == w.y[j]

    def add(amount):
        return lambda array: array.__setitem__(j, array[j] + amount)

    case.rewrite_witness("acc", add(1 << shift))
    for part in ("q", "pre", "y"):
        case.rewrite_witness(part, add(1))
    case.rewrite_io("y", add(1))
    # By rows the accumulator the multiply table computes is not the one the
    # rescale table reads. With the check the layer's two running sums
    # disagree where they meet on the bus. Either way the prover finishes,
    # every constraint holding, and the verifier's sum check turns it down.
    assert case.outcome() == "rejected by verifier"


def test_the_same_layer_is_proved_both_ways(prover, tmp_path):
    """The milestone 5 exit test: one layer, one input, one output, proved
    with a row per multiply and with the matmul check."""
    cases = {m: Case(prover, tmp_path / m, matmul=m) for m in ("rows", "check")}
    rows, check = cases["rows"], cases["check"]
    assert np.array_equal(rows.x, check.x) and np.array_equal(rows.witness.y, check.witness.y)
    for c in cases.values():
        assert c.prove_and_verify().returncode == ACCEPTED
    assert rows.io.read_bytes() == check.io.read_bytes()

    # Two commitments to the same model.
    a, b = (json.loads(c.commitment.read_text()) for c in (rows, check))
    assert a["preprocessed_root"] != b["preprocessed_root"]
    assert a["tables"] != b["tables"]
    for key in ("arithmetizer", "quantization", "statement", "public_input", "public_output", "info"):
        assert a[key] == b[key], key
    # A proof made one way is not a proof under the other commitment.
    assert rows.verify(commitment=check.commitment).returncode == NOT_ACCEPTED
    assert check.verify(commitment=rows.commitment).returncode == NOT_ACCEPTED

    # Left to itself, setup uses the check.
    default = Case(prover, tmp_path / "default")
    assert default.commitment.read_bytes() == check.commitment.read_bytes()


def test_quotient_and_remainder_shifted_together_are_not_accepted(case):
    """q + 1 with r - 2^s keeps the rescale equation true. At milestone 2 this
    was accepted; the remainder's range check now rejects it."""
    shift = case.layer.linear.shift
    high = int(np.argmax(case.witness.q))
    assert case.witness.q[high] > 140, "need a row saturated high with room to spare"

    def add(amount):
        def edit(array):
            array[high] += amount

        return edit

    case.rewrite_witness("q", add(1))
    case.rewrite_witness("r", add(-(1 << shift)))
    case.rewrite_witness("d", add(1))
    # Every arithmetic constraint holds, so a proof is produced.
    assert case.outcome() == "rejected by verifier"


@pytest.mark.parametrize(
    "part, make",
    [
        ("x", lambda a: a.astype(np.int16)),  # wrong element type
        ("pre", lambda a: a.astype(np.int64)),
        ("acc", lambda a: a.astype(np.int32)),
        ("q", lambda a: a[:-1]),  # wrong length
        ("r", lambda a: a.reshape(1, -1)),  # wrong rank
        ("b_hi", lambda a: a.astype(np.uint8)),
        ("y", lambda a: a.astype(np.float32)),
    ],
)
def test_malformed_witness_arrays_are_refused(case, part, make):
    rewrite_npz(case.run_dir / "witness.npz", case.witness_key(part), make)
    result = case.prove()
    assert result.returncode == 1 and not case.proof.exists()
    assert "panicked" not in result.stderr


def test_witness_archive_with_an_extra_or_missing_array_is_refused(case):
    path = case.run_dir / "witness.npz"
    good = load_npz(path)

    np.savez(path, **good, extra=np.zeros(1, dtype=np.int8))
    assert case.prove().returncode == 1 and not case.proof.exists()

    without_d = {key: array for key, array in good.items() if key != "fc0.d"}
    np.savez(path, **without_d)
    assert case.prove().returncode == 1 and not case.proof.exists()

    np.savez_compressed(path, **good)
    refused = case.prove()
    assert refused.returncode == 1 and "panicked" not in refused.stderr

    np.savez(path, **good)
    assert case.prove().returncode == 0


# --------------------------------------------------------------------------
# The public input and output
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, index", [("x", 0), ("x", 6), ("y", 0), ("y", 8)])
def test_one_altered_public_element_is_rejected(case, name, index):
    """The exit test: one altered element of the public input or output,
    presented with a proof made for the true statement."""
    assert case.prove().returncode == 0
    assert case.verify().returncode == ACCEPTED
    case.rewrite_io(name, bump(index))
    result = case.verify()
    assert result.returncode == NOT_ACCEPTED
    assert result.stdout.startswith("REJECTED")


@pytest.mark.parametrize("name, index", [("x", 0), ("x", 6), ("y", 0), ("y", 8)])
def test_proving_a_false_statement_is_not_accepted(case, name, index):
    """The same alteration made before proving: the prover builds its proof
    for the false statement, from an honest trace. The proof is produced, and
    rejected."""
    case.rewrite_io(name, bump(index))
    assert case.outcome() == "rejected by verifier"


def test_claiming_the_output_of_a_different_input_is_not_accepted(case):
    """The trace is an honest run on another input. The statement pairs the
    real input with that run's output."""
    other_x = case.x.copy()
    other_x[2] += 1 if other_x[2] < 100 else -1
    other = bridge.dense_witness_ref(case.layer, other_x)
    assert not np.array_equal(other.y, case.witness.y), "the claim under test must be false"
    shutil.rmtree(case.run_dir)
    bridge.write_run(case.run_dir, other)
    case.rewrite_io("x", lambda a: a.__setitem__(slice(None), case.x))
    assert case.outcome() == "rejected by verifier"


def test_malformed_public_values_are_rejected(case):
    assert case.prove().returncode == 0
    good = load_npz(case.io)

    def with_io(arrays, save=np.savez):
        path = case.run_dir / "other-io.npz"
        save(path, **arrays)
        return case.verify(io=path)

    assert with_io(good).returncode == ACCEPTED
    candidates = {
        "input int16": {**good, "x": good["x"].astype(np.int16)},
        "output int32": {**good, "y": good["y"].astype(np.int32)},
        "output uint8": {**good, "y": good["y"].astype(np.uint8)},
        "input too short": {**good, "x": good["x"][:-1]},
        "output too long": {**good, "y": np.append(good["y"], np.int8(0))},
        "output 2-D": {**good, "y": good["y"].reshape(1, -1)},
        "missing output": {"x": good["x"]},
        "extra array": {**good, "z": good["y"]},
        "names swapped": {"x": good["y"], "y": good["x"]},
    }
    for name, arrays in candidates.items():
        result = with_io(arrays)
        assert result.returncode == NOT_ACCEPTED, name
        assert result.stdout.startswith("REJECTED"), name

    compressed = with_io(good, save=np.savez_compressed)
    assert compressed.returncode == NOT_ACCEPTED

    not_an_archive = case.run_dir / "garbage.npz"
    not_an_archive.write_bytes(b"not an archive")
    assert case.verify(io=not_an_archive).returncode == NOT_ACCEPTED
    assert case.verify(io=case.run_dir / "missing.npz").returncode == NOT_ACCEPTED


def test_verify_reads_only_the_commitment_the_public_values_and_the_proof(case, tmp_path):
    """Verification must not need the weights or the witness: it succeeds from
    a directory that holds neither."""
    assert case.prove().returncode == 0
    bare = tmp_path / "verifier"
    bare.mkdir()
    for path in (case.commitment, case.io, case.proof):
        shutil.copy(path, bare / path.name)
    shutil.rmtree(case.model_dir)
    shutil.rmtree(case.run_dir)
    result = case.prover.verify(bare / "commitment.json", bare / "io.npz", bare / "proof.bin")
    assert result.returncode == ACCEPTED, result.stdout + result.stderr


# --------------------------------------------------------------------------
# The verify command's verdicts
# --------------------------------------------------------------------------


def test_usage_errors_are_not_verdicts(case):
    assert case.prove().returncode == 0
    for args in (
        ["verify", str(case.commitment), str(case.proof)],  # the milestone 2 form
        ["verify", str(case.commitment), str(case.io), str(case.proof), "--unsound-partial-statement"],
        ["verify", str(case.commitment), str(case.io), str(case.proof), "extra"],
    ):
        result = case.prover._run(*args)
        assert result.returncode == USAGE_ERROR, args
        assert "ACCEPTED" not in result.stdout and "REJECTED" not in result.stdout


def test_unreadable_proofs_are_rejected_not_crashed_on(case):
    assert case.prove().returncode == 0
    good = case.proof.read_bytes()
    assert good[:4] == b"STGP" and good[4] == 3
    assert case.verify().returncode == ACCEPTED

    candidates = {
        "empty": b"",
        "marker only": b"STGP",
        "not a proof": b"\x00\x01\x02 this is not a proof",
        "json": b'{"claimed_sums": [], "stark_proof": 5}',
        "wrong marker": b"XXXX" + good[4:],
        "future version": good[:4] + b"\x04" + good[5:],
        "previous version": good[:4] + b"\x02" + good[5:],
        "first version": good[:4] + b"\x01" + good[5:],
        "truncated": good[: len(good) // 2],
        "one byte short": good[:-1],
        "trailing byte": good + b"\x00",
        "doubled": good + good,
    }
    for name, content in candidates.items():
        bad = case.run_dir / "bad.bin"
        bad.write_bytes(content)
        result = case.verify(proof=bad)
        assert result.returncode == NOT_ACCEPTED, name
        assert result.stdout.startswith("REJECTED"), name

    missing = case.verify(proof=case.run_dir / "no-such-file.bin")
    assert missing.returncode == NOT_ACCEPTED


def test_no_corrupted_proof_is_accepted_or_crashes_the_verifier(case):
    """Corrupts a real proof many ways. The exit status must always be 1:
    never 0, and never a crash, which would show up as another status.

    Random corruption does not reliably reach the code in the proof library
    that panics. That case is built deliberately in the Rust crate's
    `tests/cli_verdicts.rs`, which runs this same binary."""
    assert case.prove().returncode == 0
    good = bytearray(case.proof.read_bytes())
    rng = np.random.default_rng(99)
    bad = case.run_dir / "corrupt.bin"

    positions = sorted(set(rng.integers(5, len(good), size=150).tolist()) | {5, 6, len(good) - 1})
    for position in positions:
        for flip in (0x01, 0x80, 0xFF):
            corrupted = bytearray(good)
            corrupted[position] ^= flip
            bad.write_bytes(corrupted)
            result = case.verify(proof=bad)
            assert result.returncode == NOT_ACCEPTED, (position, flip, result.stderr[-300:])
            assert result.stdout.startswith("REJECTED"), (position, flip)
    # Deleting or inserting a byte shifts everything after it.
    for position in positions[::10]:
        for corrupted in (good[:position] + good[position + 1 :], good[:position] + b"\x07" + good[position:]):
            bad.write_bytes(corrupted)
            result = case.verify(proof=bad)
            assert result.returncode == NOT_ACCEPTED, position


def test_altered_commitments_are_rejected(case):
    assert case.prove().returncode == 0
    good = json.loads(case.commitment.read_text())

    def with_commitment(edit):
        commitment = json.loads(json.dumps(good))
        edit(commitment)
        path = case.run_dir / "commitment.json"
        path.write_text(json.dumps(commitment))
        return case.verify(commitment=path)

    def flip_root(c):
        root = c["preprocessed_root"]
        c["preprocessed_root"] = ("0" if root[0] != "0" else "1") + root[1:]

    edits = {
        "root": flip_root,
        "parameters": lambda c: c.__setitem__("parameters", "production"),
        "config": lambda c: c["config"].__setitem__("pow_bits", 0),
        "statement": lambda c: c.__setitem__("statement", "partial-m2"),
        "arithmetizer": lambda c: c.__setitem__("arithmetizer", "stark-tinygrad-air/m2"),
        "input height": lambda c: c["tables"][0].__setitem__("log_size", 5),
        "mac height": lambda c: c["tables"][1].__setitem__("log_size", 7),
        "rescale height": lambda c: c["tables"][2].__setitem__("log_size", 5),
        "rescale shift": lambda c: c["tables"][2].__setitem__("shift", 8),
        "rescale quotient width": lambda c: c["tables"][2].__setitem__(
            "q_bits", c["tables"][2]["q_bits"] + 1
        ),
        "table order": lambda c: c["tables"].reverse(),
        "table dropped": lambda c: c["tables"].pop(),
        "public input name": lambda c: c["public_input"].__setitem__("name", "y"),
        "public input length": lambda c: c["public_input"].__setitem__("len", 8),
        "public output length": lambda c: c["public_output"].__setitem__("len", 8),
        "unknown field": lambda c: c.__setitem__("extra", 1),
        "unknown table field": lambda c: c["tables"][4].__setitem__("extra", 1),
    }
    for name, edit in edits.items():
        result = with_commitment(edit)
        assert result.returncode == NOT_ACCEPTED, name
        assert result.stdout.startswith("REJECTED"), name
    # The informational block is not part of what is verified.
    assert with_commitment(lambda c: c["info"][0].__setitem__("q_bits", 1)).returncode == ACCEPTED
    assert with_commitment(lambda c: None).returncode == ACCEPTED


# --------------------------------------------------------------------------
# Setup refuses descriptions outside the spec
# --------------------------------------------------------------------------


def test_setup_refuses_a_layer_that_violates_the_accumulator_bound(prover, tmp_path):
    """Python refuses to construct such a layer, so the files are written by
    hand. Rust must refuse it too: the bound is what makes a proof mean
    anything, and anyone must be able to rely on setup enforcing it."""
    n_in = 40000
    model_dir = tmp_path / "model"
    ok = DenseLayer(
        LinearParams(np.ones((1, n_in), dtype=np.int8), np.zeros(1, dtype=np.int32), 4),
        Q.relu_table(),
    )
    bridge.write_model(model_dir, ok)
    assert prover.setup(model_dir).returncode == 0

    rewrite_npz(
        model_dir / "weights.npz", "fc0.weight", lambda a: np.full((1, n_in), 127, dtype=np.int8)
    )
    result = prover.setup(model_dir)
    assert result.returncode == 1
    assert "cannot be proved" in result.stderr


def test_setup_refuses_malformed_descriptions(prover, tmp_path):
    def attempt(name, edit):
        c_dir = tmp_path / name
        bridge.write_model(c_dir, random_layer(np.random.default_rng(5), 6, 3, 3))
        edit(c_dir)
        result = prover.setup(c_dir)
        assert result.returncode == 1, name
        assert "panicked" not in result.stderr, name
        assert not (c_dir / "commitment.json").exists(), name

    def resave(archive, key, make):
        def edit(model_dir):
            rewrite_npz(model_dir / archive, key, make)

        return edit

    def compress(model_dir):
        np.savez_compressed(model_dir / "weights.npz", **load_npz(model_dir / "weights.npz"))

    def add_array(archive):
        def edit(model_dir):
            arrays = load_npz(model_dir / archive)
            np.savez(model_dir / archive, **arrays, extra=np.zeros(1, dtype=np.int8))

        return edit

    def drop_array(model_dir):
        arrays = load_npz(model_dir / "weights.npz")
        del arrays["fc0.bias"]
        np.savez(model_dir / "weights.npz", **arrays)

    def bare_npy(model_dir):
        """A lone .npy array where an archive is expected."""
        with open(model_dir / "weights.npz", "wb") as f:
            np.save(f, np.zeros(3, dtype=np.int8))

    def edit_json(change):
        def edit(model_dir):
            path = model_dir / "model.json"
            description = json.loads(path.read_text())
            change(description)
            path.write_text(json.dumps(description))

        return edit

    def reads_twice(a):
        a[1] = a[0]
        return a

    def bad_reset(a):
        a[1] = 1
        return a

    op = lambda j: j["operations"][0]  # noqa: E731

    attempt("weight int16", resave("weights.npz", "fc0.weight", lambda a: a.astype(np.int16)))
    attempt("bias int64", resave("weights.npz", "fc0.bias", lambda a: a.astype(np.int64)))
    attempt("bias length", resave("weights.npz", "fc0.bias", lambda a: a[:-1]))
    attempt("index dtype", resave("wiring.npz", "fc0.input_index", lambda a: a.astype(np.int32)))
    attempt("reads twice", resave("wiring.npz", "fc0.input_index", reads_twice))
    attempt("extra reset", resave("wiring.npz", "fc0.reset", bad_reset))
    attempt("reset value", resave("wiring.npz", "fc0.reset", lambda a: a * 2))
    attempt("index range", resave("wiring.npz", "fc0.weight_index", lambda a: a + 1))
    attempt("negative index", resave("wiring.npz", "fc0.weight_index", lambda a: a - 1))
    attempt("missing archive", lambda d: (d / "weights.npz").unlink())
    attempt("compressed archive", compress)
    attempt("extra wiring array", add_array("wiring.npz"))
    attempt("extra weights array", add_array("weights.npz"))
    attempt("missing array", drop_array)
    attempt("bare npy", bare_npy)
    attempt("not a zip", lambda d: (d / "wiring.npz").write_bytes(b"not an archive"))
    attempt("shift zero", edit_json(lambda j: op(j).__setitem__("shift", 0)))
    attempt("op type", edit_json(lambda j: op(j).__setitem__("type", "conv")))
    attempt("op name", edit_json(lambda j: op(j).__setitem__("name", "../evil")))
    attempt("tensor name", edit_json(lambda j: op(j).__setitem__("input", "a/b")))
    attempt("two ops", edit_json(lambda j: j["operations"].append(op(j))))
    attempt("no table", edit_json(lambda j: op(j).pop("table")))
    attempt("short table", edit_json(lambda j: op(j)["table"].pop()))
    attempt("table entry not int8", edit_json(lambda j: op(j)["table"].__setitem__(3, 128)))
    attempt("table entry not integer", edit_json(lambda j: op(j)["table"].__setitem__(3, 1.5)))
    attempt("unknown field", edit_json(lambda j: j.__setitem__("extra", 1)))
    attempt("schema", edit_json(lambda j: j.__setitem__("schema_version", 2)))
    attempt("field", edit_json(lambda j: j.__setitem__("field", "goldilocks")))
    attempt("tensor shape", edit_json(lambda j: j["tensors"][0].__setitem__("shape", [5])))
    attempt("not json", lambda d: (d / "model.json").write_text("{"))


def test_setup_refuses_unknown_parameters(prover, tmp_path):
    model_dir = tmp_path / "model"
    bridge.write_model(model_dir, random_layer(np.random.default_rng(6), 4, 2, 2))
    result = prover.setup(model_dir, parameters="production")
    assert result.returncode == 1 and "unknown proof parameters" in result.stderr
    assert not (model_dir / "commitment.json").exists()


def test_prove_needs_a_commitment(prover, tmp_path):
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    layer = random_layer(np.random.default_rng(8), 4, 2, 2)
    bridge.write_model(model_dir, layer)
    bridge.write_run(run_dir, bridge.dense_witness_ref(layer, np.zeros(4, dtype=np.int8)))
    result = prover.prove(model_dir, run_dir)
    assert result.returncode == 1 and "run setup first" in result.stderr
