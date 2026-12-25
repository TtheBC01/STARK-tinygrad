"""The kernels of the prover's tinygrad backend, as tinygrad writes them.

`tinystark.kernels` has tinygrad write each kernel as C for the CPU, into a
kernel pack that the Rust prover compiles and runs with no Python. That the
kernels compute what the proof library computes is tested where they run, in
the prover (`prover/tests/kernels.rs`), against a small pack kept in the
repository. Here: that the pack in the repository is what the exporter writes
today, and that the programs are right as tinygrad programs, on whatever
device the tests run on.

When the exporter or the pinned tinygrad changes what is written, the pack is
written again, and the prover's tests say whether it is still right:

    python -m tinystark kernels prover/tests/data/kernels --log-sizes 3,5,10,18 --threads 4
"""

import json
import os

import numpy as np
import pytest
from tinygrad import Tensor

from tinystark import kernels
from tinystark.__main__ import main

from conftest import PROVER_DIR, run_cargo

PACK = PROVER_DIR / "tests" / "data" / "kernels"
# What prover/tests/kernels.rs expects of it.
SIZES, THREADS = [3, 5, 10, 18], 4
P = kernels.P


def test_the_pack_in_the_repository_is_what_the_exporter_writes():
    source, manifest = kernels.render_pack(SIZES, THREADS)
    assert (PACK / "kernels.c").read_text() == source, "write the pack again: see this file's top"
    assert (PACK / "kernels.json").read_text() == manifest


def test_a_manifest_says_what_the_prover_needs():
    manifest = json.loads((PACK / "kernels.json").read_text())
    assert manifest["format"] == kernels.FORMAT == "tinystark-kernels/1"
    assert (manifest["device"], manifest["language"]) == ("CPU", "C")
    assert manifest["tinygrad"] == kernels.tinygrad_version() == "0.14.0"
    source = (PACK / manifest["source"]["file"]).read_bytes()
    import hashlib

    assert manifest["source"]["blake2s"] == hashlib.blake2s(source).hexdigest()
    listed = manifest["kernels"]
    # Every layer of every size, once, each a function of its own in the source.
    assert [(k["log_size"], k["layer"]) for k in listed] == [(s, i) for s in SIZES for i in range(s)]
    assert len({k["function"] for k in listed}) == len(listed) == sum(SIZES)
    text = source.decode()
    for kernel in listed:
        n, layer = 1 << kernel["log_size"], kernel["layer"]
        assert kernel["operation"] == "evaluate_layer"
        assert kernel["arguments"] == [
            {"role": "output", "dtype": "int32", "size": n},
            {"role": "values", "dtype": "int32", "size": n},
            {"role": "twiddles", "dtype": "int32", "size": n >> (layer + 1)},
        ]
        assert text.count(f"void {kernel['function']}(") == 1
        # A kernel cut into parts takes the part as a last argument, and only then.
        assert kernel["takes_part"] == (kernel["launches"] > 1)
        declaration = text[text.index(f"void {kernel['function']}(") :].split(")")[0]
        assert declaration.count(",") == 2 + kernel["takes_part"]
    # The pack has kernels of both kinds, so the prover's tests run both.
    assert {k["launches"] for k in listed if k["log_size"] == 18} == {2}
    assert {k["launches"] for k in listed if k["log_size"] < 18} == {1}
    # Plain C: none of clang's vector types, which gcc does not take.
    assert "ext_vector_type" not in text and "typedef" not in text


def test_the_same_request_gives_the_same_pack_and_another_gives_another():
    first = kernels.render_pack([3, 4])
    assert kernels.render_pack([4, 3, 3]) == first
    other = kernels.render_pack([3, 5])
    assert other[0] != first[0]
    assert json.loads(other[1])["source"]["blake2s"] != json.loads(first[1])["source"]["blake2s"]


def test_the_command_writes_a_pack(tmp_path, capsys):
    assert main(["kernels", str(tmp_path / "pack"), "--log-sizes", "3-4,6", "--threads", "2"]) == 0
    assert "wrote 13 kernels for sizes 2^3 to 2^6" in capsys.readouterr().out
    manifest = json.loads((tmp_path / "pack" / "kernels.json").read_text())
    assert sorted({k["log_size"] for k in manifest["kernels"]}) == [3, 4, 6]
    assert (tmp_path / "pack" / "kernels.c").read_text() == kernels.render_pack([3, 4, 6], 2)[0]
    # Sizes that there is no kernel for write nothing.
    for sizes in ("2", "3-31", "9-4", "x"):
        assert main(["kernels", str(tmp_path / "none"), "--log-sizes", sizes]) == 2
        assert "no pack written" in capsys.readouterr().err
    assert not (tmp_path / "none").exists()


def test_sizes_are_read_as_written():
    assert kernels.parse_log_sizes("5-8,12") == [5, 6, 7, 8, 12]
    assert kernels.parse_log_sizes("12,5,5") == [5, 12]
    for bad in ("2", "31", "8-5", "", "a-b"):
        with pytest.raises(ValueError):
            kernels.parse_log_sizes(bad)
    with pytest.raises(ValueError):
        kernels.render_evaluate_layer(5, 5)
    with pytest.raises(ValueError):
        kernels.render_evaluate_layer(2, 0)


def reference_layer(values, twiddles, layer):
    """A layer in Python's own integers: for each block, (v0 + v1 t, v0 - v1 t)."""
    out, half = list(values), 1 << layer
    for block, t in enumerate(twiddles):
        for index in range(half):
            low = (block << (layer + 1)) + index
            v0, v1 = int(values[low]), int(values[low + half])
            out[low], out[low + half] = (v0 + v1 * int(t)) % P, (v0 - v1 * int(t)) % P
    return out


@pytest.mark.parametrize("log_size", [3, 6])
def test_a_layer_as_a_tinygrad_program_is_the_butterfly(log_size):
    """On the device the tests run on, which need not be the CPU: the
    program is tinygrad's, and the C is one rendering of it."""
    rng = np.random.default_rng(log_size)
    n = 1 << log_size
    edges = np.array([0, 1, P - 1, P - 2], dtype=np.int32)
    for layer in range(log_size):
        blocks = n >> (layer + 1)
        for values, twiddles in (
            (rng.integers(0, P, n), rng.integers(0, P, blocks)),
            (np.full(n, P - 1), np.full(blocks, P - 1)),
            (rng.choice(edges, n), rng.choice(edges, blocks)),
        ):
            values, twiddles = values.astype(np.int32), twiddles.astype(np.int32)
            got = kernels.evaluate_layer(Tensor(values), Tensor(twiddles), log_size, layer).numpy()
            assert got.dtype == np.int32
            assert got.tolist() == reference_layer(values, twiddles, layer), (log_size, layer)


@pytest.mark.slow
def test_evaluate_is_the_proof_librarys_from_2_5_to_2_22(tmp_path, monkeypatch):
    """Step 2 of docs/TINYGRAD_BACKEND.md: the FFT runs from Rust with no
    Python, identical to the proof library's at every size. The pack is
    written here and the prover's own test is run on it, with its timings."""
    pack = kernels.write_pack(tmp_path / "pack", list(range(5, 23)))
    monkeypatch.setenv("TINYSTARK_KERNEL_PACK", str(pack))
    result = run_cargo(
        "test", "--release", "--features", "tinygrad-backend", "--test", "kernels",
        "--", "--ignored", "--nocapture",
    )  # fmt: skip
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "test result: ok. 1 passed" in result.stdout
    sizes = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"log_size"')]
    assert [row["log_size"] for row in sizes] == list(range(5, 23))
    assert all(row["identical"] for row in sizes)
    if os.environ.get("TINYSTARK_KERNEL_TIMES"):
        print("\n".join(json.dumps(row) for row in sizes))
