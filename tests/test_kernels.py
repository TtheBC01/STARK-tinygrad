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

import hashlib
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
    assert manifest["format"] == kernels.FORMAT == "tinystark-kernels/2"
    assert (manifest["device"], manifest["language"]) == ("CPU", "C")
    assert manifest["tinygrad"] == kernels.tinygrad_version() == "0.14.0"
    source = (PACK / manifest["source"]["file"]).read_bytes()
    assert manifest["source"]["blake2s"] == hashlib.blake2s(source).hexdigest()
    every = manifest["kernels"]
    assert len({k["function"] for k in every}) == len(every)
    text = source.decode()
    # Plain C: none of clang's vector types, which gcc does not take.
    assert "ext_vector_type" not in text and "typedef" not in text

    # The compression, first, for each number of rows the prover hashes in.
    hashing = [k for k in every if k["operation"] == "blake2s_compress"]
    assert hashing == every[: len(hashing)]
    assert [k["log_size"] for k in hashing] == list(kernels.BLAKE2S_LOG_ROWS) == [0, 3, 10]
    for kernel in hashing:
        rows = 1 << kernel["log_size"]
        assert "layer" not in kernel
        assert (kernel["launches"], kernel["takes_part"]) == (1, False)
        # The states out, then every input once, in tinygrad's order.
        assert kernel["arguments"][0] == {"role": "output", "dtype": "uint32", "size": 8 * rows}
        takes = {a["role"]: (a["dtype"], a["size"]) for a in kernel["arguments"][1:]}
        assert len(takes) == len(kernel["arguments"]) - 1 == 18
        assert takes == {
            "state": ("uint32", 8 * rows),
            **{f"message_{word}": ("uint32", rows) for word in range(16)},
            "parameters": ("uint32", 2),
        }
        declaration = text[text.index(f"void {kernel['function']}(") :].split(")")[0]
        assert declaration.count("unsigned int* restrict") == 19 and declaration.count(",") == 18
        # One loop over the rows, and a row's eight words written out in it:
        # no word chosen by a comparison.
        body = text[text.index(f"void {kernel['function']}(") :].split("\n}\n")[0]
        assert body.count("for (") == (1 if rows > 1 else 0)
        assert "?" not in body and body.count("*(data0_") == 8

    # Then every layer of every size, once, each a function of its own.
    listed = every[len(hashing) :]
    assert [(k["log_size"], k["layer"]) for k in listed] == [(s, i) for s in SIZES for i in range(s)]
    assert len(listed) == sum(SIZES)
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


def test_the_same_request_gives_the_same_pack_and_another_gives_another():
    first = kernels.render_pack([3, 4])
    assert kernels.render_pack([4, 3, 3]) == first
    other = kernels.render_pack([3, 5])
    assert other[0] != first[0]
    assert json.loads(other[1])["source"]["blake2s"] != json.loads(first[1])["source"]["blake2s"]


def test_the_command_writes_a_pack(tmp_path, capsys):
    assert main(["kernels", str(tmp_path / "pack"), "--log-sizes", "3-4,6", "--threads", "2"]) == 0
    said = capsys.readouterr().out
    assert "wrote 3 kernels for hashing, 13 for the FFT at 2^3 to 2^6" in said
    manifest = json.loads((tmp_path / "pack" / "kernels.json").read_text())
    layers = [k for k in manifest["kernels"] if k["operation"] == "evaluate_layer"]
    assert sorted({k["log_size"] for k in layers}) == [3, 4, 6]
    assert (tmp_path / "pack" / "kernels.c").read_text() == kernels.render_pack([3, 4, 6], 2)[0]
    # With no sizes, the hashing alone: what a proof uses today.
    assert main(["kernels", str(tmp_path / "hashing")]) == 0
    assert capsys.readouterr().out.startswith("wrote 3 kernels for hashing into")
    manifest = json.loads((tmp_path / "hashing" / "kernels.json").read_text())
    assert {k["operation"] for k in manifest["kernels"]} == {"blake2s_compress"}
    assert (tmp_path / "hashing" / "kernels.c").read_text() == kernels.render_pack()[0]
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


def blake2s_by_the_program(message: bytes, rows: int = 3) -> list[bytes]:
    """The BLAKE2s hash of ``message``, of whole words, from the compression
    as a tinygrad program: every row hashes the same message, a block to a
    compression, as the prover has its kernels do."""
    words = np.frombuffer(message, dtype="<u4")
    blocks = [words[at : at + 16] for at in range(0, max(len(words), 1), 16)]
    state = np.tile(np.array(kernels.BLAKE2S_IV, dtype=np.uint32), (rows, 1))
    state[:, 0] ^= 0x01010020  # no key, 32 bytes out
    state = Tensor(state.reshape(-1))
    for index, block in enumerate(blocks):
        last = index + 1 == len(blocks)
        block = np.concatenate([block, np.zeros(16 - len(block), dtype=np.uint32)])
        counter = len(message) if last else 64 * (index + 1)
        state = kernels.blake2s_compress_rows(
            state,
            [Tensor(np.full(rows, word, dtype=np.uint32)) for word in block],
            Tensor(np.array([counter, 0xFFFFFFFF if last else 0], dtype=np.uint32)),
        ).realize()
    out = state.numpy()
    assert out.dtype == np.uint32
    return [out.reshape(rows, 8)[row].astype("<u4").tobytes() for row in range(rows)]


def test_the_compression_as_a_tinygrad_program_is_blake2s():
    """On the device the tests run on, against Python's own BLAKE2s: a block
    that is the last and full, one that is not full, two blocks, and words
    that are all ones, where every addition wraps."""
    rng = np.random.default_rng(7)
    messages = [
        b"",
        bytes(4),
        rng.bytes(60),
        rng.bytes(64),
        b"\xff" * 64,
        rng.bytes(68),
        b"\xff" * 128,
    ]
    for message in messages:
        want = hashlib.blake2s(message).digest()
        assert blake2s_by_the_program(message) == [want] * 3, len(message)


def test_a_constant_state_is_summed_as_words():
    """The compression takes a constant as a Python integer, and sums the
    constants it meets before tinygrad sees them: wrapped to 32 bits, as
    the words they are. A hash's first block starts from constants."""
    rng = np.random.default_rng(9)
    start = [kernels.BLAKE2S_IV[0] ^ 0x01010020, *kernels.BLAKE2S_IV[1:]]
    # Two of the constants that the first round adds are more than a word
    # together.
    assert start[1] + start[5] > 0xFFFFFFFF
    for message in (rng.bytes(64), b"\xff" * 64, bytes(64)):
        words = np.frombuffer(message, dtype="<u4")
        out = kernels.blake2s_compress(
            start, [Tensor(np.array([word], dtype=np.uint32)) for word in words], 64, 0xFFFFFFFF
        )
        got = Tensor.stack(*out).numpy().astype("<u4").tobytes()
        assert got == hashlib.blake2s(message).digest()
    # And with nothing but constants there is nothing for tinygrad to do.
    words = list(np.frombuffer(bytes(range(64)), dtype="<u4").tolist())
    out = kernels.blake2s_compress(start, words, 64, 0xFFFFFFFF)
    assert all(isinstance(word, int) and 0 <= word <= 0xFFFFFFFF for word in out)
    got = b"".join(word.to_bytes(4, "little") for word in out)
    assert got == hashlib.blake2s(bytes(range(64))).digest()


def test_rows_are_hashed_each_on_its_own():
    """Every row with its own state and its own words, and no row's hash in
    another's place."""
    rng = np.random.default_rng(8)
    rows = 5
    state = rng.integers(0, 2**32, size=(rows, 8), dtype=np.uint32)
    message = rng.integers(0, 2**32, size=(16, rows), dtype=np.uint32)
    parameters = np.array([64, 0], dtype=np.uint32)
    together = kernels.blake2s_compress_rows(
        Tensor(state.reshape(-1)), [Tensor(word) for word in message], Tensor(parameters)
    ).numpy()
    for row in range(rows):
        alone = kernels.blake2s_compress_rows(
            Tensor(state[row]), [Tensor(word[row : row + 1]) for word in message], Tensor(parameters)
        ).numpy()
        assert together.reshape(rows, 8)[row].tolist() == alone.tolist(), row
    assert len({tuple(r) for r in together.reshape(rows, 8).tolist()}) == rows
    with pytest.raises(ValueError):
        kernels.render_blake2s_compress(-1)
    with pytest.raises(ValueError):
        kernels.render_blake2s_compress(28)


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
