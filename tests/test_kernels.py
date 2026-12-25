"""The kernels of the prover's tinygrad backend, as tinygrad writes them.

`tinystark.kernels` has tinygrad write each kernel as C for the CPU, into a
kernel pack that the Rust prover compiles and runs with no Python. That the
kernels compute what the proof library computes is tested where they run, in
the prover (`prover/tests/kernels*.rs`), against the pack kept in the
repository. Here: that the pack in the repository is what the exporter writes
today, and that the programs are right as tinygrad programs, on whatever
device the tests run on.

When the exporter or the pinned tinygrad changes what is written, the pack is
written again, and the prover's tests say whether it is still right:

    python -m tinystark kernels prover/tests/data/kernels
"""

import hashlib
import json
import os
import re

import numpy as np
import pytest
from tinygrad import Tensor

from tinystark import kernels
from tinystark.__main__ import main

from conftest import PROVER_DIR, run_cargo

PACK = PROVER_DIR / "tests" / "data" / "kernels"
P = kernels.P
FFT_SIZES = list(kernels.FFT_LOG_SIZES)
SUM_SIZES = list(kernels.INNER_PRODUCT_LOG_ROWS)

# Every kernel of a pack, a few at a time: writing them all takes tinygrad
# some ten seconds, and a test here is to take a few.
GROUPS = {
    "hashing": [(kernels.render_blake2s_compress, (rows,)) for rows in kernels.BLAKE2S_LOG_ROWS],
    "inner product": [(kernels.render_inner_product, (rows,)) for rows in SUM_SIZES],
    "scale": [(kernels.render_scale, (size,)) for size in FFT_SIZES],
    **{
        f"{name} at 2^{low} to 2^{high}": [
            (render, (size, layer)) for size in range(low, high + 1) for layer in range(size)
        ]
        for name, render in (
            ("evaluate", kernels.render_evaluate_layer),
            ("interpolate", kernels.render_interpolate_layer),
        )
        for low, high in ((5, 8), (9, 11), (12, 13), (14, 14))
    },
}


def pack_in_the_repository():
    """The manifest, and each function's source by its name."""
    manifest = json.loads((PACK / "kernels.json").read_text())
    source = (PACK / manifest["source"]["file"]).read_text()
    comment, *functions = re.split(r"^(?=void )", source, flags=re.M)
    by_name = {re.match(r"void (\w+)\(", function).group(1): function for function in functions}
    assert len(by_name) == len(functions)
    return manifest, comment, functions, by_name


@pytest.mark.parametrize("group", GROUPS)
def test_the_pack_in_the_repository_is_what_the_exporter_writes(group):
    manifest, _, _, by_name = pack_in_the_repository()
    records = {record["function"]: record for record in manifest["kernels"]}
    for render, sizes in GROUPS[group]:
        kernel = render(*sizes)
        again = "write the pack again: see this file's top"
        assert by_name[kernel.function].rstrip("\n") == kernel.source.rstrip("\n"), again
        assert records[kernel.function] == kernel.as_json(), again


def test_the_pack_in_the_repository_has_every_kernel_once_and_in_order():
    """With the test above, the whole of the pack: its kernels are the
    exporter's, in the exporter's order, and it has nothing else."""
    manifest, comment, functions, by_name = pack_in_the_repository()
    every = manifest["kernels"]
    assert [record["function"] for record in every] == list(by_name)
    wanted = [(render, sizes) for group in GROUPS.values() for render, sizes in group]
    assert len(every) == len(wanted) == 212
    operations = [record["operation"] for record in every]
    assert operations == (
        ["blake2s_compress"] * 3
        + ["inner_product"] * len(SUM_SIZES)
        + ["evaluate_layer"] * sum(FFT_SIZES)
        + ["interpolate_layer"] * sum(FFT_SIZES)
        + ["scale"] * len(FFT_SIZES)
    )
    listed = [(r["operation"], r["log_size"], r.get("layer")) for r in every]
    assert listed == sorted(set(listed), key=listed.index), "a kernel twice"
    for operation in ("evaluate_layer", "interpolate_layer"):
        layers = [(size, layer) for name, size, layer in listed if name == operation]
        assert layers == [(size, layer) for size in FFT_SIZES for layer in range(size)]
    assert comment.startswith("/* Written by tinygrad for tinystark's prover")
    assert all(function.endswith("}\n") or function.endswith("}\n\n") for function in functions)
    assert all(
        record["function"]
        == f"tinystark_{record['operation']}_{record['log_size']}"
        + (f"_{record['layer']}" if "layer" in record else "")
        for record in every
    )


def test_a_manifest_says_what_the_prover_needs():
    manifest, _, _, by_name = pack_in_the_repository()
    assert manifest["format"] == kernels.FORMAT == "tinystark-kernels/3"
    assert (manifest["device"], manifest["language"]) == ("CPU", "C")
    assert manifest["tinygrad"] == kernels.tinygrad_version() == "0.14.0"
    source = (PACK / manifest["source"]["file"]).read_bytes()
    assert manifest["source"]["blake2s"] == hashlib.blake2s(source).hexdigest()
    text = source.decode()
    # Plain C: none of clang's vector types, which gcc does not take.
    assert "ext_vector_type" not in text and "typedef" not in text
    # A kernel is called once to do the whole of its work: none takes the
    # number of a part.
    assert "core_id" not in text

    def uint32(role, size):
        return {"role": role, "dtype": "uint32", "size": size}

    for kernel in manifest["kernels"]:
        assert set(kernel) <= {"operation", "log_size", "layer", "function", "arguments"}
        operation, size = kernel["operation"], 1 << kernel["log_size"]
        body = by_name[kernel["function"]]
        declaration = body.split(")")[0]
        takes = kernel["arguments"]
        # Every buffer is unsigned 32-bit, and none is another: the C says
        # so to the compiler.
        assert declaration.count("unsigned int* restrict") == len(takes)
        assert declaration.count(",") == len(takes) - 1
        if operation == "blake2s_compress":
            assert "layer" not in kernel
            # The states out, then every input once, in tinygrad's order.
            assert takes[0] == uint32("output", 8 * size)
            rest = {a["role"]: (a["dtype"], a["size"]) for a in takes[1:]}
            assert len(rest) == len(takes) - 1 == 18
            assert rest == {
                "state": ("uint32", 8 * size),
                **{f"message_{word}": ("uint32", size) for word in range(16)},
                "parameters": ("uint32", 2),
            }
            # One loop over the rows, and a row's eight words written out in
            # it: no word chosen by a comparison.
            assert body.count("for (") == (1 if size > 1 else 0)
            assert "?" not in body and body.count("*(data0_") == 8
        elif operation == "inner_product":
            assert "layer" not in kernel
            assert takes == [
                uint32("output", 4),
                uint32("values", size),
                uint32("weights", 4 * size),
                uint32("carry", 4),
            ]
        elif operation == "scale":
            assert "layer" not in kernel
            assert takes == [uint32("output", size), uint32("values", size), uint32("factor", 1)]
        else:
            assert operation in ("evaluate_layer", "interpolate_layer")
            layer = kernel["layer"]
            # Layer 0 is given layer 1's twiddles.
            twiddles = size >> (max(layer, 1) + 1)
            assert takes == [
                uint32("output", size),
                uint32("values", size),
                uint32("twiddles", twiddles),
            ]
            # The one product is of two unsigned 32-bit values in 64 bits,
            # which is what a compiler can do eight at a time.
            assert "((unsigned long)(" in body and "(long)" not in body
            if layer == 0:
                # One loop over groups of eight values, with the eight
                # written out in it.
                assert body.count("for (") == 1 and body.count("*(data0_") == 8


def test_a_kernel_is_written_the_same_each_time_and_is_for_one_size():
    first = kernels.render_scale.__wrapped__(5)
    assert kernels.render_scale.__wrapped__(5) == first
    other = kernels.render_scale.__wrapped__(6)
    assert other.source != first.source and other.function != first.function
    layer = kernels.render_interpolate_layer.__wrapped__(5, 2)
    assert kernels.render_interpolate_layer.__wrapped__(5, 2) == layer
    assert kernels.render_evaluate_layer.__wrapped__(5, 2).source != layer.source
    # Sizes the prover has no use for are not written.
    for render, sizes in (
        (kernels.render_evaluate_layer, (4, 0)),
        (kernels.render_evaluate_layer, (15, 0)),
        (kernels.render_evaluate_layer, (5, 5)),
        (kernels.render_interpolate_layer, (5, -1)),
        (kernels.render_scale, (4,)),
        (kernels.render_scale, (15,)),
        (kernels.render_inner_product, (3,)),
        (kernels.render_inner_product, (13,)),
        (kernels.render_blake2s_compress, (-1,)),
        (kernels.render_blake2s_compress, (28,)),
    ):
        with pytest.raises(ValueError):
            render(*sizes)


def test_the_command_writes_a_pack(tmp_path, capsys, monkeypatch):
    # With the exporter's pack stood in for: writing the real one is the
    # slow test below.
    stood_in = ("/* a source */\n", json.dumps({"kernels": [{}, {}, {}]}))
    monkeypatch.setattr(kernels, "render_pack", lambda: stood_in)
    assert main(["kernels", str(tmp_path / "new" / "pack")]) == 0
    assert capsys.readouterr().out == f"wrote 3 kernels into {tmp_path / 'new' / 'pack'}\n"
    assert (tmp_path / "new" / "pack" / "kernels.c").read_text() == stood_in[0]
    assert (tmp_path / "new" / "pack" / "kernels.json").read_text() == stood_in[1]
    # The sizes are the exporter's to choose now, and not the caller's.
    with pytest.raises(SystemExit):
        main(["kernels", str(tmp_path / "pack"), "--log-sizes", "5-22"])


@pytest.mark.slow
def test_the_command_writes_the_pack_in_the_repository(tmp_path, capsys):
    assert main(["kernels", str(tmp_path / "pack")]) == 0
    assert capsys.readouterr().out.startswith("wrote 212 kernels into")
    for file in ("kernels.c", "kernels.json"):
        assert (tmp_path / "pack" / file).read_bytes() == (PACK / file).read_bytes()


# ---------------------------------------------------------------------------
# The programs, on the device the tests run on
# ---------------------------------------------------------------------------
#
# Which need not be the CPU: a program is tinygrad's, and the C is one
# rendering of it. Values are in [0, P], where P stands for zero, and what
# comes out must be P exactly where the proof library's arithmetic gives P:
# the references below are that arithmetic in Python's own integers.


def held_sum(a, b):
    """The proof library's addition of values it holds in [0, P]."""
    total = a + b
    return total - P if total >= P else total


def held_difference(a, b):
    """Its subtraction: P only for P less zero."""
    return a - b if a >= b else a - b + P


def reference_butterfly(v0, v1, t):
    m = v1 * t % P
    return held_sum(v0, m), held_difference(v0, m)


def reference_ibutterfly(v0, v1, t):
    return held_sum(v0, v1), held_difference(v0, v1) * t % P


def reference_layer(values, doubled, layer, op):
    """A layer in Python's own integers, from the doubled twiddles the
    kernel is given: layer 1's, for layer 0."""
    out = [int(value) for value in values]
    plain = [int(twiddle) >> 1 for twiddle in doubled]
    if layer == 0:
        # Each pair (x, y) of layer 1's gives y, -y, -x, x.
        plain = [t for x, y in zip(plain[0::2], plain[1::2]) for t in (y, P - y, P - x, x)]
    half = 1 << layer
    for block, t in enumerate(plain):
        for index in range(half):
            low = (block << (layer + 1)) + index
            out[low], out[low + half] = op(int(values[low]), int(values[low + half]), t)
    return out


EDGES = np.array([0, 1, P - 1, P - 2, P], dtype=np.uint32)


@pytest.mark.parametrize("log_size", [3, 6])
@pytest.mark.parametrize("direction", ["evaluate", "interpolate"])
def test_a_layer_as_a_tinygrad_program_is_the_proof_librarys_butterfly(log_size, direction):
    program, op = {
        "evaluate": (kernels.evaluate_layer, reference_butterfly),
        "interpolate": (kernels.interpolate_layer, reference_ibutterfly),
    }[direction]
    rng = np.random.default_rng(log_size)
    n = 1 << log_size
    some_p = 0
    for layer in range(log_size):
        count = n >> (max(layer, 1) + 1)
        for values, twiddles in (
            (rng.integers(0, P, n), rng.integers(0, P, count)),
            (np.full(n, P - 1), np.full(count, P - 1)),
            (np.full(n, P), np.full(count, P)),
            (rng.choice(EDGES, n), rng.choice(EDGES, count)),
            (rng.choice(EDGES, n), rng.integers(0, P, count)),
        ):
            values = values.astype(np.uint32)
            # Doubled, as the proof library's SIMD backend keeps a twiddle.
            doubled = (twiddles.astype(np.uint64) * 2).astype(np.uint32)
            got = program(Tensor(values), Tensor(doubled), log_size, layer).numpy()
            assert got.dtype == np.uint32
            want = reference_layer(values, doubled, layer, op)
            assert got.tolist() == want, (log_size, layer)
            some_p += P in want
    # The cases reach the results that are zero held as P.
    assert some_p >= 3


def test_scale_as_a_tinygrad_program_is_a_product_below_p():
    rng = np.random.default_rng(11)
    values = np.concatenate([EDGES, rng.integers(0, P, 59)]).astype(np.uint32)
    for factor in (0, 1, 2, P - 1, P, int(rng.integers(0, P))):
        got = kernels.scale(Tensor(values), Tensor(np.array([factor], dtype=np.uint32))).numpy()
        assert got.dtype == np.uint32
        assert got.tolist() == [int(value) * factor % P for value in values], factor


def test_the_inner_product_as_a_tinygrad_program_is_the_sum_of_the_products():
    """Against Python's own integers: a row's value times each of its
    weight's four coordinates, summed over the rows with what is carried
    in, and the weights read as the proof library keeps them: for each 16
    rows, their first coordinates, then their second, third and fourth."""
    rng = np.random.default_rng(12)
    for rows in (16, 64, 4096):
        for values, weights, carry in (
            (rng.integers(0, P, rows), rng.integers(0, P, (rows, 4)), rng.integers(0, P, 4)),
            # As large as everything gets.
            (np.full(rows, P), np.full((rows, 4), P), np.full(4, P)),
            (np.full(rows, P - 1), np.full((rows, 4), P - 1), np.full(4, P - 1)),
            (rng.choice(EDGES, rows), rng.choice(EDGES, (rows, 4)), np.zeros(4)),
        ):
            kept = weights.reshape(rows // 16, 16, 4).transpose(0, 2, 1).reshape(-1)
            got = kernels.inner_product(
                Tensor(values.astype(np.uint32)),
                Tensor(kept.astype(np.uint32)),
                Tensor(carry.astype(np.uint32)),
            ).numpy()
            assert got.dtype == np.uint32
            want = [
                (int(carry[c]) + sum(int(v) * int(w[c]) for v, w in zip(values, weights))) % P
                for c in range(4)
            ]
            assert got.tolist() == want, rows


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


@pytest.mark.slow
def test_the_fft_and_the_sum_are_the_proof_librarys_and_are_timed():
    """Step 4 of docs/TINYGRAD_BACKEND.md: the prover's own timing tests of
    the kernels against the proof library's SIMD backend, which also hold
    each result to that backend's. With TINYSTARK_KERNEL_TIMES the rows are
    printed."""
    rows = []
    for test in ("kernels_fft", "kernels_sum"):
        result = run_cargo(
            "test", "--release", "--features", "tinygrad-backend", "--test", test,
            "--", "--ignored", "--nocapture",
        )  # fmt: skip
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
        assert "test result: ok. 1 passed" in result.stdout
        rows += [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert {row["operation"] for row in rows} == {"interpolate", "evaluate", "inner_product"}
    assert all(row["identical"] for row in rows)
    if os.environ.get("TINYSTARK_KERNEL_TIMES"):
        print("\n".join(json.dumps(row) for row in rows))
