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
SECURE_SIZES = list(kernels.SECURE_LOG_ROWS)
NUMERATOR_COLUMNS = list(kernels.NUMERATOR_COLUMNS)
# The structures of the constraints of the prover's own test models, and of
# a table of the prover's tests that uses every operation a structure can
# have, which the pack in the repository has kernels for: the prover's tests
# keep the file to what those constraints are.
STRUCTURES = kernels.read_structures(PACK / "constraints.json")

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
    "numerators": [
        (kernels.render_accumulate_numerators, (rows, columns))
        for rows in SECURE_SIZES
        for columns in NUMERATOR_COLUMNS
    ],
    "quotients": [(kernels.render_combine_quotients, (rows,)) for rows in SECURE_SIZES],
    "folds": [
        (render, (rows,))
        for render in (kernels.render_fold_line, kernels.render_fold_circle_into_line)
        for rows in SECURE_SIZES
    ],
    "lookup": [
        (kernels.render_lookup_fractions, (rows, entries))
        for rows in SECURE_SIZES
        for entries in kernels.LOOKUP_ENTRIES
    ]
    + [(kernels.render_sum_rows, (rows,)) for rows in SECURE_SIZES]
    + [(kernels.render_prefix_sum, (rows,)) for rows in kernels.PREFIX_SUM_LOG_ROWS],
    # A kernel for each structure, in the order of their names, a few at a
    # time.
    **{
        f"constraints {part + 1} of 4": [
            (kernels.render_constraint, (text,))
            for text in sorted(STRUCTURES, key=kernels.structure_name)[part::4]
        ]
        for part in range(4)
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
    assert len(every) == len(wanted) == 241 + len(STRUCTURES) == 324
    operations = [record["operation"] for record in every]
    assert operations == (
        ["blake2s_compress"] * 3
        + ["inner_product"] * len(SUM_SIZES)
        + ["evaluate_layer"] * sum(FFT_SIZES)
        + ["interpolate_layer"] * sum(FFT_SIZES)
        + ["scale"] * len(FFT_SIZES)
        + ["accumulate_numerators"] * (len(SECURE_SIZES) * len(NUMERATOR_COLUMNS))
        + ["combine_quotients"] * len(SECURE_SIZES)
        + ["fold_line"] * len(SECURE_SIZES)
        + ["fold_circle_into_line"] * len(SECURE_SIZES)
        + ["lookup_fractions"] * (len(SECURE_SIZES) * len(kernels.LOOKUP_ENTRIES))
        + ["sum_rows"] * len(SECURE_SIZES)
        + ["prefix_sum"] * len(kernels.PREFIX_SUM_LOG_ROWS)
        + ["constraint"] * len(STRUCTURES)
    )
    # A sum of numerators is also for a number of columns, which is how many
    # buffers it takes; a column of fractions for a number of entries, which
    # is how many signs it takes; and a constraint's kernel for a structure.
    def entries(record):
        return next(a["size"] for a in record["arguments"] if a["role"] == "signs")

    listed = [
        (
            r["operation"],
            r["log_size"],
            r.get("layer"),
            r.get("structure", entries(r) if r["operation"] == "lookup_fractions" else len(r["arguments"])),
        )
        for r in every
    ]
    assert listed == sorted(set(listed), key=listed.index), "a kernel twice"
    for operation in ("evaluate_layer", "interpolate_layer"):
        layers = [(size, layer) for name, size, layer, _ in listed if name == operation]
        assert layers == [(size, layer) for size in FFT_SIZES for layer in range(size)]
    assert comment.startswith("/* Written by tinygrad for tinystark's prover")
    assert all(function.endswith("}\n") or function.endswith("}\n\n") for function in functions)
    assert all(
        record["function"]
        == f"tinystark_{record['operation']}_{record['log_size']}"
        + (f"_{record['layer']}" if "layer" in record else "")
        + (
            f"_{len(record['arguments']) - 3}"
            if record["operation"] == "accumulate_numerators"
            else ""
        )
        + (f"_{entries(record)}" if record["operation"] == "lookup_fractions" else "")
        + (f"_{record['structure'][:16]}" if "structure" in record else "")
        for record in every
    )
    # The constraints' kernels are in the order of their structures' names,
    # each named by the hash of the text it was written from.
    named = [record["structure"] for record in every if record["operation"] == "constraint"]
    assert named == sorted(kernels.structure_name(text) for text in STRUCTURES)
    assert len(set(named)) == len(named) and all(len(name) == 64 for name in named)
    numerators = [(size, count - 3) for name, size, _, count in listed if name == "accumulate_numerators"]
    assert numerators == [(size, columns) for size in SECURE_SIZES for columns in NUMERATOR_COLUMNS]


def test_a_manifest_says_what_the_prover_needs():
    manifest, _, _, by_name = pack_in_the_repository()
    assert manifest["format"] == kernels.FORMAT == "tinystark-kernels/4"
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
        assert set(kernel) <= {"operation", "log_size", "layer", "structure", "function", "arguments"}
        assert ("structure" in kernel) == (kernel["operation"] == "constraint")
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
        elif operation == "constraint":
            assert "layer" not in kernel and size == 32
            structure = json.loads(
                next(t for t in STRUCTURES if kernels.structure_name(t) == kernel["structure"])
            )
            assert takes[0] == uint32("output", 4 * size)
            rest = {a["role"]: (a["dtype"], a["size"]) for a in takes[1:]}
            assert len(rest) == len(takes) - 1
            # The rows' values with the four coordinates of their
            # coefficients after them, and the constants the structure has.
            wanted = {
                "carry": ("uint32", 4 * size),
                "values": ("uint32", (structure["values"] + 4) * size),
            }
            if structure["secure"]:
                wanted["secure"] = ("uint32", 4 * structure["secure"])
            if structure["base"]:
                wanted["base"] = ("uint32", structure["base"])
            assert rest == wanted
            assert body.count("for (") == 1 and body.count("*(data0_") == 4
        elif operation in ("lookup_fractions", "sum_rows", "prefix_sum"):
            assert "layer" not in kernel
            rest = {a["role"]: (a["dtype"], a["size"]) for a in takes[1:]}
            assert len(rest) == len(takes) - 1
            if operation == "lookup_fractions":
                count = rest["signs"][1]
                assert count in kernels.LOOKUP_ENTRIES
                assert takes[0] == uint32("output", 4 * size)
                # Six values and a multiplicity for each entry, and the six
                # powers and z of the relation.
                assert rest == {
                    "previous": ("uint32", 4 * size),
                    "values": ("uint32", 7 * count * size),
                    "elements": ("uint32", 28),
                    "signs": ("uint32", count),
                }
            elif operation == "sum_rows":
                assert takes[0] == uint32("output", 4)
                assert rest == {"carry": ("uint32", 4), "values": ("uint32", 4 * size)}
            else:
                assert takes[0] == uint32("output", 4 * size)
                assert rest == {
                    "carry": ("uint32", 4),
                    "values": ("uint32", 4 * size),
                    "shift": ("uint32", 4),
                }
        elif operation in ("accumulate_numerators", "combine_quotients", "fold_line", "fold_circle_into_line"):
            assert "layer" not in kernel
            # Four coordinates out, one after another, then every input
            # once, in tinygrad's order.
            assert takes[0] == uint32("output", 4 * size)
            rest = {a["role"]: (a["dtype"], a["size"]) for a in takes[1:]}
            assert len(rest) == len(takes) - 1
            if operation == "accumulate_numerators":
                columns = len(takes) - 3
                assert columns in NUMERATOR_COLUMNS
                assert rest == {
                    "carry": ("uint32", 4 * size),
                    "coefficients": ("uint32", 4 * columns),
                    **{f"column_{k}": ("uint32", size) for k in range(columns)},
                }
            elif operation == "combine_quotients":
                assert rest == {
                    "carry": ("uint32", 4 * size),
                    **{f"numerator_{c}": ("uint32", size) for c in range(4)},
                    "x": ("uint32", size),
                    "y": ("uint32", size),
                    "constants": ("uint32", 10),
                }
            else:
                # A circle's fold makes each pair's twiddle from half as many.
                twiddles = size if operation == "fold_line" else size // 2
                assert rest == {
                    **{f"values_{c}": ("uint32", 2 * size) for c in range(4)},
                    "twiddles": ("uint32", twiddles),
                    "alpha": ("uint32", 4),
                }
            # A row's four coordinates are written in one pass over the
            # rows, each to its own quarter of the output.
            assert body.count("*(data0_") == 4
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
    asked = []
    monkeypatch.setattr(kernels, "render_pack", lambda structures=(): asked.append(structures) or stood_in)
    assert main(["kernels", str(tmp_path / "new" / "pack")]) == 0
    assert capsys.readouterr().out == f"wrote 3 kernels into {tmp_path / 'new' / 'pack'}\n"
    assert (tmp_path / "new" / "pack" / "kernels.c").read_text() == stood_in[0]
    assert (tmp_path / "new" / "pack" / "kernels.json").read_text() == stood_in[1]
    # The sizes are the exporter's to choose now, and not the caller's.
    with pytest.raises(SystemExit):
        main(["kernels", str(tmp_path / "pack"), "--log-sizes", "5-22"])
    # A model's constraints are named by a file the prover wrote, and the
    # pack is then for them.
    assert main(["kernels", str(tmp_path / "pack"), "--constraints", str(PACK / "constraints.json")]) == 0
    assert asked == [(), STRUCTURES]
    # Anything else is not taken for one.
    (tmp_path / "other.json").write_text(json.dumps({"format": "another", "structures": []}))
    with pytest.raises(ValueError, match="not constraints' structures"):
        kernels.read_structures(tmp_path / "other.json")
    (tmp_path / "other.json").write_text(
        json.dumps({"format": kernels.STRUCTURES_FORMAT, "structures": [{"values": 1}]})
    )
    with pytest.raises(ValueError, match="a structure is its text"):
        kernels.read_structures(tmp_path / "other.json")


@pytest.mark.slow
def test_the_command_writes_the_pack_in_the_repository(tmp_path, capsys):
    assert main(["kernels", str(tmp_path / "pack"), "--constraints", str(PACK / "constraints.json")]) == 0
    assert capsys.readouterr().out.startswith("wrote 324 kernels into")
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


# ---- the extension field's programs, against Python's own integers ----------


class Secure:
    """A value of the extension field, in Python's integers: ``(a + bi) +
    (c + di)u`` with ``i`` squared -1 and ``u`` squared ``2 + i``."""

    def __init__(self, a, b=0, c=0, d=0):
        self.c = tuple(int(x) % P for x in (a, b, c, d))

    def __add__(self, other):
        return Secure(*[x + y for x, y in zip(self.c, other.c)])

    def __sub__(self, other):
        return Secure(*[x - y for x, y in zip(self.c, other.c)])

    def __mul__(self, other):
        def complex_product(x, y):
            return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

        a, b, c, d = self.c[:2], self.c[2:], other.c[:2], other.c[2:]
        ac, bd = complex_product(a, c), complex_product(b, d)
        ad, bc = complex_product(a, d), complex_product(b, c)
        return Secure(
            ac[0] + 2 * bd[0] - bd[1], ac[1] + bd[0] + 2 * bd[1], ad[0] + bc[0], ad[1] + bc[1]
        )


def complex_inverse(a, b):
    norm = pow((a * a + b * b) % P, P - 2, P)
    return a * norm % P, -b * norm % P


def secure_columns(rng, rows, edges=False):
    """Four coordinates of ``rows`` values in [0, P]."""
    if edges:
        return [rng.choice(EDGES, rows).astype(np.uint32) for _ in range(4)]
    return [rng.integers(0, P, rows).astype(np.uint32) for _ in range(4)]


def coordinates(got, rows):
    """A program's output as each row's four coordinates."""
    assert got.dtype == np.uint32 and got.shape == (4 * rows,)
    assert got.max() < P
    return [tuple(int(got[c * rows + row]) for c in range(4)) for row in range(rows)]


@pytest.mark.parametrize("fold", ["line", "circle"])
def test_a_fold_as_a_tinygrad_program_is_the_proof_librarys(fold):
    """Each pair ``(v0, v1)`` with its twiddle ``t`` gives ``(v0 + v1) +
    alpha (v0 - v1) t``. A line is given a twiddle for each pair, doubled.
    A circle is given a pair ``(x, y)`` for each four pairs, doubled, and
    its four twiddles are ``y, -y, -x, x``."""
    rng = np.random.default_rng(21)
    rows = 16
    for case in range(4):
        values = secure_columns(rng, 2 * rows, edges=case == 3)
        alpha = rng.integers(0, P, 4) if case else np.array([P - 1, 0, 1, P - 1])
        if fold == "line":
            plain = rng.integers(0, P, rows)
            own = [int(t) for t in plain]
            program = kernels.fold_line
        else:
            plain = rng.integers(0, P, rows // 2)
            own = []
            for x, y in plain.reshape(rows // 4, 2):
                own += [int(y), -int(y), -int(x), int(x)]
            program = kernels.fold_circle_into_line
        got = program(
            [Tensor(v) for v in values],
            Tensor((2 * plain).astype(np.uint32)),
            Tensor(alpha.astype(np.uint32)),
        ).numpy()
        want = []
        for row in range(rows):
            v0 = Secure(*[v[2 * row] for v in values])
            v1 = Secure(*[v[2 * row + 1] for v in values])
            want.append(((v0 + v1) + Secure(*alpha) * (v0 - v1) * Secure(own[row])).c)
        assert coordinates(got, rows) == want, case


@pytest.mark.parametrize("count", NUMERATOR_COLUMNS)
def test_the_numerators_as_a_tinygrad_program_are_the_sum_of_the_columns(count):
    rng = np.random.default_rng(22)
    rows = 16
    for case in range(3):
        if case == 2:
            # As large as everything gets.
            carry = [np.full(rows, P, dtype=np.uint32) for _ in range(4)]
            columns = [np.full(rows, P, dtype=np.uint32) for _ in range(count)]
            by = np.full((count, 4), P - 1)
        else:
            carry = secure_columns(rng, rows, edges=case == 1)
            columns = [rng.integers(0, P, rows).astype(np.uint32) for _ in range(count)]
            by = rng.integers(0, P, (count, 4))
        got = kernels.accumulate_numerators(
            Tensor(np.concatenate(carry)),
            Tensor(by.reshape(-1).astype(np.uint32)),
            [Tensor(column) for column in columns],
        ).numpy()
        want = []
        for row in range(rows):
            total = Secure(*[c[row] for c in carry])
            for k, column in enumerate(columns):
                total = total + Secure(*by[k]) * Secure(column[row])
            want.append(total.c)
        assert coordinates(got, rows) == want, case


def test_the_quotient_as_a_tinygrad_program_is_the_numerator_over_the_denominator():
    """For a sample point ``(px, py)`` with ``px = prx + pix u`` and ``py =
    pry + piy u``, and a row's point ``(x, y)`` of the domain: the
    denominator is ``(prx - x) piy - (pry - y) pix``, a value ``a + bi``,
    and the row's term is ``(numerator - first y)`` times its inverse."""
    rng = np.random.default_rng(23)
    rows = 16
    for case in range(3):
        carry = secure_columns(rng, rows, edges=case == 1)
        numerators = secure_columns(rng, rows, edges=case == 2)
        x, y = (rng.integers(0, P, rows).astype(np.uint32) for _ in range(2))
        if case == 2:
            x[:5], y[:5] = EDGES, EDGES[::-1]
        first = rng.integers(0, P, 4)
        prx, pix, pry, piy = (tuple(int(v) for v in rng.integers(0, P, 2)) for _ in range(4))

        def complex_product(a, b):
            return ((a[0] * b[0] - a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)

        one, two = complex_product(prx, piy), complex_product(pry, pix)
        rest = ((one[0] - two[0]) % P, (one[1] - two[1]) % P)
        constants = np.array([*first, *pix, *piy, *rest], dtype=np.uint32)
        got = kernels.combine_quotients(
            Tensor(np.concatenate(carry)),
            [Tensor(n) for n in numerators],
            Tensor(x),
            Tensor(y),
            Tensor(constants),
        ).numpy()
        want = []
        for row in range(rows):
            dx, dy = int(x[row]), int(y[row])
            left = complex_product(((prx[0] - dx) % P, prx[1]), piy)
            right = complex_product(((pry[0] - dy) % P, pry[1]), pix)
            inverse = complex_inverse((left[0] - right[0]) % P, (left[1] - right[1]) % P)
            numerator = Secure(*[n[row] for n in numerators]) - Secure(*first) * Secure(dy)
            term = numerator * Secure(*inverse)
            want.append((Secure(*[c[row] for c in carry]) + term).c)
        assert coordinates(got, rows) == want, case


def secure_inverse(value):
    """``1 / value`` in the extension field, in Python's integers: the
    conjugate over the norm, twice."""
    a, b = value.c[:2], value.c[2:]

    def product(x, y):
        return ((x[0] * y[0] - x[1] * y[1]) % P, (x[0] * y[1] + x[1] * y[0]) % P)

    a2, b2 = product(a, a), product(b, b)
    # (a + bu)(a - bu) = a^2 - (2 + i) b^2
    w = ((a2[0] - 2 * b2[0] + b2[1]) % P, (a2[1] - b2[0] - 2 * b2[1]) % P)
    of_w = complex_inverse(*w)
    first, second = product(a, of_w), product(b, of_w)
    inverse = Secure(first[0], first[1], -second[0], -second[1])
    assert (inverse * value).c == (1, 0, 0, 0)
    return inverse


@pytest.mark.parametrize("entries", kernels.LOOKUP_ENTRIES)
def test_the_lookup_fractions_as_a_tinygrad_program_are_the_sum_of_the_fractions(entries):
    """An entry's fraction is its multiplicity, times its sign, over
    ``sum of power_i value_i - z``; a column is the column before plus its
    entries' fractions."""
    rng = np.random.default_rng(41 + entries)
    rows = 16
    for case in range(3):
        previous = secure_columns(rng, rows, edges=case == 1)
        values = [
            (rng.choice(EDGES, rows) if case == 2 else rng.integers(0, P, rows)).astype(np.uint32)
            for _ in range(7 * entries)
        ]
        elements = rng.integers(0, P, (7, 4))
        signs = np.array([1, P - 1][:entries][::-1] if case else [1] * entries, dtype=np.uint32)
        got = kernels.lookup_fractions(
            Tensor(np.concatenate(previous)),
            Tensor(np.concatenate(values)),
            Tensor(elements.reshape(-1).astype(np.uint32)),
            Tensor(signs),
            entries,
        ).numpy()
        want = []
        for row in range(rows):
            total = Secure(*[c[row] for c in previous])
            for entry in range(entries):
                mine = values[7 * entry : 7 * entry + 7]
                denominator = Secure(0) - Secure(*elements[6])
                for i in range(6):
                    denominator = denominator + Secure(*elements[i]) * Secure(mine[i][row])
                numerator = Secure(int(mine[6][row]) * int(signs[entry]))
                total = total + numerator * secure_inverse(denominator)
            want.append(total.c)
        assert coordinates(got, rows) == want, case


def test_the_sum_of_rows_as_a_tinygrad_program_is_the_sum():
    rng = np.random.default_rng(43)
    for rows in (16, 4096):
        for values, carry in (
            (secure_columns(rng, rows), rng.integers(0, P, 4)),
            # As large as everything gets.
            ([np.full(rows, P, dtype=np.uint32)] * 4, np.full(4, P)),
            (secure_columns(rng, rows, edges=True), np.zeros(4)),
        ):
            got = kernels.sum_rows(
                Tensor(carry.astype(np.uint32)), Tensor(np.concatenate(values))
            ).numpy()
            assert got.dtype == np.uint32 and got.shape == (4,)
            want = [(int(carry[c]) + sum(int(v) for v in values[c])) % P for c in range(4)]
            assert got.tolist() == want, rows


@pytest.mark.parametrize("log_rows", kernels.PREFIX_SUM_LOG_ROWS)
def test_the_running_sum_as_a_tinygrad_program_is_each_rows_sum_so_far(log_rows):
    rng = np.random.default_rng(44)
    rows = 1 << log_rows
    for values, carry, shift in (
        (secure_columns(rng, rows), rng.integers(0, P, 4), rng.integers(0, P, 4)),
        ([np.full(rows, P, dtype=np.uint32)] * 4, np.full(4, P), np.zeros(4)),
        (secure_columns(rng, rows, edges=True), np.zeros(4), np.full(4, P - 1)),
    ):
        got = kernels.prefix_sum(
            Tensor(carry.astype(np.uint32)),
            Tensor(np.concatenate(values)),
            Tensor(shift.astype(np.uint32)),
        ).numpy()
        assert got.dtype == np.uint32 and got.max() < P
        for c in range(4):
            running, want = int(carry[c]), []
            for value in values[c]:
                running = (running + int(value) - int(shift[c])) % P
                want.append(running)
            assert got[c * rows : (c + 1) * rows].tolist() == want, (c, log_rows)


def by_the_structure(structure, values, base, secure):
    """A constraint at one row, by its structure's operations in Python's
    own integers: a value of the base field is a number, one of the
    extension field a :class:`Secure`."""
    made = []
    for operation, *of in structure["nodes"]:
        a = made[of[0]] if of and operation not in ("value", "base", "secure") else None
        b = made[of[1]] if len(of) > 1 else None
        made.append(
            {
                "zero": lambda: 0,
                "one": lambda: 1,
                "value": lambda: int(values[of[0]]),
                "base": lambda: int(base[of[0]]),
                "add": lambda: (a + b) % P,
                "sub": lambda: (a - b) % P,
                "mul": lambda: a * b % P,
                "neg": lambda: -a % P,
                "secure_zero": lambda: Secure(0),
                "secure_one": lambda: Secure(1),
                "secure": lambda: Secure(*secure[of[0]]),
                "lifted": lambda: Secure(a),
                "combined": lambda: Secure(*[made[index] for index in of]),
                "secure_add": lambda: a + b,
                "secure_sub": lambda: a - b,
                "secure_mul": lambda: a * b,
                "scaled": lambda: a * Secure(b),
                "secure_neg": lambda: Secure(0) - a,
            }[operation]()
        )
    return made[structure["constraint"]]


def structures_to_work_through():
    """Every seventh structure by length, and the shortest that has each
    operation: the test models' constraints leave some operations out, and
    the table of every operation has them."""
    by_length = sorted(STRUCTURES, key=len)
    chosen = by_length[::7]
    operations = sorted({node[0] for text in STRUCTURES for node in json.loads(text)["nodes"]})
    assert operations == sorted(
        ["value", "base", "secure", "zero", "one", "secure_one", "add", "sub", "mul", "neg"]
        + ["lifted", "combined", "scaled", "secure_add", "secure_sub", "secure_mul", "secure_neg"]
    )
    for operation in operations:
        chosen.append(next(text for text in by_length if f'["{operation}"' in text))
    return sorted(set(chosen), key=by_length.index)


@pytest.mark.parametrize("text", structures_to_work_through(), ids=kernels.structure_name)
def test_a_constraint_as_a_tinygrad_program_is_its_structures_operations(text):
    """``carry`` plus the constraint times the row's coefficient, with the
    values, the coefficient and the constants where the prover puts them."""
    which = len(text)
    structure = json.loads(text)
    rng = np.random.default_rng(31 + which)
    rows = 32
    count = structure["values"]
    for case in range(2):
        draw = (lambda n: rng.choice(EDGES, n)) if case else (lambda n: rng.integers(0, P, n))
        values = [draw(rows).astype(np.uint32) for _ in range(count)]
        coefficient = secure_columns(rng, rows)
        carry = secure_columns(rng, rows, edges=bool(case))
        base = rng.integers(0, P, structure["base"]).astype(np.uint32)
        secure = rng.integers(0, P, (structure["secure"], 4)).astype(np.uint32)
        got = kernels.constraint(
            structure,
            Tensor(np.concatenate(carry)),
            Tensor(np.concatenate([*values, *coefficient])),
            Tensor(secure.reshape(-1)) if structure["secure"] else None,
            Tensor(base) if structure["base"] else None,
        ).numpy()
        want = []
        for row in range(rows):
            at_row = by_the_structure(structure, [v[row] for v in values], base, secure)
            term = Secure(*[c[row] for c in coefficient]) * at_row
            want.append((Secure(*[c[row] for c in carry]) + term).c)
        assert coordinates(got, rows) == want, (kernels.structure_name(text), case)


def test_a_structures_name_is_the_hash_of_its_text():
    text = STRUCTURES[0]
    assert kernels.structure_name(text) == hashlib.blake2s(text.encode()).hexdigest()
    kernel = kernels.render_constraint(text)
    assert kernel.structure == kernels.structure_name(text)
    assert kernel.function == f"tinystark_constraint_5_{kernel.structure[:16]}"
    assert kernel.as_json()["structure"] == kernel.structure
    # Kernels that are for no structure say nothing of one.
    assert "structure" not in kernels.render_scale(5).as_json()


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
