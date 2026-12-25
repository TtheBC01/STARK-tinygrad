"""Kernels for the prover's tinygrad backend, written by tinygrad.

The prover's heavy arithmetic can be done by kernels in place of the proof
library's own SIMD code (``docs/TINYGRAD_BACKEND.md``). Each kernel is a
tinygrad program over whole columns of field elements. tinygrad writes it as
source for a device, here, where Python is present. The Rust prover loads and
launches what was written, with no Python.

What is written is a **kernel pack**, a directory of two files:

- ``kernels.c``: every kernel as a C function, as tinygrad rendered it;
- ``kernels.json``: for each, what it computes, its function's name, how many
  times it is launched, and its arguments in order with their sizes and types;
  with the device, the tinygrad version and a hash of the source.

A pack is how the prover computes. It is not part of a commitment or of a
proof, and a verifier never reads one. **It is code**: whoever can write a
pack decides what the prover runs, so keep one where you keep the prover.

The operations so far, for the CPU:

- ``blake2s_compress``: BLAKE2s's compression function on many rows at once,
  which is all of a Merkle tree's hashing. It does not depend on a model's
  sizes: the prover hashes any number of rows a block at a time, so a pack
  has it for a few numbers of rows and every pack has it.
- ``evaluate_layer``: a layer of the circle FFT over M31 that the proof
  library calls ``evaluate``. A kernel is for one size, so there is one for
  each layer of each size asked for. No proof uses it yet.

    python -m tinystark kernels <pack dir> [--log-sizes 5-22]
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from tinygrad import Tensor, dtypes

FORMAT = "tinystark-kernels/2"
SOURCE_FILE = "kernels.c"
MANIFEST_FILE = "kernels.json"

# The field: integers modulo 2^31 - 1.
P = (1 << 31) - 1

# The smallest size with layers of the general shape. The proof library does
# the two smaller ones by hand, and so does the prover.
MIN_LOG_SIZE = 3
MAX_LOG_SIZE = 30

EVALUATE_LAYER = "evaluate_layer"
BLAKE2S_COMPRESS = "blake2s_compress"

# The numbers of rows a pack has the compression for, as powers of two. The
# prover takes the largest that fits what is left to hash: a block of 2^10
# rows is 64 kB of message and as much of states, inside a core's own cache;
# 2^3 is one step of the compiler's 8-lane loop; 2^0 is for what is left.
BLAKE2S_LOG_ROWS = (0, 3, 10)


# ---------------------------------------------------------------------------
# The arithmetic, as tinygrad programs
# ---------------------------------------------------------------------------
#
# Columns are int32 with every value in [0, P). The arithmetic is in signed
# 64-bit: at the pinned tinygrad the simplifier treats unsigned arithmetic as
# if it never wraps, and signed 64-bit never does here. Every kernel is held
# to the proof library's own result by a test of the prover's.


def _reduce(x: Tensor) -> Tensor:
    """``x`` in [0, 2P) as its residue in [0, P)."""
    return (x >= P).where(x - P, x)


def mulmod(a: Tensor, b: Tensor) -> Tensor:
    """``a * b`` modulo P, for int64 ``a`` and ``b`` in [0, P]."""
    product = a * b  # at most P^2, below 2^62
    # 2^31 is 1 modulo P, so the high part is added to the low. The low part
    # is at most P and the high at most P - 1, and only for P * P are they
    # P - 1 and 1: the sum is below 2P, and one subtraction reduces it.
    return _reduce((product & P) + (product >> 31))


def butterfly(v0: Tensor, v1: Tensor, twiddle: Tensor) -> tuple[Tensor, Tensor]:
    """The proof library's butterfly: ``(v0 + v1 t, v0 - v1 t)`` modulo P."""
    m = mulmod(v1, twiddle)
    difference = v0 - m
    return _reduce(v0 + m), (difference < 0).where(difference + P, difference)


def evaluate_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int) -> Tensor:
    """One layer of the circle FFT from coefficients to evaluations.

    ``values`` are the ``2^log_size`` values going into the layer, int32.
    ``twiddles`` are the layer's ``2^(log_size - layer - 1)`` twiddles, int32:
    one for each block of ``2^(layer + 1)`` values, whose two halves it
    combines. The layers run from ``log_size - 1`` down to 0, and what
    comes out of layer 0 is the evaluations in bit-reversed order.
    """
    n = 1 << log_size
    blocks, half = n >> (layer + 1), 1 << layer
    assert values.shape == (n,) and twiddles.shape == (blocks,), (values.shape, twiddles.shape)
    x = values.reshape(blocks, 2, half).cast(dtypes.int64)
    t = twiddles.cast(dtypes.int64).reshape(blocks, 1)
    low, high = butterfly(x[:, 0, :], x[:, 1, :], t)
    return Tensor.stack(low, high, dim=1).cast(dtypes.int32).reshape(n).contiguous()


# ---------------------------------------------------------------------------
# BLAKE2s's compression function, as a tinygrad program
# ---------------------------------------------------------------------------
#
# RFC 7693, section 3.2, on unsigned 32-bit words, a row to a hash. Nothing
# here compares or divides, which is where the pinned tinygrad's simplifier
# goes wrong on unsigned numbers: additions wrap, and every shift is of the
# result of an exclusive or. The prover's tests hold the kernel to the proof
# library's own hashes.

_WORD = 0xFFFFFFFF
BLAKE2S_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)  # fmt: skip
BLAKE2S_SIGMA = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
    (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
    (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
    (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
    (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
    (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
    (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
    (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
    (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0),
)

# A word here is a uint32 Tensor or, for a constant, a Python int below 2^32.
# The constants are kept as ints for as long as they meet only one another, so
# that tinygrad is handed a wrapped sum and never one it would have to wrap.


def _add(*words):
    constant = sum(word for word in words if isinstance(word, int)) & _WORD
    tensors = [word for word in words if not isinstance(word, int)]
    if not tensors:
        return constant
    total = tensors[0]
    for tensor in tensors[1:]:
        total = total + tensor
    return total + constant if constant else total


def _xor(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a ^ b
    return b ^ a if isinstance(a, int) else a ^ b


def _rotate_right(word, bits: int):
    if isinstance(word, int):
        return ((word >> bits) | (word << (32 - bits))) & _WORD
    return (word >> bits) | (word << (32 - bits))


def blake2s_compress(state, message, counter, final):
    """BLAKE2s's compression function ``F``: the eight words of the next
    state, from the eight of ``state`` and the sixteen of ``message``.

    ``counter`` is how many bytes have been hashed, this block's included,
    which the prover keeps below 2^32; ``final`` is all ones for a hash's
    last block and zero for the others.
    """
    iv = BLAKE2S_IV
    v = [*state, iv[0], iv[1], iv[2], iv[3], _xor(counter, iv[4]), iv[5], _xor(final, iv[6]), iv[7]]

    def mix(a: int, b: int, c: int, d: int, x, y) -> None:
        v[a] = _add(v[a], v[b], x)
        v[d] = _rotate_right(_xor(v[d], v[a]), 16)
        v[c] = _add(v[c], v[d])
        v[b] = _rotate_right(_xor(v[b], v[c]), 12)
        v[a] = _add(v[a], v[b], y)
        v[d] = _rotate_right(_xor(v[d], v[a]), 8)
        v[c] = _add(v[c], v[d])
        v[b] = _rotate_right(_xor(v[b], v[c]), 7)

    for order in BLAKE2S_SIGMA:
        m = [message[index] for index in order]
        mix(0, 4, 8, 12, m[0], m[1])
        mix(1, 5, 9, 13, m[2], m[3])
        mix(2, 6, 10, 14, m[4], m[5])
        mix(3, 7, 11, 15, m[6], m[7])
        mix(0, 5, 10, 15, m[8], m[9])
        mix(1, 6, 11, 12, m[10], m[11])
        mix(2, 7, 8, 13, m[12], m[13])
        mix(3, 4, 9, 14, m[14], m[15])
    return [_xor(_xor(state[i], v[i]), v[i + 8]) for i in range(8)]


def blake2s_compress_rows(state: Tensor, message: list[Tensor], parameters: Tensor) -> Tensor:
    """The compression of every row: ``rows`` states of eight words each, a
    hash after another, from as many states and sixteen columns of message
    words.

    ``state`` is ``8 * rows`` uint32, row by row: a hash's eight words
    together, as the proof library keeps a hash. ``message[j]`` is each
    row's word ``j``, ``rows`` uint32: a column of a trace, as it is.
    ``parameters`` is the counter and the final flag of
    :func:`blake2s_compress`, the same for every row.
    """
    rows = message[0].shape[0]
    assert state.shape == (8 * rows,) and len(message) == 16 and parameters.shape == (2,)
    assert all(word.shape == (rows,) for word in message)
    words = state.reshape(rows, 8)
    out = blake2s_compress([words[:, i] for i in range(8)], message, parameters[0], parameters[1])
    return Tensor.stack(*out, dim=1).reshape(8 * rows).contiguous()


# ---------------------------------------------------------------------------
# Rendering: a tinygrad program as a device's source, without running it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Argument:
    """One buffer a kernel takes, in the order of its function's parameters."""

    role: str
    dtype: str
    size: int

    def as_json(self) -> dict:
        return {"role": self.role, "dtype": self.dtype, "size": self.size}


@dataclass(frozen=True)
class Kernel:
    """One kernel of a pack.

    ``log_size`` is the size the kernel is for, as a power of two: values
    for a layer of ``evaluate``, rows for the compression. ``layer`` is
    ``None`` for an operation that has no layers.

    ``launches`` is how many times the function is called to do the whole of
    its work. Where it is more than one, tinygrad cut the work into that many
    parts for as many threads, and the function takes the part's number as a
    last ``int`` argument: every part must be run, in any order or at once.
    """

    operation: str
    log_size: int
    layer: int | None
    function: str
    launches: int
    takes_part: bool
    arguments: tuple[Argument, ...]
    source: str

    def as_json(self) -> dict:
        return {
            "operation": self.operation,
            "log_size": self.log_size,
            **({} if self.layer is None else {"layer": self.layer}),
            "function": self.function,
            "launches": self.launches,
            "takes_part": self.takes_part,
            "arguments": [argument.as_json() for argument in self.arguments],
        }


def _c_renderer(threads: int | None):
    """tinygrad's C renderer for the CPU, asked for C that any compiler takes.

    tinygrad's own CPU device hands its kernels to clang and writes them with
    clang's vector types. With those turned off it writes plain loops, which
    gcc compiles as well, and the compiler is left to vectorize them.
    """
    from tinygrad.renderer import Target
    from tinygrad.renderer.cstyle import ClangRenderer

    class PlainC(ClangRenderer):
        supports_float4 = False

    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    # The architecture names the compiler tinygrad would run. Nothing is
    # compiled here, and the source does not depend on it.
    return PlainC(Target(device="CPU", renderer="CLANG", arch=f"{arch},native"))


def _render(
    output: Tensor, inputs: list[Tensor], renderer, threads: int | None, unrolled: int | None = None
):
    """The one kernel that computes ``output`` from ``inputs``, as source.

    These are the steps tinygrad takes to make a program of a kernel, without
    the last, which hands the source to the device's compiler: no compiler
    and no device is needed to write a pack. Returns the program's
    description, the order its function takes the inputs in, as indices into
    ``inputs``, and its source.

    ``unrolled`` names an axis of the output to write out in full, in place
    of tinygrad's own choice of how to loop: one statement for each place
    along it, inside the loops over the others.
    """
    import dataclasses

    from tinygrad.codegen import do_linearize, full_rewrite_to_sink
    from tinygrad.codegen.opt import Opt, OptOps
    from tinygrad.helpers import Context
    from tinygrad.uop.ops import Ops, ProgramInfo, UOp

    settings = {"ALLOW_DEVICE_USAGE": 0}
    if threads is not None:
        settings["NUM_CPU_THREADS"] = threads
    with Context(**settings):
        linear, variables = output.linear_with_vars()
        if len(linear.src) != 1 or variables:
            raise RuntimeError(f"expected one kernel, got {len(linear.src)}")
        call = linear.src[0]
        ast, buffers = call.src[0], call.src[1:]
        # The output's buffer first, then every input once, in an order that
        # is tinygrad's to choose.
        bases = [tensor.uop.base for tensor in inputs]
        order = [
            next((index for index, base in enumerate(bases) if base is buffer), None)
            for buffer in buffers[1:]
        ]
        if sorted(order, key=lambda index: -1 if index is None else index) != list(
            range(len(inputs))
        ):
            raise RuntimeError("the kernel's buffers are not the output and then each input once")
        if unrolled is not None:
            unroll = (Opt(OptOps.UPCAST, unrolled, 0),)
            ast = ast.replace(arg=dataclasses.replace(ast.arg, opts_to_apply=unroll))
        sink = full_rewrite_to_sink(ast, renderer, optimize=ast.tag is None)
        info = ProgramInfo.from_sink(sink, renderer.target)
        program = do_linearize(renderer, UOp(Ops.PROGRAM, src=(sink,), arg=info), sink)
        source = renderer.render(list(program.src[1].src))
    count = len(buffers)
    if info.globals != tuple(range(count)) or info.outs != (0,) or info.ins != tuple(range(1, count)):
        raise RuntimeError(f"unexpected buffers: {info.globals}, {info.outs}, {info.ins}")
    return info, order, source


def _renamed(info, source: str, function: str) -> str:
    """The source with its one function given the pack's name for it."""
    opening = f"void {info.function_name}("
    if source.count(opening) != 1:
        raise RuntimeError(f"{info.function_name} is not defined once in its source")
    return source.replace(opening, f"void {function}(").strip() + "\n"


def render_evaluate_layer(log_size: int, layer: int, threads: int | None = None) -> Kernel:
    """The kernel for one layer of ``evaluate`` at one size, as C for the CPU."""
    if not MIN_LOG_SIZE <= log_size <= MAX_LOG_SIZE or not 0 <= layer < log_size:
        raise ValueError(f"no layer {layer} of size 2^{log_size}")
    n = 1 << log_size
    values = Tensor.empty(n, dtype=dtypes.int32, device="CPU")
    twiddles = Tensor.empty(n >> (layer + 1), dtype=dtypes.int32, device="CPU")
    output = evaluate_layer(values, twiddles, log_size, layer)
    info, order, source = _render(output, [values, twiddles], _c_renderer(threads), threads)
    if order != [0, 1]:
        raise RuntimeError(f"the layer's buffers are in the order {order}")

    parts = [variable.expr for variable in info.vars]
    if parts not in ([], ["core_id"]):
        raise RuntimeError(f"unexpected variables: {parts}")
    launches = int(info.global_size[0])
    if tuple(info.global_size[1:]) != (1, 1) or (launches > 1) != bool(parts):
        raise RuntimeError(f"unexpected launch sizes: {info.global_size} with {parts}")

    function = f"tinystark_{EVALUATE_LAYER}_{log_size}_{layer}"
    return Kernel(
        operation=EVALUATE_LAYER,
        log_size=log_size,
        layer=layer,
        function=function,
        launches=launches,
        takes_part=bool(parts),
        arguments=(
            Argument("output", "int32", n),
            Argument("values", "int32", n),
            Argument("twiddles", "int32", n >> (layer + 1)),
        ),
        source=_renamed(info, source, function),
    )


@functools.lru_cache(maxsize=None)
def render_blake2s_compress(log_rows: int) -> Kernel:
    """The kernel that compresses ``2^log_rows`` rows, as C for the CPU.

    One loop over the rows, with a row's eight words written out in it, and
    never cut into parts: the prover hands blocks of rows to its own
    threads. The function takes its buffers in an order tinygrad chooses,
    which the kernel's arguments give.

    Writing one takes about a second, and every pack has the same ones: what
    was written is kept for the rest of the process.
    """
    if not 0 <= log_rows <= MAX_LOG_SIZE - 3:
        raise ValueError(f"no compression of 2^{log_rows} rows")
    rows = 1 << log_rows
    state = Tensor.empty(8 * rows, dtype=dtypes.uint32, device="CPU")
    message = [Tensor.empty(rows, dtype=dtypes.uint32, device="CPU") for _ in range(16)]
    parameters = Tensor.empty(2, dtype=dtypes.uint32, device="CPU")
    output = blake2s_compress_rows(state, message, parameters)
    inputs = [state, *message, parameters]
    takes = [
        Argument("state", "uint32", 8 * rows),
        *[Argument(f"message_{word}", "uint32", rows) for word in range(16)],
        Argument("parameters", "uint32", 2),
    ]
    # The output is rows by words. The words are the second axis of the
    # kernel's loops, and the only one where there is a single row.
    info, order, source = _render(output, inputs, _c_renderer(1), 1, 1 if log_rows else 0)
    if info.vars or tuple(info.global_size) != (1, 1, 1):
        raise RuntimeError(f"the compression was cut into parts: {info.global_size}")
    function = f"tinystark_{BLAKE2S_COMPRESS}_{log_rows}"
    return Kernel(
        operation=BLAKE2S_COMPRESS,
        log_size=log_rows,
        layer=None,
        function=function,
        launches=1,
        takes_part=False,
        arguments=(Argument("output", "uint32", 8 * rows), *[takes[index] for index in order]),
        source=_renamed(info, source, function),
    )


# ---------------------------------------------------------------------------
# A pack
# ---------------------------------------------------------------------------


def tinygrad_version() -> str:
    return metadata.version("tinygrad")


def render_pack(log_sizes: list[int] = (), threads: int | None = None) -> tuple[str, str]:
    """The two files of a pack: the source and the manifest, as text. The
    same request gives the same text.

    Every pack has the BLAKE2s compression. ``log_sizes`` are the sizes to
    add ``evaluate``'s layers for."""
    sizes = sorted(set(log_sizes))
    kernels = [render_blake2s_compress(log_rows) for log_rows in BLAKE2S_LOG_ROWS] + [
        render_evaluate_layer(log_size, layer, threads)
        for log_size in sizes
        for layer in range(log_size)
    ]
    names = [kernel.function for kernel in kernels]
    assert len(set(names)) == len(names), "two kernels of one name"
    source = (
        "/* Written by tinygrad for tinystark's prover: python -m tinystark kernels.\n"
        "   Not to be edited: kernels.json holds this file's hash. */\n\n"
        + "\n".join(kernel.source for kernel in kernels)
    )
    head = {
        "format": FORMAT,
        "device": "CPU",
        "language": "C",
        "tinygrad": tinygrad_version(),
        "source": {
            "file": SOURCE_FILE,
            "blake2s": hashlib.blake2s(source.encode()).hexdigest(),
        },
    }
    # A kernel to a line, so that a pack kept in a repository reads and
    # compares line by line.
    lines = ",\n".join("  " + json.dumps(kernel.as_json()) for kernel in kernels)
    manifest = json.dumps(head, indent=1)[:-2] + ',\n "kernels": [\n' + lines + "\n ]\n}\n"
    json.loads(manifest)
    return source, manifest


def write_pack(
    directory: Path | str, log_sizes: list[int] = (), threads: int | None = None
) -> Path:
    """Writes a kernel pack for the CPU into ``directory`` and returns it.

    ``threads`` is into how many parts tinygrad may cut a large kernel's
    work. Left out, it is tinygrad's own choice for this machine, which is
    its number of processors.
    """
    directory = Path(directory)
    source, manifest = render_pack(log_sizes, threads)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SOURCE_FILE).write_text(source)
    (directory / MANIFEST_FILE).write_text(manifest)
    return directory


def parse_log_sizes(text: str) -> list[int]:
    """``"5-8,12"`` as ``[5, 6, 7, 8, 12]``."""
    sizes: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        low, high = int(first), int(last or first)
        if not MIN_LOG_SIZE <= low <= high <= MAX_LOG_SIZE:
            raise ValueError(
                f"sizes are from 2^{MIN_LOG_SIZE} to 2^{MAX_LOG_SIZE}, low to high: {part!r}"
            )
        sizes.extend(range(low, high + 1))
    return sorted(set(sizes))
