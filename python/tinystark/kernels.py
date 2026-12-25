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
  which is all of a Merkle tree's hashing.
- ``evaluate_layer`` and ``interpolate_layer``: a layer of the circle FFT
  over M31, from coefficients to evaluations and back. With ``scale``, which
  multiplies a column by one value, they are the proof library's
  ``evaluate`` and ``interpolate``.
- ``inner_product``: the sum of a column's values each times a weight in the
  extension field, which is how the proof library evaluates a column at a
  point outside its domain.

None depends on a model's sizes. A kernel is for one size, and the prover
does a column of any size with the kernels of a few: it hashes rows a block
at a time, and takes a large column through the FFT 2^14 values at a time.
So every pack has the same kernels.

    python -m tinystark kernels <pack dir>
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

FORMAT = "tinystark-kernels/3"
SOURCE_FILE = "kernels.c"
MANIFEST_FILE = "kernels.json"

# The field: integers modulo 2^31 - 1.
P = (1 << 31) - 1

EVALUATE_LAYER = "evaluate_layer"
INTERPOLATE_LAYER = "interpolate_layer"
SCALE = "scale"
INNER_PRODUCT = "inner_product"
BLAKE2S_COMPRESS = "blake2s_compress"

# The sizes a pack has the FFT's layers for, as powers of two. 2^5 is the
# smallest column the proof library's SIMD backend uses its FFT for; the
# smaller ones it does a value at a time, and the prover leaves them to it.
# 2^14 values and the buffer they are written to are 128 kB, inside the cache
# a core has to itself: the prover does a larger column in pieces of that
# size, so no larger kernel is needed.
FFT_LOG_SIZES = tuple(range(5, 15))

# The numbers of rows a pack has the inner product for. The proof library
# holds a column in vectors of 16 values, so 2^4 is the smallest; a column
# of more than 2^12 rows is summed 2^12 at a time, each sum carried into the
# next.
INNER_PRODUCT_LOG_ROWS = tuple(range(4, 13))

# The numbers of rows a pack has the compression for, as powers of two. The
# prover takes the largest that fits what is left to hash: a block of 2^10
# rows is 64 kB of message and as much of states, inside a core's own cache;
# 2^3 is one step of the compiler's 8-lane loop; 2^0 is for what is left.
BLAKE2S_LOG_ROWS = (0, 3, 10)


# ---------------------------------------------------------------------------
# The arithmetic, as tinygrad programs
# ---------------------------------------------------------------------------
#
# A column is uint32 with every value in [0, P]. **P is allowed, and stands
# for zero**: the proof library's SIMD backend holds values that way, and
# hashes what it holds. So a kernel must return P exactly where that
# backend's own code would, and each function below says where it does.
#
# The arithmetic is unsigned 32-bit, with one product in 64 bits. At the
# pinned tinygrad the simplifier is wrong about unsigned arithmetic that
# wraps: it moves a constant across a comparison as if nothing could. Two
# other ways of writing this file's butterfly came out wrong for that
# reason. What is written here gives it nothing to move:
#
# - no sum reaches 2^32, and the one product is below 2^62;
# - a comparison is of a sum with a constant, or of two values, and never of
#   a difference;
# - a difference that would be negative is only ever the branch not taken.
#
# Every kernel is held to the proof library's own result, bit for bit, by a
# test of the prover's.


def _wrapped(x: Tensor) -> Tensor:
    """``x`` in [0, 2P] as the value in [0, P] that the proof library's
    addition gives: ``x - P`` from P up, so 2P is P and P is zero."""
    return (x >= P).where(x - P, x)


def _difference(a: Tensor, b: Tensor) -> Tensor:
    """``a - b`` for ``a`` and ``b`` in [0, P], in [0, P], as the proof
    library's subtraction gives it: P only for P less zero."""
    return (a < b).where(a + (P - b), a - b)


def mulmod(a: Tensor, b: Tensor) -> Tensor:
    """``a * b`` modulo P, in [0, P) always, for uint32 ``a`` and ``b`` in
    [0, P]."""
    product = a.cast(dtypes.uint64) * b.cast(dtypes.uint64)  # at most P^2, below 2^62
    # 2^31 is 1 modulo P, so the high part is added to the low. The low part
    # is at most P and the high at most P - 1: the sum is below 2P.
    return _wrapped((product & P).cast(dtypes.uint32) + (product >> 31).cast(dtypes.uint32))


def butterfly(v0: Tensor, v1: Tensor, twiddle: Tensor) -> tuple[Tensor, Tensor]:
    """The proof library's butterfly: ``(v0 + v1 t, v0 - v1 t)`` modulo P.
    The sum is below P. The difference is P where ``v0`` is P and ``v1 t``
    is zero."""
    m = mulmod(v1, twiddle)
    return _wrapped(v0 + m), _difference(v0, m)


def ibutterfly(v0: Tensor, v1: Tensor, twiddle: Tensor) -> tuple[Tensor, Tensor]:
    """The proof library's inverse butterfly: ``(v0 + v1, (v0 - v1) t)``
    modulo P. The sum is P where both are P. The product is below P."""
    return _wrapped(v0 + v1), mulmod(_difference(v0, v1), twiddle)


def _fft_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int, op) -> Tensor:
    """One layer of the circle FFT in either direction: ``op`` on the two
    halves of each block of ``2^(layer + 1)`` values, with the block's
    twiddle.

    ``values`` are ``2^log_size`` uint32. ``twiddles`` are as the proof
    library's SIMD backend keeps them, each **doubled**, uint32:

    - for a layer above 0, the layer's own ``2^(log_size - layer - 1)``, one
      for each block;
    - for layer 0, **layer 1's** ``2^(log_size - 2)``. Layer 0's are made
      from them here, as the proof library makes them: each pair ``(x, y)``
      gives ``y, -y, -x, x`` for four pairs of values.
    """
    n = 1 << log_size
    plain = twiddles >> 1
    if layer:
        blocks, half = n >> (layer + 1), 1 << layer
        assert values.shape == (n,) and twiddles.shape == (blocks,), (values.shape, twiddles.shape)
        x = values.reshape(blocks, 2, half)
        low, high = op(x[:, 0, :], x[:, 1, :], plain.reshape(blocks, 1))
        return Tensor.stack(low, high, dim=1).reshape(n).contiguous()
    fours = n >> 3
    assert values.shape == (n,) and twiddles.shape == (2 * fours,), (values.shape, twiddles.shape)
    pairs, x = plain.reshape(fours, 2), values.reshape(fours, 8)
    tx, ty = pairs[:, 0], pairs[:, 1]
    out = []
    for pair, twiddle in enumerate((ty, P - ty, P - tx, tx)):
        out.extend(op(x[:, 2 * pair], x[:, 2 * pair + 1], twiddle))
    return Tensor.stack(*out, dim=1).reshape(n).contiguous()


def evaluate_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int) -> Tensor:
    """One layer of the circle FFT from coefficients to evaluations. The
    layers run from ``log_size - 1`` down to 0, and what comes out of layer
    0 is the evaluations in bit-reversed order. See :func:`_fft_layer`."""
    return _fft_layer(values, twiddles, log_size, layer, butterfly)


def interpolate_layer(values: Tensor, twiddles: Tensor, log_size: int, layer: int) -> Tensor:
    """One layer of the circle FFT from evaluations back towards
    coefficients, with the twiddles' inverses. The layers run from 0 up to
    ``log_size - 1``, and what comes out is the coefficients times
    ``2^log_size``: :func:`scale` divides. See :func:`_fft_layer`."""
    return _fft_layer(values, twiddles, log_size, layer, ibutterfly)


def scale(values: Tensor, factor: Tensor) -> Tensor:
    """Every value times ``factor``'s one value, modulo P, in [0, P)."""
    assert factor.shape == (1,)
    return mulmod(values, factor.expand(values.shape[0])).contiguous()


def inner_product(values: Tensor, weights: Tensor, carry: Tensor) -> Tensor:
    """``carry`` plus the sum over the rows of ``values`` times ``weights``,
    in the extension field: four values in [0, P).

    ``values`` are ``rows`` uint32. ``weights`` are ``4 * rows`` uint32, as
    the proof library's SIMD backend keeps a column of the extension field:
    for each 16 rows, their first coordinates, then their second, their
    third and their fourth. ``carry`` is four uint32 in [0, P], a sum so
    far, so that a column is summed a block after another.
    """
    rows = values.shape[0]
    assert rows % 16 == 0 and weights.shape == (4 * rows,) and carry.shape == (4,)
    v = values.reshape(rows // 16, 1, 16).cast(dtypes.uint64)
    w = weights.reshape(rows // 16, 4, 16).cast(dtypes.uint64)
    product = v * w
    # 2^31 is 1 modulo P, so a product's high part is added to its low.
    # Each term is then below 2^32, and there are at most 2^12 rows to a
    # block: the sum is far below 2^60.
    total = ((product & P) + (product >> 31)).sum(axis=(0, 2)) + carry.cast(dtypes.uint64)
    # The same once more: the low part is at most P and the high part below
    # 2^29, so the sum is below 2P.
    return _wrapped((total & P) + (total >> 31)).cast(dtypes.uint32).contiguous()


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
    """One kernel of a pack: a C function that is called once to do the
    whole of its work.

    ``log_size`` is the size the kernel is for, as a power of two: values
    for a layer of the FFT or for ``scale``, rows for the compression and
    the inner product. ``layer`` is ``None`` for an operation that has no
    layers.
    """

    operation: str
    log_size: int
    layer: int | None
    function: str
    arguments: tuple[Argument, ...]
    source: str

    def as_json(self) -> dict:
        return {
            "operation": self.operation,
            "log_size": self.log_size,
            **({} if self.layer is None else {"layer": self.layer}),
            "function": self.function,
            "arguments": [argument.as_json() for argument in self.arguments],
        }


def _c_renderer():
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


def _render(output: Tensor, inputs: list[Tensor], unrolled: int | None = None):
    """The one kernel that computes ``output`` from ``inputs``, as source.

    These are the steps tinygrad takes to make a program of a kernel, without
    the last, which hands the source to the device's compiler: no compiler
    and no device is needed to write a pack. Returns the program's
    description, the order its function takes the inputs in, as indices into
    ``inputs``, and its source.

    ``unrolled`` names an axis of the output to write out in full, in place
    of tinygrad's own choice of how to loop: one statement for each place
    along it, inside the loops over the others.

    The kernel is one function called once: tinygrad is not let cut it into
    parts for threads. The prover has threads of its own, and hands each a
    piece that fits a core's cache.
    """
    import dataclasses

    from tinygrad.codegen import do_linearize, full_rewrite_to_sink
    from tinygrad.codegen.opt import Opt, OptOps
    from tinygrad.helpers import Context
    from tinygrad.uop.ops import Ops, ProgramInfo, UOp

    renderer = _c_renderer()
    with Context(ALLOW_DEVICE_USAGE=0, NUM_CPU_THREADS=1):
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
    if info.vars or tuple(info.global_size) != (1, 1, 1):
        raise RuntimeError(f"the kernel was cut into parts: {info.global_size}")
    return info, order, source


def _renamed(info, source: str, function: str) -> str:
    """The source with its one function given the pack's name for it."""
    opening = f"void {info.function_name}("
    if source.count(opening) != 1:
        raise RuntimeError(f"{info.function_name} is not defined once in its source")
    return source.replace(opening, f"void {function}(").strip() + "\n"


def _kernel(
    operation: str,
    log_size: int,
    layer: int | None,
    output: Tensor,
    takes: list[tuple[Tensor, Argument]],
    *,
    in_order: bool,
    unrolled: int | None = None,
) -> Kernel:
    """``output`` as a kernel of the pack, as C for the CPU.

    ``takes`` are the buffers it is computed from, each with what the
    manifest says of it. The function takes them in an order tinygrad
    chooses, which the kernel's arguments give. ``in_order`` says that the
    prover hands them over in the order given here, and so that tinygrad
    must have kept it.
    """
    info, order, source = _render(output, [tensor for tensor, _ in takes], unrolled)
    if in_order and order != list(range(len(takes))):
        raise RuntimeError(f"{operation}'s buffers are in the order {order}")
    function = f"tinystark_{operation}_{log_size}" + ("" if layer is None else f"_{layer}")
    if output.dtype != dtypes.uint32:
        raise RuntimeError(f"{operation} writes {output.dtype}, and a column is uint32")
    result = Argument("output", "uint32", output.shape[0])
    return Kernel(
        operation=operation,
        log_size=log_size,
        layer=layer,
        function=function,
        arguments=(result, *[takes[index][1] for index in order]),
        source=_renamed(info, source, function),
    )


def _empty(role: str, size: int) -> tuple[Tensor, Argument]:
    """A buffer of ``size`` uint32 that a kernel reads, and what the
    manifest says of it."""
    return Tensor.empty(size, dtype=dtypes.uint32, device="CPU"), Argument(role, "uint32", size)


def _render_fft_layer(operation: str, program, log_size: int, layer: int) -> Kernel:
    if log_size not in FFT_LOG_SIZES or not 0 <= layer < log_size:
        raise ValueError(f"no layer {layer} of size 2^{log_size}")
    n = 1 << log_size
    values = _empty("values", n)
    # Layer 0 is given layer 1's twiddles, and makes its own from them.
    twiddles = _empty("twiddles", n >> (max(layer, 1) + 1))
    output = program(values[0], twiddles[0], log_size, layer)
    # Layer 0 is one loop over groups of eight values, with the eight
    # written out in it.
    unrolled = None if layer else 1
    return _kernel(
        operation, log_size, layer, output, [values, twiddles], in_order=True, unrolled=unrolled
    )


@functools.lru_cache(maxsize=None)
def render_evaluate_layer(log_size: int, layer: int) -> Kernel:
    """The kernel for one layer of ``evaluate`` at one size."""
    return _render_fft_layer(EVALUATE_LAYER, evaluate_layer, log_size, layer)


@functools.lru_cache(maxsize=None)
def render_interpolate_layer(log_size: int, layer: int) -> Kernel:
    """The kernel for one layer of ``interpolate`` at one size."""
    return _render_fft_layer(INTERPOLATE_LAYER, interpolate_layer, log_size, layer)


@functools.lru_cache(maxsize=None)
def render_scale(log_size: int) -> Kernel:
    """The kernel that multiplies ``2^log_size`` values by one."""
    if log_size not in FFT_LOG_SIZES:
        raise ValueError(f"no scale of size 2^{log_size}")
    values, factor = _empty("values", 1 << log_size), _empty("factor", 1)
    output = scale(values[0], factor[0])
    return _kernel(SCALE, log_size, None, output, [values, factor], in_order=True)


@functools.lru_cache(maxsize=None)
def render_inner_product(log_rows: int) -> Kernel:
    """The kernel for the inner product of ``2^log_rows`` rows."""
    if log_rows not in INNER_PRODUCT_LOG_ROWS:
        raise ValueError(f"no inner product of 2^{log_rows} rows")
    rows = 1 << log_rows
    values, weights, carry = _empty("values", rows), _empty("weights", 4 * rows), _empty("carry", 4)
    output = inner_product(values[0], weights[0], carry[0])
    return _kernel(INNER_PRODUCT, log_rows, None, output, [values, weights, carry], in_order=True)


@functools.lru_cache(maxsize=None)
def render_blake2s_compress(log_rows: int) -> Kernel:
    """The kernel that compresses ``2^log_rows`` rows.

    One loop over the rows, with a row's eight words written out in it. The
    function takes its buffers in an order tinygrad chooses, which the
    kernel's arguments give, and the prover hands them over by role.

    Writing one takes about a second, and every pack has the same ones: what
    was written is kept for the rest of the process.
    """
    if not 0 <= log_rows <= 27:
        raise ValueError(f"no compression of 2^{log_rows} rows")
    rows = 1 << log_rows
    state = _empty("state", 8 * rows)
    message = [_empty(f"message_{word}", rows) for word in range(16)]
    parameters = _empty("parameters", 2)
    output = blake2s_compress_rows(state[0], [word for word, _ in message], parameters[0])
    # The output is rows by words. The words are the second axis of the
    # kernel's loops, and the only one where there is a single row.
    return _kernel(
        BLAKE2S_COMPRESS,
        log_rows,
        None,
        output,
        [state, *message, parameters],
        in_order=False,
        unrolled=1 if log_rows else 0,
    )


# ---------------------------------------------------------------------------
# A pack
# ---------------------------------------------------------------------------


def tinygrad_version() -> str:
    return metadata.version("tinygrad")


@functools.lru_cache(maxsize=None)
def render_pack() -> tuple[str, str]:
    """The two files of a pack: the source and the manifest, as text. Every
    pack is the same pack: no kernel depends on a model."""
    kernels = (
        [render_blake2s_compress(log_rows) for log_rows in BLAKE2S_LOG_ROWS]
        + [render_inner_product(log_rows) for log_rows in INNER_PRODUCT_LOG_ROWS]
        + [
            render(log_size, layer)
            for render in (render_evaluate_layer, render_interpolate_layer)
            for log_size in FFT_LOG_SIZES
            for layer in range(log_size)
        ]
        + [render_scale(log_size) for log_size in FFT_LOG_SIZES]
    )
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


def write_pack(directory: Path | str) -> Path:
    """Writes the kernel pack for the CPU into ``directory`` and returns it."""
    directory = Path(directory)
    source, manifest = render_pack()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SOURCE_FILE).write_text(source)
    (directory / MANIFEST_FILE).write_text(manifest)
    return directory
