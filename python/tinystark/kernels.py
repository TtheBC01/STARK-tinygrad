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

So far there is one operation, for the CPU: a layer of the circle FFT over
M31 that the proof library calls ``evaluate``. A kernel is for one size, so
there is one for each layer of each size asked for.

    python -m tinystark kernels <pack dir> --log-sizes 5-22
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from tinygrad import Tensor, dtypes

FORMAT = "tinystark-kernels/1"
SOURCE_FILE = "kernels.c"
MANIFEST_FILE = "kernels.json"

# The field: integers modulo 2^31 - 1.
P = (1 << 31) - 1

# The smallest size with layers of the general shape. The proof library does
# the two smaller ones by hand, and so does the prover.
MIN_LOG_SIZE = 3
MAX_LOG_SIZE = 30

EVALUATE_LAYER = "evaluate_layer"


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

    ``launches`` is how many times the function is called to do the whole of
    its work. Where it is more than one, tinygrad cut the work into that many
    parts for as many threads, and the function takes the part's number as a
    last ``int`` argument: every part must be run, in any order or at once.
    """

    operation: str
    log_size: int
    layer: int
    function: str
    launches: int
    takes_part: bool
    arguments: tuple[Argument, ...]
    source: str

    def as_json(self) -> dict:
        return {
            "operation": self.operation,
            "log_size": self.log_size,
            "layer": self.layer,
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


def _render(output: Tensor, inputs: list[Tensor], renderer, threads: int | None):
    """The one kernel that computes ``output`` from ``inputs``, as source.

    These are the steps tinygrad takes to make a program of a kernel, without
    the last, which hands the source to the device's compiler: no compiler
    and no device is needed to write a pack. Returns the program's
    description and its source.
    """
    from tinygrad.codegen import do_linearize, full_rewrite_to_sink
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
        # The output's buffer first, then the inputs in the order given.
        if len(buffers) != 1 + len(inputs) or any(
            buffer is not tensor.uop.base for buffer, tensor in zip(buffers[1:], inputs)
        ):
            raise RuntimeError("the kernel's buffers are not the output and then the inputs")
        sink = full_rewrite_to_sink(ast, renderer, optimize=ast.tag is None)
        info = ProgramInfo.from_sink(sink, renderer.target)
        program = do_linearize(renderer, UOp(Ops.PROGRAM, src=(sink,), arg=info), sink)
        source = renderer.render(list(program.src[1].src))
    count = len(buffers)
    if info.globals != tuple(range(count)) or info.outs != (0,) or info.ins != tuple(range(1, count)):
        raise RuntimeError(f"unexpected buffers: {info.globals}, {info.outs}, {info.ins}")
    return info, source


def render_evaluate_layer(log_size: int, layer: int, threads: int | None = None) -> Kernel:
    """The kernel for one layer of ``evaluate`` at one size, as C for the CPU."""
    if not MIN_LOG_SIZE <= log_size <= MAX_LOG_SIZE or not 0 <= layer < log_size:
        raise ValueError(f"no layer {layer} of size 2^{log_size}")
    n = 1 << log_size
    values = Tensor.empty(n, dtype=dtypes.int32, device="CPU")
    twiddles = Tensor.empty(n >> (layer + 1), dtype=dtypes.int32, device="CPU")
    output = evaluate_layer(values, twiddles, log_size, layer)
    info, source = _render(output, [values, twiddles], _c_renderer(threads), threads)

    parts = [variable.expr for variable in info.vars]
    if parts not in ([], ["core_id"]):
        raise RuntimeError(f"unexpected variables: {parts}")
    launches = int(info.global_size[0])
    if tuple(info.global_size[1:]) != (1, 1) or (launches > 1) != bool(parts):
        raise RuntimeError(f"unexpected launch sizes: {info.global_size} with {parts}")

    function = f"tinystark_{EVALUATE_LAYER}_{log_size}_{layer}"
    opening = f"void {info.function_name}("
    if source.count(opening) != 1:
        raise RuntimeError(f"{info.function_name} is not defined once in its source")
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
        source=source.replace(opening, f"void {function}(").strip() + "\n",
    )


# ---------------------------------------------------------------------------
# A pack
# ---------------------------------------------------------------------------


def tinygrad_version() -> str:
    return metadata.version("tinygrad")


def render_pack(log_sizes: list[int], threads: int | None = None) -> tuple[str, str]:
    """The two files of a pack with ``evaluate``'s layers at each size:
    the source and the manifest, as text. The same request gives the same
    text."""
    sizes = sorted(set(log_sizes))
    kernels = [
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


def write_pack(directory: Path | str, log_sizes: list[int], threads: int | None = None) -> Path:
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
