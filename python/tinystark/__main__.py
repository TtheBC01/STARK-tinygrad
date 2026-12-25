"""Command line.

    python -m tinystark check-commitment <commitment.json> <model dir>

Computes the commitment of the model in a directory again, from its
``model.json``, ``weights.npz`` and ``wiring.npz``, and compares it with a
published one. Exit status 0: it is that model's. 1: it is not. 2: there is
no answer, because a file is missing or setup refuses the model.

    python -m tinystark kernels <pack dir> [--log-sizes 5-22] [--threads N]

Has tinygrad write the kernels of the prover's tinygrad backend for the CPU
into a kernel pack: the hashing, and the FFT at each of the sizes given. See
``tinystark.kernels``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bridge import ProverError, commitment_differences


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tinystark")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check-commitment", help="check that a commitment is the one of a model"
    )
    check.add_argument("commitment", type=Path, help="the published commitment.json")
    check.add_argument("model_dir", type=Path, help="the directory with the model's files")
    kernels = commands.add_parser(
        "kernels", help="write the kernels of the prover's tinygrad backend, for the CPU"
    )
    kernels.add_argument("pack_dir", type=Path, help="the directory to write the pack into")
    kernels.add_argument(
        "--log-sizes",
        help="column sizes to write the FFT for, as powers of two, such as 5-22 or 5,8,12",
    )
    kernels.add_argument(
        "--threads", type=int, help="parts a large kernel's work may be cut into (default: tinygrad's)"
    )
    args = parser.parse_args(arguments)
    if args.command == "kernels":
        return write_kernels(args)
    try:
        differences = commitment_differences(args.commitment, args.model_dir)
    except (OSError, ValueError, ProverError) as error:
        print(f"no answer: {error}", file=sys.stderr)
        return 2
    if differences:
        print(f"DIFFERENT: not this model's commitment. They differ in: {', '.join(differences)}")
        return 1
    print("SAME: this is the model's commitment.")
    return 0


def write_kernels(args: argparse.Namespace) -> int:
    # tinygrad is read only by the command that needs it.
    from . import kernels

    try:
        sizes = kernels.parse_log_sizes(args.log_sizes) if args.log_sizes else []
    except ValueError as error:
        print(f"no pack written: {error}", file=sys.stderr)
        return 2
    pack = kernels.write_pack(args.pack_dir, sizes, args.threads)
    hashing = len(kernels.BLAKE2S_LOG_ROWS)
    fft = f", {sum(sizes)} for the FFT at 2^{sizes[0]} to 2^{sizes[-1]}" if sizes else ""
    print(f"wrote {hashing} kernels for hashing{fft} into {pack}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
