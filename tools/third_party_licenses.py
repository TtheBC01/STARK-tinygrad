"""Writes LICENSES-THIRD-PARTY: the licenses of the Rust libraries that are
compiled into the prover, which the released wheel has to carry.

    uv run python tools/third_party_licenses.py [--check]

The libraries are the ones cargo says the prover links: not the ones used
only to build or test it. Most offer a choice of licenses, and one is chosen
for each. Its text is copied from the library's own source, since that is
where the copyright notice is; where the source has none, the license's
standard text is given. With ``--check`` nothing is written, and the exit
status says whether the file is up to date.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "LICENSES-THIRD-PARTY"
TARGET = "x86_64-unknown-linux-gnu"
#: In order of preference, with the files that may hold each one's text.
CHOICES = (
    ("MIT", ("LICENSE-MIT", "LICENSE")),
    ("Apache-2.0", ("LICENSE-APACHE", "LICENSE_A2", "LICENSE")),
    ("BSD-3-Clause", ("LICENSE",)),
    ("Zlib", ("LICENSE",)),
)

HEADER = """\
The prover in this package, stark-tinygrad-prover, is compiled from its own
source and from the libraries below. Each is used under the license named
here. Where a library offers a choice of licenses, one has been chosen.

It also contains the Rust standard library, which is used under the MIT
license: Copyright (c) The Rust Project Contributors.

Written by tools/third_party_licenses.py. Do not edit.
"""


def linked_crates(cargo: str) -> list[tuple[str, str, Path]]:
    """Name and version, license expression, and source directory of every
    library the prover links."""
    result = subprocess.run(
        [cargo, "tree", "--manifest-path", "prover/Cargo.toml", "--locked", "--target", TARGET]
        + ["--edges", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}|{l}"]
        # Whatever CARGO_TERM_COLOR says: the output is read here, not shown.
        + ["--color", "never"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr)
    registry = Path(cargo_home()) / "registry" / "src"
    crates = {}
    for line in result.stdout.splitlines():
        package, license = line.removesuffix(" (*)").split("|")
        name, version = package.split()[:2]
        if name == "stark-tinygrad-prover":
            continue
        folder = f"{name}-{version.removeprefix('v')}"
        sources = sorted(registry.glob(f"*/{folder}"))
        if not sources:
            raise SystemExit(f"the source of {folder} is not in {registry}")
        crates[folder] = (license, sources[0])
    return [(name, *crates[name]) for name in sorted(crates)]


def cargo_home() -> str:
    import os

    return os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))


def choose(name: str, expression: str, source: Path) -> tuple[str, str]:
    """The license a library is used under, and its text."""
    if " AND " in expression:
        raise SystemExit(f"{name} is under {expression}: all of it applies. Teach this script.")
    offered = {part.strip() for part in re.split(r" OR |/", expression)}
    for license, files in CHOICES:
        if license not in offered:
            continue
        for file in files:
            if (source / file).is_file():
                return license, (source / file).read_text(errors="replace")
    # No text in the source. Only Apache's has no notice of its own to miss.
    if "Apache-2.0" in offered:
        return "Apache-2.0", (ROOT / "LICENSE-APACHE").read_text()
    raise SystemExit(f"{name} is under {expression}, and no text was found for it")


def normalized(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\f", "").strip().splitlines())


def contents(cargo: str) -> str:
    by_text: dict[tuple[str, str], list[str]] = {}
    for name, expression, source in linked_crates(cargo):
        license, text = choose(name, expression, source)
        by_text.setdefault((license, normalized(text)), []).append(name)
    parts = [HEADER]
    for (license, text), names in sorted(by_text.items(), key=lambda item: item[1]):
        parts.append("=" * 78 + f"\n{license}: {', '.join(names)}\n" + "=" * 78 + f"\n\n{text}\n")
    return "\n".join(parts)


def main(arguments: list[str]) -> int:
    import shutil

    cargo = shutil.which("cargo") or str(Path(cargo_home()) / "bin" / "cargo")
    text = contents(cargo)
    if "--check" in arguments:
        return 0 if OUTPUT.is_file() and OUTPUT.read_text() == text else 1
    OUTPUT.write_text(text)
    print(f"wrote {OUTPUT.name}: {len(text):,} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
