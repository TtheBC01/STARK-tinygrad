# Packaging: the design of milestone 17

**Status: built.** The owner approved the proposal on December 15, 2026, with its four recommendations. [What differs as built](#what-differs-as-built) and [how to release](#how-to-release) are at the end; the rest is the proposal as approved.

## The goal

On a Linux machine with no Rust and no copy of this repository:

```bash
pip install <the package>
```

and then the README's example runs, proof included, from any folder.

Today that takes cloning the repository, installing rustup, building the prover and setting `PYTHONPATH`.

## What stands in the way

| Today | Change |
| --- | --- |
| No build tool is set up, so there is nothing to install | Add one: decision 1 |
| The package looks for the prover in this repository's `prover/target/release` | Look beside the installed package as well. `TINYSTARK_PROVER` still comes first, and a checkout still uses its own build |
| The prover builds only from inside `prover/`, where its toolchain and flags are found | Move `rust-toolchain.toml` and `.cargo/config.toml` to the repository's root. Building from `prover/` goes on working |
| The prover is built for the processor it is built on | Build the released one for x86-64-v3, which processors from about 2015 on have. On an older one, say so clearly and don't crash |
| tinygrad is pinned to a Git commit, which PyPI does not accept | Pin `tinygrad==0.14.0`, which is the same code |
| `pytest` is a dependency of the package itself | Make it a development dependency |
| Only Python 3.14 is allowed, and one exact numpy | Widen both: decision 2 |

## What was tried first

On December 15, 2026, in a scratch copy, with nothing added to the project:

- **The whole idea works.** A wheel put together by hand, the package plus the prover, is 1.6 MB. Installed in a fresh environment, it ran the README's example from an empty folder, and the proof was accepted. Its dependencies were borrowed from the project's environment, so installing those was not part of the trial.
- **A portable prover costs almost nothing.** Proving the trained ResNet-20, with the draft parameters, eight images in one call, the median of four runs:

  | Built for | Time an image | |
  | --- | --- | --- |
  | This processor, as now | 0.405 s | |
  | x86-64-v3 | 0.412 s | 2% slower |
  | Any x86-64 | 0.720 s | 78% slower |

  All three make the same proofs, byte for byte.
- **tinygrad 0.14.0 on PyPI is our pin.** All 228 files are identical to the installed ones.
- **The build works from the repository's root** once the toolchain file is there. With the file where it is now, it does not.
- **The prover needs glibc 2.34**, which Ubuntu 22.04, Debian 12 and later releases have.

## Decisions for the owner

1. **The build tool: maturin.** *Recommended.* It builds a Rust program and a Python package into one wheel. `ruff` ships its Rust program in a Python package this way. It is needed only to build the package, not to use it. It has not been run on this project yet, because it is a new dependency.
   - *hatchling* or *uv's own build tool* know nothing of Rust. We would write and maintain the part that builds the prover and labels the wheel for its platform.
   - *setuptools-rust* would work, and needs more setup for the same result.
2. **Python 3.12 to 3.14, and a range of numpy versions** in place of one. *Recommended.* An exact numpy pin makes the package hard to install beside anything else. The numpy we use needs Python 3.12. CI would test the oldest and newest of each, and that decides the range. tinygrad stays at exactly 0.14.0, because the package relies on its internals in one place.
3. **Publish on GitHub first, and on PyPI later.** *Recommended.* A GitHub release holds the wheel, and people install it from its link. PyPI gives the short `pip install stark-tinygrad`, but a version published there can never be replaced, and it invites people who have not read the README. The name was free on December 15, 2026, and so was `tinystark`, the project's name now, on December 22. It would need a PyPI account of the owner's, and approval of its own.
4. **A warning when proofs are made with the default parameters.** *Recommended.* The default, `insecure-test`, makes proofs that can be forged. In this repository that is hard to miss. In an installed package it is not. `st.setup` would warn unless the parameters are named.

## What it would not change

No constraint, no proof, no file format and no change to the quantization spec. Working in the repository stays as it is: `uv sync`, `uv run pytest` and the examples.

## Building it

| Step | Work |
| --- | --- |
| 1 | Move the two Rust configuration files; find an installed prover; check the processor |
| 2 | `pyproject.toml`: maturin, the dependencies, the license files, version `0.1.0a1` |
| 3 | The licenses of the Rust libraries that are compiled into the prover, in the wheel. There are about a hundred, all under permissive licenses, and most ask for their notice to be kept |
| 4 | The warning about the default parameters |
| 5 | CI: build the wheel, install it on a runner with no copy of the repository and no Rust, and run the README's example, on the oldest and newest Python |
| 6 | A release workflow, started by hand, that puts the wheel on a GitHub release |
| 7 | The README's instructions |

**Exit test.** On a clean CI runner, with Rust removed and from an empty folder, the wheel and its dependencies install with `pip` and the README's example is proved and verified, on the oldest and newest Python supported.

This adds one CI job on the standard runners. It needs no long test runs: the prover's code does not change.

## What differs as built

- **The processor is not checked ahead of time.** If the prover is stopped for using an instruction the processor lacks, the package says so and how to build one that runs. That needs no list of processor features to be kept right. It also mends a fault: `st.verify` took any end of the program but success for a proof that is not accepted, and would have said so of a good proof.
- **The range of numpy is from 2.0.** CI tests the oldest Python with it, on the tests of the arithmetic and the quantizer and on the README's examples.
- **The repository's own environment is unchanged.** uv still takes tinygrad from its commit there, and the lock file still has numpy 2.5.5. `.python-version` keeps it on Python 3.14.
- **A copy of the repository never uses an installed prover**, which could be of another version. It says to build one.
- **The README's examples are run from the wheel's own description**, so the machine that tests it needs no copy of the repository.

## How to release

1. Set the version in `pyproject.toml` and in `python/tinystark/__init__.py`, which a test keeps alike, and in the README's install command. Merge that.
2. On GitHub, under Actions, run the workflow "Release" on `main`. It builds the wheel, tests it as CI does, and makes a pre-release with the wheel attached. It refuses a version that is released already.

Never attach a wheel built on your own machine: the prover in it contains the paths it was built in, your user name among them.

## Not in this milestone

- **macOS, Windows and ARM.** Nothing here has been run on them. Elsewhere `pip` would try to build from source, which needs rustup.
- **A smaller package for verifying only**, for people who check proofs and never make them. It is worth doing later: the verifier needs neither tinygrad nor the prover's code.
- **Publishing on PyPI**, as decision 3 says.
