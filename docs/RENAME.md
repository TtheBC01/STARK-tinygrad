# Renaming stark-tinygrad to tinystark: a plan

Written on 2026-12-22, from a search of the repository at `848fd0f`. The owner approved it the same day
with the recommended answer to each of the [decisions](#decisions-for-the-owner).
[Step 1](#step-1-done), [step 2](#step-2-done) and [step 3](#step-3-done) are done. [Step 4](#step-4-ready-to-release),
the release, is ready: what is left is to run it.

## Step 1, done

On 2026-12-22. The name was free on PyPI and crates.io. GitHub has a few small hobby projects of the
same or a similar name.

- **Renamed**: the package, the crate and the program, the five environment variables, the format
  strings, the four stored models' `model.json`, both CI workflows and the code in the README. A
  comparison of every changed line found only the name, the new test, and the project's place in the
  two lock files. No dependency's version moved.
- **Refused**: `test_files_from_before_the_project_was_renamed_are_refused` puts each old string back.
  The prover's setup refuses the model, the verifier the commitment, and the package's reader the
  spec.
- **Formatting**: `cargo fmt` moved two imports and joined one line, since the new name is shorter and
  sorts elsewhere. That was found after step 2, and the Rust tests were run again.
- **Tests**: 1,668 Python tests and 435 Rust tests pass. 29 Python tests are skipped: 24 too slow on the
  emulator, three that need Pillow, and two that stand for the Rust tests, which were run by
  themselves. One Rust test is ignored, as before: it needs an archive of several gigabytes.
- **Left for step 3**: the documents, and the README's link to the `v0.1.0a1` wheel, which goes with step 4.

## Step 2, done

On 2026-12-22.

- **Commitments differ only in the names.** Four stored models and Laya's 31-segment chain at 512
  tokens were set up before and after, with the `unreviewed-draft-1` parameters. Every root, table
  and size is the same. Laya's commitment differs in 63 places, all of them one of the strings: two
  for each segment, and the chain's own.
- **The wheel works by itself.** Built as CI builds it, and installed in a new environment with Python
  3.14, it imports as `tinystark`, finds its own `tinystark-prover`, and runs the README's three
  examples from an empty folder. `import stark_tinygrad` fails there. CI also tries Python 3.12.
- **The old name is left in three places outside `docs/`**: the test that refuses the old strings, on
  two lines, and the README's link to the `v0.1.0a1` wheel.
- **Laya's saved model** has the new strings, so it does not have to be quantized again. The old
  commitment is kept beside the two 512-token proofs.

## Step 3, done

On 2026-12-22.

- **The documents.** The README, `DESIGN.md`, `PACKAGING.md` and `QUANTIZER.md` use the new name, and so
  do the two commands in `NOTES.md` and `SOUNDNESS_AUDIT.md` that a reader would copy. `NOTES.md` and
  `DECISIONS.md` say at the top that their earlier entries use the old one. Until step 4, the README
  says that the released wheel installs as `stark_tinygrad`.
- **GitHub.** The repository is `TtheBC01/tinystark`. The old address leads to the new one for the
  page, a pull request, the release's wheel and `git`, each tried once. The branch protection on
  `main` still names the same two jobs.
- **Not added then**: the line saying the project is independent of tinygrad's makers and of StarkWare.
  The owner confirmed it afterwards, and step 4 adds it.

## Step 4, ready to release

On 2026-12-22.

- **The version is `0.1.0a2`**, in `pyproject.toml`, the package and `uv.lock`.
- **The README** installs the new wheel and no longer marks what `v0.1.0a1` lacked. It says what to do
  with that older release, and that the project is independent of tinygrad's makers and of StarkWare.
- **Tried here**: a wheel built as CI builds it has the file name the README links to. In a new
  environment with Python 3.14 it ran the README's three examples from an empty folder. CI's wheel is
  the one released, not this one.
- **Not run again**: the full suites, since only the version and documents changed after step 2. CI
  runs them.
- **Left**: merge this, then run the "Release" workflow on `main`, which needs the owner's go-ahead.
  Between the two, the README's install link leads nowhere, so they should be close together.

## The short version

The old name is in 102 files. Almost all of it is mechanical: a package, a program, some environment
variables and links. Two things are not:

1. **The name is inside the file formats.** `model.json` and `commitment.json` carry
   `stark-tinygrad-air/m26` and `stark-tinygrad-quant-v0` or `-v1`. The prover refuses any other
   string, and both are bound into every proof. Changing them makes every existing commitment and
   proof invalid, though no constraint changes.
2. **The released wheel keeps the old name.** `v0.1.0a1` installs `stark_tinygrad`. Once the README
   says `import tinystark`, its install command gives a package that its examples cannot import, until
   there is a new release.

It is a cheap time to do it. The project has one pre-release, is not on PyPI, and its repository has
no forks. Commitments and proofs made with `v0.1.0a1` are refused by today's prover anyway: it wrote
`m14`, and this one reads `m26`.

## What changes

| Now | After | Where |
| --- | --- | --- |
| `stark-tinygrad`, the package | `tinystark` | `pyproject.toml`, `uv.lock`, `wheel.yml` |
| `import stark_tinygrad as st` | `import tinystark as st` | `python/`, tests, examples, tools, documents |
| `python/stark_tinygrad/` | `python/tinystark/` | moved with `git mv`, so its history follows |
| `stark-tinygrad-prover`, the crate and the program | `tinystark-prover` | `prover/Cargo.toml`, `Cargo.lock`, `bridge.py`, tests |
| `STARK_TINYGRAD_PROVER` and four others | `TINYSTARK_PROVER` and so on | `bridge.py`, tests, both CI workflows |
| `stark-tinygrad-air/m26` | `tinystark-air/m26` | `model.rs`, `export.py`, four stored models, tests |
| `stark-tinygrad-quant-v0`, `-v1` | `tinystark-quant-v0`, `-v1` | `model.rs`, `quant.py`, four stored models, tests |
| `github.com/TtheBC01/STARK-tinygrad` | `github.com/TtheBC01/tinystark` | GitHub, the README, `pyproject.toml` |
| "The stark-tinygrad contributors" | "The tinystark contributors" | `LICENSE-MIT` |

`st` stays the short name in code.

## What does not change

- **Any constraint, the proof format, the schema version or the quantization spec's rules.** The
  arithmetizer stays at `m26` because the constraints are the same; only the word before it changes.
- **Dated records.** `DECISIONS.md`, the reports in `NOTES.md`, `SOUNDNESS_AUDIT.md` and the finished
  plans say what was true on their day. An audit of `stark-tinygrad-air/m21` was of that. They keep
  the old strings, and `NOTES.md` gets a line that says so. Commands and code that a reader would
  copy are updated wherever they are.
- **Old tags, commits, pull requests and the `v0.1.0a1` release.**
- **CI's job names.** The branch protection on `main` requires two of them by name.

## Steps

Each ends with a report, as usual.

**1. The code and the formats**, on a new branch from `main`.
- Rename the package, the crate, the program, the variables and the format strings.
- Rewrite the two strings in the four stored `model.json` files. Their weights do not change.
- Regenerate `uv.lock`, `Cargo.lock` and `LICENSES-THIRD-PARTY` with their own tools, and check that
  no dependency's version moves.
- A negative test: a `model.json` and a commitment with the old strings are refused.

**2. The checks.**
- **Nothing but the name changed in a commitment.** Set up a stored model before and after. The two
  `commitment.json` files must differ only in the two strings, with the same root.
- The Rust tests and the full Python suite.
- A wheel built and installed in a clean environment, which imports `tinystark`, finds
  `tinystark-prover` and runs the README's examples.
- A search for the old name. Every place left must be a dated record or a link to `v0.1.0a1`.

**3. The documents and GitHub.**
- The README, `DESIGN.md` and `PACKAGING.md`. The README's top says the project was called
  stark-tinygrad, and that the `v0.1.0a1` wheel still installs under that name.
- Rename the repository on GitHub, then point `origin` at it. GitHub redirects the old address for
  links, clones and release downloads, so nothing breaks in between.
- One pull request, merged when CI passes.

**4. A release, `0.1.0a2`**, the first named tinystark. The README's install command changes to it.
It also brings chains, text encoders, 16-bit tensors and padding, which `v0.1.0a1` does not have.

**The cost in CI** is one run for the pull request, one for `main` after the merge, and one for the
release.

## What to do on this machine

- **Laya's saved model** outside the repository took 18 minutes to quantize. Changing the two strings
  in its `model.json` keeps it. Its chain is set up again in about 100 seconds. The two 512-token
  proofs no longer verify with the renamed prover, as with any change to these strings. The figures
  stand.
- **The folder `~/code/STARK-tinygrad`** can keep its name: nothing in the code reads it. Renaming it
  breaks the virtual environment and makes the prover build again. The assistant's saved
  notes are filed under the folder's path, so they would have to be moved as well. If it is
  wanted, it is best done last, outside a session.

## Exit test

- `import tinystark as st` works from the repository and from an installed wheel, and every README
  example runs as written.
- Commitments differ from the old ones only in the two strings, and files with the old strings are
  refused.
- The full suites pass, and the search finds the old name only in dated records and links to the old
  release.
- The old GitHub address leads to the new one.

## Risks and things not known

- **The name drops "tinygrad"**, which says what the project is for. The description under it has to:
  "STARK proofs that a quantized tinygrad model was run correctly".
- **It may read as official.** "tiny" is how tinygrad's makers name their products, and STARKs are
  closely tied to StarkWare. A line in the README saying the project is independent of both would settle it, if
  the owner confirms it is so.
- **GitHub's redirect ends** if a repository is ever made again under the old name.
- **Anyone using `v0.1.0a1`** has to uninstall it and change their imports. pip sees two unrelated
  packages.

## Decisions for the owner

1. **May the name be looked up** on PyPI and GitHub before step 1? *Recommended.* Changing it again
   later would cost another round of all this.
2. **The strings in the file formats: rename them, or freeze them?** *Recommended: rename them now*, while
   no outside commitment depends on them. Keeping them would leave the old name in every file users
   publish. This is a file format change, so it needs approval of its own.
3. **Should the old names keep working for a while**, as an import or a variable that warns?
   *Recommended: no.* There is one pre-release, and a second way in has to be tested and later removed.
4. **The release in step 4: part of this, or later?** *Recommended: part of this*, so that the README's
   install command and its examples agree. Running the release needs its own go-ahead when it comes.
