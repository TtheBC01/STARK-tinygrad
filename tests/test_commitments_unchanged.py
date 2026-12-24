"""The commitments of four small models, as the prover made them when the
arithmetizer took its name.

A change that leaves the arithmetizer's name as it is must leave every
commitment as it is: a commitment is what a proof is checked against, and one
made by an earlier prover of the same name has to stay good. The file in
`tests/data` was written by the prover that first had the name
`tinystark-air/m27`, the one that took the argmax (`docs/LANGUAGE_MODELS.md`,
step 3). Before it was written, that prover's commitments of the first three
models were compared with those of release 0.1.0a2, under `m26`: they were
the same but for the name.

When the arithmetizer's name moves, the commitments may change, and the file
is written again by the new prover:

    TINYSTARK_PROVER=path/to/tinystark-prover python tests/test_commitments_unchanged.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

import tinystark as st
from tinystark import quant as Q

GOLDEN = Path(__file__).parent / "data" / "commitments_m27.json"


def pattern(shape, low: int, high: int, dtype, step: int = 37) -> np.ndarray:
    """Integers from ``low`` to ``high`` in a fixed order, with both ends
    among them: no random generator, so that they are the same everywhere."""
    count = int(np.prod(shape))
    values = [low + (k * step + 11) % (high - low + 1) for k in range(count)]
    values[:2] = [low, high]
    return np.array(values, dtype=dtype).reshape(shape)


def models() -> dict:
    """Each model as (a function, its input's shape, where to cut it)."""
    conv = Q.ConvParams(pattern((4, 1, 3, 3), -128, 127, np.int8), pattern(4, -900, 900, np.int32), 9, padding=(1, 1), groups=2)
    hidden = Q.LinearParams(pattern((6, 16), -128, 127, np.int8, 41), pattern(6, -3000, 3000, np.int32), 10)
    last = Q.LinearParams(pattern((3, 6), -128, 127, np.int8, 43), pattern(3, -50, 50, np.int32), 7)

    def int8(x):
        h = st.max_pool2d(st.conv2d(x, conv), 2)
        return st.linear(st.linear(st.flatten(h), hidden), last)

    widen = Q.ConvParams(pattern((2, 2, 1, 1), -128, 127, np.int8), np.zeros(2, np.int32), 1, bits=12)
    narrow = Q.ConvParams(pattern((2, 2, 1, 1), -128, 127, np.int8, 41), np.zeros(2, np.int32), 9, input_bits=12)

    def wide_tensors(x):
        return st.conv2d(st.conv2d(x, widen), narrow)

    picked = Q.ArgmaxParams(pattern((5, 4), -2048, 2047, np.int16, 43), pattern(5, -700, 700, np.int32), weight_bits=12)

    def argmax(x):
        return st.argmax(st.conv2d(x, conv), picked)

    return {
        # A model that ends in an argmax, with weights of 12 bits.
        "argmax": (argmax, (2, 4, 4), None),
        "int8": (int8, (2, 4, 4), None),
        "wide tensors": (wide_tensors, (2, 2, 2), None),
        # The first model again, as a chain cut after its pooling.
        "chain": (int8, (2, 4, 4), 1),
    }


def commitments(prover: st.Prover, directory: Path) -> dict:
    made = {}
    for name, (model, shape, cut) in models().items():
        description = st.export(model, shape)
        if cut is not None:
            description = st.segment(description, cuts=[st.cuts(description)[cut]])
        where = directory / name.replace(" ", "-")
        made[name] = json.loads(st.setup(description, where, parameters="insecure-test", prover=prover).read_text())
    return made


def test_each_commitment_is_what_the_released_prover_made(prover_binary, tmp_path):
    golden = json.loads(GOLDEN.read_text())
    made = commitments(st.Prover(prover_binary), tmp_path)
    assert set(made) == set(golden["commitments"])
    for name, commitment in made.items():
        assert commitment == golden["commitments"][name], name
    # They are of the three specs: only the argmax's model has a wide weight.
    assert made["argmax"]["quantization"] == "tinystark-quant-v2"
    assert made["int8"]["quantization"] == "tinystark-quant-v0"
    assert made["wide tensors"]["quantization"] == "tinystark-quant-v1"
    assert made["chain"]["quantization"] == "tinystark-quant-v0"


def test_the_file_is_of_the_arithmetizer_now(prover_binary, tmp_path):
    """Read from a commitment, since nothing else says the name in Python."""
    golden = json.loads(GOLDEN.read_text())
    made = commitments(st.Prover(prover_binary), tmp_path)
    assert made["int8"]["arithmetizer"] == golden["arithmetizer"], "the name moved: write the file again"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        made = commitments(st.Prover(Path(os.environ["TINYSTARK_PROVER"])), Path(tmp))
    contents = {"written_by": sys.argv[1], "arithmetizer": made["int8"]["arithmetizer"], "commitments": made}
    GOLDEN.write_text(json.dumps(contents, indent=1) + "\n")
    print(f"wrote {GOLDEN}")
