"""Checks a proof that a language model wrote a reply to a prompt.

Step 4 of `docs/LANGUAGE_MODELS.md`. It needs three files and no model:

    python tools/verify_reply.py COMMITMENT.json STATEMENT.json PROOF.bin

``STATEMENT.json`` is what `tools/prove_smollm2.py` writes beside a proof:
``ids``, the token ids the model read; ``picks``, the token it picked at each
position; ``prompt`` and ``length``, how many tokens of the text are the
prompt and how many the text has; and ``first``, the token the text begins
with if the model holds its first position as constants, or null.

Two things make the reply the model's, and both are checked:

- the proof shows that the committed model, reading ``ids``, picks ``picks``;
- each token of the reply is the pick at the position before it.

The commitment is taken as it is: `python -m tinystark check-commitment` says
whether it is a given model's. How ids become text is outside the package.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

import tinystark as st


def main() -> None:
    commitment, statement_file, proof = (Path(arg) for arg in sys.argv[1:4])
    statement = json.loads(statement_file.read_text())
    ids = np.array(statement["ids"], dtype=np.int64)
    picks = np.array(statement["picks"], dtype=np.int64)
    prompt, length = int(statement["prompt"]), int(statement["length"])
    skipped = 0 if statement.get("first") is None else 1
    # The whole text: what the model read, after the token it does not read.
    text = ids.tolist() if not skipped else [statement["first"], *ids.tolist()]
    if not skipped < prompt < length <= len(text) or len(picks) != len(ids):
        raise SystemExit("the statement's prompt, length, ids and picks do not fit each other")
    stated = json.loads(commitment.read_text())
    last = stated["segments"][-1] if "segments" in stated else stated
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        accepted = st.verify(commitment, public_input=ids, public_output=picks, proof=proof)
    # The pick at position p of the text is for token p + 1.
    reply = range(prompt - 1, length - 1)
    picked = [int(picks[p - skipped]) == text[p + 1] for p in reply]
    verdict = {
        "the proof is accepted": bool(accepted),
        "the model chooses among": last["public_output"].get("vocab"),
        "reply tokens": len(picked),
        "each is the model's pick": all(picked),
        "the reply is the model's": bool(accepted) and all(picked),
        "parameters": stated["parameters"],
        "warnings": [str(w.message) for w in caught],
    }
    print(json.dumps(verdict, indent=1))
    sys.exit(0 if verdict["the reply is the model's"] else 1)


if __name__ == "__main__":
    main()
