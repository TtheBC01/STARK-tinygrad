"""Has a quantized language model write its reply to a prompt.

Step 4 of `docs/LANGUAGE_MODELS.md`. The model ends in an argmax: at each
position its output is the token it picks to come next. A reply is that pick
taken again and again, which is what a proof of the reply then says the model
did.

    DEV=CUDA python tools/reply_smollm2.py QUANTIZED_DIR PROMPTS.json TEXTS.json --first 1 --stop 2

This file reads nothing from the repository: it needs `tinystark` and numpy,
as someone who installed the wheel has them. ``QUANTIZED_DIR`` is what
`Quantized.save` wrote. ``PROMPTS.json`` is a list of prompts, each a list of
token ids, with whatever the model's chat template puts around a question:
how text becomes ids is outside the package. ``TEXTS.json`` is what
`tools/prove_smollm2.py` reads: for each prompt ``{"ids": [...], "prompt":
n}``, the prompt and the reply, and how many of the ids are the prompt.

A token at a time: the model reads the text so far, filled to its length with
``--fill``, and its pick at the text's last position is the next token. No
position of this model reads a later one, so the filling changes nothing
before it. The reply ends with the ``--stop`` token, which is kept as its
last, or when the text is as long as the model.

``--first`` is for a model that holds the first position as constants, as
`examples/smollm2.py` does: the token every text begins with, which the model
does not read.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tinystark as st


def replies(quantized, prompts: list[list[int]], *, first: int | None, stop: int | None, fill: int) -> list[dict]:
    """Each prompt with the reply the model writes to it, as
    ``{"ids": [...], "prompt": n}``."""
    description = quantized.description
    if description.choices is None:
        raise SystemExit("the model does not end in an argmax: its output is scores, not the token it picks")
    tokens = int(np.prod(description.input_shape))
    # How many of a text's first tokens the model does not read.
    skipped = 0 if first is None else 1
    longest = tokens + skipped
    texts = np.full((len(prompts), longest), fill, dtype=np.int32)
    lengths = []
    for n, prompt in enumerate(prompts):
        if not skipped < len(prompt) < longest:
            raise SystemExit(f"prompt {n}: {len(prompt)} ids leave no room in a model of {longest}")
        if skipped and prompt[0] != first:
            raise SystemExit(f"prompt {n} does not begin with token {first}")
        texts[n, : len(prompt)] = prompt
        lengths.append(len(prompt))
    writing = [True] * len(prompts)
    while any(writing):
        # One pass over every text. The pick at position p of what the model
        # reads is the token for the place after it.
        picks = quantized.evaluate(quantized.to_input(np.ascontiguousarray(texts[:, skipped:])), batch=len(prompts))
        picks = picks.reshape(len(prompts), tokens)
        for n in range(len(prompts)):
            if not writing[n]:
                continue
            token = int(picks[n, lengths[n] - 1 - skipped])
            texts[n, lengths[n]] = token
            lengths[n] += 1
            writing[n] = token != stop and lengths[n] < longest
    return [
        {"ids": texts[n, : lengths[n]].tolist(), "prompt": len(prompt)} for n, prompt in enumerate(prompts)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("quantized")
    parser.add_argument("prompts")
    parser.add_argument("texts")
    parser.add_argument("--first", type=int, help="the token every text begins with, which the model does not read")
    parser.add_argument("--stop", type=int, help="the token a reply ends with")
    parser.add_argument("--fill", type=int, default=2, help="the id a short text is filled with")
    args = parser.parse_args()

    start = time.time()
    quantized = st.load_quantized(args.quantized)
    prompts = json.loads(Path(args.prompts).read_text())
    texts = replies(quantized, prompts, first=args.first, stop=args.stop, fill=args.fill)
    Path(args.texts).write_text(json.dumps(texts))
    written = [len(text["ids"]) - text["prompt"] for text in texts]
    print(json.dumps({"prompts": len(prompts), "reply tokens": written, "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
