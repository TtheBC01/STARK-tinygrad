"""Proves one pass of a quantized language model over a prompt and its reply.

Step 2 of `docs/LANGUAGE_MODELS.md`: what the package can prove of SmolLM2,
and what it costs. The model's output is its int8 scores at every position,
so the statement is weak: it does not say which token the model picks, and
in int8 the largest score is often tied.

    DEV=CUDA python tools/prove_smollm2.py QUANTIZED_DIR TEXTS.json WORK_DIR OUT.json --first 1

This file reads nothing from the repository: it needs `tinystark` and numpy,
as someone who installed the wheel has them. ``QUANTIZED_DIR`` is what
`Quantized.save` wrote. ``TEXTS.json`` is a list of texts, each
``{"ids": [...], "prompt": n}``: the token ids of a prompt and its reply, and
how many of them are the prompt. How text became ids is outside the package.
A text shorter than the model's length is filled with ``--fill``: no position
of this model reads a later one, so the filling changes nothing before it.

``--first`` is for a model that holds the first position as constants, as
`examples/smollm2.py` does: the token every text begins with, which the model
does not read. A text must begin with it, and the model is given the rest.
Without it the model is given the whole text.

``WORK_DIR`` keeps the chain's files, the runs and the proofs. A proof that
is already there and accepted is not made again.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

import tinystark as st


def peak_children_gb() -> float:
    """The largest resident memory of any process this one has waited for."""
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20


def directory_bytes(directory: Path) -> int:
    return sum(f.stat().st_size for f in Path(directory).rglob("*") if f.is_file())


def top_tokens(scores: np.ndarray, ids: np.ndarray, prompt: int, length: int, skipped: int) -> dict:
    """What the int8 scores say at the reply's positions. ``ids`` is the
    whole text. ``scores`` is vocabulary by the positions the model computes,
    which are the text's but for its first ``skipped``; the score at
    position p of the text is for token p + 1."""
    positions = range(prompt - 1, length - 1)
    among = alone = 0
    tied = []
    for p in positions:
        column = scores[:, p - skipped]
        largest = np.flatnonzero(column == column.max())
        tied.append(int(len(largest)))
        among += int(ids[p + 1] in largest)
        alone += int(len(largest) == 1 and largest[0] == ids[p + 1])
    return {
        "reply positions": len(positions),
        "reply's token has the largest score": among,
        "and no other token has it": alone,
        "tokens sharing the largest score, median": float(np.median(tied)) if tied else None,
        "tokens sharing the largest score, most": max(tied, default=None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("quantized")
    parser.add_argument("texts")
    parser.add_argument("work")
    parser.add_argument("out")
    parser.add_argument("--max-elements", type=int, default=10_000_000, help="the README's way to cut a chain")
    parser.add_argument("--parameters", default="unreviewed-draft-1")
    parser.add_argument("--fill", type=int, default=2, help="the id a short text is filled with")
    parser.add_argument("--first", type=int, help="the token every text begins with, which the model does not read")
    parser.add_argument("--setup-only", action="store_true", help="stop once the chain is set up")
    args = parser.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    result: dict = {"tinystark": st.__version__, "parameters": args.parameters, "max_elements": args.max_elements}
    if args.first is not None:
        result["the first token, which the model does not read"] = args.first

    def save() -> None:
        Path(args.out).write_text(json.dumps(result, indent=1))

    def lap(what: str, start: float, into: dict | None = None) -> None:
        seconds = (result if into is None else into).setdefault("seconds", {})
        seconds[what] = round(time.time() - start, 1)
        print(f"{what}: {seconds[what]} s", flush=True)
        save()

    start = time.time()
    quantized = st.load_quantized(args.quantized)
    lap("load the quantized model", start)
    description = quantized.description
    tokens = int(np.prod(description.input_shape))
    result["model"] = {
        "operations": len(description.ops),
        "tokens": tokens,
        "vocabulary": description.vocab,
        "widths": {str(b): sum(v == b for v in description.bits.values()) for b in sorted(set(description.bits.values()))},
        "quantization": description.spec_id,
    }

    chain = st.segment(description, max_elements=args.max_elements)
    result["chain"] = {
        "segments": len(chain.segments),
        "operations in each": [len(part.ops) for part in chain.segments],
        "elements in each": list(chain.elements),
        "boundary widths": [part.input_bits for part in chain.segments[1:]],
    }
    save()
    print(json.dumps(result["chain"]), flush=True)

    model_dir = work / "model"
    prover = st.Prover()
    start = time.time()
    commitment = st.setup(chain, model_dir, parameters=args.parameters, prover=prover)
    lap("setup", start)
    result["files"] = {"model directory, bytes": directory_bytes(model_dir), "commitment, bytes": commitment.stat().st_size}
    result["peak of the setup process, GB"] = round(peak_children_gb(), 1)
    save()
    if args.setup_only:
        print(json.dumps(result, indent=1))
        return

    texts = json.loads(Path(args.texts).read_text())
    result["texts"] = []
    made = []
    # How many of a text's first tokens the model does not read.
    skipped = 0 if args.first is None else 1
    for n, text in enumerate(texts):
        length, prompt = len(text["ids"]), int(text["prompt"])
        if not skipped < prompt < length <= tokens + skipped:
            raise SystemExit(
                f"text {n}: a prompt of {prompt} and {length} ids do not fit a model of {tokens + skipped}"
            )
        if skipped and text["ids"][0] != args.first:
            raise SystemExit(f"text {n} does not begin with token {args.first}")
        whole = np.full(tokens + skipped, args.fill, dtype=np.int32)
        whole[:length] = text["ids"]
        # What the model reads, and what a proof's public input is.
        ids = np.ascontiguousarray(whole[skipped:])
        entry: dict = {"length": length, "prompt": prompt}
        result["texts"].append(entry)

        start = time.time()
        ints = quantized.evaluate(quantized.to_input(ids[None]))[0]
        lap("one pass of the integer model", start, entry)
        run_dir = work / f"run{n}"
        start = time.time()
        y = st.run_chain(chain, quantized.to_input(ids), run_dir).numpy()
        lap("run the chain", start, entry)
        if y.reshape(-1).tolist() != ints.reshape(-1).tolist():
            raise SystemExit(f"text {n}: the chain's output is not the model's")
        entry["run directory, bytes"] = directory_bytes(run_dir)
        entry["scores"] = top_tokens(y.reshape(description.vocab, tokens), whole, prompt, length, skipped)

        start = time.time()
        proof = st.prove_chain(model_dir, run_dir, prover=prover)
        lap("prove", start, entry)
        entry["proof bytes"] = proof.stat().st_size
        entry["peak of a prover process so far, GB"] = round(peak_children_gb(), 1)

        start = time.time()
        accepted = st.verify(commitment, public_input=ids, public_output=y, proof=proof, prover=prover)
        lap("verify", start, entry)
        # The statement with one thing changed: a score, and a token of the reply.
        wrong_output = y.copy().reshape(-1)
        wrong_output[0] += 1 if wrong_output[0] < 100 else -1
        wrong_input = ids.copy()
        at = prompt - skipped
        wrong_input[at] = (wrong_input[at] + 1) % description.vocab
        entry["verified"] = {
            "accepted": bool(accepted),
            "another score refused": not st.verify(
                commitment, public_input=ids, public_output=wrong_output, proof=proof, prover=prover
            ),
            "another reply token refused": not st.verify(
                commitment, public_input=wrong_input, public_output=y, proof=proof, prover=prover
            ),
        }
        made.append((ids, y, proof))
        save()

    if len(made) > 1:
        # Each text's proof against the other's statement.
        (ids0, y0, proof0), (ids1, y1, proof1) = made[0], made[1]
        result["another text's proof refused"] = [
            not st.verify(commitment, public_input=ids0, public_output=y0, proof=proof1, prover=prover),
            not st.verify(commitment, public_input=ids1, public_output=y1, proof=proof0, prover=prover),
        ]
    result["peak of a prover process, GB"] = round(peak_children_gb(), 1)
    save()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
