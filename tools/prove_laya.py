"""Proves one question through Laya's decision model, with Laya's own weights.

The exit test of milestone 25 (`docs/WIDER_NUMBERS.md`): Laya quantized with
wide tensors as step 2 measured it, at least-error scales on 32 calibration
questions of one type, with ``max_bits=16``. It is cut into a chain, set up,
run on one held-out question, proved and verified; and the option the proved
output picks is compared with the one the real model picks.

    DEV=CUDA python tools/prove_laya.py LAYA_DIR CALIBRATION.npz QUESTIONS.npz WORK_DIR OUT.json

The questions are from `tools/laya_questions.py`. ``WORK_DIR`` keeps the
quantized model, the chain's files and the run, so that a second run reuses
the quantization. ``--agreement`` also measures, on every held-out question
of the type, how often the integer model picks the real model's option, as
`tools/measure_laya.py` does. The chain's first cut is after the embedding
and its normalization, as `measure.rs` cuts ModernBERT's shape: the
embedding's table of entries is as large as a block.

With ``--padded`` (`docs/PADDING.md`, step 5) the model is padded and the
questions are of their own lengths, from `tools/laya_questions.py --natural`.
``--question`` may name several, by index or as ``shortest``, the type's
shortest question: each is run and proved under the one commitment.

``--setup-only`` stops after the chain is set up, before anything is run or
proved (`docs/LONG_TEXTS.md`, step 2).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor

import stark_tinygrad as st

ROOT = Path(__file__).resolve().parent.parent


def load_laya():
    spec = importlib.util.spec_from_file_location("laya", ROOT / "examples" / "laya.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["laya"] = module
    spec.loader.exec_module(module)
    return module


laya = load_laya()


def balanced(shares: list[int], parts: int) -> list[int]:
    """Where to end each part but the last, so that ``shares`` fall into
    ``parts`` runs whose largest is as small as it can be, and of those ways
    the most even one."""
    if not 1 <= parts <= len(shares):
        raise ValueError(f"{len(shares)} places do not make {parts} segments")
    total = [0]
    for share in shares:
        total.append(total[-1] + share)
    # For each number of shares taken: (the largest run, the sum of squares, where the runs end).
    best = {0: (0, 0, ())}
    for _ in range(parts):
        step = {}
        for end in range(1, len(shares) + 1):
            options = [
                (max(big, total[end] - total[at]), squares + (total[end] - total[at]) ** 2, ends + (end - 1,))
                for at, (big, squares, ends) in best.items()
                if at < end
            ]
            if options:
                step[end] = min(options)
        best = step
    return list(best[len(shares)][2][:-1])


def choose_cuts(description, segments: int) -> list[str]:
    """The embedding's normalization, then those that make the largest
    segment of the rest the smallest, in tensor elements. The largest sets
    the prover's peak memory."""
    places = st.cuts(description)
    ops = description.ops
    assert ops[0].kind == "embedding" and ops[1].kind == "layer_norm", [op.kind for op in ops[:2]]
    first = ops[1].output
    later = places[places.index(first) + 1 :]
    shares, ends, share = [], [], 0
    for op in ops[2:]:
        share += int(np.prod(description.shapes[op.output]))
        if op.output in later or op is ops[-1]:
            shares.append(share)
            ends.append(op.output)
            share = 0
    return [first] + [ends[k] for k in balanced(shares, segments - 1)]


def peak_children_gb() -> float:
    """The largest resident memory of any process this one has waited for. A
    process starts with the peak of the one that started it, so where this is
    no more than this process's own peak it is only an upper bound."""
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("laya")
    parser.add_argument("calibration")
    parser.add_argument("questions")
    parser.add_argument("work")
    parser.add_argument("out")
    parser.add_argument("--type", default="noul", choices=laya.QUESTION_TYPES)
    parser.add_argument("--question", default="0", help="which held-out questions of the type: indices, or shortest")
    parser.add_argument("--padded", action="store_true", help="a padded model, on questions of their own lengths")
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--parameters", default="unreviewed-draft-1")
    parser.add_argument("--agreement", action="store_true")
    parser.add_argument("--setup-only", action="store_true", help="stop once the chain is set up")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--calibration-count", type=int, default=32)
    args = parser.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    result: dict = {"type": args.type, "parameters": args.parameters, "padded": args.padded}

    def save():
        Path(args.out).write_text(json.dumps(result, indent=1))

    def lap(what: str, start: float) -> None:
        result.setdefault("seconds", {})[what] = round(time.time() - start, 1)
        print(f"{what}: {result['seconds'][what]} s", flush=True)
        save()

    weights = laya.read_safetensors(Path(args.laya) / "model.safetensors")
    temperature = float(weights["temperature"][laya.QUESTION_TYPES.index(args.type)])
    t = laya.QUESTION_TYPES.index(args.type)
    with np.load(args.questions) as z:
        pick = z["question_type"] == t
        ids, markers, answers = z["ids"][pick], z["markers"][pick], z["answer"][pick]
        lengths = z["length"][pick] if "length" in z.files else np.full(len(ids), ids.shape[1])
        pad = int(z["pad"]) if args.padded else None
    model = laya.Laya(laya.Config(tokens=ids.shape[1], pad=pad), args.type)
    chosen = [int(np.argmin(lengths)) if q == "shortest" else int(q) for q in args.question.split(",")]
    result["questions"] = [{"index": q, "length": int(lengths[q])} for q in chosen]
    laya.load_weights(model, weights)

    saved = work / "quantized"
    start = time.time()
    if (saved / "model.json").exists():
        quantized = st.load_quantized(saved)
        lap("load the quantized model", start)
    else:
        with np.load(args.calibration) as z:
            samples = z["ids"][z["question_type"] == t][: args.calibration_count]
        quantized = st.quantize(model, samples, percentile="least error", max_bits=16, batch=args.batch)
        quantized.save(saved)
        lap("quantize", start)
    description = quantized.description
    result["widths"] = {str(b): sum(v == b for v in description.bits.values()) for b in sorted(set(description.bits.values()))}

    def options(scores: np.ndarray, row: np.ndarray) -> np.ndarray:
        return laya.decide(scores.reshape(-1), list(row[row >= 0]), temperature)

    if args.agreement:
        start = time.time()
        reals = np.concatenate(
            [model(Tensor(ids[s : s + args.batch])).numpy().reshape(len(ids[s : s + args.batch]), -1) for s in range(0, len(ids), args.batch)]
        )
        got = quantized.to_real(quantized.evaluate(quantized.to_input(ids), batch=args.batch)).reshape(len(ids), -1)
        same = [options(g, m).argmax() == options(r, m).argmax() for g, r, m in zip(got, reals, markers)]
        result["agreement"] = {"questions": len(ids), "same option": int(sum(same))}
        lap("agreement", start)

    cuts = choose_cuts(description, args.segments)
    chain = st.segment(description, cuts=cuts)
    result["chain"] = {
        "segments": len(chain.segments),
        "boundary widths": [part.input_bits for part in chain.segments[1:]],
        "given the length": [part.padded for part in chain.segments],
    }
    model_dir = work / "model"
    prover = st.Prover()
    start = time.time()
    commitment = st.setup(chain, model_dir, parameters=args.parameters, prover=prover)
    lap("setup", start)
    if args.setup_only:
        result["peak of the setup process, GB"] = round(peak_children_gb(), 1)
        save()
        print(json.dumps(result, indent=1))
        return
    for entry in result["questions"]:
        q = entry["index"]
        question, row = ids[q], markers[q]
        real = options(model(Tensor(question[None])).numpy(), row)
        ints = quantized.evaluate(quantized.to_input(question[None]))[0]
        integer = options(quantized.to_real(ints), row)
        entry["options"] = {
            "answer": int(answers[q]),
            "real": int(real.argmax()),
            "real probabilities": [round(float(p), 4) for p in real],
            "integer": int(integer.argmax()),
            "integer probabilities": [round(float(p), 4) for p in integer],
        }
        save()
        run_dir = work / f"run{q}"
        start = time.time()
        y = st.run_chain(chain, quantized.to_input(question), run_dir).numpy().reshape(-1)
        lap(f"run the chain on {q}", start)
        assert y.tolist() == ints.reshape(-1).tolist(), "the chain's output is not the model's"
        start = time.time()
        proof = st.prove_chain(model_dir, run_dir, prover=prover)
        lap(f"prove {q}", start)
        entry["proof bytes"] = proof.stat().st_size
        entry["proof version"] = proof.read_bytes()[4]
        start = time.time()
        accepted = st.verify(commitment, public_input=question, public_output=y, proof=proof, prover=prover)
        lap(f"verify {q}", start)
        wrong = y.copy()
        wrong[0] += 1 if wrong[0] < 100 else -1
        refused = not st.verify(commitment, public_input=question, public_output=wrong, proof=proof, prover=prover)
        proved = options(quantized.to_real(y), row)
        entry["verified"] = {"accepted": bool(accepted), "another output refused": refused}
        entry["options"]["proved"] = int(proved.argmax())
        save()
    result["peak of a prover process, GB"] = round(peak_children_gb(), 1)
    save()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
