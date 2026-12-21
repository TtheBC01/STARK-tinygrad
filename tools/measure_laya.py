"""Measures Laya's decision model in int8 against the real one.

Step 2 of milestone 24 (`docs/TEXT_ENCODERS.md`). For each kind of question,
which is a model of its own: Laya in real numbers (`examples/laya.py`) is
held to PyTorch's scores on the same questions, then quantized with
`st.quantize` on one set of questions, with numbers for the channels of the
residual stream up to 1, 4, 16 and 64, or with wide tensors of up to
``--max-bits`` (spec v1, milestone 25), and measured on another set:

- how often the int8 model picks the option the real one picks;
- how often each is right;
- how far its probabilities are from the real ones, with Laya's temperature;
- with `--second-head`, how far its act probability is from the real one
  (`docs/SECOND_HEAD.md`), and how often both are on the same side of 0.5;
- how close each block's output is, from the quantizer's report.

    python tools/measure_laya.py LAYA_DIR CALIBRATION.npz QUESTIONS.npz TORCH.npz OUT.json
    python tools/measure_laya.py ... OUT.json --numbers "" --max-bits 16
    python tools/measure_laya.py ... OUT.json --numbers "" --max-bits 16 --padded
    python tools/measure_laya.py ... OUT.json --numbers "" --max-bits 16 --padded --wide-reads 12

With `--padded` the model is padded (`docs/PADDING.md`), and the questions
are of their own lengths, from `tools/laya_questions.py --natural`; the real
model in PyTorch scored each alone.

The questions are from `tools/laya_questions.py`, and `TORCH.npz` from
`tools/laya_reference.py --laya` on `QUESTIONS.npz`.

Each quantization of the full model on 32 questions takes about six minutes
on one GPU, and holds every tensor of a batch at once: batches of 2 fit in
10 GB. On tinygrad's NV backend one of the quantizer's kernels is refused
("does not fit"); `DEV=CUDA` runs it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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


def real_outputs(model, ids: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.concatenate([model(Tensor(ids[s : s + batch])).numpy() for s in range(0, len(ids), batch)])
    return laya.split(out, model.config)


def acts(scores: np.ndarray, first: np.ndarray, markers: np.ndarray, head) -> np.ndarray:
    return np.array([laya.act(s, f, list(m[m >= 0]), head) for s, f, m in zip(scores, first, markers)])


def confidence_entry(p: list[np.ndarray], want: list[np.ndarray]) -> dict:
    """How far Laya's confidence in the decisions ``p`` is from its
    confidence in ``want``."""
    difference = np.abs([laya.confidence(a) - laya.confidence(b) for a, b in zip(p, want)])
    return {"confidence difference, mean": float(difference.mean()), "confidence difference, largest": float(difference.max())}


def act_entry(p: np.ndarray, want: np.ndarray) -> dict:
    """How far the act probabilities ``p`` are from ``want``."""
    difference = np.abs(p - want)
    return {
        "act difference, mean": float(difference.mean()),
        "act difference, median": float(np.median(difference)),
        "act difference, 90th percentile": float(np.percentile(difference, 90)),
        "act difference, largest": float(difference.max()),
        "act same side of 0.5": float(np.mean((p >= 0.5) == (want >= 0.5))),
        "act correlation": float(np.corrcoef(p, want)[0, 1]),
    }


def decisions(scores: np.ndarray, markers: np.ndarray, temperature: float) -> list[np.ndarray]:
    return [laya.decide(s, m[m >= 0], temperature) for s, m in zip(scores, markers)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("laya")
    parser.add_argument("calibration")
    parser.add_argument("questions")
    parser.add_argument("torch")
    parser.add_argument("out")
    parser.add_argument("--numbers", default="1,4,16,64")
    parser.add_argument("--max-bits", default="", help="widths to try, as 16 or 12,16")
    parser.add_argument(
        "--wide-reads", type=int, default=None, help="with --max-bits, st.quantize's wide_reads (docs/WIDER_ATTENTION.md)"
    )
    parser.add_argument("--types", default="choice,score,noul")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--calibration-count", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--padded", action="store_true", help="a padded model, on questions of their own lengths")
    parser.add_argument("--second-head", action="store_true", help="with the second head's act probability")
    parser.add_argument("--act-scale", type=float, default=laya.Config.act_scale, help="the second head's factor in the model")
    args = parser.parse_args()

    weights = laya.read_safetensors(Path(args.laya) / "model.safetensors")
    temperatures = weights["temperature"]
    with np.load(args.questions) as z:
        questions = {k: z[k] for k in z.files}
    with np.load(args.calibration) as z:
        calibration = {k: z[k] for k in z.files}
    with np.load(args.torch) as z:
        torch_scores = z["scores"]
        torch_acts = z["act"] if "act" in z.files else None
    head = laya.ActHead.from_arrays(weights, laya.Config().channels)
    pad = int(questions["pad"]) if args.padded else None
    config = laya.Config(tokens=args.tokens, pad=pad, second_head=args.second_head, act_scale=args.act_scale)
    results = {
        "tokens": args.tokens,
        "padded": args.padded,
        "wide reads": args.wide_reads,
        "act scale": args.act_scale,
        "types": {},
    }

    for name in args.types.split(","):
        t = laya.QUESTION_TYPES.index(name)
        pick = questions["question_type"] == t
        ids, markers = questions["ids"][pick], questions["markers"][pick]
        answers, families = questions["answer"][pick], questions["family"][pick]
        samples = calibration["ids"][calibration["question_type"] == t][: args.calibration_count]
        model = laya.Laya(config, name)
        laya.load_weights(model, weights)

        start = time.time()
        reals, real_first = real_outputs(model, ids, args.batch)
        want = torch_scores[pick]
        act_real = acts(reals, real_first, markers, head) if args.second_head else None
        at = [(i, m) for i, row in enumerate(markers) for m in row if m >= 0]
        # The scores at padded positions mean nothing, and PyTorch's are 0.
        lengths = questions["length"][pick] if args.padded else np.full(len(ids), ids.shape[1])
        text = np.arange(ids.shape[1])[None, :] < lengths[:, None]
        shorter = lengths < ids.shape[1]
        to_torch = {
            "all tokens": float(np.abs(np.where(text, reals - want, 0)).max()),
            "markers": float(max(abs(reals[i, m] - want[i, m]) for i, m in at)),
            "scale": float(np.abs(want).max()),
        }
        if torch_acts is not None and args.second_head:
            to_torch["act, largest difference"] = float(np.abs(act_real - torch_acts[pick]).max())
        p_real = decisions(reals, markers, float(temperatures[t]))
        p_torch = decisions(want, markers, float(temperatures[t]))
        choice_real = np.array([p.argmax() for p in p_real])
        entry = {
            "questions": int(pick.sum()),
            "calibration": len(samples),
            "families": sorted(set(families.tolist())),
            "against PyTorch": to_torch
            | {"same choice": float(np.mean(choice_real == [p.argmax() for p in p_torch]))},
            "real right": float(np.mean(choice_real == answers)),
            "real right by family": {
                f: float(np.mean(choice_real[families == f] == answers[families == f])) for f in sorted(set(families))
            },
            "real act": {
                "mean": float(act_real.mean()),
                "at least 0.5": float(np.mean(act_real >= 0.5)),
                "quartiles": [float(np.percentile(act_real, q)) for q in (25, 50, 75)],
            }
            if args.second_head
            else None,
            "real seconds": time.time() - start,
            "int8": {},
        }
        print(name, json.dumps(entry, indent=1), flush=True)

        ways = [(f"numbers {n}", dict(channel_numbers=int(n))) for n in args.numbers.split(",") if n]
        ways += [(f"bits {b}", dict(max_bits=int(b), wide_reads=args.wide_reads)) for b in args.max_bits.split(",") if b]
        for numbers, way in ways:
            start = time.time()
            try:
                quantized = st.quantize(model, samples, percentile="least error", batch=args.batch, **way)
            except st.QuantError as error:
                # Larger numbers can take a normalization past the spec's bounds.
                entry["int8"][numbers] = {"refused": str(error)}
                print(name, numbers, "refused:", error, flush=True)
                results["types"][name] = entry
                Path(args.out).write_text(json.dumps(results, indent=1))
                continue
            seconds = time.time() - start
            ints = quantized.evaluate(quantized.to_input(ids), batch=args.batch)
            got, first = laya.split(quantized.to_real(ints), model.config)
            act_int8 = acts(got, first, markers, head) if args.second_head else None
            p_int8 = decisions(got, markers, float(temperatures[t]))
            choice_int8 = np.array([p.argmax() for p in p_int8])
            report = quantized.report
            streams = [r for r in report.tensors if r.kind == "add"]
            entry["int8"][numbers] = {
                "same choice": float(np.mean(choice_int8 == choice_real)),
                "same choice, shorter texts": float(np.mean((choice_int8 == choice_real)[shorter]))
                if shorter.any()
                else None,
                "shorter texts": int(shorter.sum()),
                "right": float(np.mean(choice_int8 == answers)),
                "right by family": {
                    f: float(np.mean(choice_int8[families == f] == answers[families == f])) for f in sorted(set(families))
                },
                "probability difference, mean": float(np.mean([np.abs(a - b).max() for a, b in zip(p_int8, p_real)])),
                "probability difference, largest": float(max(np.abs(a - b).max() for a, b in zip(p_int8, p_real))),
                **confidence_entry(p_int8, p_real),
                **(
                    act_entry(act_int8, act_real)
                    | {
                        "act same side of 0.5, when the choice is the same": float(
                            np.mean(((act_int8 >= 0.5) == (act_real >= 0.5))[choice_int8 == choice_real])
                        ),
                        "first layer error at token 0": float(
                            np.sqrt(np.mean((first - real_first) ** 2) / np.mean(real_first**2))
                        ),
                    }
                    if args.second_head
                    else {}
                ),
                "scores error": float(
                    np.sqrt(np.mean(np.where(text, got - reals, 0) ** 2) / np.mean(np.where(text, reals, 0) ** 2))
                ),
                "score correlation at markers": float(
                    np.corrcoef([got[i, m] for i, m in at], [reals[i, m] for i, m in at])[0, 1]
                ),
                "quantize seconds": seconds,
                "output error": report.tensors[-1].error / report.tensors[-1].magnitude,
                "stream errors": [round(r.error / r.magnitude, 4) for r in streams],
                "stream saturated": [round(r.saturated, 5) for r in streams],
                "widths": {str(b): sum(r.bits == b for r in report.tensors) for b in sorted({r.bits for r in report.tensors})},
                "tensors": [
                    {
                        "tensor": r.tensor,
                        "kind": r.kind,
                        "bits": r.bits,
                        "scale": r.scale,
                        "saturated": r.saturated,
                        "error": r.error / r.magnitude if r.magnitude else None,
                    }
                    for r in report.tensors
                ],
            }
            short = {k: v for k, v in entry["int8"][numbers].items() if k not in ("tensors",)}
            print(name, numbers, json.dumps(short, indent=1), flush=True)
            results["types"][name] = entry
            Path(args.out).write_text(json.dumps(results, indent=1))
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
