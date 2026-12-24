"""How closely the integer SmolLM2 follows the real one: step 1 of
`docs/LANGUAGE_MODELS.md`, and of `docs/LANGUAGE_MODEL_ACCURACY.md`.

The example holds the first position of every text as constants, so nothing
here is measured there: a text's positions are counted from its second.

    python tools/measure_smollm2.py prompts questions.txt prompts.json
    python tools/measure_smollm2.py texts FILES prompt_ids.json texts.npz --tinygrad-source DIR
    python tools/measure_smollm2.py measure FILES texts.npz out.json --max-bits 16,8
    python tools/measure_smollm2.py simulate FILES texts.npz out.json --ways 8:tensor:16,8:row:20

`prompts` writes each question as the model's chat template has it, for
`tools/smollm2_tokens.py` to turn into ids.

`texts` has tinygrad's own `Transformer` answer each prompt, always taking
its top token, and checks `examples/smollm2.py` against it on every text.
The copy of tinygrad 0.14.0 that pip installs lacks a module that
`tinygrad.llm.model` imports; ``--tinygrad-source`` is a git checkout that
holds the pinned commit, from which that one module is read. With the CUDA
backend, run it with ``JIT=2``.

`measure` quantizes the model on the texts of even number and measures it on
the others, at the positions of each text alone. A text is the prompt and the
reply; what follows it in a row is the end token.

`simulate` asks what finer weights and a wider residual stream would give,
without building either: the real model, with its weights held in so many
bits at one scale for each ``tensor``, ``row`` or run of so many weights, and
with the output of every add rounded to so many bits, 0 for not at all. All
else is exact, so it says what a remedy can recover at most. ``12/8`` holds
weights in 12 bits, but in 8 for each block's last convolution. The stream
is the example's, of every position but the first. The figures of
`docs/LANGUAGE_MODEL_ACCURACY.md` that say "apart" were made when the example
still computed the first position, by rounding it at a scale of its own.

FILES is the folder of the model's files from Hugging Face. They are data
from elsewhere: nothing in them is run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from tinygrad import Tensor, nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import tinystark as st  # noqa: E402
from tinystark import ptq, quant, quantizer  # noqa: E402
from tinystark.evaluate import Batched, each_step, embedder, steps_of  # noqa: E402

#: The commit of tinygrad that `pyproject.toml` pins.
PIN = "6f87158d77f66a36d5f8bbe915170b24e2acabe8"
#: The widths at which the output's scores are compared.
WIDTHS = (8, 12, 16)


def load_example():
    spec = importlib.util.spec_from_file_location("smollm2", ROOT / "examples" / "smollm2.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["smollm2"] = module
    spec.loader.exec_module(module)
    return module


smollm2 = load_example()


#: Set by ``--layers``, to try the tool on the model's first blocks alone.
LAYERS: int | None = None


def load_model(files: Path, tokens: int):
    arrays = smollm2.read_safetensors(files / "model.safetensors")
    config = smollm2.Config(tokens=tokens)
    if LAYERS is not None:
        config = smollm2.Config(tokens=tokens, layers=LAYERS)
        arrays = {
            k: v for k, v in arrays.items() if ".layers." not in k or int(k.split(".")[2]) < LAYERS
        }
    model = smollm2.SmolLM2(config)
    smollm2.load_weights(model, arrays)
    return model, arrays


def text_scores(model, rows: np.ndarray) -> np.ndarray:
    """The example's scores for a batch of texts, (n, vocab, tokens), by the
    texts' positions. The model does not compute the first position, and
    what is here for it is zeros, which nothing counts."""
    out = model(Tensor(smollm2.after_first(rows, model.config))).numpy()[:, :, 0, :]
    return np.concatenate([np.zeros_like(out[:, :, :1]), out], axis=2)


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------


def prompts(args) -> None:
    questions = [q for q in Path(args.questions).read_text().splitlines() if q.strip()]
    Path(args.out).write_text(json.dumps([smollm2.chat(q) for q in questions]))
    print(len(questions), "prompts")


# --------------------------------------------------------------------------
# texts: tinygrad's own Transformer as the reference
# --------------------------------------------------------------------------


def reference(arrays: dict[str, np.ndarray], config, source: str | None):
    """tinygrad's `Transformer` with the published weights."""
    try:
        from tinygrad.llm.model import Transformer, TransformerConfig
    except ModuleNotFoundError:
        if source is None:
            raise SystemExit("tinygrad.llm.model does not import here: give --tinygrad-source")
        path = "tinygrad/llm/kernels/amd.py"
        text = subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{path}"], text=True)
        package = types.ModuleType("tinygrad.llm.kernels")
        package.__path__ = []
        module = types.ModuleType("tinygrad.llm.kernels.amd")
        sys.modules["tinygrad.llm.kernels"], sys.modules["tinygrad.llm.kernels.amd"] = package, module
        exec(compile(text, path, "exec"), module.__dict__)
        from tinygrad.llm.model import Transformer, TransformerConfig
    model = Transformer(
        TransformerConfig(
            num_blocks=config.layers,
            dim=config.channels,
            hidden_dim=config.intermediate,
            n_heads=config.heads,
            n_kv_heads=config.kv_heads,
            norm_eps=config.eps,
            vocab_size=config.vocab,
            head_dim=config.head_channels,
            rope_theta=config.base,
            rope_dim=config.head_channels,
            v_head_dim=config.head_channels,
            max_context=config.tokens,
        )
    )
    table = arrays["model.embed_tokens.weight"]
    state = {"token_embd.weight": table, "output.weight": table, "output_norm.weight": arrays["model.norm.weight"]}
    names = {
        "attn_norm": "input_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "ffn_norm": "post_attention_layernorm",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    }
    for k in range(config.layers):
        for theirs, published in names.items():
            state[f"blk.{k}.{theirs}.weight"] = arrays[f"model.layers.{k}.{published}.weight"]
    nn.state.load_state_dict(model, {k: Tensor(v) for k, v in state.items()}, verbose=False, consume=True)
    return model


def reference_scores(model, row: np.ndarray) -> np.ndarray:
    """The reference's scores at every position of one row of ids, (vocab, tokens)."""
    x = model.token_embd(Tensor(row[None])).float()
    for block in model.blk:
        x = block(x, 0)
    return model.output(model.output_norm(x)).numpy()[0].T


def texts(args) -> None:
    model, arrays = load_model(Path(args.files), args.tokens)
    config = model.config
    theirs = reference(arrays, config, args.tinygrad_source)
    given = json.loads(Path(args.prompt_ids).read_text())
    rows = np.full((len(given), config.tokens), config.end, dtype=np.int32)
    prompt_len, text_len = (np.zeros(len(given), dtype=np.int32) for _ in range(2))
    start = time.time()
    for i, ids in enumerate(given):
        text = list(ids)
        if len(text) >= config.tokens:
            raise SystemExit(f"prompt {i} has {len(text)} tokens, and the model {config.tokens}")
        for token in theirs.generate(list(ids)):
            text.append(int(token))
            if token == config.end or len(text) == config.tokens:
                break
        rows[i, : len(text)] = text
        prompt_len[i], text_len[i] = len(ids), len(text)
    print(f"{len(given)} replies in {time.time() - start:.0f} s", flush=True)
    same = positions = 0
    largest = 0.0
    for i in range(0, len(rows), args.batch):
        mine = text_scores(model, rows[i : i + args.batch])
        for j, ours in enumerate(mine):
            # Every position of the text but the first, which the example does not compute.
            n = text_len[i + j]
            other = reference_scores(theirs, rows[i + j])
            same += int((ours[:, 1:n].argmax(0) == other[:, 1:n].argmax(0)).sum())
            positions += int(n) - 1
            largest = max(largest, float(np.abs(ours[:, 1:n] - other[:, 1:n]).max()))
    np.savez(args.out, ids=rows, prompt_len=prompt_len, text_len=text_len)
    ended = int((rows[np.arange(len(rows)), text_len - 1] == config.end).sum())
    summary = {
        "texts": len(rows),
        "replies that end before the model's length": ended,
        "tokens of a text, least, median, most": [int(text_len.min()), float(np.median(text_len)), int(text_len.max())],
        "tokens of a reply, median": float(np.median(text_len - prompt_len)),
        "positions": positions,
        "positions with the reference's top token": same,
        "largest difference from the reference's scores": largest,
    }
    print(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------
# measure
# --------------------------------------------------------------------------


def log_softmax(scores: np.ndarray) -> np.ndarray:
    """Over the first axis, in float64."""
    scores = scores.astype(np.float64)
    scores = scores - scores.max(axis=0, keepdims=True)
    return scores - np.log(np.exp(scores).sum(axis=0, keepdims=True))


def real_scores(model, rows: np.ndarray, batch: int):
    """Each row's scores, (vocab, tokens), a batch at a time."""
    for i in range(0, len(rows), batch):
        yield from text_scores(model, rows[i : i + batch])


class Output:
    """The integer model's last layer, done here in exact integers, so that
    its sums can be looked at before they are rounded."""

    def __init__(self, quantized, first: int) -> None:
        description = quantized.description
        #: The token every text begins with, which the model does not read.
        self.first = first
        self.steps = steps_of(description.ops, description.input_name)
        layer = self.steps[-1][0]
        if not isinstance(layer, quant.ConvLayer) or layer.table is not None or layer.conv.bits != 8:
            raise SystemExit("the model's last layer is not a convolution that writes int8")
        self.before = embedder(description.ops[0].layer)
        # Sums stay below 2**31, so float64 holds them exactly.
        self.weight = layer.conv.weight.reshape(len(layer.conv.weight), -1).astype(np.float64)
        self.bias = layer.conv.bias.astype(np.float64)[:, None]
        self.shift = int(layer.conv.shift)
        self.scale = quantized.output_scale
        self.bodies: dict[int, Batched] = {}

    def body(self, rows: np.ndarray, device: str | None = None) -> np.ndarray:
        """What the last layer reads, (n, channels, tokens), for a batch of
        texts, by the texts' positions: zeros at the first, which the model
        does not compute."""
        if not (rows[:, 0] == self.first).all():
            raise SystemExit(f"a text does not begin with token {self.first}")

        def run(part: Tensor) -> Tensor:
            y = part
            for _, y in each_step(self.steps[:-1], part):
                pass
            return y

        if len(rows) not in self.bodies:
            self.bodies[len(rows)] = Batched(run, len(rows), self.before)
        read = self.bodies[len(rows)](np.ascontiguousarray(rows[:, 1:]), device).numpy()[:, :, 0, :]
        return np.concatenate([np.zeros_like(read[:, :, :1]), read], axis=2)

    def sums(self, read: np.ndarray) -> np.ndarray:
        """The sums of one text, (vocab, tokens), from what the layer reads."""
        return self.weight @ read.astype(np.float64) + self.bias

    def rounded(self, sums: np.ndarray, bits: int) -> np.ndarray:
        """The scores as the spec rounds them, were the output ``bits`` wide."""
        shift = self.shift - (bits - 8)
        if shift < 1:
            raise ValueError(f"the output's shift, {self.shift}, leaves none for {bits} bits")
        low, high = quant.int_range(bits)
        return np.clip(np.floor((sums + 2.0 ** (shift - 1)) / 2.0**shift), low, high)


def tied(scores: np.ndarray) -> np.ndarray:
    """At each position, whether more than one score is the largest."""
    return (scores == scores.max(axis=0, keepdims=True)).sum(axis=0) > 1


class Tally:
    """What is counted over the positions of a set of texts."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, name: str, values: np.ndarray, keep: np.ndarray) -> None:
        self.columns.setdefault(name, []).append(np.asarray(values)[keep])

    def mean(self, name: str) -> float:
        return float(np.concatenate(self.columns[name]).mean())

    def count(self, name: str) -> int:
        return int(np.concatenate(self.columns[name]).size)


def perplexity(tally: Tally, name: str) -> float:
    return float(np.exp(-tally.mean(name)))


def places(prompt: int, length: int, tokens: int) -> dict[str, np.ndarray]:
    """The positions counted, as masks: those whose next token is in the text,
    all of them but the first, which the model does not compute, and those
    whose next token is of the reply."""
    p = np.arange(tokens)
    return {"all": (p >= 1) & (p < length - 1), "reply": (p >= prompt - 1) & (p < length - 1)}


def measure_real(model, rows, prompt_len, text_len, batch) -> tuple[list[np.ndarray], dict]:
    """The real model's scores are too many to keep: its top token at every
    position, and the log probability of the token that follows."""
    tops, tallies = [], {k: Tally() for k in ("all", "reply")}
    for i, scores in enumerate(real_scores(model, rows, batch)):
        logp = log_softmax(scores)
        following = np.append(rows[i, 1:], 0)
        for where, keep in places(prompt_len[i], text_len[i], rows.shape[1]).items():
            tallies[where].add("logp", logp[following, np.arange(rows.shape[1])], keep)
        tops.append(scores.argmax(0))
    return tops, {k: {"perplexity": perplexity(t, "logp"), "positions": t.count("logp")} for k, t in tallies.items()}


def compare(scores_of, real_model, rows, prompt_len, text_len, batch) -> dict:
    """Another model's scores against the real one's, text by text.
    ``scores_of`` gives, for a row's index, a dict of named score arrays:
    ``"exact"`` is the model's own, and any others are it rounded."""
    tallies = {k: Tally() for k in ("all", "reply")}
    tokens = rows.shape[1]
    at = np.arange(tokens)
    for i, real in enumerate(real_scores(real_model, rows, batch)):
        named = scores_of(i)
        following = np.append(rows[i, 1:], 0)
        real_top = real.argmax(0)
        for where, keep in places(prompt_len[i], text_len[i], tokens).items():
            tally = tallies[where]
            for name, scores in named.items():
                top = scores.argmax(0)
                tally.add(f"{name}: same top token", top == real_top, keep)
                tally.add(f"{name}: tied at the top", tied(scores), keep)
            exact = named["exact"]
            top = exact.argmax(0)
            tally.add("rank", (real > real[top, at][None, :]).sum(0), keep)
            tally.add("logp", log_softmax(exact * named.get("unit", 1.0))[following, at], keep)
            tally.add("follows", top == following, keep)
            tally.add("real follows", real_top == following, keep)
    out = {}
    for where, tally in tallies.items():
        entry = {"positions": tally.count("rank")}
        for name in tally.columns:
            if ":" in name:
                entry[name] = tally.mean(name)
        ranks = np.concatenate(tally.columns["rank"])
        entry["its top token is among the real model's top 5"] = float((ranks < 5).mean())
        entry["its top token is the text's next"] = tally.mean("follows")
        entry["the real model's top token is the text's next"] = tally.mean("real follows")
        entry["perplexity"] = perplexity(tally, "logp")
        out[where] = entry
    return out


def with_int8_weights(files: Path, tokens: int):
    """The real model with every convolution's weights rounded as the
    quantizer rounds them, and everything else in real numbers."""
    model, _ = load_model(files, tokens)
    layers = [model.output]
    for block in model.blocks:
        layers += [block.query, block.key, block.value, block.out, block.gate, block.up, block.down]
    for layer in layers:
        weight = layer.weight.numpy()
        f = ptq.scale_for(float(np.abs(weight).max()))
        layer.weight = Tensor((ptq.quantize_values(weight, f) * 2.0**-f).astype(np.float32)).realize()
    return model


def with_weights_of(quantized, files: Path, tokens: int):
    """The real model with every convolution's weights as the integer model
    holds them, at whatever width each got, and everything else in real
    numbers. Also the widths, by the layer's place in a block."""
    model, _ = load_model(files, tokens)
    layers = []
    for block in model.blocks:
        layers += [block.query, block.key, block.value, block.out, block.gate, block.up, block.down]
    layers.append(model.output)
    scales = {t.tensor: t.weight_scale for t in quantized.report.tensors}
    ops = [op for op in quantized.description.ops if op.kind == "conv2d" and op.params.groups == 1]
    if len(ops) != len(layers):
        raise SystemExit(f"{len(ops)} convolutions in the integer model, and {len(layers)} in the real one")
    names = ["query", "key", "value", "out", "gate", "up", "down"]
    widths: dict[str, dict[int, int]] = {}
    for k, (layer, op) in enumerate(zip(layers, ops)):
        weight = op.params.weight.astype(np.float64) * 2.0 ** -scales[op.output]
        if weight.shape != tuple(layer.weight.shape):
            raise SystemExit(f"{op.name} is not the layer it is taken for")
        layer.weight = Tensor(weight.astype(np.float32)).realize()
        name = names[k % 7] if k < len(ops) - 1 else "output"
        widths.setdefault(name, {}).setdefault(op.params.weight_bits, 0)
        widths[name][op.params.weight_bits] += 1
    return model, widths


def replies(output: Output, rows: np.ndarray, prompt_len: np.ndarray, end: int) -> list[list[int]]:
    """Each prompt's reply by the integer model, always its top token: the
    lowest id among the largest sums."""
    rows, length = rows.copy(), prompt_len.astype(int).copy()
    rows[np.arange(rows.shape[1])[None, :] >= length[:, None]] = end
    done = np.zeros(len(rows), dtype=bool)
    while not done.all():
        read = output.body(rows)
        for i in np.flatnonzero(~done):
            token = int(output.sums(read[i][:, length[i] - 1 : length[i]]).argmax())
            rows[i, length[i]] = token
            length[i] += 1
            done[i] = token == end or length[i] == rows.shape[1]
    return [rows[i, prompt_len[i] : length[i]].tolist() for i in range(len(rows))]


def measure(args) -> None:
    files = Path(args.files)
    data = np.load(args.texts)
    rows, prompt_len, text_len = data["ids"], data["prompt_len"], data["text_len"]
    tokens = rows.shape[1]
    model, _ = load_model(files, tokens)
    config = model.config
    calibration = smollm2.after_first(rows[0::2][: args.calibration], config)
    if args.wide_input_bits is not None:
        quantizer.WIDE_WEIGHT_INPUT_BITS = args.wide_input_bits
    held = slice(1, None, 2)
    rows, prompt_len, text_len = (a[held][: args.held] for a in (rows, prompt_len, text_len))
    results = {"tokens": tokens, "texts to quantize with": len(calibration), "texts held out": len(rows)}

    def write() -> None:
        Path(args.out).write_text(json.dumps(results, indent=1))

    start = time.time()
    _, results["real"] = measure_real(model, rows, prompt_len, text_len, args.batch)
    print("real", json.dumps(results["real"]), f"{time.time() - start:.0f} s", flush=True)

    rounded = with_int8_weights(files, tokens)
    scores = real_scores(rounded, rows, args.batch)
    results["int8 weights, real arithmetic"] = compare(
        lambda i: {"exact": next(scores)}, model, rows, prompt_len, text_len, args.batch
    )
    print("int8 weights", json.dumps(results["int8 weights, real arithmetic"]["reply"], indent=1), flush=True)
    del rounded, scores
    write()

    results["integer"] = {}
    for n, bits in enumerate(int(b) for b in args.max_bits.split(",")):
        name = f"max_bits {bits}"
        start = time.time()
        try:
            quantized = st.quantize(
                model,
                calibration,
                percentile="least error",
                max_bits=bits,
                weight_bits=args.weight_bits,
                wide_reads=args.wide_reads,
                batch=args.batch,
            )
        except st.QuantError as error:
            results["integer"][name] = {"refused": str(error)}
            print(name, "refused:", error, flush=True)
            write()
            continue
        entry = {"seconds to quantize": time.time() - start}
        output = Output(quantized, config.first)
        report = quantized.report
        entry["operations"] = len(quantized.description.ops)
        entry["widths of the residual stream"] = sorted({t.bits for t in report.tensors if t.kind == "add"})
        description = quantized.description
        entry["widths of the gated products"] = sorted(
            description.bits[op.output] for op in description.ops if op.kind == "product"
        )
        if args.weight_bits > 8:
            entry["weights wider than int8 are asked for, up to"] = args.weight_bits
            entry["a wide reader's input is kept to at least"] = quantizer.WIDE_WEIGHT_INPUT_BITS
            held, widths = with_weights_of(quantized, files, tokens)
            entry["widths of the weights, by layer"] = widths
            its = real_scores(held, rows, args.batch)
            entry["these weights, real arithmetic"] = compare(
                lambda i: {"exact": next(its)}, model, rows, prompt_len, text_len, args.batch
            )["reply"]
            print("these weights", json.dumps(entry["these weights, real arithmetic"], indent=1), json.dumps(widths), flush=True)
            del held, its
        entry["output error"] = report.tensors[-1].error
        entry["output saturated"] = report.tensors[-1].saturated
        entry["output shift"] = output.shift

        # The last layer done here must be the package's own.
        whole = quantized.evaluate(smollm2.after_first(rows[:1], config), batch=1)[0, :, 0, :]
        mine = output.rounded(output.sums(output.body(rows[:1])[0]), 8)[:, 1:]
        entry["scores unlike the package's, of one text"] = int((whole != mine).sum())

        read = (r for i in range(0, len(rows), args.batch) for r in output.body(rows[i : i + args.batch]))

        def scores_of(i: int) -> dict:
            sums = output.sums(next(read))
            named = {"exact": sums, "unit": 2.0 ** -(output.scale + output.shift)}
            for width in WIDTHS:
                if output.shift - (width - 8) >= 1:
                    named[f"{width} bits"] = output.rounded(sums, width)
            return named

        def without_unit(i: int) -> dict:
            named = scores_of(i)
            unit = named.pop("unit")
            named["exact"] = named["exact"] * unit
            return named

        entry.update(compare(without_unit, model, rows, prompt_len, text_len, args.batch))
        print(name, json.dumps(entry, indent=1), flush=True)
        results["integer"][name] = entry
        write()
        if n == 0 and args.save:
            quantized.save(Path(args.save))
        if n == 0 and args.replies:
            start = time.time()
            count = min(args.replies, len(rows))
            made = replies(output, rows[:count], prompt_len[:count], config.end)
            theirs = [rows[i, prompt_len[i] : text_len[i]].tolist() for i in range(count)]
            entry["replies"] = {
                "prompts": count,
                "seconds": time.time() - start,
                "the same as the real model's": sum(a == b for a, b in zip(made, theirs)),
                "tokens before the first difference, median": float(
                    np.median([next((k for k, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))) for x, y in zip(made, theirs)])
                ),
            }
            Path(args.replies_out).write_text(json.dumps({"integer": made, "real": theirs}))
            print(name, json.dumps(entry["replies"], indent=1), flush=True)
            write()


# --------------------------------------------------------------------------
# simulate
# --------------------------------------------------------------------------


def held_as(weight: np.ndarray, bits: int, group: str | int) -> np.ndarray:
    """``weight`` as integers of ``bits`` bits at the largest power-of-two
    scale that holds each group, and back in real numbers."""
    top = 2 ** (bits - 1) - 1
    flat = weight.reshape(len(weight), -1).astype(np.float64)
    if group == "tensor":
        size = np.abs(flat).max()
    elif group == "row":
        size = np.abs(flat).max(axis=1, keepdims=True)
    else:
        runs = np.abs(flat.reshape(len(flat), -1, int(group))).max(axis=2)
        size = np.repeat(runs, int(group), axis=1)
    size = np.maximum(size, 1e-30)
    f = np.floor(np.log2(top / size))
    f = np.where(np.rint(size * 2.0 ** (f + 1)) <= top, f + 1, f)
    held = np.clip(np.rint(flat * 2.0**f), -top - 1, top) / 2.0**f
    return held.reshape(weight.shape).astype(np.float32)


def simulate(args) -> None:
    files = Path(args.files)
    data = np.load(args.texts)
    held = slice(1, None, 2)
    rows, prompt_len, text_len = (data[k][held][: args.held] for k in ("ids", "prompt_len", "text_len"))
    tokens = rows.shape[1]
    model, _ = load_model(files, tokens)
    stream = {"bits": 0}
    plain_add = smollm2.real.add

    def add(a: Tensor, b: Tensor) -> Tensor:
        out = plain_add(a, b)
        if not stream["bits"]:
            return out
        # As wide as the stream is, holding the largest value of the batch.
        top = 2 ** (stream["bits"] - 1) - 1

        step = out.abs().max() / top
        return ((out / step).round().clip(-top - 1, top) * step).realize()

    smollm2.real.add = add
    results = {}
    for way in args.ways.split(","):
        weight_bits, group, stream_bits = way.split(":")
        other, _ = load_model(files, tokens)
        # "12/8" is 12 bits, but 8 for each block's last convolution, the one
        # that reads the gated product and so has the least room for weights.
        weight_bits, _, down_bits = weight_bits.partition("/")
        down_bits = down_bits or weight_bits
        layers = [(other.output, weight_bits)]
        for block in other.blocks:
            layers += [(layer, weight_bits) for layer in (block.query, block.key, block.value, block.out, block.gate, block.up)]
            layers.append((block.down, down_bits))
        if int(weight_bits):
            for layer, bits in layers:
                layer.weight = Tensor(held_as(layer.weight.numpy(), int(bits), group)).realize()

        def scores():
            for i in range(0, len(rows), args.batch):
                stream["bits"] = int(stream_bits)
                out = text_scores(other, rows[i : i + args.batch])
                stream["bits"] = 0
                yield from out

        made = scores()
        entry = compare(lambda i: {"exact": next(made)}, model, rows, prompt_len, text_len, args.batch)
        results[way] = {
            "weights": "exact"
            if not int(weight_bits)
            else f"{weight_bits} bits, one scale a {group}"
            + (f", {down_bits} bits for each block's last convolution" if down_bits != weight_bits else ""),
            "stream": f"{stream_bits} bits" if int(stream_bits) else "exact",
            "same top token, reply": entry["reply"]["exact: same top token"],
            "perplexity, reply": entry["reply"]["perplexity"],
        }
        print(way, json.dumps(results[way]), flush=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        del other, made
    smollm2.real.add = plain_add


def watch(seconds: float) -> None:
    """Prints, every so often, the memory in use and where the work is."""
    import threading
    import traceback

    main_thread, start = threading.main_thread().ident, time.time()

    def loop() -> None:
        while True:
            time.sleep(seconds)
            status = Path("/proc/self/status").read_text()
            resident = int(status.split("VmRSS:")[1].split()[0]) / 1e6
            frame = sys._current_frames().get(main_thread)
            names = [f.f_code.co_name for f, _ in traceback.walk_stack(frame)]
            ours = [n for n in names if not n.startswith("<")][-6:]
            try:
                group = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
                whole = int(Path(f"/sys/fs/cgroup{group}/memory.current").read_text()) / 1e9
            except (OSError, ValueError):
                whole = float("nan")
            print(
                f"[{time.time() - start:6.0f} s, {resident:5.1f} GB, with helpers {whole:5.1f} GB] "
                + " < ".join(ours),
                flush=True,
            )

    threading.Thread(target=loop, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prompts")
    p.add_argument("questions")
    p.add_argument("out")
    p = commands.add_parser("texts")
    p.add_argument("files")
    p.add_argument("prompt_ids")
    p.add_argument("out")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--tinygrad-source")
    p = commands.add_parser("measure")
    p.add_argument("files")
    p.add_argument("texts")
    p.add_argument("out")
    p.add_argument("--max-bits", default="16,8")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--calibration", type=int, default=50)
    p.add_argument("--held", type=int, default=50, help="how many of the other texts to measure on")
    p.add_argument("--save", help="where to keep the first quantized model")
    p.add_argument("--weight-bits", type=int, default=8, help="the widest a layer's weights may be")
    p.add_argument("--wide-input-bits", type=int, help="how narrow a wide reader's input may be made for its weights")
    p.add_argument("--wide-reads", type=int, help="widen what reads a normalization too, to so many bits")
    p.add_argument("--replies", type=int, default=20, help="prompts the first integer model answers")
    p.add_argument("--replies-out", default="replies.json")
    p.add_argument("--layers", type=int, help="the model's first blocks alone, to try the tool")
    p.add_argument("--watch", type=float, help="print memory and progress every so many seconds")
    p = commands.add_parser("simulate")
    p.add_argument("files")
    p.add_argument("texts")
    p.add_argument("out")
    p.add_argument("--ways", required=True, help="weight bits:tensor, row or a run's length:stream bits")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--held", type=int, default=50)
    args = parser.parse_args()
    global LAYERS
    LAYERS = getattr(args, "layers", None)
    if getattr(args, "watch", None):
        watch(args.watch)
    {"prompts": prompts, "texts": texts, "measure": measure, "simulate": simulate}[args.command](args)


if __name__ == "__main__":
    main()
