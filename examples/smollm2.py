"""Proves that a small language model wrote a reply, end to end.

SmolLM2-135M-Instruct (https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct,
Apache 2.0) is a small language model of Llama's design: 30 blocks 576 wide,
each an attention and a gated feed-forward layer after an RMS normalization,
with rotary positions and three key and value heads shared among nine query
heads. Its input is token ids. At every position it has a score for every
token of the vocabulary, and its output is the token with the largest: the
one it would write next there (`real.argmax`, as `Tensor.argmax`).

    uv run --with "tokenizers<1" examples/smollm2.py FILES "How many days are there in a week?" [--draft]

With the package installed from a release there is no need for the
repository: this file and `tools/smollm2_questions.txt` are enough, with
``--questions`` saying where the second is.

``FILES`` is a folder with the model's `model.safetensors` and
`tokenizer.json`, which you download from the page above: nothing here
fetches anything, and nothing in either file is run. The `tokenizers`
package turns text into token ids; its release 1.0.0 has no `encode`, so an
earlier one is asked for. The script

1. reads the weights into the model written below;
2. has that model, in real numbers, answer 48 questions, and quantizes it on
   those texts (`st.quantize`): once, about 40 minutes, kept in ``--work``;
3. has the integer model write its reply to your question, a token at a time;
4. commits to the integer model and proves one pass of it over the prompt
   and the reply, as a chain of ten proofs;
5. checks the proof, and that each token of the reply is what the model
   picks at the position before it.

What the proof states is: the committed model, reading these token ids, picks
these tokens. The reply is the model's because both checks of step 5 hold.
How text becomes ids, and ids text, is the tokenizer's and is not proved.

Proving takes about 25 GB of memory and two minutes; writing the reply takes
about 8 seconds a token. The proof parameters are the insecure test set, or
with `--draft` the unreviewed draft. This shows that the pipeline works on a
model other people use, not that the result is secure.
`docs/PROVING_A_REPLY.md` goes through the same steps one at a time.

The model comes first in this file, then the weights, then the five steps.

Two things the package has no layer of its own for are written here with
the layers it has:

* **RMS normalization** is the layer normalization of a tensor joined to its
  own negation. The mean of the two together is zero, so what is left is the
  tensor divided by the root of its mean square (`RmsNorm`).
* **Shared key and value heads** are copies: each of the three is taken out
  and joined three times, so that every query head has a key and value head
  of its own to read (`spread`).

A commitment is for one length, `Config.tokens`. No token reads a later one,
so a shorter text is its ids followed by anything, and what the model gives
at the text's positions is the same whatever follows.

**The first position is not computed: it is held as constants.** The first
token reads nothing but itself, and every text of this model begins with the
same token, ``<|im_start|>``. So what the model computes at the first
position is the same for every text. The other positions need only its keys
and values, which each block computes from the normalized stream there: 576
numbers a block, worked out once from the weights (`SmolLM2.fix_first`). The
model reads a text without its first token (`after_first`) and gives scores
at every position but the first.

The reason is the integer model. This model, like other language models,
writes one very large value into the residual stream at the first position
alone. A tensor has one scale, so that value set the scale of every position
of the stream, and of two more tensors in each block. Held as constants it
is in no tensor at all (`docs/LANGUAGE_MODEL_ACCURACY.md`).

This file is an example, not part of the package. `docs/LANGUAGE_MODELS.md`
is the plan it belongs to.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import tinystark as st  # noqa: E402
from tinystark import real  # noqa: E402

#: The system turn the model's chat template puts first when none is given.
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


@dataclass(frozen=True)
class Config:
    """The shape of the model. The defaults are SmolLM2-135M's."""

    channels: int = 576
    heads: int = 9
    #: Key and value heads; each is read by ``heads / kv_heads`` query heads.
    kv_heads: int = 3
    layers: int = 30
    intermediate: int = 1536
    vocab: int = 49152
    base: float = 100000.0
    eps: float = 1e-5
    #: The length of the texts this model is for, with their first token.
    tokens: int = 128
    #: The token every text begins with, ``<|im_start|>``. The model does not
    #: read it: what it computes after it is held as constants.
    first: int = 1
    #: The token that ends a turn, and fills the end of a shorter text.
    end: int = 2

    @property
    def head_channels(self) -> int:
        return self.channels // self.heads


def chat(question: str, system: str = SYSTEM) -> str:
    """The text the model reads for a question, as its chat template writes
    it: a system turn, the user's, and the opening of the assistant's."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def after_first(ids: np.ndarray, config: Config) -> np.ndarray:
    """What the model reads of texts of (n, tokens) ids: all but their first
    token, which must be the one the model's constants were worked out for."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != config.tokens:
        raise ValueError(f"texts are (n, {config.tokens}) token ids, not {ids.shape}")
    if not (ids[:, 0] == config.first).all():
        raise ValueError(f"every text begins with token {config.first}: this model is for no other")
    return np.ascontiguousarray(ids[:, 1:])


def conv(c_in: int, c_out: int) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 1, bias=False)


class RmsNorm:
    """RMS normalization with a gain for each channel, as a layer
    normalization of twice the width.

    ``-x`` is ``-2x + x``: a convolution with a weight for each channel, and
    an add. Joined to ``x``, the two have a mean of zero and the mean square
    of ``x``, so their layer normalization is ``x`` over the root of its mean
    square, in the first half of the channels.
    """

    def __init__(self, channels: int, eps: float) -> None:
        self.channels = channels
        self.minus_two = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.minus_two.weight = Tensor.full((channels, 1, 1, 1), -2.0).contiguous().realize()
        self.norm = nn.LayerNorm(2 * channels, eps=eps)

    def set_gain(self, gain: np.ndarray) -> None:
        both = np.concatenate([gain, gain]).astype(np.float32)
        self.norm.weight = Tensor(both).realize()

    def __call__(self, x: Tensor) -> Tensor:
        negated = real.add(real.conv2d(x, self.minus_two), x)
        joined = real.concat([x, negated], axis="channels")
        return real.take(real.layer_norm(joined, self.norm), 0, self.channels, axis="channels")


def spread(x: Tensor, config: Config) -> Tensor:
    """The key or value heads, each copied for the query heads that read it:
    head ``h`` of the result is head ``h // (heads / kv_heads)`` of ``x``."""
    c = config.head_channels
    parts = [real.take(x, g * c, (g + 1) * c, axis="channels") for g in range(config.kv_heads)]
    share = config.heads // config.kv_heads
    return real.concat([parts[h // share] for h in range(config.heads)], axis="channels")


def silu(x: Tensor) -> Tensor:
    return x.silu()


class Block:
    """One block of Llama: attention, then a gated feed-forward layer, each
    after an RMS normalization and added to the residual stream.

    The stream is of positions 1 to ``tokens - 1``. The keys and values of
    position 0 are computed from ``first``, a constant."""

    def __init__(self, config: Config) -> None:
        c, i, kv = config.channels, config.intermediate, config.kv_heads * config.head_channels
        self.config = config
        self.attn_norm, self.mlp_norm = RmsNorm(c, config.eps), RmsNorm(c, config.eps)
        self.query, self.key, self.value, self.out = conv(c, c), conv(c, kv), conv(c, kv), conv(c, c)
        self.gate, self.up, self.down = conv(c, i), conv(c, i), conv(i, c)
        numbers = dict(head=config.head_channels, base=config.base)
        #: The queries are of positions 1 on, and are turned as those.
        self.query_turn = tuple(a[:, :, 1:] for a in real.rotary_numbers(c, config.tokens, **numbers))
        self.key_turn = real.rotary_numbers(kv, config.tokens, **numbers)
        #: Each token reads itself and those before it: a row for each
        #: position from 1 on, and a key for every position.
        self.mask = np.tril(np.ones((config.tokens, config.tokens), dtype=bool))[1:]
        #: The normalized stream at position 0, (channels, 1, 1), which this
        #: block's keys and values there are computed from: `SmolLM2.fix_first`.
        self.first: Tensor | None = None

    def __call__(self, x: Tensor) -> Tensor:
        config = self.config
        half = config.head_channels // 2
        if self.first is None:
            raise ValueError("the first position's constants are not worked out: SmolLM2.fix_first")
        h = self.attn_norm(x)
        seen = real.concat([real.constant(self.first, h), h], axis="positions")
        q = real.rotary(real.conv2d(h, self.query), *self.query_turn, half=half)
        k = real.rotary(real.conv2d(seen, self.key), *self.key_turn, half=half)
        v = real.conv2d(seen, self.value)
        scores = real.channel_dot(q, spread(k, config), groups=config.heads)
        average = real.softmax_average(
            scores,
            spread(v, config),
            temperature=float(np.sqrt(config.head_channels)),
            mask=self.mask,
            shape=(1, config.tokens - 1),
        )
        x = real.add(x, real.conv2d(average, self.out))
        h = self.mlp_norm(x)
        gated = real.product(
            real.activation(real.conv2d(h, self.gate), silu), real.conv2d(h, self.up)
        )
        return real.add(x, real.conv2d(gated, self.down))


class SmolLM2:
    """The model, on (n, tokens - 1) token ids: texts without their first
    token (`after_first`). Gives (n, 1, tokens - 1) ids: at every position
    but the first, the token it picks to come next. `scores` gives what it
    picks among: a score for each token of the vocabulary."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.table = np.zeros((config.vocab, config.channels), dtype=np.float32)
        self.blocks = [Block(config) for _ in range(config.layers)]
        self.final_norm = RmsNorm(config.channels, config.eps)
        #: The same numbers as the table: the model's embedding is tied.
        self.output = conv(config.channels, config.vocab)

    def stream(self, ids: Tensor) -> Tensor:
        """The residual stream after the last block, normalized: what the
        output layer reads."""
        h = real.embedding(ids, self.table)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def scores(self, ids: Tensor) -> Tensor:
        """(n, vocab, 1, tokens - 1): at every position but the first, a
        score for each token that could come next. For comparing the model
        with another; the model's own output is the largest of them."""
        return real.conv2d(self.stream(ids), self.output)

    def __call__(self, ids: Tensor) -> Tensor:
        return real.argmax(self.scores(ids), axis=1)

    def fix_first(self) -> None:
        """Works out each block's constant from the weights: the model at
        position 0, reading ``config.first``.

        Position 0 reads itself alone, so its attention is its own value,
        whatever its query and key are. Each block's constant is the stream
        there after the attention's normalization. In float64, as the
        weights are: nothing is rounded but the result, to float32.
        """
        config = self.config
        share = config.heads // config.kv_heads

        def weight(layer: nn.Conv2d) -> np.ndarray:
            return layer.weight.numpy().astype(np.float64).reshape(layer.weight.shape[:2])

        def rms(x: np.ndarray, norm: RmsNorm) -> np.ndarray:
            gain = norm.norm.weight.numpy().astype(np.float64)[: config.channels]
            return x / np.sqrt(np.square(x).mean() + config.eps) * gain

        x = self.table[config.first].astype(np.float64)
        for block in self.blocks:
            h = rms(x, block.attn_norm)
            block.first = Tensor(h.astype(np.float32).reshape(config.channels, 1, 1)).realize()
            value = (weight(block.value) @ h).reshape(config.kv_heads, config.head_channels)
            x = x + weight(block.out) @ np.repeat(value, share, axis=0).reshape(-1)
            h = rms(x, block.mlp_norm)
            gate = weight(block.gate) @ h
            x = x + weight(block.down) @ (gate / (1 + np.exp(-gate)) * (weight(block.up) @ h))


# --------------------------------------------------------------------------
# The published weights
# --------------------------------------------------------------------------


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a safetensors file of bfloat16, float16 or float32
    arrays, as float32: a header that says where each is, and their bytes.
    Nothing in it is run."""
    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    if not 2 <= length <= min(len(data) - 8, 1 << 22):
        raise ValueError(f"{path} is not a safetensors file")
    header, body = json.loads(data[8 : 8 + length]), data[8 + length :]
    header.pop("__metadata__", None)
    kinds = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
    out = {}
    for name, entry in header.items():
        start, stop = entry["data_offsets"]
        if entry["dtype"] not in kinds or not 0 <= start <= stop <= len(body):
            raise ValueError(f"{path}: {name} is not an array of floats in the file")
        array = np.frombuffer(body[start:stop], dtype=kinds[entry["dtype"]])
        if entry["dtype"] == "BF16":
            # A bfloat16 is the upper half of a float32.
            array = (array.astype(np.uint32) << 16).view(np.float32)
        out[name] = array.reshape(tuple(entry["shape"])).astype(np.float32)
    return out


def load_weights(model: SmolLM2, arrays: dict[str, np.ndarray]) -> None:
    """Puts the arrays, by their published names, into ``model``, and works
    out the first position's constants from them. Every array must be there
    with its shape, and none may be left over."""
    config, c = model.config, model.config.channels
    kv = config.kv_heads * config.head_channels
    given = dict(arrays)

    def take(name: str, *shape: int) -> np.ndarray:
        array = given.pop(name)
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, not {shape}")
        return array

    def put(layer: nn.Conv2d, name: str, c_out: int, c_in: int) -> None:
        weight = take(name, c_out, c_in).reshape(c_out, c_in, 1, 1)
        layer.weight = Tensor(np.ascontiguousarray(weight)).realize()

    model.table = take("model.embed_tokens.weight", config.vocab, c)
    model.output.weight = Tensor(model.table.reshape(config.vocab, c, 1, 1)).realize()
    for k, block in enumerate(model.blocks):
        at = f"model.layers.{k}"
        block.attn_norm.set_gain(take(f"{at}.input_layernorm.weight", c))
        put(block.query, f"{at}.self_attn.q_proj.weight", c, c)
        put(block.key, f"{at}.self_attn.k_proj.weight", kv, c)
        put(block.value, f"{at}.self_attn.v_proj.weight", kv, c)
        put(block.out, f"{at}.self_attn.o_proj.weight", c, c)
        block.mlp_norm.set_gain(take(f"{at}.post_attention_layernorm.weight", c))
        put(block.gate, f"{at}.mlp.gate_proj.weight", config.intermediate, c)
        put(block.up, f"{at}.mlp.up_proj.weight", config.intermediate, c)
        put(block.down, f"{at}.mlp.down_proj.weight", c, config.intermediate)
    model.final_norm.set_gain(take("model.norm.weight", c))
    if given:
        raise ValueError(f"arrays the model does not use: {sorted(given)[:5]}")
    model.fix_first()


# --------------------------------------------------------------------------
# From a question to a proof
# --------------------------------------------------------------------------

#: The questions the real model answers to make the texts it is quantized on.
QUESTIONS = Path(__file__).resolve().parents[1] / "tools" / "smollm2_questions.txt"
#: How many of them. The scales are chosen on these texts and no others.
SAMPLES = 48
#: A chain is cut so that no segment has more elements than this: about
#: 25 GB to prove the largest.
MAX_ELEMENTS = 10_000_000


def write_replies(
    pick: Callable[[np.ndarray], np.ndarray], prompts: list[list[int]], config: Config
) -> list[list[int]]:
    """Each prompt followed by the reply a model writes to it, a token at a
    time. ``pick`` is the model: for (n, tokens - 1) ids, the texts without
    their first token, the (n, tokens - 1) tokens it picks.

    The model reads the text so far, filled to its length with the end token,
    and its pick at the text's last position is the next token. No position
    reads a later one, so the filling changes nothing before it. A reply
    ends with the end token, or when the text is as long as the model.
    """
    texts = np.full((len(prompts), config.tokens), config.end, dtype=np.int32)
    lengths = []
    for n, prompt in enumerate(prompts):
        if not 1 < len(prompt) < config.tokens:
            raise ValueError(f"a prompt of {len(prompt)} tokens leaves no room in a model of {config.tokens}")
        texts[n, : len(prompt)] = prompt
        lengths.append(len(prompt))
    writing = [True] * len(prompts)
    while any(writing):
        picks = np.asarray(pick(after_first(texts, config))).reshape(len(prompts), config.tokens - 1)
        for n in range(len(prompts)):
            if writing[n]:
                # The pick at position p of the text, which is place p - 1 of
                # what the model reads, is the token for position p + 1.
                token = int(picks[n, lengths[n] - 2])
                texts[n, lengths[n]] = token
                lengths[n] += 1
                writing[n] = token != config.end and lengths[n] < config.tokens
    return [texts[n, : lengths[n]].tolist() for n in range(len(prompts))]


def as_rows(texts: list[list[int]], config: Config) -> np.ndarray:
    """Texts as (n, tokens) ids, each filled to the model's length with the
    end token."""
    rows = np.full((len(texts), config.tokens), config.end, dtype=np.int32)
    for n, text in enumerate(texts):
        rows[n, : len(text)] = text
    return rows


def real_replies(model: SmolLM2, prompts: list[list[int]], batch: int = 16) -> list[list[int]]:
    """Each prompt with the reply the model in real numbers writes to it:
    texts like those the model will read, to quantize it on."""

    def real_pick(ids: np.ndarray) -> np.ndarray:
        parts = [model(Tensor(ids[at : at + batch])).numpy() for at in range(0, len(ids), batch)]
        return np.concatenate(parts)

    return write_replies(real_pick, prompts, model.config)


def quantize(model: SmolLM2, texts: list[list[int]]):
    """The integer model: `st.quantize` on texts, each a prompt and a reply.

    ``max_bits=16`` lets the residual stream and what writes into it be up to
    16 bits wide, and ``weight_bits=12`` lets a layer's weights be up to 12.
    A language model needs both: with int8 alone this one's integer model
    picks the real model's token at 80% of a reply's positions, and with them
    at 85% (`docs/LANGUAGE_MODEL_ACCURACY.md`).
    """
    samples = after_first(as_rows(texts, model.config), model.config)
    return st.quantize(model, samples, percentile="least error", max_bits=16, weight_bits=12, batch=4)


def prove_reply(quantized, prompt: list[int], config: Config, work: Path, parameters: str) -> dict:
    """The integer model's reply to a prompt, proved and checked. Gives the
    text, the model's picks and whether the proof and the reply hold; the
    commitment, the statement and the proof are left in ``work``."""
    description = quantized.description

    def integer_pick(ids: np.ndarray) -> np.ndarray:
        return quantized.evaluate(quantized.to_input(ids), batch=len(ids))

    start = time.time()
    (text,) = write_replies(integer_pick, [prompt], config)
    seconds = {"write the reply": time.time() - start}
    # What the model reads, and the proof's public input: the text without
    # its first token, filled to the model's length.
    ids = after_first(as_rows([text], config), config)[0]

    # Once for the model: a commitment for texts of this length.
    start = time.time()
    chain = st.segment(description, max_elements=MAX_ELEMENTS)
    commitment = st.setup(chain, work / "model", parameters=parameters)
    seconds["commit to the model"] = time.time() - start

    # Once for a text: every value of the pass, then the proof.
    start = time.time()
    run = work / "run"
    picks = st.run_chain(chain, quantized.to_input(ids), run).numpy().reshape(-1)
    proof = st.prove_chain(work / "model", run)
    seconds["prove"] = time.time() - start

    # Anywhere, with only the commitment, the ids, the picks and the proof.
    start = time.time()
    accepted = st.verify(commitment, public_input=ids, public_output=picks, proof=proof)
    seconds["verify"] = time.time() - start
    # The pick at position p of the text is for token p + 1.
    reply = range(len(prompt) - 1, len(text) - 1)
    picked = all(int(picks[p - 1]) == text[p + 1] for p in reply)

    statement = {
        "ids": ids.tolist(),
        "picks": picks.tolist(),
        "prompt": len(prompt),
        "length": len(text),
        "first": config.first,
    }
    (run / "statement.json").write_text(json.dumps(statement))
    return {
        "text": text,
        "picks": picks,
        "the proof is accepted": bool(accepted),
        "each reply token is the model's pick": picked,
        "commitment": commitment,
        "statement": run / "statement.json",
        "proof": proof,
        "segments": len(chain.segments),
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", help="the folder with model.safetensors and tokenizer.json")
    parser.add_argument("question")
    parser.add_argument("--work", default="smollm2-work", help="where the integer model and the proof are kept")
    parser.add_argument("--draft", action="store_true", help="the unreviewed-draft-1 parameters, not insecure-test")
    parser.add_argument("--questions", default=str(QUESTIONS), help="the questions the model is quantized on, one a line")
    args = parser.parse_args()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit('text becomes token ids with the tokenizers package: uv run --with "tokenizers<1" ...') from None
    files, work = Path(args.files), Path(args.work)
    tokenizer = Tokenizer.from_file(str(files / "tokenizer.json"))
    config = Config()

    def ids_of(question: str) -> list[int]:
        return tokenizer.encode(chat(question), add_special_tokens=False).ids

    saved = work / "quantized"
    if (saved / "quantized.json").exists():
        print(f"the integer model is read from {saved}")
        quantized = st.load_quantized(saved)
    else:
        print("reading the weights")
        model = SmolLM2(config)
        load_weights(model, read_safetensors(files / "model.safetensors"))
        questions = Path(args.questions).read_text().splitlines()[:SAMPLES]
        print(f"the real model answers {len(questions)} questions: about 17 minutes")
        start = time.time()
        texts = real_replies(model, [ids_of(question) for question in questions])
        print(f"answered in {time.time() - start:.0f} s; quantizing on those texts: about 25 minutes")
        start = time.time()
        quantized = quantize(model, texts)
        quantized.save(saved)
        print(f"quantized in {time.time() - start:.0f} s, and kept in {saved}")

    parameters = "unreviewed-draft-1" if args.draft else "insecure-test"
    made = prove_reply(quantized, ids_of(args.question), config, work, parameters)
    prompt = len(ids_of(args.question))
    print()
    print("the reply:", tokenizer.decode(made["text"][prompt:], skip_special_tokens=True).strip())
    print()
    for what, seconds in made["seconds"].items():
        print(f"{what}: {seconds:.1f} s")
    megabytes = made["proof"].stat().st_size / 1e6
    print(f"{made['segments']} proofs in one file of {megabytes:.1f} MB, under the {parameters} parameters")
    print("the proof is accepted:", made["the proof is accepted"])
    print("each token of the reply is the model's pick:", made["each reply token is the model's pick"])
    print()
    print("to check it again, anywhere, from these three files alone, with the repository's tools/verify_reply.py:")
    print(f"  python verify_reply.py {made['commitment']} {made['statement']} {made['proof']}")
    if not (made["the proof is accepted"] and made["each reply token is the model's pick"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
