"""SmolLM2 in real numbers, written with `tinystark.real`.

SmolLM2-135M-Instruct (https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct,
Apache 2.0) is a small language model of Llama's design: 30 blocks 576 wide,
each an attention and a gated feed-forward layer after an RMS normalization,
with rotary positions and three key and value heads shared among nine query
heads. Its input is token ids. At every position it has a score for every
token of the vocabulary, and its output is the token with the largest: the
one it would write next there (`real.argmax`, as `Tensor.argmax`).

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

This module is an example, not part of the package. `docs/LANGUAGE_MODELS.md`
is the plan it belongs to.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor, nn

from tinystark import real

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
