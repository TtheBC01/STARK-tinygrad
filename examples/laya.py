"""Laya's decision model in real numbers, written with `stark_tinygrad.real`.

Laya (https://huggingface.co/convaiinnovations/laya, Apache 2.0) is a "System
1" decision model: given a question with options and a state, it gives a
distribution over the options. It is ModernBERT-large, fine-tuned, with a
head of its own. Its input is

    [CLS] <type> question: ... [SEP] [MASK] option 0 [MASK] option 1 ... [SEP] state [SEP]

and the decision is the softmax over the options of the scores its head
gives at their `[MASK]` markers, each divided by a temperature for the
question's type and number of options.

Here the head's scorer runs on every token, and the model's output is every
token's score. Which tokens are the markers is in the ids; taking their
scores and the softmax is left to the reader (`decide`), so that nothing in
the model reads at places the input chooses. The question's type is part of
the model: its learned vector is added to every token as a constant. The
second head, which says whether to act, is left out.

A commitment is for one length, `Config.tokens`. With `Config.pad`, the
padding token, a shorter text is its ids then the padding token to the end,
and every attention leaves the padded keys out, as Laya's own code does with
its attention mask (`docs/PADDING.md`). Without it, a text has exactly
`Config.tokens` tokens.

This module is an example, not part of the package. `docs/TEXT_ENCODERS.md`
is the plan it belongs to.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor, nn

from stark_tinygrad import real

#: The three kinds of question, in the order of Laya's type embedding.
QUESTION_TYPES = ("choice", "score", "noul")


@dataclass(frozen=True)
class Config:
    """The shape of the model. The defaults are Laya's: ModernBERT-large's
    encoder and Laya's head."""

    channels: int = 1024
    heads: int = 16
    layers: int = 28
    intermediate: int = 2624
    vocab: int = 50368
    #: Every third layer, from the first, attends to every token; the others
    #: to those at most `reach` away.
    global_every: int = 3
    reach: int = 64
    global_base: float = 160000.0
    local_base: float = 10000.0
    eps: float = 1e-5
    head_layers: int = 2
    head_hidden: int = 4096
    #: The length of the texts this model is for.
    tokens: int = 512
    #: The padding token, for a padded model; ModernBERT's is 50283. None:
    #: every text has exactly `tokens` tokens.
    pad: int | None = None

    @property
    def head_channels(self) -> int:
        return self.channels // self.heads

    @property
    def head_heads(self) -> int:
        """Laya's head has a head of attention for each 64 channels."""
        return max(1, self.channels // 64)


def gelu(x: Tensor) -> Tensor:
    """The exact one, by the error function, as ModernBERT and Laya have it."""
    return x.gelu("none")


def norm(channels: int, eps: float) -> nn.LayerNorm:
    """A layer normalization; one without offsets keeps its offsets at zero,
    since tinygrad's ignores the gains of one without them."""
    return nn.LayerNorm(channels, eps=eps)


def conv(c_in: int, c_out: int, bias: bool) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 1, bias=bias)


class EncoderLayer:
    """One layer of ModernBERT: attention, then a gated feed-forward layer,
    each after a layer normalization and added to the residual stream. The
    first layer has no normalization before its attention."""

    def __init__(self, config: Config, index: int) -> None:
        c, i = config.channels, config.intermediate
        self.config, self.index = config, index
        self.attn_norm = None if index == 0 else norm(c, config.eps)
        self.query, self.key, self.value, self.out = (conv(c, c, False) for _ in range(4))
        self.mlp_norm = norm(c, config.eps)
        self.up, self.gate, self.down = conv(c, i, False), conv(c, i, False), conv(i, c, False)
        self.attends_to_all = index % config.global_every == 0
        base = config.global_base if self.attends_to_all else config.local_base
        self.cos, self.sin = real.rotary_numbers(
            c, config.tokens, head=config.head_channels, base=base
        )
        self.mask = None if self.attends_to_all else real.window_mask(config.tokens, config.reach)

    def __call__(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        config = self.config
        h = x if self.attn_norm is None else real.layer_norm(x, self.attn_norm)
        half = config.head_channels // 2
        q = real.rotary(real.conv2d(h, self.query), self.cos, self.sin, half=half)
        k = real.rotary(real.conv2d(h, self.key), self.cos, self.sin, half=half)
        scores = real.channel_dot(q, k, groups=config.heads)
        average = real.softmax_average(
            scores,
            real.conv2d(h, self.value),
            temperature=float(np.sqrt(config.head_channels)),
            mask=self.mask,
            lengths=lengths,
        )
        x = real.add(x, real.conv2d(average, self.out))
        h = real.layer_norm(x, self.mlp_norm)
        gated = real.product(
            real.activation(real.conv2d(h, self.up), gelu), real.conv2d(h, self.gate)
        )
        return real.add(x, real.conv2d(gated, self.down))


class HeadLayer:
    """PyTorch's `TransformerEncoderLayer` with `norm_first`, as Laya's head
    has two: attention, then a feed-forward layer with ReLU, each after a
    layer normalization with offsets, and biases everywhere."""

    def __init__(self, config: Config) -> None:
        c = config.channels
        self.config = config
        self.norm1, self.norm2 = (norm(c, 1e-5) for _ in range(2))
        self.query, self.key, self.value, self.out = (conv(c, c, True) for _ in range(4))
        self.up, self.down = conv(c, config.head_hidden, True), conv(config.head_hidden, c, True)

    def __call__(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        heads = self.config.head_heads
        h = real.layer_norm(x, self.norm1)
        q, k, v = (real.conv2d(h, layer) for layer in (self.query, self.key, self.value))
        scores = real.channel_dot(q, k, groups=heads)
        temperature = float(np.sqrt(self.config.channels // heads))
        average = real.softmax_average(scores, v, temperature=temperature, lengths=lengths)
        x = real.add(x, real.conv2d(average, self.out))
        h = real.relu(real.conv2d(real.layer_norm(x, self.norm2), self.up))
        return real.add(x, real.conv2d(h, self.down))


class Laya:
    """The decision model for questions of one type, on (n, tokens) token ids.
    Gives (n, 1, 1, tokens): every token's score."""

    def __init__(self, config: Config, question_type: str = "choice") -> None:
        if question_type not in QUESTION_TYPES:
            raise ValueError(f"a question's type is one of {QUESTION_TYPES}")
        c = config.channels
        self.config, self.question_type = config, question_type
        self.table = np.zeros((config.vocab, c), dtype=np.float32)
        self.embedding_norm = norm(c, config.eps)
        self.layers = [EncoderLayer(config, k) for k in range(config.layers)]
        self.final_norm = norm(c, config.eps)
        #: The question type's vector, on every token.
        self.type_vector = Tensor.zeros(c, 1, config.tokens)
        self.head = [HeadLayer(config) for _ in range(config.head_layers)]
        self.scorer_norm = norm(c, 1e-5)
        self.scorer_dense = conv(c, c, True)
        self.scorer_out = conv(c, 1, True)

    def __call__(self, ids: Tensor) -> Tensor:
        pad = self.config.pad
        lengths = None if pad is None else real.text_lengths(ids, pad)
        h = real.layer_norm(real.embedding(ids, self.table, pad=pad), self.embedding_norm)
        for layer in self.layers:
            h = layer(h, lengths)
        h = real.layer_norm(h, self.final_norm)
        h = real.add(h, real.constant(self.type_vector, h))
        for layer in self.head:
            h = layer(h, lengths)
        h = real.activation(real.conv2d(real.layer_norm(h, self.scorer_norm), self.scorer_dense), gelu)
        return real.conv2d(h, self.scorer_out)


# --------------------------------------------------------------------------
# The published weights
# --------------------------------------------------------------------------


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a safetensors file of float16 or float32 arrays, as
    float32: a header that says where each is, and their bytes. Nothing in
    it is run."""
    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    if not 2 <= length <= min(len(data) - 8, 1 << 22):
        raise ValueError(f"{path} is not a safetensors file")
    header, body = json.loads(data[8 : 8 + length]), data[8 + length :]
    header.pop("__metadata__", None)
    kinds = {"F16": "<f2", "F32": "<f4"}
    out = {}
    for name, entry in header.items():
        start, stop = entry["data_offsets"]
        if entry["dtype"] not in kinds or not 0 <= start <= stop <= len(body):
            raise ValueError(f"{path}: {name} is not an array of floats in the file")
        array = np.frombuffer(body[start:stop], dtype=kinds[entry["dtype"]])
        out[name] = array.reshape(tuple(entry["shape"])).astype(np.float32)
    return out


def load_weights(model: Laya, arrays: dict[str, np.ndarray]) -> None:
    """Puts Laya's arrays, by their published names, into ``model``. Every
    array the model uses must be there with its shape. The second head and
    the temperatures are not part of the model and are left."""
    config, c = model.config, model.config.channels
    given = dict(arrays)

    def take(name: str, *shape: int) -> np.ndarray:
        array = given.pop(name)
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, not {shape}")
        return array

    def put(owner, attribute: str, value: np.ndarray) -> None:
        old = getattr(owner, attribute)
        setattr(owner, attribute, Tensor(value.astype(np.float32).reshape(old.shape)).realize())

    def put_norm(layer: nn.LayerNorm, prefix: str, offset: bool) -> None:
        put(layer, "weight", take(f"{prefix}.weight", c))
        if offset:
            put(layer, "bias", take(f"{prefix}.bias", c))

    def put_convs(convs, weight: np.ndarray, bias: np.ndarray | None) -> None:
        parts = np.split(weight, len(convs))
        biases = np.split(bias, len(convs)) if bias is not None else [None] * len(convs)
        for layer, w, b in zip(convs, parts, biases):
            put(layer, "weight", w)
            if b is not None:
                put(layer, "bias", b)

    model.table = take("encoder.embeddings.tok_embeddings.weight", config.vocab, c)
    put_norm(model.embedding_norm, "encoder.embeddings.norm", False)
    for k, layer in enumerate(model.layers):
        at = f"encoder.layers.{k}"
        if layer.attn_norm is not None:
            put_norm(layer.attn_norm, f"{at}.attn_norm", False)
        qkv = take(f"{at}.attn.Wqkv.weight", 3 * c, c)
        put_convs((layer.query, layer.key, layer.value), qkv, None)
        put(layer.out, "weight", take(f"{at}.attn.Wo.weight", c, c))
        put_norm(layer.mlp_norm, f"{at}.mlp_norm", False)
        put_convs((layer.up, layer.gate), take(f"{at}.mlp.Wi.weight", 2 * config.intermediate, c), None)
        put(layer.down, "weight", take(f"{at}.mlp.Wo.weight", c, config.intermediate))
    put_norm(model.final_norm, "encoder.final_norm", False)
    types = take("type_emb.weight", len(QUESTION_TYPES), c)
    row = types[QUESTION_TYPES.index(model.question_type)]
    model.type_vector = Tensor(np.repeat(row[:, None, None], config.tokens, axis=2)).realize()
    for k, layer in enumerate(model.head):
        at = f"head.layers.{k}"
        put_norm(layer.norm1, f"{at}.norm1", True)
        put_convs(
            (layer.query, layer.key, layer.value),
            take(f"{at}.self_attn.in_proj_weight", 3 * c, c),
            take(f"{at}.self_attn.in_proj_bias", 3 * c),
        )
        put(layer.out, "weight", take(f"{at}.self_attn.out_proj.weight", c, c))
        put(layer.out, "bias", take(f"{at}.self_attn.out_proj.bias", c))
        put_norm(layer.norm2, f"{at}.norm2", True)
        put(layer.up, "weight", take(f"{at}.linear1.weight", config.head_hidden, c))
        put(layer.up, "bias", take(f"{at}.linear1.bias", config.head_hidden))
        put(layer.down, "weight", take(f"{at}.linear2.weight", c, config.head_hidden))
        put(layer.down, "bias", take(f"{at}.linear2.bias", c))
    put_norm(model.scorer_norm, "scorer.0", True)
    put(model.scorer_dense, "weight", take("scorer.1.weight", c, c))
    put(model.scorer_dense, "bias", take("scorer.1.bias", c))
    put(model.scorer_out, "weight", take("scorer.3.weight", 1, c))
    put(model.scorer_out, "bias", take("scorer.3.bias", 1))
    left = sorted(name for name in given if not name.startswith(("act_head.", "temperature")))
    if left:
        raise ValueError(f"arrays the model does not use: {left[:5]}")


def decide(scores: np.ndarray, markers: list[int], temperature: float) -> np.ndarray:
    """The decision: the softmax over the options of their markers' scores,
    each divided by the temperature for the question's type and number of
    options. Outside the proof, on numbers it states."""
    logits = np.asarray(scores, dtype=np.float64).reshape(-1)[markers] / temperature
    e = np.exp(logits - logits.max())
    return e / e.sum()
