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
the model: its learned vector is added to every token as a constant.

Laya's confidence in a decision (`confidence`) is a function of the
decision, so it too is the reader's.

The second head, which says whether to act, reads the first token's hidden
state and four numbers made from the options' scores (`docs/SECOND_HEAD.md`).
It is off unless `Config.second_head`: its act probability was 1 on every
question measured, and Laya's README says to use the confidence instead.
Its first layer is split: the part that reads the hidden state is in the
model, as a 1 x 1 convolution on every token joined to the scores along the
channels, so that the output is (1 + 256, 1, tokens). The rest is `act`, on
numbers the model states, as `decide` is. `split` takes the output apart.

The join has one scale, and Laya's first layer at token 0 is in the
thousands where its scores are below 10. So the model states that layer
times `Config.act_scale`, a power of two that brings it to the scores' range,
and `split` divides it back.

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
import math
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
    #: The second head's part in the model, and its width. Without it the
    #: output is the scores alone, as in milestones 24 and 25. Off: Laya's
    #: act probability is 1 on every question measured, and Laya's README
    #: says not to use it (`docs/SECOND_HEAD.md`); `confidence` is what it
    #: says to use, and needs nothing in the model.
    second_head: bool = False
    act_hidden: int = 256
    #: What the model states of the second head's first layer is that layer
    #: times this: a power of two, so that the scores keep their scale in the
    #: join (`docs/SECOND_HEAD.md`, step 1).
    act_scale: float = 2.0**-10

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
    Gives (n, 1, 1, tokens), every token's score; with the second head,
    (n, 1 + 256, 1, tokens), the scores then the second head's first layer at
    every token, of which `act` reads token 0's."""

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
        self.act_in = conv(c, config.act_hidden, True) if config.second_head else None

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
        g = real.activation(real.conv2d(real.layer_norm(h, self.scorer_norm), self.scorer_dense), gelu)
        scores = real.conv2d(g, self.scorer_out)
        if self.act_in is None:
            return scores
        return real.concat([scores, real.conv2d(h, self.act_in)], axis="channels")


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
    array the model uses must be there with its shape. The second head's part
    outside the model (`ActHead`) and the temperatures are left; without the
    second head, all of it is."""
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
    if model.act_in is not None:
        first = given.pop("act_head.0.weight")
        if first.shape != (config.act_hidden, c + 4):
            raise ValueError(f"act_head.0.weight has shape {first.shape}, not {(config.act_hidden, c + 4)}")
        put(model.act_in, "weight", first[:, :c] * config.act_scale)
        put(model.act_in, "bias", take("act_head.0.bias", config.act_hidden) * config.act_scale)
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


def confidence(p: np.ndarray) -> float:
    """Laya's confidence in a decision ``p`` (`decide`): 1 minus its entropy
    over the logarithm of the number of options, as `confidence_from_probs`
    in Laya's `rl_common.py`; 1 for one option. Outside the proof, on numbers
    it states."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if len(p) < 2:
        return 1.0
    entropy = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum()
    return float(1.0 - entropy / math.log(len(p)))


def split(output: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray | None]:
    """The model's output, (n, 1 + 256, 1, tokens) or (n, 1, 1, tokens), as
    every token's score, (n, tokens), and the second head's first layer at
    token 0, (n, 256), divided back by `Config.act_scale`, or None without
    the second head."""
    output = np.asarray(output).reshape(-1, 1 + config.act_hidden * config.second_head, config.tokens)
    return output[:, 0], output[:, 1:, 0] / config.act_scale if config.second_head else None


@dataclass(frozen=True)
class ActHead:
    """The second head's numbers that are outside the model: the first
    layer's weights for the four statistics, (256, 4), and the last layer,
    (2, 256) and (2,)."""

    statistics: np.ndarray
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], channels: int) -> "ActHead":
        first, weight, bias = (np.asarray(arrays[f"act_head.{k}"], dtype=np.float64) for k in ("0.weight", "2.weight", "2.bias"))
        if first.shape[1] != channels + 4 or weight.shape != (2, first.shape[0]) or bias.shape != (2,):
            raise ValueError("act_head's arrays are not of a second head for these channels")
        return cls(first[:, channels:], weight, bias)


def statistics(scores: np.ndarray, markers: list[int]) -> np.ndarray:
    """The four numbers the second head reads besides the hidden state, as
    Laya's `DecisionModel.forward` makes them: from the softmax of the
    markers' scores, without the temperature, its largest value, how far it
    is from the second, its entropy over the logarithm of the number of
    options, and the number of options over 255. Fewer than 2 options count
    as 2, as Laya's code has it."""
    logits = np.asarray(scores, dtype=np.float64).reshape(-1)[markers]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    k = max(len(markers), 2)
    entropy = -(p * np.log(np.maximum(p, 1e-9))).sum() / np.log(k)
    first, second = np.sort(np.concatenate([p, [0.0]]))[::-1][:2]
    return np.array([first, first - second, entropy, k / 255.0])


def act_logits(scores: np.ndarray, first: np.ndarray, markers: list[int], head: ActHead) -> np.ndarray:
    """The second head's two outputs, from a question's scores and its first
    layer at token 0 (`split`)."""
    z = np.asarray(first, dtype=np.float64) + head.statistics @ statistics(scores, markers)
    hidden = 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    return head.weight @ hidden + head.bias


def act(scores: np.ndarray, first: np.ndarray, markers: list[int], head: ActHead) -> float:
    """The act probability, as Laya's API returns it: the first of the
    softmax of the second head's outputs. Outside the proof, on numbers it
    states and the numbers of `ActHead`."""
    logits = act_logits(scores, first, markers, head)
    e = np.exp(logits - logits.max())
    return float(e[0] / e.sum())
