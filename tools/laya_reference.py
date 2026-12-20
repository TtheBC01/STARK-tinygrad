"""Writes `tests/data/laya_reference.npz`: a small Laya, with random weights,
and the scores its reference implementation gives on one input.

The reference is ModernBERT as Hugging Face `transformers` has it, and
Laya's head as Laya's code has it (`DecisionModel` in its `rl_common.py`),
written out here with PyTorch's own layers. Run once, in an environment with
PyTorch and `transformers`, which the package does not depend on:

    python tools/laya_reference.py tests/data/laya_reference.npz

Nothing is downloaded: the configuration is made here, and the weights are
random. The test that reads the file (`tests/test_laya.py`) needs neither
PyTorch nor `transformers`.

With Laya's own weights, it scores questions instead, for the measurement of
step 2 of milestone 24:

    python tools/laya_reference.py --laya LAYA_DIR QUESTIONS.npz OUT.npz

`LAYA_DIR` holds Laya's `model.safetensors` and `encoder/config.json`, and
`QUESTIONS.npz` is from `tools/laya_questions.py`. `OUT.npz` has `scores`,
every token's score for each question, and `hidden`, the encoder's output for
the first few. Questions of their own lengths (`--natural`) are each scored
alone, at their length, with no padding; their scores past it are 0.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import transformers
from torch import nn
from transformers import ModernBertConfig, ModernBertModel

#: Small, but with every part: two layers that attend to every token, two to
#: those at most 2 away, heads of 16 channels, and Laya's head of two layers.
CONFIG = dict(
    hidden_size=32,
    intermediate_size=16,
    num_hidden_layers=4,
    num_attention_heads=2,
    vocab_size=50,
    max_position_embeddings=64,
    global_attn_every_n_layers=3,
    local_attention=4,
    global_rope_theta=160000.0,
    local_rope_theta=10000.0,
    norm_eps=1e-5,
    norm_bias=False,
    attention_bias=False,
    mlp_bias=False,
    hidden_activation="gelu",
    embedding_dropout=0.0,
    attention_dropout=0.0,
    mlp_dropout=0.0,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    cls_token_id=1,
    sep_token_id=2,
)
TOKENS, QUESTION_TYPE, SEED = 12, 1, 20261217
QUERY_KEY_GAIN = 25.0


class Head(nn.Module):
    """Laya's head as `DecisionModel` builds it, but for the second head."""

    def __init__(self, d: int, layers: int = 2) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, max(1, d // 64), 4 * d, 0.0, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, h: torch.Tensor, qtype: torch.Tensor) -> torch.Tensor:
        h = h + self.type_emb(qtype)[:, None, :]
        pad = torch.zeros(h.shape[:2], dtype=torch.bool)
        for layer in self.head.layers:
            h = layer(h, src_key_padding_mask=pad)
        # On every token: the reference gathers the markers first.
        return self.scorer(h).squeeze(-1)


def main(path: str) -> None:
    torch.manual_seed(SEED)
    config = ModernBertConfig(**CONFIG)
    config._attn_implementation = "eager"
    encoder = ModernBertModel(config).eval()
    head = Head(config.hidden_size).eval()
    # Gains and offsets away from 1 and 0, so that a gain or an offset put in
    # the wrong place shows. Queries and keys many times larger than at
    # initialization, so that attention is sharp: with the scores near zero
    # it is nearly an even average, and the rotary and the window would hardly
    # change it.
    with torch.no_grad():
        for layer in encoder.layers:
            layer.attn.Wqkv.weight[: 2 * config.hidden_size].mul_(QUERY_KEY_GAIN)
        for module in list(encoder.modules()) + list(head.modules()):
            if isinstance(module, nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                if module.bias is not None:
                    module.bias.add_(0.3 * torch.randn_like(module.bias))
    ids = torch.randint(3, config.vocab_size, (1, TOKENS))
    with torch.no_grad():
        hidden = encoder(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        scores = head(hidden, torch.tensor([QUESTION_TYPE]))
    arrays = {f"encoder.{k}": v for k, v in encoder.state_dict().items()}
    arrays |= {k: v for k, v in head.state_dict().items()}
    weights = {f"weight/{k}": v.numpy().astype(np.float32) for k, v in arrays.items()}
    np.savez_compressed(
        path,
        ids=ids.numpy().astype(np.int32),
        question_type=np.int64(QUESTION_TYPE),
        hidden=hidden.numpy().astype(np.float32),
        scores=scores.numpy().astype(np.float32),
        versions=np.array([torch.__version__, transformers.__version__]),
        **weights,
    )
    print(f"wrote {path}: {len(weights)} arrays, torch {torch.__version__}, "
          f"transformers {transformers.__version__}")


def score_questions(laya: str, questions: str, out: str, batch: int = 16, keep_hidden: int = 4) -> None:
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    torch.set_grad_enabled(False)
    settings = json.loads((Path(laya) / "encoder" / "config.json").read_text())
    config = ModernBertConfig(**settings)
    config._attn_implementation = "eager"
    encoder = ModernBertModel(config).eval()
    head = Head(config.hidden_size).eval()
    weights = {k: v.float() for k, v in load_file(str(Path(laya) / "model.safetensors")).items()}
    left = encoder.load_state_dict({k[8:]: v for k, v in weights.items() if k.startswith("encoder.")}, strict=True)
    mine = {k: v for k, v in weights.items() if k.split(".")[0] in ("head", "type_emb", "scorer")}
    head.load_state_dict(mine, strict=True)
    print("loaded", left)
    with np.load(questions) as z:
        ids, types = z["ids"], z["question_type"]
        lengths = z["length"] if "length" in z.files else None
    scores, hidden = [], []
    if lengths is not None and (lengths < ids.shape[1]).any():
        for k, (row, n) in enumerate(zip(ids, lengths)):
            x = torch.from_numpy(row[None, :n].astype(np.int64))
            h = encoder(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
            if k < keep_hidden:
                hidden.append(np.pad(h.numpy(), ((0, 0), (0, ids.shape[1] - n), (0, 0))))
            row_scores = head(h, torch.from_numpy(types[k : k + 1].astype(np.int64))).numpy()
            scores.append(np.pad(row_scores, ((0, 0), (0, ids.shape[1] - n))))
            if (k + 1) % 16 == 0:
                print(f"{k + 1} of {len(ids)}", flush=True)
        batch = len(ids)
    for start in range(0, len(ids) if not scores else 0, batch):
        x = torch.from_numpy(ids[start : start + batch].astype(np.int64))
        h = encoder(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
        if len(hidden) * batch < keep_hidden:
            hidden.append(h.numpy())
        scores.append(head(h, torch.from_numpy(types[start : start + batch].astype(np.int64))).numpy())
        print(f"{start + len(x)} of {len(ids)}", flush=True)
    np.savez(
        out,
        scores=np.concatenate(scores).astype(np.float32),
        hidden=np.concatenate(hidden)[:keep_hidden].astype(np.float32),
        versions=np.array([torch.__version__, transformers.__version__]),
    )


if __name__ == "__main__":
    if sys.argv[1] == "--laya":
        score_questions(*sys.argv[2:5])
    else:
        main(sys.argv[1])
