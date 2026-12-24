"""`examples/smollm2.py` writes SmolLM2, a small language model of Llama's
design, with `tinystark.real` (`docs/LANGUAGE_MODELS.md`, step 1).

Here a small one, with random weights, is held to the same model written
out in numpy the way Hugging Face `transformers` computes it: RMS
normalization as itself, rotary positions by halves of a head, and shared
key and value heads by repeating them. The example has neither as a layer,
and makes both from layers the package has.

The example does not compute the first position: it holds what the others
read of it as constants, worked out from the weights for the one token every
text begins with (`docs/LANGUAGE_MODEL_ACCURACY.md`, step 1). The reference
computes every position, and the two are compared at all but the first.

On the real weights the example was held to tinygrad's own `Transformer`,
outside the tests: see the plan's report.
"""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from test_trained_mobilenet import load_example
from tinygrad import Tensor, nn

smollm2 = load_example("smollm2")
#: Float32 rounding is below 1e-5 here. A mistake must show at ten times it.
TOLERANCE = 1e-4
SMALL = dict(channels=24, heads=6, kv_heads=2, layers=2, intermediate=16, vocab=40, tokens=10)


def arrays_of(config, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights under the published names."""
    rng = np.random.default_rng(seed)
    c, i, kv = config.channels, config.intermediate, config.kv_heads * config.head_channels

    def weight(*shape: int) -> np.ndarray:
        return (rng.normal(size=shape) / np.sqrt(shape[-1])).astype(np.float32)

    def gain() -> np.ndarray:
        return rng.uniform(0.5, 1.5, size=c).astype(np.float32)

    arrays = {"model.embed_tokens.weight": weight(config.vocab, c), "model.norm.weight": gain()}
    for k in range(config.layers):
        at = f"model.layers.{k}"
        arrays |= {
            f"{at}.input_layernorm.weight": gain(),
            f"{at}.self_attn.q_proj.weight": weight(c, c),
            f"{at}.self_attn.k_proj.weight": weight(kv, c),
            f"{at}.self_attn.v_proj.weight": weight(kv, c),
            f"{at}.self_attn.o_proj.weight": weight(c, c),
            f"{at}.post_attention_layernorm.weight": gain(),
            f"{at}.mlp.gate_proj.weight": weight(i, c),
            f"{at}.mlp.up_proj.weight": weight(i, c),
            f"{at}.mlp.down_proj.weight": weight(c, i),
        }
    return arrays


def small(**change):
    config = smollm2.Config(**(SMALL | change))
    model = smollm2.SmolLM2(config)
    arrays = arrays_of(smollm2.Config(**SMALL))
    smollm2.load_weights(model, arrays)
    return model, arrays


def llama(arrays, config, ids: np.ndarray) -> np.ndarray:
    """The scores of one text, (tokens, vocab), in float64."""
    a = {k: v.astype(np.float64) for k, v in arrays.items()}
    heads, kv, d = config.heads, config.kv_heads, config.head_channels
    tokens = len(ids)

    def rms(x, gain):
        return x / np.sqrt(np.square(x).mean(axis=-1, keepdims=True) + config.eps) * gain

    def turned(x):  # (tokens, heads, d)
        angle = np.arange(tokens)[:, None] * config.base ** (-np.arange(d // 2) * 2.0 / d)[None, :]
        cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
        first, second = x[..., : d // 2], x[..., d // 2 :]
        return np.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)

    x = a["model.embed_tokens.weight"][ids]
    for k in range(config.layers):
        at = f"model.layers.{k}"
        h = rms(x, a[f"{at}.input_layernorm.weight"])
        q = turned((h @ a[f"{at}.self_attn.q_proj.weight"].T).reshape(tokens, heads, d))
        key = turned((h @ a[f"{at}.self_attn.k_proj.weight"].T).reshape(tokens, kv, d))
        value = (h @ a[f"{at}.self_attn.v_proj.weight"].T).reshape(tokens, kv, d)
        key, value = (np.repeat(t, heads // kv, axis=1) for t in (key, value))
        scores = np.einsum("qhd,khd->hqk", q, key) / np.sqrt(d)
        scores = np.where(np.tril(np.ones((tokens, tokens), dtype=bool)), scores, -np.inf)
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        mixed = np.einsum("hqk,khd->qhd", p, value).reshape(tokens, -1)
        x = x + mixed @ a[f"{at}.self_attn.o_proj.weight"].T
        h = rms(x, a[f"{at}.post_attention_layernorm.weight"])
        gate = h @ a[f"{at}.mlp.gate_proj.weight"].T
        gate = gate / (1 + np.exp(-gate))
        x = x + (gate * (h @ a[f"{at}.mlp.up_proj.weight"].T)) @ a[f"{at}.mlp.down_proj.weight"].T
    return rms(x, a["model.norm.weight"]) @ a["model.embed_tokens.weight"].T


def ids_of(config, seed: int = 1) -> np.ndarray:
    """Two texts, each beginning with the token every text begins with."""
    ids = np.random.default_rng(seed).integers(0, config.vocab, size=(2, config.tokens)).astype(np.int32)
    ids[:, 0] = config.first
    return ids


def scores_of(model, ids: np.ndarray) -> np.ndarray:
    """(n, tokens - 1, vocab): the example's scores at every position of the
    texts but the first, as the reference has them."""
    return model.scores(Tensor(ids[:, 1:])).numpy()[:, :, 0, :].transpose(0, 2, 1)


def reference(arrays, config, ids: np.ndarray) -> np.ndarray:
    """The reference at the same positions: it computes the first, and its
    scores there are left out."""
    return np.stack([llama(arrays, config, text)[1:] for text in ids])


def test_the_example_is_llama_as_written_out():
    model, arrays = small()
    ids = ids_of(model.config)
    got = scores_of(model, ids)
    assert got.shape == (2, model.config.tokens - 1, model.config.vocab)
    assert np.abs(got - reference(arrays, model.config, ids)).max() < TOLERANCE


def test_the_models_output_is_the_token_with_the_largest_score():
    """What the model gives is ids: at each position but the first, the
    token the reference scores highest."""
    model, arrays = small()
    ids = ids_of(model.config)
    got = model(Tensor(ids[:, 1:])).numpy()
    assert got.dtype == np.int32 and got.shape == (2, 1, model.config.tokens - 1)
    assert np.array_equal(got[:, 0], reference(arrays, model.config, ids).argmax(axis=-1))


@pytest.mark.parametrize(
    "change",
    [dict(base=10000.0), dict(eps=1e-2), dict(heads=3, kv_heads=1), dict(first=5)],
    ids=["rotary base", "eps", "larger heads", "constants for another first token"],
)
def test_the_comparison_would_see_a_mistake(change):
    """The reference keeps the configuration; the example is given another."""
    model, arrays = small()
    other = smollm2.SmolLM2(smollm2.Config(**(SMALL | change)))
    smollm2.load_weights(other, arrays)
    ids = ids_of(model.config)
    want = reference(arrays, model.config, ids)
    assert np.abs(scores_of(other, ids) - want).max() > 10 * TOLERANCE


@pytest.mark.parametrize("wrong", ["queries turned as from position 0", "a mask that hides position 0"])
def test_the_comparison_would_see_the_first_position_misplaced(wrong):
    """The queries are of positions 1 on, and each reads the first position."""
    model, arrays = small()
    config = model.config
    ids = ids_of(config)
    numbers = dict(head=config.head_channels, base=config.base)
    for block in model.blocks:
        if wrong.startswith("queries"):
            turn = smollm2.real.rotary_numbers(config.channels, config.tokens, **numbers)
            block.query_turn = tuple(a[:, :, :-1] for a in turn)
        else:
            block.mask = block.mask.copy()
            block.mask[:, 0] = False
    assert np.abs(scores_of(model, ids) - reference(arrays, config, ids)).max() > 10 * TOLERANCE


def test_the_constants_are_the_first_positions_normalized_stream():
    """Each block's constant against the same thing computed with the
    package's own layers, on the one token, as the model was written before:
    position 0 reads itself alone."""
    model, _ = small()
    config = model.config
    x = smollm2.real.embedding(Tensor(np.array([[config.first]], dtype=np.int32)), model.table)
    for block in model.blocks:
        h = block.attn_norm(x)
        assert np.abs(h.numpy()[0] - block.first.numpy()).max() < 1e-5
        x = x + block.out(smollm2.spread(block.value(h), config))
        h = block.mlp_norm(x)
        x = x + block.down(block.gate(h).silu() * block.up(h))


def test_a_model_without_its_constants_does_not_run():
    config = smollm2.Config(**SMALL)
    with pytest.raises(ValueError, match="fix_first"):
        smollm2.SmolLM2(config)(Tensor(ids_of(config)[:, 1:]))
    with pytest.raises(ValueError, match="fix_first"):
        smollm2.SmolLM2(config).scores(Tensor(ids_of(config)[:, 1:]))


def test_a_text_must_begin_with_the_first_token():
    config = smollm2.Config(**SMALL)
    ids = ids_of(config)
    assert np.array_equal(smollm2.after_first(ids, config), ids[:, 1:])
    other = ids.copy()
    other[1, 0] = config.first + 1
    with pytest.raises(ValueError, match="begins with"):
        smollm2.after_first(other, config)
    with pytest.raises(ValueError, match="token ids"):
        smollm2.after_first(ids[:, 1:], config)


def test_the_comparison_would_see_heads_shared_in_another_order(monkeypatch):
    """Query head ``h`` reads key and value head ``h // 3``, not ``h % 2``."""
    model, arrays = small()
    ids = ids_of(model.config)
    want = reference(arrays, model.config, ids)

    def in_turn(x, config):
        c = config.head_channels
        parts = [smollm2.real.take(x, g * c, (g + 1) * c, axis="channels") for g in range(config.kv_heads)]
        return smollm2.real.concat([parts[h % config.kv_heads] for h in range(config.heads)], axis="channels")

    monkeypatch.setattr(smollm2, "spread", in_turn)
    assert np.abs(scores_of(model, ids) - want).max() > 10 * TOLERANCE


def test_rms_normalization_is_tinygrads():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 24, 1, 5)).astype(np.float32) * 7
    gain = rng.uniform(0.5, 1.5, size=24).astype(np.float32)
    ours = smollm2.RmsNorm(24, 1e-5)
    ours.set_gain(gain)
    theirs = nn.RMSNorm(24, 1e-5)
    theirs.weight = Tensor(gain)
    want = theirs(Tensor(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2).numpy()
    assert np.abs(ours(Tensor(x)).numpy() - want).max() < 1e-5


def test_shared_heads_are_copies():
    config = smollm2.Config(**SMALL)
    d = config.head_channels
    x = np.arange(2 * config.kv_heads * d * 3, dtype=np.float32).reshape(2, config.kv_heads * d, 1, 3)
    got = smollm2.spread(Tensor(x), config).numpy()
    want = np.repeat(x.reshape(2, config.kv_heads, d, 1, 3), config.heads // config.kv_heads, axis=1)
    assert np.array_equal(got, want.reshape(2, config.channels, 1, 3))


def test_no_token_reads_a_later_one():
    """What makes a shorter text its ids followed by anything."""
    model, _ = small()
    ids = ids_of(model.config)
    other = ids.copy()
    other[:, 6:] = (other[:, 6:] + 1) % model.config.vocab
    # Row p of the scores is position p + 1 of the text.
    a, b = scores_of(model, ids), scores_of(model, other)
    assert np.abs(a[:, :5] - b[:, :5]).max() < 1e-5
    assert np.abs(a[:, 5:] - b[:, 5:]).max() > 10 * TOLERANCE


def test_the_chat_template_is_the_models():
    """As the `chat_template` of the model's `tokenizer_config.json` writes a
    question with no system turn given."""
    assert smollm2.chat("Hi?") == (
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
        "<|im_end|>\n<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"
    )


def safetensors(arrays: dict[str, tuple[str, np.ndarray]]) -> bytes:
    header, body = {}, b""
    for name, (kind, array) in arrays.items():
        header[name] = {"dtype": kind, "shape": list(array.shape), "data_offsets": [len(body), len(body) + array.nbytes]}
        body += array.tobytes()
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + body


def test_bfloat16_is_read_as_the_upper_half_of_a_float32(tmp_path):
    values = np.array([[1.0, -2.5, 0.0], [3.140625, -1e-3, 65280.0]], dtype=np.float32)
    upper = (values.view(np.uint32) >> 16).astype(np.uint16)
    path = tmp_path / "model.safetensors"
    path.write_bytes(safetensors({"a": ("BF16", upper), "b": ("F32", values)}))
    got = smollm2.read_safetensors(path)
    assert np.array_equal(got["b"], values)
    assert np.array_equal(got["a"], (upper.astype(np.uint32) << 16).view(np.float32))
    assert np.abs(got["a"] - values).max() <= np.abs(values).max() * 2.0**-8
    path.write_bytes(safetensors({"a": ("I64", np.zeros(2, dtype=np.int64))}))
    with pytest.raises(ValueError, match="not an array of floats"):
        smollm2.read_safetensors(path)


def test_the_weights_must_be_exactly_the_models():
    config = smollm2.Config(**SMALL)
    arrays = arrays_of(config)
    with pytest.raises(ValueError, match="does not use"):
        smollm2.load_weights(smollm2.SmolLM2(config), arrays | {"lm_head.bias": np.zeros(3)})
    with pytest.raises(KeyError):
        smollm2.load_weights(smollm2.SmolLM2(config), {k: v for k, v in arrays.items() if k != "model.norm.weight"})
    arrays["model.layers.1.self_attn.k_proj.weight"] = np.zeros((config.channels, config.channels), dtype=np.float32)
    with pytest.raises(ValueError, match="has shape"):
        smollm2.load_weights(smollm2.SmolLM2(config), arrays)


# --------------------------------------------------------------------------
# A reply, written by the integer model and proved (step 4)
# --------------------------------------------------------------------------


def load_tool(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_reply_is_written_by_the_integer_model_proved_and_checked(prover_binary, tmp_path):
    """The small model, quantized, writes a reply to a prompt a token at a
    time; the pass over the prompt and reply is proved; and the proof is
    checked by the tool that needs the commitment, the statement and the
    proof alone. Then each false statement is refused."""
    import subprocess
    import sys

    import tinystark as st

    reply_tool, prove_tool = load_tool("reply_smollm2"), load_tool("prove_smollm2")
    model, _ = small()
    config = model.config
    texts = np.random.default_rng(5).integers(0, config.vocab, size=(8, config.tokens)).astype(np.int32)
    texts[:, 0] = config.first
    quantized = st.quantize(model, smollm2.after_first(texts, config), max_bits=16, weight_bits=12)
    description = quantized.description
    assert description.choices == config.vocab and description.ops[-1].kind == "argmax"

    # Two prompts of four tokens, and no stop token: each reply runs to the
    # model's length.
    prompts = [texts[0, :4].tolist(), texts[1, :4].tolist()]
    written = reply_tool.replies(quantized, prompts, first=config.first, stop=None, fill=2)
    assert [(len(text["ids"]), text["prompt"]) for text in written] == [(config.tokens, 4)] * 2
    assert [text["ids"][:4] for text in written] == prompts
    # A reply is the model's picks: one pass over the whole text says so.
    for text in written:
        ids = np.array(text["ids"], dtype=np.int32)
        picks = quantized.evaluate(quantized.to_input(ids[None, 1:]))[0].reshape(-1)
        # The model reads the text from its second token: its pick at place
        # j is for the text's token j + 2.
        assert picks[2:-1].tolist() == text["ids"][4:]
        count = prove_tool.reply_is_picked(picks, ids, 4, config.tokens, 1)
        assert count == {"reply positions": 6, "the reply's token is the model's pick": 6}
    # A stop token ends a reply, and is its last.
    stop = written[0]["ids"][5]
    stopped = reply_tool.replies(quantized, prompts[:1], first=config.first, stop=stop, fill=2)[0]
    assert stopped["ids"] == written[0]["ids"][: stopped["ids"].index(stop, 4) + 1]
    with pytest.raises(SystemExit, match="does not begin with"):
        reply_tool.replies(quantized, [[config.first + 1, 3, 4]], first=config.first, stop=None, fill=2)
    with pytest.raises(SystemExit, match="leave no room"):
        reply_tool.replies(quantized, [written[0]["ids"]], first=config.first, stop=None, fill=2)

    # Proved, as a chain of two segments.
    prover = st.Prover(prover_binary)
    chain = st.segment(description, cuts=st.cuts(description)[len(st.cuts(description)) // 2 :][:1])
    commitment = st.setup(chain, tmp_path / "model", parameters="insecure-test", prover=prover)
    made = []
    for n, text in enumerate(written):
        ids = np.array(text["ids"][1:], dtype=np.int32)
        picks = st.run_chain(chain, quantized.to_input(ids), tmp_path / f"run{n}").numpy().reshape(-1)
        proof = st.prove_chain(tmp_path / "model", tmp_path / f"run{n}", prover=prover)
        statement = {"ids": ids.tolist(), "picks": picks.tolist(), "prompt": 4, "length": config.tokens, "first": config.first}
        made.append((statement, proof))

    def checked(statement: dict, proof) -> dict:
        path = tmp_path / "statement.json"
        path.write_text(json.dumps(statement))
        tool = Path(__file__).parent.parent / "tools" / "verify_reply.py"
        # A process of its own, which finds the package where this one did.
        package = str(Path(st.__file__).parent.parent)
        env = {**os.environ, "TINYSTARK_PROVER": str(prover_binary), "PYTHONPATH": package}
        command = [sys.executable, str(tool), str(commitment), str(path), str(proof)]
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        assert result.stdout, result.stderr
        verdict = json.loads(result.stdout)
        assert (result.returncode == 0) == verdict["the reply is the model's"]
        return verdict

    (first, proof0), (second, proof1) = made
    verdict = checked(first, proof0)
    assert verdict["the reply is the model's"] and verdict["reply tokens"] == 6
    assert verdict["the model chooses among"] == config.vocab

    def other(statement: dict, at: int, pick: bool = False) -> dict:
        changed = json.loads(json.dumps(statement))
        changed["ids"][at] = (changed["ids"][at] + 1) % config.vocab
        if pick:
            changed["picks"][at - 1] = changed["ids"][at]
        return changed

    refused = {
        "a reply token changed": (other(first, 6), proof0),
        "a reply token changed, and the pick to match": (other(first, 6, pick=True), proof0),
        "a prompt token changed": (other(first, 1), proof0),
        "the picks of another reply": ({**first, "picks": second["picks"]}, proof0),
        "the proof of another prompt": (first, proof1),
    }
    assert first["picks"] != second["picks"]
    for what, (statement, proof) in refused.items():
        verdict = checked(statement, proof)
        assert not verdict["the reply is the model's"], what
        assert not verdict["the proof is accepted"], what
    # A prompt said to be shorter claims a prompt token as the model's own.
    verdict = checked({**first, "prompt": 2}, proof0)
    assert verdict["the proof is accepted"] and not verdict["each is the model's pick"]
    assert not verdict["the reply is the model's"]


# --------------------------------------------------------------------------
# The example's own path from a question to a proof (step 5)
# --------------------------------------------------------------------------


def test_a_reply_is_written_a_token_at_a_time():
    """With a model that picks, at each place, the token after the one it
    reads there: a reply counts up from the prompt's last token."""
    config = smollm2.Config(**SMALL)
    seen = []

    def pick(ids):
        seen.append(ids.copy())
        return (ids + 1) % config.vocab

    written = smollm2.write_replies(pick, [[config.first, 5], [config.first, 20, 37]], config)
    # The first runs to the model's length. The second counts 38, 39, 0, 1
    # and then the end token, which is kept and ends it.
    assert written == [[1, 5, 6, 7, 8, 9, 10, 11, 12, 13], [1, 20, 37, 38, 39, 0, 1, 2]]
    # The model is given every text without its first token, filled with the
    # end token, and all of them together until the last is done.
    assert all(ids.shape == (2, config.tokens - 1) for ids in seen) and len(seen) == 8
    assert seen[0].tolist() == [[5] + [2] * 8, [20, 37] + [2] * 7]
    assert smollm2.as_rows(written, config).tolist() == [written[0], written[1] + [2, 2]]
    # A prompt has room for a reply, and begins as every text does.
    for prompt, message in [([1] * 10, "leaves no room"), ([1], "leaves no room"), ([3, 5], "begins with token 1")]:
        with pytest.raises(ValueError, match=message):
            smollm2.write_replies(pick, [prompt], config)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_the_example_proves_a_reply(prover_binary, tmp_path, monkeypatch):
    """The example's own steps, on the small model: quantized on the real
    model's replies, a reply written by the integer model, proved as a chain
    and checked; and the files it leaves are what the checking tool takes."""
    import subprocess
    import sys

    import tinystark as st

    model, _ = small()
    config = model.config
    rng = np.random.default_rng(6)
    prompts = [[config.first, *rng.integers(3, config.vocab, size=3).tolist()] for _ in range(8)]
    texts = smollm2.real_replies(model, prompts)
    assert [text[:4] for text in texts] == prompts
    quantized = smollm2.quantize(model, texts)
    assert quantized.description.choices == config.vocab
    assert quantized.description.spec_id == "tinystark-quant-v2"

    # Small enough that the model is cut, as the real one is.
    monkeypatch.setattr(smollm2, "MAX_ELEMENTS", 3000)
    monkeypatch.setenv("TINYSTARK_PROVER", str(prover_binary))
    made = smollm2.prove_reply(quantized, prompts[0], config, tmp_path, "insecure-test")
    assert made["segments"] > 1
    assert made["the proof is accepted"] and made["each reply token is the model's pick"]
    text = made["text"]
    assert text[:4] == prompts[0] and 4 < len(text) <= config.tokens
    # The reply is what one pass of the integer model picks.
    ids = smollm2.after_first(smollm2.as_rows([text], config), config)
    picks = quantized.evaluate(quantized.to_input(ids))[0].reshape(-1)
    assert picks.tolist() == made["picks"].tolist()
    assert picks[2 : len(text) - 2].tolist() == text[4:]
    # And the three files are a statement the tool accepts, and refuses with
    # a token of the reply changed.
    tool = Path(__file__).parent.parent / "tools" / "verify_reply.py"
    env = {**os.environ, "PYTHONPATH": str(Path(st.__file__).parent.parent)}

    def checked(statement: Path) -> dict:
        command = [sys.executable, str(tool), str(made["commitment"]), str(statement), str(made["proof"])]
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        assert result.stdout, result.stderr
        return json.loads(result.stdout)

    assert checked(made["statement"])["the reply is the model's"]
    statement = json.loads(made["statement"].read_text())
    assert statement["prompt"] == 4 and statement["length"] == len(text) and statement["first"] == config.first
    statement["ids"][4] = (statement["ids"][4] + 1) % config.vocab
    (tmp_path / "other.json").write_text(json.dumps(statement))
    assert not checked(tmp_path / "other.json")["the reply is the model's"]
