"""Milestone 24, the exit test: small encoders with every new operation,
proved as chains.

Random models of text, as `test_text_operations.py` makes them: an
embedding of token ids, then blocks of attention with rotary on the queries
and keys and a mask or none, a gated feed-forward layer, residual adds, and
a dense layer. Each goes from ``st.export`` through ``st.segment``, setup,
proving and verification on the command line, and gives what
``st.evaluate_batch`` gives. The first segment takes the ids; the rest take
int8 boundaries.
"""

import json
import warnings

import numpy as np
import pytest
from test_text_operations import random_text_model

import stark_tinygrad as st


def chained(rng, tmp_path, prover):
    model, tokens, vocab = random_text_model(rng)
    description = st.export(model, (tokens,), vocab=vocab)
    total = sum(int(np.prod(s)) for s in description.shapes.values())
    chain = st.segment(description, max_elements=total // 3 + 1)
    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    commitment = st.setup(chain, model_dir, parameters="insecure-test", prover=prover)
    ids = rng.integers(0, vocab, tokens)
    ids[0], ids[-1] = 0, vocab - 1
    y = st.run_chain(chain, ids, run_dir).numpy()
    return description, chain, commitment, model_dir, run_dir, ids, y


@pytest.mark.parametrize("seed", range(4))
def test_a_text_encoder_is_proved_as_a_chain(prover_binary, tmp_path, seed):
    prover = st.Prover(prover_binary)
    rng = np.random.default_rng(240 + seed)
    description, chain, commitment, model_dir, run_dir, ids, y = chained(rng, tmp_path, prover)
    kinds = {op.kind for op in description.ops}
    assert {"embedding", "rotary", "product", "softmax_average"} <= kinds
    assert len(chain.segments) >= 2 and chain.segments[0].vocab == description.vocab
    assert all(part.vocab is None for part in chain.segments[1:])
    # The chain's statement is the ids and the output, and the output is the
    # model's.
    with np.load(run_dir / "io.npz") as io:
        assert io[description.input_name].dtype == np.int32
        assert io[description.input_name].tolist() == ids.tolist()
    assert y.tolist() == st.evaluate_batch(description, ids[None])[0].tolist()
    proof = st.prove_chain(model_dir, run_dir, prover=prover)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", st.InsecureParametersWarning)
        assert st.verify(commitment, public_input=ids, public_output=y, proof=proof, prover=prover)
        other = ids.copy()
        other[1] = (other[1] + 1) % description.vocab
        assert not st.verify(commitment, public_input=other, public_output=y, proof=proof, prover=prover)
        wrong = y.copy()
        wrong[0] += 1 if wrong[0] < 100 else -1
        assert not st.verify(commitment, public_input=ids, public_output=wrong, proof=proof, prover=prover)
    first = json.loads(commitment.read_text())["segments"][0]
    assert first["public_input"]["vocab"] == description.vocab


def test_every_new_operation_and_a_mask_are_among_the_models():
    """The random models the test above proves have, between them, masks and
    softmaxes over every key."""
    masked = []
    for seed in range(4):
        model, tokens, vocab = random_text_model(np.random.default_rng(240 + seed))
        description = st.export(model, (tokens,), vocab=vocab)
        for op in description.ops:
            if op.kind == "softmax_average":
                masked.append(op.params.mask is not None)
    assert any(masked) and not all(masked), masked


def test_the_ids_of_a_chain_are_checked_before_they_are_narrowed(tmp_path):
    """An id past int32 that would wrap round to 1."""
    rng = np.random.default_rng(250)
    model, tokens, vocab = random_text_model(rng)
    chain = st.segment(st.export(model, (tokens,), vocab=vocab))
    ids = np.zeros(tokens, np.int64)
    ids[0] = 2**32 + 1
    with pytest.raises(st.QuantError):
        st.run_chain(chain, ids, tmp_path / "run")
