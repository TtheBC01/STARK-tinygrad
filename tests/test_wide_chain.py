"""Milestone 25, the exit test: a small model with every kind of wide tensor,
proved as a chain.

A small Laya with random weights, as `test_laya.py` makes it, quantized with
``max_bits=16``: its stream, the adds that write it and the convolutions that
write into them are wide, as are its gated products, and its layer
normalizations read the wide stream. It goes from ``st.quantize`` through
``st.segment``, cut at wide tensors and at an int8 one, setup, proving and
verification on the command line, and gives what ``st.evaluate_batch``
gives.
"""

import warnings

import numpy as np
import pytest
from test_laya import reference, small  # noqa: F401  (a fixture)

import tinystark as st
from tinystark.chain import part_dir


@pytest.mark.slow
def test_a_small_laya_with_wide_tensors_is_proved_as_a_chain(prover_binary, reference, tmp_path):  # noqa: F811
    prover = st.Prover(prover_binary)
    model = small(reference)
    rng = np.random.default_rng(25)
    samples = rng.integers(3, 50, (40, 12))
    quantized = st.quantize(model, samples[:24], percentile=100.0, max_bits=16, batch=24)
    description = quantized.description
    bits = description.bits
    assert description.spec_id == "tinystark-quant-v1"
    written_wide = {op.kind for op in description.ops if bits[op.output] > 8}
    read_wide = {op.kind for op in description.ops if any(bits[t] > 8 for t in op.inputs)}
    assert written_wide == {"add", "conv2d", "product"}
    assert read_wide == {"add", "conv2d", "layer_norm"}
    assert {"embedding", "rotary", "softmax_average"} <= {op.kind for op in description.ops}

    # Cut at an int8 tensor and at three wide ones, of the encoder and the
    # head: segments that begin and end at either.
    places = st.cuts(description)
    wide = [name for name in places if bits[name] > 8]
    narrow = [name for name in places if bits[name] == 8 and places.index(name) > 0]
    assert len(wide) >= 6 and narrow
    cuts = sorted({narrow[0], wide[1], wide[len(wide) // 2], wide[-1]}, key=places.index)
    chain = st.segment(description, cuts=cuts)
    widths = [part.input_bits for part in chain.segments[1:]]
    assert 8 in widths and 16 in widths and len(chain.segments) == 5

    model_dir, run_dir = tmp_path / "model", tmp_path / "run"
    commitment = st.setup(chain, model_dir, parameters="insecure-test", prover=prover)
    for k, ids in enumerate(quantized.to_input(samples[30:32])):
        run = run_dir / str(k)
        y = st.run_chain(chain, ids, run).numpy().reshape(-1)
        assert y.tolist() == st.evaluate_batch(description, ids[None])[0].reshape(-1).tolist()
        with np.load(part_dir(run, 2, len(chain.segments)) / "io.npz") as io:
            assert io[chain.segments[2].input_name].dtype == np.int16
        proof = st.prove_chain(model_dir, run, prover=prover)
        assert proof.read_bytes()[:5] == b"STGC\x02"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", st.InsecureParametersWarning)
            assert st.verify(commitment, public_input=ids, public_output=y, proof=proof, prover=prover)
            other = ids.copy()
            other[1] = 3 + (other[1] - 2) % 47
            assert not st.verify(commitment, public_input=other, public_output=y, proof=proof, prover=prover)
            wrong = y.copy()
            wrong[0] += 1 if wrong[0] < 100 else -1
            assert not st.verify(commitment, public_input=ids, public_output=wrong, proof=proof, prover=prover)
