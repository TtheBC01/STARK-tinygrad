"""Which of the proof library's backends the prover makes a proof on.

`backend=` at setup and at prove chooses, or `TINYSTARK_BACKEND` for a prover
run by hand: the SIMD backend, which is what the prover has always used and
uses when nothing is said, or the tinygrad backend of
`docs/TINYGRAD_BACKEND.md`, where the prover was built with it. A backend is
how a proof is computed. The commitment and the proof are the same bytes
whichever makes them, and the verifier has no backend to choose.

The tinygrad backend computes with kernels that tinygrad writes at setup, into
the model's directory, and that the prover compiles with the system's C
compiler: so far its hashing, its FFT and its evaluation of a column at a
point. The tests that need a prover built with it say so and are skipped
where it was not: continuous integration does not build it.
"""

import hashlib
import json
import re

import numpy as np
import pytest
from tinygrad import Tensor

import tinystark as st
from tinystark import quant as Q


def a_model():
    rng = np.random.default_rng(3)
    hidden = Q.LinearParams(rng.integers(-128, 128, size=(6, 9)).astype(np.int8), np.zeros(6, np.int32), 8)
    last = Q.LinearParams(rng.integers(-128, 128, size=(4, 6)).astype(np.int8), np.zeros(4, np.int32), 7)
    x = rng.integers(-128, 128, size=9).astype(np.int8)
    return (lambda h: st.linear(st.activation(st.linear(h, hidden), st.relu_table()), last)), x


def has_tinygrad(prover_binary, directory) -> bool:
    """Whether this prover was built with the tinygrad backend: it says so
    when asked to use it. Asked with no kernels, one that was built with it
    says that instead."""
    result = st.Prover(prover_binary, backend="tinygrad").setup(directory, "insecure-test")
    assert result.returncode != 0
    if "built without the tinygrad backend" in result.stderr:
        return False
    assert "the tinygrad backend has no kernels" in result.stderr, result.stderr
    assert "TINYSTARK_KERNEL_PACK" in result.stderr
    return True


@pytest.fixture
def tinygrad_prover(prover_binary, tmp_path, monkeypatch):
    """The prover's binary, where it was built with the tinygrad backend."""
    monkeypatch.delenv("TINYSTARK_BACKEND", raising=False)
    monkeypatch.delenv("TINYSTARK_KERNEL_PACK", raising=False)
    model, _ = a_model()
    st.export(model, (9,)).write(tmp_path / "probe")
    if not has_tinygrad(prover_binary, tmp_path / "probe"):
        pytest.skip("the prover was built without the tinygrad backend")
    return prover_binary


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_backend_is_chosen_at_setup_and_changes_no_byte(prover_binary, tmp_path, monkeypatch):
    monkeypatch.delenv("TINYSTARK_BACKEND", raising=False)
    monkeypatch.delenv("TINYSTARK_KERNEL_PACK", raising=False)
    model, x = a_model()
    prover = st.Prover(prover_binary)
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)

    made = {}
    names = ["simd", None]
    description.write(tmp_path / "probe")
    if has_tinygrad(prover_binary, tmp_path / "probe"):
        names.append("tinygrad")
    for name in names:
        where = tmp_path / str(name)
        commitment = st.setup(
            description, where / "model", parameters="insecure-test", prover=prover, backend=name
        )
        proof = st.prove(
            description, witness, where / "model", where / "run", prover=prover, backend=name
        )
        made[name] = (json.loads(commitment.read_text()), proof.read_bytes(), commitment, proof)
        # Only the tinygrad backend has kernels: written at setup by
        # tinygrad, and compiled by the prover where it was asked to use them.
        pack = where / "model" / "kernels"
        assert pack.exists() == (name == "tinygrad")
        if name == "tinygrad":
            manifest = json.loads((pack / "kernels.json").read_text())
            assert {k["operation"] for k in manifest["kernels"]} == {
                "blake2s_compress",
                "inner_product",
                "evaluate_layer",
                "interpolate_layer",
                "scale",
                "accumulate_numerators",
                "combine_quotients",
                "fold_line",
                "fold_circle_into_line",
                "lookup_fractions",
                "sum_rows",
                "prefix_sum",
                "constraint",
            }
            assert len(list((pack / "build").glob("kernels-*.so"))) == 1
    # Unasked is the SIMD backend, and each other backend's commitment and
    # proof are its own, byte for byte.
    for name in names:
        assert made[name][0] == made["simd"][0], name
        assert made[name][1] == made["simd"][1], name
    # A proof made on one is checked with no backend named, and with any.
    with np.load(tmp_path / "simd" / "run" / "io.npz") as arrays:
        output = arrays[made["simd"][0]["public_output"]["name"]]
    # The verifier has no backend, and no kernels: one that is asked for the
    # tinygrad backend and given none still checks a proof.
    for name in names:
        _, _, commitment, proof = made[names[-1]]
        if name is None:
            monkeypatch.delenv("TINYSTARK_BACKEND", raising=False)
        else:
            monkeypatch.setenv("TINYSTARK_BACKEND", name)
        assert st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)


def altered(pack, into, what):
    """A copy of a kernel pack with the kernels of one operation made
    wrong, and its manifest made to match: it opens and runs.

    For the hash, one rotation is a bit off. For the others, the high part
    of a product is taken a bit too low."""
    into.mkdir()
    source = (pack / "kernels.c").read_text()
    if what == "blake2s_compress":
        assert source.count(">>12u)|") > 100
        wrong = source.replace(">>12u)|", ">>13u)|")
    else:
        comment, *functions = re.split(r"^(?=void )", source, flags=re.M)
        mine = [f for f in functions if f.startswith(f"void tinystark_{what}_")]
        assert mine and all(">>31ul)" in function for function in mine)
        wrong = comment + "".join(
            function.replace(">>31ul)", ">>30ul)") if function in mine else function
            for function in functions
        )
    manifest = (pack / "kernels.json").read_text()
    old, new = (hashlib.blake2s(text.encode()).hexdigest() for text in (source, wrong))
    assert manifest.count(old) == 1 and old != new
    (into / "kernels.c").write_text(wrong)
    (into / "kernels.json").write_text(manifest.replace(old, new))
    return into


# The operations no model's setup does.
AT_A_PROOF = {
    "inner_product",
    "accumulate_numerators",
    "combine_quotients",
    "fold_line",
    "fold_circle_into_line",
    "lookup_fractions",
    "sum_rows",
    "prefix_sum",
    "constraint",
}


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
@pytest.mark.parametrize(
    "what",
    [
        "blake2s_compress",
        "interpolate_layer",
        "evaluate_layer",
        "scale",
        "inner_product",
        "accumulate_numerators",
        "combine_quotients",
        "fold_line",
        "fold_circle_into_line",
        "lookup_fractions",
        "sum_rows",
        "prefix_sum",
        "constraint",
    ],
)
def test_the_tinygrad_backend_computes_with_the_kernels_it_is_given(tinygrad_prover, tmp_path, what):
    """The same bytes say nothing of what computed them. With the kernels of
    one operation made wrong, nothing the prover makes is accepted: what it
    hashes, transforms and sums is the kernels'.

    A model's tree is interpolated, evaluated and hashed when it is set up,
    so those give another commitment. A column's value at a point is first
    summed in a proof, and FRI's quotients and folds are a proof's alone."""
    model, x = a_model()
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)
    good = tmp_path / "good"
    commitment = st.setup(
        description, good, parameters="insecure-test", prover=st.Prover(tinygrad_prover), backend="tinygrad"
    )
    right = json.loads(commitment.read_text())

    wrong_kernels = altered(good / "kernels", tmp_path / "altered", what)
    wrong_prover = st.Prover(tinygrad_prover, backend="tinygrad", kernels=wrong_kernels)
    description.write(tmp_path / "other")
    result = wrong_prover.setup(tmp_path / "other", "insecure-test")
    assert result.returncode == 0, result.stderr
    wrong = json.loads((tmp_path / "other" / "commitment.json").read_text())
    assert {k: v for k, v in wrong.items() if k != "preprocessed_root"} == {
        k: v for k, v in right.items() if k != "preprocessed_root"
    }
    witness.write(tmp_path / "run", description)
    with np.load(tmp_path / "run" / "io.npz") as arrays:
        output = arrays[right["public_output"]["name"]]
    proof = tmp_path / "run" / "proof.bin"
    if what in AT_A_PROOF:
        # Nothing of it is done at setup: the model has the same root.
        assert wrong["preprocessed_root"] == right["preprocessed_root"]
        result = wrong_prover.prove(good, tmp_path / "run")
    else:
        # Set up with them, the model has another root.
        assert wrong["preprocessed_root"] != right["preprocessed_root"]
        # Proving against the right commitment, the prover finds that the
        # tree it computed is not the committed one, and stops.
        result = wrong_prover.prove(good, tmp_path / "run")
        assert result.returncode != 0 and not proof.exists(), result.stderr
        # It is told to go on.
        result = wrong_prover.prove(good, tmp_path / "run", allow_commitment_mismatch=True)
    # It makes a proof that is not accepted, or finds that it cannot make one.
    if result.returncode == 0:
        assert not st.verify(commitment, public_input=x, public_output=output, proof=proof)
    else:
        assert not proof.exists(), result.stderr
    # With the right kernels the same run is proved and accepted.
    proof = st.prove(description, witness, good, tmp_path / "run2", backend="tinygrad",
                     prover=st.Prover(tinygrad_prover))  # fmt: skip
    assert st.verify(commitment, public_input=x, public_output=output, proof=proof)


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_pack_without_a_models_constraints_gives_the_same_proof(tinygrad_prover, tmp_path):
    """A pack is written for a model, with a kernel for each kind of
    constraint its tables have. Given a pack that has none of them, the
    backend leaves the constraints to the SIMD backend's code and does not
    stop: the proof is the same bytes."""
    from tinystark import kernels

    model, x = a_model()
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)
    prover = st.Prover(tinygrad_prover)
    good = tmp_path / "good"
    st.setup(description, good, parameters="insecure-test", prover=prover, backend="tinygrad")
    proof = st.prove(description, witness, good, tmp_path / "run", backend="tinygrad", prover=prover)

    def operations(pack):
        manifest = json.loads((pack / "kernels.json").read_text())
        return [kernel["operation"] for kernel in manifest["kernels"]]

    # The model's own pack has its constraints' kernels, each for a
    # structure the prover named.
    assert operations(good / "kernels").count("constraint") > 10
    plain = kernels.write_pack(tmp_path / "plain")
    assert "constraint" not in operations(plain)
    witness.write(tmp_path / "other", description)
    other = st.Prover(tinygrad_prover, backend="tinygrad", kernels=plain)
    result = other.prove(good, tmp_path / "other")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "other" / "proof.bin").read_bytes() == proof.read_bytes()


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_the_tinygrad_backend_without_its_kernels_says_so(tinygrad_prover, tmp_path, monkeypatch):
    model, x = a_model()
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)
    prover = st.Prover(tinygrad_prover)
    # A model set up on the SIMD backend has no kernels to prove with.
    st.setup(description, tmp_path / "model", parameters="insecure-test", prover=prover)
    with pytest.raises(st.ProverError, match='Set the model up with backend="tinygrad"'):
        st.prove(description, witness, tmp_path / "model", tmp_path / "run", prover=prover, backend="tinygrad")
    with pytest.raises(st.ProverError, match="has no kernels"):
        st.prove_chain(tmp_path / "model", tmp_path / "run", prover=prover, backend="tinygrad")
    # Asked for by the environment alone, the prover says what it lacks and
    # does not go on with the other backend.
    monkeypatch.setenv("TINYSTARK_BACKEND", "tinygrad")
    result = prover.prove(tmp_path / "model", tmp_path / "run")
    assert result.returncode != 0 and "the tinygrad backend has no kernels" in result.stderr
    assert not (tmp_path / "run" / "proof.bin").exists()
    # A directory that is not a pack, and a pack of another format.
    monkeypatch.setenv("TINYSTARK_KERNEL_PACK", str(tmp_path / "nowhere"))
    result = prover.prove(tmp_path / "model", tmp_path / "run")
    assert result.returncode != 0 and "TINYSTARK_KERNEL_PACK" in result.stderr
    from tinystark import kernels

    old = kernels.write_pack(tmp_path / "old")
    manifest = (old / "kernels.json").read_text()
    (old / "kernels.json").write_text(manifest.replace(kernels.FORMAT, "tinystark-kernels/1"))
    monkeypatch.setenv("TINYSTARK_KERNEL_PACK", str(old))
    result = prover.prove(tmp_path / "model", tmp_path / "run")
    assert result.returncode != 0 and "Write the kernels again" in result.stderr, result.stderr
    # And with the pack as it was written, the environment is enough.
    (old / "kernels.json").write_text(manifest)
    assert prover.prove(tmp_path / "model", tmp_path / "run").returncode == 0


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_chain_is_proved_on_the_tinygrad_backend_with_one_pack(tinygrad_prover, tmp_path):
    """A chain is segments, each set up and proved on its own. They share
    the chain's kernels, and the chain's commitment and proof are the SIMD
    backend's."""
    from test_chain import random_stack

    rng = np.random.default_rng(7)
    model, shape = random_stack(rng)
    description = st.export(model, shape)
    total = sum(int(np.prod(s)) for s in description.shapes.values())
    chain = st.segment(description, max_elements=total // 3 + 1)
    assert len(chain.segments) >= 3
    x = rng.integers(-128, 128, size=shape).astype(np.int8)
    prover = st.Prover(tinygrad_prover)
    made = {}
    for name in ("simd", "tinygrad"):
        model_dir, run_dir = tmp_path / name / "model", tmp_path / name / "run"
        commitment = st.setup(chain, model_dir, parameters="insecure-test", prover=prover, backend=name)
        y = st.run_chain(chain, Tensor(x), run_dir).numpy()
        proof = st.prove_chain(model_dir, run_dir, prover=prover, backend=name)
        segments = sorted(model_dir.glob("segments/*/commitment.json"))
        assert len(segments) == len(chain.segments)
        made[name] = (commitment.read_bytes(), proof.read_bytes(), [f.read_bytes() for f in segments])
    assert made["tinygrad"] == made["simd"]
    # One pack, the chain's, and none of a segment's own.
    model_dir = tmp_path / "tinygrad" / "model"
    assert (model_dir / "kernels" / "kernels.json").is_file()
    assert len(list((model_dir / "kernels" / "build").glob("kernels-*.so"))) == 1
    assert not list(model_dir.glob("segments/*/kernels"))
    assert st.verify(model_dir / "commitment.json", public_input=x, public_output=y,
                     proof=tmp_path / "tinygrad" / "run" / "proof.bin")  # fmt: skip


def test_a_backend_is_named_or_left_out(prover_binary, tmp_path):
    for name in ("cuda", "SIMD", ""):
        with pytest.raises(ValueError, match="backend must be one of"):
            st.Prover(prover_binary, backend=name)
        with pytest.raises(ValueError, match="backend must be one of"):
            st.prove_chain(tmp_path, tmp_path, prover=st.Prover(prover_binary), backend=name)
    # Kernels are the tinygrad backend's alone.
    for name in (None, "simd"):
        with pytest.raises(ValueError, match="kernels are the tinygrad backend's"):
            st.Prover(prover_binary, backend=name, kernels=tmp_path)
    prover = st.Prover(prover_binary, backend="tinygrad", kernels=tmp_path)
    assert (prover.backend, prover.kernels) == ("tinygrad", tmp_path)
    assert st.Prover(prover_binary).backend is None


def test_a_backend_the_prover_does_not_have_is_refused(prover_binary, tmp_path, monkeypatch):
    model, _ = a_model()
    prover = st.Prover(prover_binary)
    st.export(model, (9,)).write(tmp_path)
    for name in ("cuda", "SIMD", ""):
        monkeypatch.setenv("TINYSTARK_BACKEND", name)
        result = prover.setup(tmp_path, "insecure-test")
        assert result.returncode != 0 and "unknown backend" in result.stderr, (name, result.stderr)
        assert "TINYSTARK_BACKEND" in result.stderr
    monkeypatch.setenv("TINYSTARK_BACKEND", "simd")
    assert prover.setup(tmp_path, "insecure-test").returncode == 0
