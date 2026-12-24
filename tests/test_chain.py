"""Milestone 23, step 1: a model cut into segments.

A segment reads one tensor and writes one, so each is a model as the prover
knows one, set up, proved and verified with the commands there are. These
tests hold the cutting to its rule (a cut where exactly one tensor crosses),
check that a chain computes what the whole model computes, and prove each
segment of a chain with the prover as it is. Nothing here ties the segments'
proofs into one; that is step 3.
"""

import re

import numpy as np
import pytest
from conftest import REPO_ROOT
from test_independent_reader import random_model
from tinygrad import Tensor

import tinystark as st
from tinystark.chain import MAX_SEGMENT_OPS, part_dir, segment_dir
from tinystark.export import ModelDescription, OpDescription, read_layers

STORED = ["deit_tiny", "mobilenet_cifar10", "transformer_cifar10", "transformer_ln_cifar10"]


def stored(name):
    """A stored model's description, without its wiring, which cutting does
    not need."""
    shape, entries = read_layers(REPO_ROOT / "examples" / "models" / name)
    return ModelDescription(ops=tuple(OpDescription(**e) for e in entries), input_shape=shape)


def single_crossings(description):
    """The places to cut, worked out the slow way: after operation k, every
    tensor written so far, the input included, that an operation after k
    reads. A place to cut is where that is one tensor."""
    ops = description.ops
    places = []
    for k in range(len(ops) - 1):
        written = {description.input_name} | {op.output for op in ops[: k + 1]}
        read_later = {name for op in ops[k + 1 :] for name in op.inputs}
        crossing = written & read_later
        if len(crossing) == 1:
            # Then it is what operation k wrote, which only later ones read.
            assert crossing == {ops[k].output}
            places.append(ops[k].output)
    return places


def random_stack(rng):
    """A random transformer: a stem as DeiT's (a convolution, a class token
    joined on and a position embedding added), blocks of attention or of two
    convolutions, each added to the residual stream, then a normalization,
    the class token and a dense layer. As a function and its input's shape."""

    def weight(*shape):
        return rng.integers(-128, 128, size=shape).astype(np.int8)

    def bias(n):
        return rng.integers(-5000, 5000, size=n).astype(np.int32)

    def finished(table):
        return lambda y: y if table is None else st.activation(y, table)

    def table():
        return finished(weight(256) if rng.random() < 0.4 else None)

    def conv(c_out, c_in):
        params = st.ConvParams(weight(c_out, c_in, 1, 1), bias(c_out), int(rng.integers(5, 11)))
        done = table()
        return lambda h: done(st.conv2d(h, params))

    def norm(c):
        params = st.LayerNormParams(
            rng.integers(1, 5, size=c).astype(np.int32),
            rng.integers(-200, 200, size=c).astype(np.int32),
            int(rng.integers(0, 5)),
        )
        done = table()
        return lambda h: done(st.layer_norm(h, params))

    def add():
        shifts = ((0, 0), 0)
        if rng.random() < 0.6:
            shifts = tuple(int(v) for v in rng.integers(0, 6, size=2)), int(rng.integers(1, 7))
        done = table()
        return lambda a, b: done(st.add(a, b, input_shifts=shifts[0], shift=shifts[1]))

    c, side, c0 = 2 * int(rng.integers(1, 4)), int(rng.integers(2, 4)), int(rng.integers(1, 4))
    tokens = side * side + 1
    stem, token, position, join = conv(c, c0), weight(c, 1, 1), weight(c, 1, tokens), add()
    blocks = []
    for _ in range(int(rng.integers(2, 5))):
        if rng.random() < 0.5:
            groups = int(rng.choice([g for g in (1, 2) if c % g == 0]))
            dot_shift, dot_done = int(rng.integers(5, 12)), table()
            weights = np.sort(rng.integers(0, 256, size=256).astype(np.uint8))[::-1].copy()
            weights[0] = max(weights[0], 1)
            mix = table()
            parts = norm(c), conv(c, c), conv(c, c), conv(c, c), conv(c, c), add()

            def attention(h, parts=parts, groups=groups, s=dot_shift, d=dot_done, w=weights, m=mix):
                n_, q_, k_, v_, out, residual = parts
                n = n_(h)
                scores = d(st.channel_dot(q_(n), k_(n), shift=s, groups=groups))
                return residual(h, out(m(st.softmax_average(scores, v_(n), w, shape=(1, tokens)))))

            blocks.append(attention)
        else:
            parts = norm(c), conv(2 * c, c), conv(c, 2 * c), add()

            def mlp(h, parts=parts):
                n_, up, down, residual = parts
                return residual(h, down(up(n_(h))))

            blocks.append(mlp)
    last = norm(c)
    head = st.LinearParams(weight(3, c), bias(3), 10)
    head_done = table()

    def model(x):
        h = stem(x)
        h = st.concat([st.constant(token), h], axis="positions")
        h = join(h, st.constant(position))
        for block in blocks:
            h = block(h)
        h = st.take(last(h), 0, 1, axis="positions")
        return head_done(st.linear(st.flatten(h), head))

    return model, (c0, side, side)


def descriptions(seed, count):
    """Random stacks and random graphs, exported, with an input for each."""
    rng = np.random.default_rng(seed)
    for k in range(count):
        model, shape = (random_stack if k % 2 == 0 else random_model)(rng)
        x = rng.integers(-128, 128, size=shape).astype(np.int8)
        yield st.export(model, shape), x, rng


# ----------------------------------------------------------------- cutting


@pytest.mark.parametrize("name", STORED)
def test_the_places_to_cut_a_stored_model_are_its_single_crossings(name):
    description = stored(name)
    assert st.cuts(description) == single_crossings(description)


def test_deit_tiny_is_cut_between_its_blocks_and_nowhere_inside_them():
    """Its 12 blocks are operations 5 + 12k to 16 + 12k. One tensor crosses
    after the stem's convolution, its join and its add, after each block's
    two residual adds, and after the last normalization, the class token and
    its flattening; nowhere else."""
    description = stored("deit_tiny")
    after = {op.output: k for k, op in enumerate(description.ops)}
    blocks = [k for b in range(12) for k in (12 + 12 * b, 16 + 12 * b)]
    assert [after[name] for name in st.cuts(description)] == [0, 2, 4, *blocks, 149, 150, 151]


@pytest.mark.slow
def test_the_places_to_cut_random_models_are_their_single_crossings():
    for description, _, _ in descriptions(1, 30):
        assert st.cuts(description) == single_crossings(description)


# ----------------------------------------------------------------- running


@pytest.mark.slow
def test_a_chain_computes_what_the_model_does(tmp_path):
    """Every way of cutting a random model into segments that each compute
    something gives the whole model's output, and each segment's input in its
    files is the output in the previous one's."""
    tried = 0
    for k, (description, x, rng) in enumerate(descriptions(2, 16)):
        want = st.evaluate_batch(description, x[None])[0]
        places = st.cuts(description)
        for trial in range(3):
            chosen = [p for p in places if rng.random() < 0.5]
            ops = {op.output: i for i, op in enumerate(description.ops)}
            ends = [ops[p] for p in chosen] + [len(description.ops) - 1]
            starts = [0] + [e + 1 for e in ends[:-1]]
            computes = all(
                any(op.kind not in ("concat", "take", "constant") for op in description.ops[a : b + 1])
                for a, b in zip(starts, ends)
            )
            if not computes:
                with pytest.raises(st.QuantError, match="only joins, parts and constants"):
                    st.segment(description, cuts=chosen)
                continue
            chain = st.segment(description, cuts=chosen)
            assert chain.boundaries == tuple(chosen)
            run_dir = tmp_path / f"{k}-{trial}"
            y = st.run_chain(chain, Tensor(x), run_dir)
            assert np.array_equal(y.numpy(), want), (k, chosen)
            check_boundaries(chain, run_dir, x, want)
            tried += len(chain.segments) > 1
    assert tried >= 10


def check_boundaries(chain, run_dir, x, y):
    """Each segment's ``io.npz`` reads what the one before wrote, and the
    chain begins at ``x`` and ends at ``y``."""
    previous = x.reshape(-1)
    for index, part in enumerate(chain.segments):
        with np.load(part_dir(run_dir, index, len(chain.segments)) / "io.npz") as io:
            assert sorted(io.files) == sorted({part.input_name, part.output_name})
            assert np.array_equal(io[part.input_name], previous), index
            previous = io[part.output_name]
    assert np.array_equal(previous, y.reshape(-1))


# ----------------------------------------------------------------- proving


def test_each_segment_is_proved_with_the_prover_as_it_is(prover_binary, tmp_path):
    prover = st.Prover(prover_binary)
    rng = np.random.default_rng(3)
    model, shape = random_stack(rng)
    description = st.export(model, shape)
    places = st.cuts(description)
    chain = st.segment(description, cuts=places[2::3])
    assert len(chain.segments) >= 3
    x = rng.integers(-128, 128, size=shape).astype(np.int8)
    y = st.run_chain(chain, Tensor(x), tmp_path / "run")
    check_boundaries(chain, tmp_path / "run", x, st.evaluate_batch(description, x[None])[0])
    for index, part in enumerate(chain.segments):
        model_dir, run_dir = segment_dir(tmp_path / "model", index), segment_dir(tmp_path / "run", index)
        commitment = st.setup(part, model_dir, parameters="insecure-test", prover=prover)
        assert prover.prove(model_dir, run_dir).returncode == 0
        with np.load(run_dir / "io.npz") as io:
            arrays = {name: io[name] for name in io.files}
        for changed in (None, part.input_name, part.output_name):
            given = dict(arrays)
            if changed:
                given[changed] = given[changed].copy()
                given[changed][0] ^= 1
            verdict = st.verify(
                commitment,
                public_input=given[part.input_name],
                public_output=given[part.output_name],
                proof=run_dir / "proof.bin",
                prover=prover,
            )
            assert verdict is (changed is None), (index, changed)
    assert y.shape == (3,)


# ---------------------------------------------------------------- refusals


def test_a_cut_where_two_tensors_cross_is_refused():
    description = stored("deit_tiny")
    # Inside the first block the residual stream and the attention cross.
    inside = description.ops[8].output
    with pytest.raises(st.QuantError, match=f"cannot be cut at {inside}: .* also crosses"):
        st.segment(description, cuts=[inside])


def test_a_constant_read_on_both_sides_of_a_cut_is_refused():
    """A model that adds one constant twice, before and after the place it
    would be cut. The constant crosses with the residual stream."""
    rng = np.random.default_rng(4)
    shape = (2, 3, 3)
    first, second = (
        st.ConvParams(rng.integers(-128, 128, (2, 2, 1, 1)).astype(np.int8), np.zeros(2, np.int32), 7)
        for _ in range(2)
    )
    offset = rng.integers(-128, 128, shape).astype(np.int8)
    head = st.LinearParams(rng.integers(-128, 128, (3, 18)).astype(np.int8), np.zeros(3, np.int32), 9)

    def model(x):
        h = st.conv2d(x, first)
        c = st.constant(offset)
        h = st.add(h, c)
        h = st.add(st.conv2d(h, second), c)
        return st.linear(st.flatten(h), head)

    description = st.export(model, shape)
    kinds = [op.kind for op in description.ops]
    assert kinds == ["conv2d", "constant", "add", "conv2d", "add", "linear"]
    constant, inside = description.ops[1].output, description.ops[3].output
    with pytest.raises(st.QuantError, match=f"{constant} is a constant read on both sides"):
        st.segment(description, cuts=[inside])
    # Before the constant is made, and after its last reader, it does not cross.
    assert st.cuts(description) == [description.ops[0].output, description.ops[4].output]


def test_a_segment_with_nothing_to_compute_is_refused():
    """Between the cuts after DeiT-Tiny's convolution and after its join there
    is only a constant and a join."""
    description = stored("deit_tiny")
    first, second = description.ops[0].output, description.ops[2].output
    with pytest.raises(st.QuantError, match="segment 1, op1 to op2, has only joins"):
        st.segment(description, cuts=[first, second])
    # Each by itself is a cut.
    assert len(st.segment(description, cuts=[first]).segments) == 2
    assert len(st.segment(description, cuts=[second]).segments) == 2


def test_cuts_that_name_no_place_are_refused():
    description = stored("transformer_cifar10")
    place = st.cuts(description)[3]
    for cuts, message in [
        (["nothing"], "is not the output of an operation"),
        ([description.input_name], "is not the output of an operation"),
        ([description.output_name], "is the model's output"),
        ([place, place], "named twice"),
    ]:
        with pytest.raises(st.QuantError, match=message):
            st.segment(description, cuts=cuts)
    with pytest.raises(ValueError, match="not both"):
        st.segment(description, cuts=[place], max_elements=10)
    # The order they are named in does not matter.
    places = st.cuts(description)
    assert st.segment(description, cuts=places[5:1:-2]).boundaries == tuple(places[3:6:2])


@pytest.mark.parametrize("name", STORED)
def test_a_budget_cuts_each_segment_as_long_as_it_can_be(name):
    description = stored(name)
    ops, shapes = description.ops, description.shapes
    size = {name: int(np.prod(shape)) for name, shape in shapes.items()}
    total = sum(size.values())
    after = {op.output: k for k, op in enumerate(ops)}
    places = [after[p] for p in st.cuts(description)]

    def elements(start, end):
        """A segment of operations start to end: its input and their outputs."""
        first = description.input_name if start == 0 else ops[start - 1].output
        return size[first] + sum(size[op.output] for op in ops[start : end + 1])

    def computes(start, end):
        return any(op.kind not in ("concat", "take", "constant") for op in ops[start : end + 1])

    for parts in (1, 2, 3, 5, 8, 1000):
        budget = total // parts + 1
        chain = st.segment(description, max_elements=budget)
        assert st.segment(description, cuts=chain.boundaries) == chain
        start = 0
        for index, part in enumerate(chain.segments):
            end = after[part.output_name]
            assert chain.elements[index] == elements(start, end)
            assert computes(start, end)
            if elements(start, end) > budget:
                # Too large, but it could not be cut: no place inside it
                # leaves something to compute on both sides.
                inside = [p for p in places if start <= p < end]
                assert not [p for p in inside if computes(start, p) and computes(p + 1, end)]
            elif index < len(chain.segments) - 1:
                # It stops where going on to the next place passes the budget.
                following = [p for p in places if p > end]
                if following:
                    assert elements(start, following[0]) > budget, (parts, index)
            start = end + 1
    assert len(st.segment(description, max_elements=total).segments) == 1


def test_a_budget_leaves_no_last_segment_with_nothing_to_compute():
    """A model that ends with a part: the place before it is not cut at,
    however small the budget."""
    rng = np.random.default_rng(5)
    first, second = (
        st.ConvParams(rng.integers(-128, 128, (2, 2, 1, 1)).astype(np.int8), np.zeros(2, np.int32), 7)
        for _ in range(2)
    )

    def model(x):
        return st.take(st.conv2d(st.conv2d(x, first), second), 0, 1, axis="positions")

    description = st.export(model, (2, 3, 3))
    assert st.cuts(description) == ["t1", "t2"]
    chain = st.segment(description, max_elements=1)
    assert chain.boundaries == ("t1",)
    assert [op.kind for op in chain.segments[-1].ops] == ["conv2d", "take"]


def test_no_segment_has_more_operations_than_the_prover_takes(monkeypatch):
    from tinystark import chain as module

    monkeypatch.setattr(module, "MAX_SEGMENT_OPS", 20)
    description = stored("deit_tiny")
    with pytest.raises(st.QuantError, match="segment 0 has 153 operations; the prover takes at most 20"):
        st.segment(description)
    chain = st.segment(description, max_elements=10**9)
    assert max(len(part.ops) for part in chain.segments) <= 20
    # Each stops where going on to the next place would pass 20.
    after = {op.output: k for k, op in enumerate(description.ops)}
    places = [after[p] for p in st.cuts(description)]
    start = 0
    for part in chain.segments[:-1]:
        end = after[part.output_name]
        following = [p for p in places if p > end]
        assert following and following[0] - start + 1 > 20
        start = end + 1


def test_the_segment_size_limit_is_the_provers():
    source = (REPO_ROOT / "prover" / "src" / "model.rs").read_text(encoding="utf-8")
    assert re.search(r"pub const MAX_OPS: usize = (\d+);", source).group(1) == str(MAX_SEGMENT_OPS)
