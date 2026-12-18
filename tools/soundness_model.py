"""Arithmetic for sizing proof parameters. NOT a security claim.

This evaluates a published model of round-by-round soundness for a
FRI-based STARK, for this project's field and proof shapes, so that the
numbers in docs/MEASUREMENTS.md can be recomputed and checked.

The model is the one in the Ethereum Foundation's soundness calculator
(github.com/ethereum/soundcalc, read on 2026-12-14). Its formulas come from:

- BCHKS25: Ben-Sasson, Carmon, Haböck, Kopparty, Saraf, "On Proximity Gaps
  for Reed-Solomon Codes" (ECCC TR25-169), Corollary 1.4 and Theorem 4.2.
- Haböck, "A summary on the FRI low degree test" (ePrint 2022/1216),
  Theorem 8, for the constraint and out-of-domain rounds.

What this is not:

- It is not an analysis of the proof library. The model is of a textbook
  DEEP-ALI and FRI protocol over Reed-Solomon codes. The library proves over
  circle codes with its own commitment layout, and nobody has checked that
  the model describes it.
- It is not reviewed. The formulas were transcribed from the calculator's
  source and are tested here against one of that calculator's published
  reports, which checks the transcription and nothing else.

Usage:

    python tools/soundness_model.py docs/measurements/m7.jsonl
    python tools/soundness_model.py --queries 100 --pow 22 --log-blowup 2

The first form prints, for each measured proof, the bits each round of the
protocol gives under each regime. The second prints how many FRI queries a
target needs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field

M31 = 2**31 - 1
#: The size of the field every challenge is drawn from.
QM31 = M31**4

#: What the lookup relation combines: an id, an index and a value.
BUS_TUPLE_WIDTH = 3
#: The highest degree of a constraint, in the trace polynomials.
CONSTRAINT_DEGREE = 3
#: The most points one column is opened at: this row and the one before.
MASK_POINTS = 2


def bits(error: float) -> float:
    """An error probability as bits of security."""
    return -math.log2(error)


# ---------------------------------------------------------------------------
# Proximity gaps: the chance that a random combination of functions is close
# to the code when the functions are not.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UniqueDecoding:
    """Proximity parameter (1 - rate) / 2. One codeword within reach."""

    field_size: int = QM31
    name: str = "unique decoding"

    def proximity(self, rate: float) -> float:
        return (1 - rate) / 2

    def list_size(self, rate: float) -> float:
        return 1.0

    def line_error(self, rate: float, dimension: float) -> float:
        # BCHKS25 Corollary 1.4.
        n = dimension / rate
        return (self.proximity(rate) * n + 1) / self.field_size

    def powers_error(self, rate: float, dimension: float, functions: int) -> float:
        return self.line_error(rate, dimension) * (functions - 1)


@dataclass(frozen=True)
class Johnson:
    """Proximity parameter 1 - sqrt(rate) - gap. A list of codewords."""

    field_size: int = QM31
    #: The distance kept from the Johnson radius. `None` is the calculator's
    #: default for a field of this size.
    gap: float | None = None
    name: str = "Johnson"

    def _gap(self, rate: float) -> float:
        if self.gap is not None:
            return self.gap
        sqrt_rate = math.sqrt(rate)
        if self.field_size > 2**150:
            return sqrt_rate / 100
        return max(rate / 20, sqrt_rate / 100)

    def proximity(self, rate: float) -> float:
        return 1 - math.sqrt(rate) - self._gap(rate)

    def list_size(self, rate: float) -> float:
        return 1.0 / (2 * self._gap(rate) * math.sqrt(rate))

    def multiplicity(self, rate: float) -> int:
        return max(math.ceil(math.sqrt(rate) / (2 * self._gap(rate))), 3)

    def line_error(self, rate: float, dimension: float) -> float:
        # BCHKS25 Theorem 4.2.
        sqrt_rate = math.sqrt(rate)
        m = self.multiplicity(rate) + 0.5
        n = dimension / rate
        first = (2 * m**5 + 3 * m * self.proximity(rate) * rate) * n / (3 * rate * sqrt_rate)
        return (first + m / sqrt_rate) / self.field_size

    def powers_error(self, rate: float, dimension: float, functions: int) -> float:
        return self.line_error(rate, dimension) * (functions - 1)


REGIMES = (UniqueDecoding(), Johnson())


# ---------------------------------------------------------------------------
# One proof
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """What the model needs to know about a proof."""

    #: log2 of the degree bound of the largest committed polynomial.
    log_dimension: int
    log_blowup: int
    n_queries: int
    #: Grinding before the queries are drawn.
    pow_bits: int
    #: Values combined with powers of one challenge before FRI: those opened
    #: at the out-of-domain point, and one more for each column opened at two.
    opened_values: int
    n_constraints: int
    #: Entries on the lookup bus, over all tables.
    lookup_entries: int = 0
    #: The matmul check's polynomial degrees, added over the layers that use
    #: it: (output channels x positions) - 1 for each.
    matmul_degree: int = 0
    #: Each FRI round folds by 2 to this power.
    fold_step: int = 1
    #: FRI stops at a polynomial of this log2 degree bound.
    log_last_layer: int = 0
    constraint_degree: int = CONSTRAINT_DEGREE
    mask_points: int = MASK_POINTS
    tuple_width: int = BUS_TUPLE_WIDTH
    #: Grinding before other rounds. The proof library has none of these at
    #: the pinned version; they are here to check the transcription against
    #: systems that do, and to ask what such grinding would buy.
    grinding_lookup: int = 0
    grinding_deep: int = 0
    grinding_batching: int = 0
    grinding_commit: int = 0
    #: Folding factors per round, when they are not all 2^fold_step.
    folding_factors: tuple[int, ...] = field(default=())

    @property
    def rate(self) -> float:
        return 2.0**-self.log_blowup

    @property
    def dimension(self) -> int:
        return 1 << self.log_dimension

    def factors(self) -> tuple[int, ...]:
        if self.folding_factors:
            return self.folding_factors
        rounds = math.ceil((self.log_dimension - self.log_last_layer) / self.fold_step)
        return (1 << self.fold_step,) * max(rounds, 0)


def round_bits(shape: Shape, regime) -> dict[str, float]:
    """Bits given by each round of the protocol, in order."""
    q = regime.field_size
    rate, dimension = shape.rate, shape.dimension
    domain = dimension / rate
    list_size = regime.list_size(rate)
    out: dict[str, float] = {}

    # The lookup and matmul challenges, drawn together after the main trace
    # is committed. A false lookup or a false product survives only if the
    # challenge is a root of a nonzero polynomial of this degree.
    degree = shape.lookup_entries * shape.tuple_width + shape.matmul_degree
    if degree:
        out["lookups and matmul"] = bits(degree / q) + shape.grinding_lookup

    # The constraints are combined with powers of one challenge.
    out["constraints"] = bits(list_size * shape.n_constraints / q)

    # The out-of-domain point.
    deep = (
        list_size
        * (
            shape.constraint_degree * (dimension + shape.mask_points - 1)
            + (dimension - 1)
        )
        / (q - dimension - domain)
    )
    out["out-of-domain point"] = bits(deep) + shape.grinding_deep

    # All opened values are combined with powers of one challenge.
    out["batching"] = (
        bits(regime.powers_error(rate, dimension, shape.opened_values))
        + shape.grinding_batching
    )

    # Each folding round.
    folded = 1
    worst = math.inf
    for factor in shape.factors():
        folded *= factor
        error = regime.powers_error(rate, dimension / folded, factor)
        worst = min(worst, bits(error) + shape.grinding_commit)
    if worst < math.inf:
        out["folding rounds (worst)"] = worst

    out["queries"] = shape.n_queries * bits(1 - regime.proximity(rate)) + shape.pow_bits
    return out


def total_bits(shape: Shape, regime) -> float:
    return min(round_bits(shape, regime).values())


def queries_for(target_bits: float, pow_bits: int, log_blowup: int, regime) -> int:
    """The fewest queries whose round reaches the target."""
    per_query = bits(1 - regime.proximity(2.0**-log_blowup))
    return math.ceil((target_bits - pow_bits) / per_query - 1e-9)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def shape_of(measurement: dict) -> Shape:
    """The shape of a proof measured by `prover/examples/measure.rs`."""
    return Shape(
        log_dimension=measurement["max_log_size"],
        log_blowup=measurement["log_blowup"],
        n_queries=measurement["n_queries"],
        pow_bits=measurement["pow_bits"],
        # Measurements before 2026-12-17 have only the values in the proof,
        # which is too few: for DeiT-Tiny, by 399 of 2,552, or 0.2 bits.
        opened_values=measurement.get("batched_values", measurement["opened_values"]),
        n_constraints=measurement["constraints"],
        # A lookup column holds two entries a row, and takes four cells of
        # the interaction trace. The matmul check's columns are in that
        # trace too, so this is an upper bound.
        lookup_entries=measurement["cells"][2] // 2,
        matmul_degree=measurement["matmul_degree"],
        fold_step=measurement.get("fold_step", 1),
        log_last_layer=measurement.get("log_last_layer", 0),
    )


def report(path: str) -> str:
    lines = []
    with open(path) as handle:
        measurements = [json.loads(line) for line in handle if line.strip()]
    for m in measurements:
        shape = shape_of(m)
        lines.append(
            f"{m['spec']}  [{m['parameters_name']}: pow {shape.pow_bits}, "
            f"blowup 2^{shape.log_blowup}, {shape.n_queries} queries]  "
            f"2^{shape.log_dimension} rows, {shape.opened_values} opened values"
        )
        for regime in REGIMES:
            rounds = round_bits(shape, regime)
            weakest = min(rounds, key=rounds.get)
            detail = ", ".join(f"{name} {value:.1f}" for name, value in rounds.items())
            lines.append(
                f"  {regime.name:<16} {rounds[weakest]:6.1f} bits (weakest: {weakest})  |  {detail}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("measurements", nargs="?", help="JSON lines from the measure example")
    parser.add_argument("--queries", type=float, metavar="BITS", help="target for the query round")
    parser.add_argument("--pow", type=int, default=0)
    parser.add_argument("--log-blowup", type=int, default=1)
    args = parser.parse_args()
    if args.queries is not None:
        for regime in REGIMES:
            n = queries_for(args.queries, args.pow, args.log_blowup, regime)
            print(f"{regime.name}: {n} queries")
    if args.measurements:
        print(report(args.measurements))


if __name__ == "__main__":
    main()
