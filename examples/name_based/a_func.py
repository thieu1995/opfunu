"""Evaluate name-based benchmarks beginning with A and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Ackley01, Ackley02, Ackley03, Adjiman, Alpine01, Alpine02, AMGM,
)

CASES = (
    (Ackley01, 25, 1),
    (Ackley02, None, 1),
    (Ackley03, None, 1),
    (Adjiman, None, 1),
    (Alpine01, 14, 1),
    (Alpine02, 3, 1),
    (AMGM, 3, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
