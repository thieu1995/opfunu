"""Evaluate name-based benchmarks beginning with E and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Easom, ElAttarVidyasagarDutta, EggCrate, EggHolder, Exponential, Exp2, Eckerle4,
)

CASES = (
    (Easom, None, 1),
    (ElAttarVidyasagarDutta, None, 1),
    (EggCrate, None, 1),
    (EggHolder, 11, 1),
    (Exponential, 11, 1),
    (Exp2, None, 1),
    (Eckerle4, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
