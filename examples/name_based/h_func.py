"""Evaluate name-based benchmarks beginning with H and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Hansen, Hartmann3, Hartmann6, HelicalValley, Himmelblau, Hosaki, HolderTable,
)

CASES = (
    (Hansen, None, 1),
    (Hartmann3, None, 1),
    (Hartmann6, None, 1),
    (HelicalValley, None, 1),
    (Himmelblau, None, 1),
    (Hosaki, None, 1),
    (HolderTable, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
