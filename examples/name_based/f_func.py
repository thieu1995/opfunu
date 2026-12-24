"""Evaluate name-based benchmarks beginning with F and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    FreudensteinRoth,
)

CASES = (
    (FreudensteinRoth, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
