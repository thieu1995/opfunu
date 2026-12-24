"""Evaluate name-based benchmarks beginning with I and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Infinity,
)

CASES = (
    (Infinity, 13, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
