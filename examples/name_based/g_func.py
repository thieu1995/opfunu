"""Evaluate name-based benchmarks beginning with G and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Giunta, GoldsteinPrice, Griewank, Gulf, Gear,
)

CASES = (
    (Giunta, None, 1),
    (GoldsteinPrice, None, 1),
    (Griewank, 11, 1),
    (Gulf, None, 1),
    (Gear, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
