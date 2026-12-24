"""Evaluate CEC 2008 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12008, F22008, F32008, F42008, F52008, F62008, F72008,
)

CASES = (
    (F12008, 100, 1),
    (F22008, 100, 1),
    (F32008, 100, 1),
    (F42008, 100, 1),
    (F52008, 100, 1),
    (F62008, 100, 1),
    (F72008, 100, 0.5),
)


if __name__ == "__main__":
    show_cases(CASES)
