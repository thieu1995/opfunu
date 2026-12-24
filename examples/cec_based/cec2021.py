"""Evaluate CEC 2021 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12021, F22021, F32021, F42021, F52021, F62021, F72021, F82021, F92021, F102021,
)

CASES = (
    (F12021, 10, 1),
    (F22021, 10, 1),
    (F32021, 10, 1),
    (F42021, 10, 1),
    (F52021, 10, 1),
    (F62021, 10, 1),
    (F72021, 10, 1),
    (F82021, 10, 1),
    (F92021, 10, 1),
    (F102021, 10, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
