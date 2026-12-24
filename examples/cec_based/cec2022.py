"""Evaluate CEC 2022 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12022, F22022, F32022, F42022, F52022, F62022, F72022, F82022, F92022, F102022, F112022, F122022,
)

CASES = (
    (F12022, 10, 1),
    (F22022, 10, 1),
    (F32022, 10, 1),
    (F42022, 10, 1),
    (F52022, 10, 1),
    (F62022, 10, 1),
    (F72022, 10, 1),
    (F82022, 10, 1),
    (F92022, 10, 1),
    (F102022, 10, 1),
    (F112022, 10, 1),
    (F122022, 10, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
