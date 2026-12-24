"""Evaluate CEC 2015 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12015, F22015, F32015, F42015, F52015, F62015, F72015, F82015, F92015, F102015, F112015,
    F122015, F132015, F142015, F152015,
)

CASES = (
    (F12015, 30, 1),
    (F22015, 30, 1),
    (F32015, 30, 1),
    (F42015, 30, 1),
    (F52015, 30, 1),
    (F62015, 30, 1),
    (F72015, 30, 1),
    (F82015, 30, 1),
    (F92015, 30, 1),
    (F102015, 30, 1),
    (F112015, 30, 1),
    (F122015, 30, 1),
    (F132015, 30, 1),
    (F142015, 30, 1),
    (F152015, 30, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
