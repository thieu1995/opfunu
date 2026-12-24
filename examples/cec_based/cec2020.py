"""Evaluate CEC 2020 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12020, F22020, F32020, F42020, F52020, F62020, F72020, F82020, F92020, F102020,
)

CASES = (
    (F12020, 30, 1),
    (F22020, 30, 1),
    (F32020, 30, 1),
    (F42020, 30, 1),
    (F52020, 10, 1),
    (F62020, 10, 1),
    (F72020, 10, 1),
    (F82020, 10, 1),
    (F92020, 10, 1),
    (F102020, 10, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
