"""Evaluate CEC 2019 and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.cec_based import (
    F12019, F22019, F32019, F42019, F52019, F62019, F72019, F82019, F92019, F102019,
)

CASES = (
    (F12019, 9, 1),
    (F22019, 16, 1),
    (F32019, 18, 1),
    (F42019, 10, 1),
    (F52019, 10, 1),
    (F62019, 10, 1),
    (F72019, 10, 1),
    (F82019, 10, 1),
    (F92019, 10, 1),
    (F102019, 10, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
