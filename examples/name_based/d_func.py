"""Evaluate name-based benchmarks beginning with D and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    Damavandi, Deb01, Deb03, Decanomial, Deceptive, DeckkersAarts, DeflectedCorrugatedSpring,
    DeVilliersGlasser01, DeVilliersGlasser02, DixonPrice, Dolan, DropWave,
)

CASES = (
    (Damavandi, None, 1),
    (Deb01, 2, 1),
    (Deb03, 18, 1),
    (Decanomial, None, 1),
    (Deceptive, 5, 1),
    (DeckkersAarts, None, 1),
    (DeflectedCorrugatedSpring, 5, 1),
    (DeVilliersGlasser01, None, 1),
    (DeVilliersGlasser02, None, 1),
    (DixonPrice, 5, 1),
    (Dolan, None, 1),
    (DropWave, 2, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
