"""Evaluate name-based benchmarks beginning with C and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    CamelThreeHump, CamelSixHump, ChenBird, ChenV, Chichinadze, ChungReynolds, Cigar, Cola, Colville,
    Corana, CosineMixture, CrossInTray, CrossLegTable, CrownedCross, Csendes, Cube,
)

CASES = (
    (CamelThreeHump, None, 1),
    (CamelSixHump, None, 1),
    (ChenBird, None, 1),
    (ChenV, None, 1),
    (Chichinadze, None, 1),
    (ChungReynolds, 7, 1),
    (Cigar, 7, 1),
    (Cola, None, 1),
    (Colville, None, 1),
    (Corana, None, 1),
    (CosineMixture, 7, 1),
    (CrossInTray, None, 1),
    (CrossLegTable, None, 1),
    (CrownedCross, None, 1),
    (Csendes, 7, 1),
    (Cube, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
