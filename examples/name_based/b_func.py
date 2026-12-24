"""Evaluate name-based benchmarks beginning with B and inspect their known optima."""

from examples._single_objective import show_cases
from opfunu.name_based import (
    BartelsConn, Beale, BiggsExp02, BiggsExp03, BiggsExp04, BiggsExp05, Bird, Bohachevsky1,
    Bohachevsky2, Bohachevsky3, Booth, BoxBetts, Branin01, Branin02, Brent, Brown, Bukin02, Bukin04,
    Bukin06,
)

CASES = (
    (BartelsConn, None, 1),
    (Beale, None, 1),
    (BiggsExp02, None, 1),
    (BiggsExp03, None, 1),
    (BiggsExp04, None, 1),
    (BiggsExp05, None, 1),
    (Bird, None, 1),
    (Bohachevsky1, None, 1),
    (Bohachevsky2, None, 1),
    (Bohachevsky3, None, 1),
    (Booth, None, 1),
    (BoxBetts, None, 1),
    (Branin01, None, 1),
    (Branin02, None, 1),
    (Brent, None, 1),
    (Brown, 13, 1),
    (Bukin02, None, 1),
    (Bukin04, None, 1),
    (Bukin06, None, 1),
)


if __name__ == "__main__":
    show_cases(CASES)
