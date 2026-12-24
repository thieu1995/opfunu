"""Evaluate the fixed-dimension CEC 2013 LSGO suite."""

from examples._single_objective import show_cases
from opfunu.cec_based import cec2013_lsgo


def main():
    # Each class supplies its competition dimension: 905 for F13/F14, 1000 for the others.
    cases = ((getattr(cec2013_lsgo, name), None, 0.) for name in cec2013_lsgo.__all__)
    show_cases(cases)


if __name__ == "__main__":
    main()
