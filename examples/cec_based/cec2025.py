"""Evaluate CEC 2025 GNBG-II and inspect all known global minimizers."""

from examples._single_objective import show_cases
from opfunu.cec_based import cec2025


def main():
    cases = ((getattr(cec2025, name), None, 0.) for name in cec2025.__all__)
    show_cases(cases)

    problem = cec2025.F242025()
    minima = problem.global_minima
    print("\nF242025 global minimizers:", len(minima))
    print("Values at the global minimizers:", [problem.evaluate(x) for x in minima])
    print("Competition evaluation budget:", problem.max_evals)


if __name__ == "__main__":
    main()
