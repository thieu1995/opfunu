"""Select a CEC 2026 Niching instance and evaluate its global minimizers."""

from examples._single_objective import show_cases
from opfunu.cec_based import cec2026


def main():
    cases = ((getattr(cec2026, name), 5, 0.) for name in cec2026.__all__)
    show_cases(cases, instance=7)

    problem = cec2026.F12026(ndim=5, instance=7)
    print("\nF12026 global minimizers:", problem.global_minima.shape)
    print("Values at the global minimizers:", [problem.evaluate(x) for x in problem.global_minima])
    print("Competition evaluation budget:", problem.max_evals)


if __name__ == "__main__":
    main()
