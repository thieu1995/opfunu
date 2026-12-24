"""Evaluate CEC 2026 GNBG-III, including its noisy and dynamic problems."""

import numpy as np

from examples._single_objective import show_cases
from opfunu.cec_based import cec2026_gnbg


def main():
    static_cases = ((getattr(cec2026_gnbg, f"F{number}2026GNBG"), None, 0.) for number in range(1, 23))
    show_cases(static_cases)

    noisy = cec2026_gnbg.F232026GNBG(seed=42)
    print("\nF232026GNBG noise-free optimum:", noisy.f_global)
    print("Noisy observations at x_global:", [noisy.evaluate(noisy.x_global) for _ in range(3)])

    dynamic = cec2026_gnbg.F242026GNBG(seed=42)
    x = (dynamic.lb + dynamic.ub) / 2
    initial_optimum = dynamic.x_global.copy()
    for _ in range(dynamic.dynamic_period - 1):
        dynamic.evaluate(x)
    before = dynamic.evaluate(x)
    after = dynamic.evaluate(x)
    print("\nF242026GNBG at the same candidate before and after the shift:", before, after)
    print("Distance between the old and current x_global:", np.linalg.norm(initial_optimum - dynamic.x_global))
    print("Evaluations so far:", dynamic.n_fe)


if __name__ == "__main__":
    main()
