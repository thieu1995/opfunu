"""Shared output for the single-objective benchmark examples."""

import numpy as np


def show_cases(cases):
    for benchmark, ndim, candidate_value in cases:
        problem = benchmark() if ndim is None else benchmark(ndim=ndim)
        lower, upper = problem.lb, problem.ub
        x = np.full(problem.ndim, candidate_value, dtype=float)
        if np.any((x < lower) | (x > upper)):
            x = (lower + upper) / 2

        print(f"\n{benchmark.__name__} ({problem.ndim} variables)")
        print("f(x) =", problem.evaluate(x))
        optimum = problem.x_global
        if optimum is not None:
            print("Known optimum:", problem.f_global)
            print("Value at the known solution:", problem.evaluate(optimum))
