"""Run Mealpy's weighted-sum method on Opfunu multi-objective benchmarks."""

import argparse
from pathlib import Path

import numpy as np

from opfunu.multi_objective import BNH, DTLZ2, ZDT1, ZDT3
from opfunu.multi_objective.cec2009 import CF6, UF8
from opfunu.multi_objective.cec2018 import MaF4
from opfunu.multi_objective.cec2024 import MaOP1


def weight_vectors(n_obj, steps):
    """Provide several trade-offs, including equal weights for many objectives."""
    if n_obj == 2:
        first = np.linspace(0.05, 0.95, steps)
        return np.column_stack((first, 1 - first))
    equal = np.full((1, n_obj), 1 / n_obj)
    return np.vstack((equal, 0.8 * np.eye(n_obj) + 0.2 / n_obj))


def constraint_violation(G, H, tolerance):
    return np.sum(np.maximum(G - tolerance, 0)) + np.sum(np.maximum(np.abs(H) - tolerance, 0))


def solve_weighted(benchmark, weights, *, epoch=80, pop_size=50, seed=42, penalty=1000., tolerance=1e-8):
    """Return one decision per weight vector using Mealpy's native scalarization."""
    from mealpy import FloatVar, PSO

    constrained = benchmark.n_ieq_constr or benchmark.n_eq_constr

    def with_penalty(x):
        F, G, H = benchmark.evaluate_with_constraints(x)
        return np.r_[F, constraint_violation(G, H, tolerance)]

    objective = with_penalty if constrained else benchmark.evaluate
    solutions = []
    for weight in weights:
        problem = {
            "obj_func": objective,
            "obj_weights": np.r_[weight, penalty] if constrained else weight,
            "bounds": FloatVar(lb=benchmark.lb, ub=benchmark.ub),
            "minmax": "min",
            "log_to": None,
        }
        optimizer = PSO.OriginalPSO(epoch=epoch, pop_size=pop_size)
        best = optimizer.solve(problem, seed=seed)
        solutions.append(best.solution)
    return np.stack(solutions)


def main():
    benchmarks = {
        "ZDT1": lambda: ZDT1(ndim=6),
        "ZDT3": lambda: ZDT3(ndim=6),
        "BNH": BNH,
        "DTLZ2": lambda: DTLZ2(ndim=6, n_obj=3),
        "CF6": lambda: CF6(ndim=6),
        "UF8": lambda: UF8(ndim=6),
        "MaF4": lambda: MaF4(n_obj=5),
        "MaOP1": MaOP1,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=benchmarks, default="ZDT1")
    parser.add_argument("--weights", nargs="+", type=float, help="Run once with these objective weights")
    parser.add_argument("--steps", type=int, default=9, help="Number of weight vectors for two objectives")
    parser.add_argument("--epoch", type=int, default=80)
    parser.add_argument("--penalty", type=float, default=1000., help="Weight for total constraint violation")
    parser.add_argument("--plot", type=Path, help="Save a plot with the feasible results and reference front")
    args = parser.parse_args()
    benchmark = benchmarks[args.benchmark]()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if args.epoch < 1:
        parser.error("--epoch must be positive")
    if not np.isfinite(args.penalty) or args.penalty <= 0:
        parser.error("--penalty must be positive and finite")

    weights = weight_vectors(benchmark.n_obj, args.steps)
    if args.weights is not None:
        weight = np.asarray(args.weights)
        if (len(weight) != benchmark.n_obj or not np.isfinite(weight).all()
                or np.any(weight < 0) or not np.any(weight > 0)):
            parser.error(f"--weights requires {benchmark.n_obj} nonnegative finite numbers with at least one positive value")
        weight = weight / weight.max()
        weights = (weight / weight.sum())[None, :]

    tolerance = 1e-8
    solutions = solve_weighted(benchmark, weights, epoch=args.epoch, penalty=args.penalty, tolerance=tolerance)
    F, G, H = benchmark.evaluate_batch_with_constraints(solutions)
    feasible = np.all(G <= tolerance, axis=1) & np.all(np.abs(H) <= tolerance, axis=1)
    for weight, values, is_feasible in zip(weights, F, feasible):
        print(f"Weights {np.round(weight, 4)}  objectives {np.round(values, 6)}  feasible {is_feasible}")
    print(f"{feasible.sum()} of {len(weights)} weighted runs returned a feasible candidate.")

    if args.plot:
        import matplotlib.pyplot as plt

        args.plot.parent.mkdir(parents=True, exist_ok=True)
        figure = benchmark.plot_pareto_front(values=F[feasible], filename=args.plot)
        plt.close(figure)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
