"""Save Pareto figures for representative or all built-in benchmarks."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import OSY, ZDT1, ZDT3
from opfunu.multi_objective.cec2009 import CF6, UF8
from opfunu.multi_objective.cec2018 import MaF4, MaF8
from opfunu.multi_objective.cec2024 import MaOP7


def build_gallery(output, *, all_benchmarks=False):
    """Write reusable PNG examples and optionally plot every available default front."""
    output.mkdir(parents=True, exist_ok=True)
    specifications = [
        (ZDT1(), "zdt1-front", {}),
        (ZDT3(), "zdt3-disconnected-front", {}),
        (UF8(), "uf8-three-objective-front", {}),
        (MaF4(n_obj=5), "maf4-parallel-coordinates", {"n_points": 130}),
        (MaOP7(n_obj=8), "maop7-objective-pairs", {"objectives": (0, 1, 2, 7), "kind": "pairs"}),
    ]
    for problem, name, options in specifications:
        figure = problem.plot_pareto_front(filename=output / f"{name}.png", **options)
        plt.close(figure)

    figure = MaF8(n_obj=5).plot_pareto_set(filename=output / "maf8-decision-space.png")
    plt.close(figure)

    rng = np.random.default_rng(42)
    problem = CF6()
    near_front = problem.pareto_set(100) + rng.normal(0, 0.035, size=(100, problem.ndim))
    F, G, _ = problem.evaluate_batch_with_constraints(np.clip(near_front, problem.lb, problem.ub))
    feasible = F[np.all(G <= 0, axis=1)]
    figure = problem.plot_pareto_front(values=feasible, filename=output / "cf6-feasible-candidates.png")
    plt.close(figure)

    problem = OSY()
    F, G, _ = problem.evaluate_batch_with_constraints(rng.uniform(problem.lb, problem.ub, size=(2000, problem.ndim)))
    feasible = F[np.all(G <= 0, axis=1)]
    figure = problem.plot_pareto_front(values=feasible, title="OSY feasible candidates",
                                       filename=output / "osy-feasible-candidates.png")
    plt.close(figure)

    if all_benchmarks:
        catalog = output / "catalog"
        catalog.mkdir(exist_ok=True)
        for benchmark in get_multi_objective_functions():
            problem = benchmark()
            if problem.pareto_front(1) is None:
                continue
            figure = problem.plot_pareto_front(filename=catalog / f"{benchmark.__name__.lower()}.png")
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("pareto-gallery"))
    parser.add_argument("--all", action="store_true", help="Also plot every built-in benchmark with a default reference front")
    args = parser.parse_args()
    build_gallery(args.output, all_benchmarks=args.all)
    print(f"Saved Pareto figures to {args.output}")


if __name__ == "__main__":
    main()
