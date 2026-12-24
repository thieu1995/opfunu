"""Evaluate candidates, check constraints, and sample Pareto fronts."""

import numpy as np

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import ZDT1
from opfunu.multi_objective.cec2009 import CF6, UF8, WFG1_M5
from opfunu.multi_objective.cec2018 import MaF4
from opfunu.multi_objective.cec2024 import MaOP7
from opfunu.multi_objective.lsmop import LSMOP9


def main():
    rng = np.random.default_rng(42)
    for problem in (ZDT1(), UF8(), WFG1_M5(), MaF4(n_obj=5), MaOP7(n_obj=8), LSMOP9()):
        x = (problem.lb + problem.ub) / 2
        print(f"\n{problem.name}")
        print("One candidate:", problem.evaluate(x))
        X = rng.uniform(problem.lb, problem.ub, size=(5, problem.ndim))
        print("Batch objective shape:", problem.evaluate_batch(X).shape)
        print("Pareto front shape:", problem.pareto_front(n_points=50).shape)

    problem = CF6()
    candidates = rng.uniform(problem.lb, problem.ub, size=(10, problem.ndim))
    decisions = problem.pareto_set(n_points=5)
    F, G, H = problem.evaluate_batch_with_constraints(np.vstack((candidates, decisions)))
    tol = 1e-10
    feasible = np.all(G <= tol, axis=1) & np.all(np.abs(H) <= tol, axis=1)
    print(f"\n{problem.name}")
    print("Feasible objective vectors:\n", F[feasible])
    print("All supplied Pareto decisions feasible:", feasible[-len(decisions):].all())

    five_objectives = get_multi_objective_functions(ndim=30, n_obj=5)
    print("\nFive-objective benchmarks:", [benchmark.__name__ for benchmark in five_objectives])


if __name__ == "__main__":
    main()
