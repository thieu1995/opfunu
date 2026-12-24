# Opfunu usage examples

Start with the [examples index](examples/README.md) for runnable scripts by
benchmark suite, including CEC, name-based functions, and multi-objective
benchmarks. Run the scripts from the repository root with Opfunu installed.

## Evaluate a CEC candidate

```python
from opfunu.cec_based.cec2022 import F12022

problem = F12022(ndim=10)
candidate = problem.create_solution()
print(problem.evaluate(candidate))
print(problem.f_global, problem.x_global)
```

Use `problem.ndim` when creating a candidate and `problem.lb` and `problem.ub`
for the search bounds. Some suites have fixed dimensions. For instance,
CEC 2013 LSGO F13 uses 905 variables.

## Evaluate a batch and get a Pareto front

```python
import numpy as np

from opfunu.multi_objective.cec2024 import MaOP7

problem = MaOP7(n_obj=5)
rng = np.random.default_rng(42)
candidates = rng.uniform(problem.lb, problem.ub, size=(5, problem.ndim))
print(problem.evaluate_batch(candidates))
print(problem.pareto_front(n_points=50).shape)
```
