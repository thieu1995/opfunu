# Opfunu examples

Run these commands from the repository root with Opfunu installed.

| Example | Command |
| --- | --- |
| Evaluate name-based benchmarks | `python -m examples.basic_use_cases_benchmark Sphere Ackley02 Rosenbrock --ndim 2` |
| List name-based benchmark classes | `python -m examples.basic_use_cases_benchmark --list` |
| Find single-objective CEC benchmarks | `python -m examples.basic_use_cases_cec` |
| Evaluate a single-objective CEC edition | `python -m examples.cec_based.cec2022` |
| Evaluate multi-objective problems and sample Pareto fronts | `python -m examples.basic_use_cases_multi_objective` |
| Save example Pareto plots and plots for the benchmark catalog | `python -m examples.visualize.pareto_gallery --all` |

The basic multi-objective example evaluates single candidates and batches,
checks inequality and equality residuals, and samples published and analytic
Pareto fronts.

## Mealpy 3

Install `mealpy>=3,<4` before running the optimizer examples.

```bash
python -m examples.example_with_mealpy --benchmark Ackley02
python -m examples.example_with_mealpy --benchmark F12022
python -m examples.multi_objective_with_mealpy --benchmark ZDT1 --plot results/zdt1.png
python -m examples.multi_objective_with_mealpy --benchmark CF6 --plot results/cf6.png
python -m examples.multi_objective_with_mealpy --benchmark DTLZ2 --weights 0.2 0.3 0.5
```

The multi-objective example passes Opfunu's objective vector and a set of
weights to Mealpy's `obj_weights`. Each weight vector starts a separate
optimization run. Weighted sums can miss parts of nonconvex or disconnected
fronts. Objective scales affect the trade-off, so choose weights in the
context of the objective ranges. For constrained problems, the example gives
total constraint violation a separate penalty weight and checks feasibility
again before plotting the results.

See the [Mealpy weighting guide](https://mealpy.readthedocs.io/en/latest/pages/general/advance_guide.html).
