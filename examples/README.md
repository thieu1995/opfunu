# Opfunu examples

Run these commands from the repository root with Opfunu installed.

| Example | Command |
| --- | --- |
| Evaluate name-based benchmarks | `python -m examples.basic_use_cases_benchmark Sphere Ackley02 Rosenbrock --ndim 2` |
| List name-based benchmark classes | `python -m examples.basic_use_cases_benchmark --list` |
| Find single-objective CEC classes and evaluate a candidate | [`python -m examples.basic_use_cases_cec`](basic_use_cases_cec.py) |
| Evaluate CEC 2009, CEC 2018 MaF, CEC 2024 MaOP, and LSMOP | [`python -m examples.basic_use_cases_multi_objective`](basic_use_cases_multi_objective.py) |
| Save example Pareto plots and plots for the benchmark catalog | `python -m examples.visualize.pareto_gallery --all` |

The basic multi-objective example evaluates single candidates and batches,
checks inequality and equality residuals, and samples published and analytic
Pareto fronts.

## Single-objective CEC suites

Each script evaluates every problem in the corresponding suite. Use the
class and dimension from the script to evaluate your own candidate.

| Suite | Run from the repository root |
| --- | --- |
| CEC 2005 | [`python -m examples.cec_based.cec2005`](cec_based/cec2005.py) |
| CEC 2008 LSGO | [`python -m examples.cec_based.cec2008`](cec_based/cec2008.py) |
| CEC 2010 LSGO | [`python -m examples.cec_based.cec2010`](cec_based/cec2010.py) |
| CEC 2013 Real-Parameter | [`python -m examples.cec_based.cec2013`](cec_based/cec2013.py) |
| CEC 2013 LSGO | [`python -m examples.cec_based.cec2013_lsgo`](cec_based/cec2013_lsgo.py) |
| CEC 2014 | [`python -m examples.cec_based.cec2014`](cec_based/cec2014.py) |
| CEC 2015 | [`python -m examples.cec_based.cec2015`](cec_based/cec2015.py) |
| CEC 2017 | [`python -m examples.cec_based.cec2017`](cec_based/cec2017.py) |
| CEC 2019 | [`python -m examples.cec_based.cec2019`](cec_based/cec2019.py) |
| CEC 2020 | [`python -m examples.cec_based.cec2020`](cec_based/cec2020.py) |
| CEC 2021 | [`python -m examples.cec_based.cec2021`](cec_based/cec2021.py) |
| CEC 2022 | [`python -m examples.cec_based.cec2022`](cec_based/cec2022.py) |
| CEC 2025 GNBG-II | [`python -m examples.cec_based.cec2025`](cec_based/cec2025.py) |
| CEC 2026 Niching | [`python -m examples.cec_based.cec2026`](cec_based/cec2026.py) |
| CEC 2026 GNBG-III | [`python -m examples.cec_based.cec2026_gnbg`](cec_based/cec2026_gnbg.py) |

```python
from opfunu.cec_based.cec2013_lsgo import F132013LSGO
from opfunu.cec_based.cec2025 import F242025
from opfunu.cec_based.cec2026 import F12026
from opfunu.cec_based.cec2026_gnbg import F232026GNBG

lsgo = F132013LSGO()
print(lsgo.ndim, lsgo.evaluate(lsgo.x_global))  # 905 variables, optimum 0.0

gnbg = F242025()
print(gnbg.global_minima.shape)  # 7 global minimizers, each with 30 variables

niching = F12026(ndim=5, instance=7)
print(niching.evaluate(niching.create_solution()))

noisy = F232026GNBG(seed=42)
print(noisy.f_global, noisy.evaluate(noisy.x_global))  # target and noisy observation
```

CEC 2013 LSGO F14 has no published global optimum and returns `None` for
`x_global` and `f_global`. GNBG-III F24 changes its landscape after each
20,000 completed evaluations. Its example evaluates the same candidate
before and after the first shift.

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
