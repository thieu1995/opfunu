# Opfunu examples

Run these commands from the repository root with Opfunu installed.

| Example | Command |
| --- | --- |
| Find and evaluate name-based benchmarks | `python -m examples.basic_use_cases_benchmark` |
| Find single-objective CEC benchmarks | `python -m examples.basic_use_cases_cec` |
| Evaluate a single-objective CEC edition | `python -m examples.cec_based.cec2022` |
| Evaluate name-based benchmarks by letter | `python -m examples.name_based.a_func` |
| Evaluate multi-objective problems, check constraints, and sample Pareto fronts | `python -m examples.basic_use_cases_multi_objective` |

The multi-objective script uses ZDT1, UF8, CF6, WFG1_M5, MaF4, and MaOP7.
It evaluates a single candidate and a batch, filters feasible results using
the reported inequality and equality residuals, and evaluates known
Pareto-optimal decisions for CF6. MaOP7 demonstrates sampling a published
Pareto front with eight objectives.

For the optimizer integration, install Mealpy 3 and run
`python -m examples.example_with_mealpy --benchmark Ackley02`.
