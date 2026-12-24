"""Optimize an Opfunu benchmark with Mealpy 3."""

import argparse

from opfunu.cec_based import F12022
from opfunu.name_based import Ackley02, Cube, Dolan, Eckerle4


def main():
    from mealpy import FloatVar, WOA

    benchmarks = {cls.__name__: cls for cls in (Ackley02, Cube, Dolan, Eckerle4)}
    benchmarks["F12022"] = lambda: F12022(ndim=2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=benchmarks, default="Ackley02")
    benchmark = benchmarks[parser.parse_args().benchmark]()
    problem = {
        "obj_func": benchmark.evaluate,
        "bounds": FloatVar(lb=benchmark.lb, ub=benchmark.ub),
        "minmax": "min",
        "log_to": None,
    }
    optimizer = WOA.OriginalWOA(epoch=100, pop_size=50)
    best = optimizer.solve(problem, seed=42)
    print("Best solution:", best.solution)
    print("Best objective:", best.target.fitness)
    print("Known minimum:", benchmark.f_global)


if __name__ == "__main__":
    main()
