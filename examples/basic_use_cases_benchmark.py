"""Discover name-based benchmarks and inspect a two-variable problem."""

import numpy as np

from opfunu import get_name_based_functions
from opfunu.name_based import Ackley02


def main():
    differentiable = get_name_based_functions(ndim=2, differentiable=True)
    print("Two-variable differentiable functions:", [cls.__name__ for cls in differentiable])

    problem = Ackley02()
    print("Value at [5, 4]:", problem.evaluate(np.array([5, 4])))
    print("Bounds:", problem.bounds)
    print("Known solution:", problem.x_global)
    print("Known minimum:", problem.f_global)
    print("Parameters:", problem.get_paras())
    print("LaTeX formula:", problem.latex_formula)


if __name__ == "__main__":
    main()
