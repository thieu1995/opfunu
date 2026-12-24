"""Discover single-objective CEC problems and evaluate a known solution."""

import numpy as np

from opfunu import get_cec_based_functions
from opfunu.cec_based import F32005, F212005


def main():
    rotated = get_cec_based_functions(ndim=2, rotated=True)
    noisy = get_cec_based_functions(randomized_term=True)
    print("Two-variable rotated CEC problems:", [cls.__name__ for cls in rotated])
    print("CEC problems with noise:", [cls.__name__ for cls in noisy])

    problem = F32005(ndim=10)
    print("F32005 evaluated at ones:", problem.evaluate(np.ones(problem.ndim)))
    print("Rotation matrix shape:", problem.f_matrix.shape)

    problem = F212005(ndim=10)
    print("Known solution:", problem.x_global)
    print("Solution reaches the known optimum:", problem.is_succeed(problem.x_global))


if __name__ == "__main__":
    main()
