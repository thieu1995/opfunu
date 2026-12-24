"""Classical continuous benchmarks with inequality constraints."""

import numpy as np

from .benchmark import MultiObjectiveBenchmark


class BNH(MultiObjectiveBenchmark):
    """Binh and Korn's two-variable problem with two circular constraints."""

    name = "BNH"

    def __init__(self):
        super().__init__(ndim=2, n_obj=2, bounds=(0, (5, 3)), n_ieq_constr=2)

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return ndim in (None, 2) and n_obj in (None, 2)

    def _evaluate(self, X):
        return np.column_stack((4 * np.sum(X**2, axis=1), np.sum((X - 5)**2, axis=1)))

    def _evaluate_constraints(self, X):
        inside_circle = np.sum((X - (5, 0))**2, axis=1) - 25
        outside_circle = 7.7 - np.sum((X - (8, -3))**2, axis=1)
        return np.column_stack((inside_circle, outside_circle)), None

    def _pareto_set(self, n_points):
        first = np.linspace(0, 5, n_points)
        return np.column_stack((first, np.minimum(first, 3)))


class OSY(MultiObjectiveBenchmark):
    """Osyczka and Kundu's six-variable problem with six inequalities."""

    name = "OSY"

    def __init__(self):
        super().__init__(ndim=6, n_obj=2, bounds=((0, 0, 1, 0, 1, 0), (10, 10, 5, 6, 5, 10)),
                         n_ieq_constr=6)

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return ndim in (None, 6) and n_obj in (None, 2)

    def _evaluate(self, X):
        offsets = X[:, :5] - (2, 2, 1, 4, 1)
        first = -np.sum(offsets**2 * (25, 1, 1, 1, 1), axis=1)
        return np.column_stack((first, np.sum(X**2, axis=1)))

    def _evaluate_constraints(self, X):
        a, b, c, d, e, f = X.T
        residuals = np.column_stack((
            2 - a - b,
            a + b - 6,
            b - a - 2,
            a - 3 * b - 2,
            (c - 3)**2 + d - 4,
            4 - (e - 3)**2 - f,
        ))
        return residuals, None
