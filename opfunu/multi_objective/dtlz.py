"""Scalable multi-objective benchmarks from the DTLZ family."""

import numpy as np

from .benchmark import MultiObjectiveBenchmark, _integer


class DTLZ2(MultiObjectiveBenchmark):
    """Scalable DTLZ benchmark whose Pareto front is the nonnegative unit sphere.

    The default number of objectives is three. When ``ndim`` is omitted,
    ten distance variables are used in addition to the ``n_obj - 1``
    angular variables.
    """

    name = "DTLZ2"

    def __init__(self, ndim=None, n_obj=3):
        n_obj = _integer("n_obj", n_obj, 2)
        ndim = n_obj + 9 if ndim is None else _integer("ndim", ndim, n_obj)
        super().__init__(ndim=ndim, n_obj=n_obj, bounds=(0, 1))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        objectives = 3 if n_obj is None else n_obj
        return objectives >= 2 and (ndim is None or ndim >= objectives)

    def _evaluate(self, X):
        angles = (np.pi / 2) * X[:, :self.n_obj - 1]
        distance = np.sum((X[:, self.n_obj - 1:] - 0.5)**2, axis=1)
        ones = np.ones(len(X))
        cosine_products = np.cumprod(np.column_stack((ones, np.cos(angles))), axis=1)
        sine_factors = np.column_stack((ones, np.sin(angles)[:, ::-1]))
        return (1 + distance[:, None]) * cosine_products[:, ::-1] * sine_factors

    def _pareto_set(self, n_points):
        axes = min(n_points, self.n_obj)
        rng = np.random.RandomState(0)
        directions = np.empty((n_points, self.n_obj))
        directions[:axes] = 0
        indices = np.arange(axes)
        directions[indices, indices] = 1
        directions[axes:] = np.abs(rng.standard_normal((n_points - axes, self.n_obj)))
        prefix_norms = np.sqrt(np.cumsum(directions[:, :-1]**2, axis=1))
        angles = np.arctan2(directions[:, 1:], prefix_norms)[:, ::-1]

        decisions = np.full((n_points, self.ndim), 0.5)
        decisions[:, :self.n_obj - 1] = (2 / np.pi) * angles
        return decisions
