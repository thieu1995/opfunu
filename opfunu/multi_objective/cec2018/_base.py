"""Shared configuration and shape functions for the MaF benchmarks."""

import numpy as np

from ..benchmark import MultiObjectiveBenchmark, _integer


class _MaF(MultiObjectiveBenchmark):
    _extra_variables = 9
    _min_objectives = 3
    _default_objectives = 3
    _constraints_count = 0

    def __init__(self, ndim=None, n_obj=None):
        n_obj = self._default_objectives if n_obj is None else _integer("n_obj", n_obj, self._min_objectives)
        ndim = self._default_dimension(n_obj) if ndim is None else _integer("ndim", ndim, 1)
        if not self._valid_dimension(ndim, n_obj):
            raise ValueError(f"ndim={ndim} is unsupported for {self.name} with {n_obj} objectives")
        super().__init__(ndim, n_obj, self._search_bounds(ndim, n_obj), n_ieq_constr=self._constraints_count)

    @classmethod
    def _default_dimension(cls, n_obj):
        return n_obj + cls._extra_variables

    @classmethod
    def _valid_dimension(cls, ndim, n_obj):
        return ndim >= n_obj

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        n_obj = cls._default_objectives if n_obj is None else n_obj
        return n_obj >= cls._min_objectives and (ndim is None or cls._valid_dimension(ndim, n_obj))

    def _search_bounds(self, ndim, n_obj):
        return 0, 1

    def _partition(self, X):
        return X[:, :self.n_obj - 1], X[:, self.n_obj - 1:]

    def _positions(self, n_points):
        return np.random.RandomState(0).uniform(size=(n_points, self.n_obj - 1))

    def _decisions(self, positions, tail=0.5):
        decisions = np.full((len(positions), self.ndim), tail)
        decisions[:, :self.n_obj - 1] = positions
        return decisions
