"""Shared configuration and competition front data for CEC 2024 MaOP."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..benchmark import MultiObjectiveBenchmark, _integer


@lru_cache(maxsize=16)
def _load_front(name, n_obj):
    with np.load(Path(__file__).with_name("pareto_fronts.npz"), allow_pickle=False) as data:
        return data[f"{name}_{n_obj}"]


class _MaOP(MultiObjectiveBenchmark):
    _reference_objectives = (3, 5, 8, 10)

    def __init__(self, ndim=None, n_obj=3):
        n_obj = _integer("n_obj", n_obj, 3)
        ndim = n_obj + 4 if ndim is None else _integer("ndim", ndim, n_obj)
        super().__init__(ndim, n_obj, (0, 1))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        n_obj = 3 if n_obj is None else n_obj
        return n_obj >= 3 and (ndim is None or ndim >= n_obj)

    def _pareto_front(self, n_points):
        if self.n_obj not in self._reference_objectives:
            return None
        front = _load_front(self.name, self.n_obj)
        indices = np.linspace(0, len(front) - 1, min(n_points, len(front)), dtype=int)
        return front[indices]


class _LinkedMaOP(_MaOP):
    def __init__(self, ndim=None, n_obj=3):
        super().__init__(ndim, n_obj)
        self._indices = np.arange(self.n_obj, self.ndim + 1)

    def _position_and_residual(self, X):
        positions = X[:, :self.n_obj - 1]
        linked = np.prod(np.sin(np.pi / 2 * positions), axis=1, keepdims=True)
        target = np.where(self._indices % 5 == 0, linked, 0.5)
        return positions, X[:, self.n_obj - 1:] - target
