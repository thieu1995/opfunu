"""The large-scale linked MaF14 and MaF15 problems."""

import numpy as np

from ..dtlz import _linear_shape, _pareto_positions, _spherical_objectives
from ._base import _MaF


def _group_widths(n_obj):
    weights = np.empty(n_obj)
    value = 0.1
    for i in range(n_obj):
        value = 3.8 * value * (1 - value)
        weights[i] = value
    allocation = np.floor(20 * n_obj * weights / weights.sum() + 0.5)
    return ((allocation.astype(int) + 1) // 2)


class _LargeMaF(_MaF):
    @classmethod
    def _default_dimension(cls, n_obj):
        return n_obj - 1 + 2 * int(_group_widths(n_obj).sum())

    @classmethod
    def _valid_dimension(cls, ndim, n_obj):
        return ndim == cls._default_dimension(n_obj)

    def _search_bounds(self, ndim, n_obj):
        self._widths = _group_widths(n_obj)
        self._splits = np.cumsum(2 * self._widths)[:-1]
        self._relative_index = np.arange(n_obj, ndim + 1) / ndim
        return 0, np.r_[np.ones(n_obj - 1), np.full(ndim - n_obj + 1, 10.)]

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        linked = self._link() * tail - 10 * positions[:, :1]
        groups = np.split(linked, self._splits, axis=1)
        distance = np.column_stack([
            self._distance(group.reshape(len(X), 2, width), i).sum(axis=1) / (2 * width)
            for i, (group, width) in enumerate(zip(groups, self._widths))
        ])
        return self._shape(positions, distance)

    def _pareto_set(self, n_points):
        positions = _pareto_positions(n_points, self.n_obj)
        link, optimum = self._link(), self._optimal_tail()
        positions[:, 0] = np.minimum(positions[:, 0], np.min(link - optimum / 10))
        return np.column_stack((positions, (10 * positions[:, :1] + optimum) / link))


class MaF14(_LargeMaF):
    """Linearly linked Rastrigin and Rosenbrock distance groups."""

    name = "MaF14"

    def _link(self):
        return 1 + self._relative_index

    def _distance(self, groups, i):
        if i % 2:
            left, right = groups[:, :, :-1], groups[:, :, 1:]
            return np.sum(100 * (left**2 - right)**2 + (left - 1)**2, axis=2)
        return np.sum(groups**2 + 10 * (1 - np.cos(2 * np.pi * groups)), axis=2)

    def _shape(self, positions, distance):
        return (1 + distance) * _linear_shape(positions)

    def _optimal_tail(self):
        return np.repeat(np.arange(self.n_obj) % 2, 2 * self._widths)


class MaF15(_LargeMaF):
    """Cosine-linked Griewank and Sphere groups with inverted objectives."""

    name = "MaF15"

    def _link(self):
        return 1 + np.cos(np.pi / 2 * self._relative_index)

    def _distance(self, groups, i):
        squares = np.sum(groups**2, axis=2)
        if i % 2:
            return squares
        factors = np.cos(groups / np.sqrt(np.arange(1, groups.shape[2] + 1)))
        return squares / 4000 + (1 - np.prod(factors, axis=2))

    def _shape(self, positions, distance):
        neighbor = np.column_stack((distance[:, 1:], np.zeros(len(distance))))
        return (1 + distance + neighbor) * (1 - _spherical_objectives(positions))

    def _optimal_tail(self):
        return 0.
