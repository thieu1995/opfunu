"""CEC 2018 MaF problems derived from DTLZ."""

import numpy as np

from ..dtlz import _linear_shape, _pareto_positions, _spherical_objectives
from ._base import _MaF


def _sphere_distance(tail):
    return np.sum((tail - 0.5)**2, axis=1, keepdims=True)


def _multimodal_distance(tail):
    delta = tail - 0.5
    return 100 * np.sum(delta**2 + (1 - np.cos(20 * np.pi * delta)), axis=1, keepdims=True)


class _DTLZMaF(_MaF):
    def _pareto_set(self, n_points):
        return self._decisions(_pareto_positions(n_points, self.n_obj))


class MaF1(_DTLZMaF):
    """Inverted linear objectives with a quadratic distance function."""

    name = "MaF1"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        return (1 + _sphere_distance(tail)) * (1 - _linear_shape(positions))


class MaF2(_DTLZMaF):
    """Spherical objectives with separate distance groups and restricted angles."""

    name = "MaF2"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        group_size = tail.shape[1] // self.n_obj
        groups = np.split(tail, group_size * np.arange(1, self.n_obj), axis=1)
        distance = np.column_stack([np.sum(((group - 0.5) / 2)**2, axis=1) for group in groups])
        return (1 + distance) * _spherical_objectives(0.25 + 0.5 * positions)

    def _pareto_set(self, n_points):
        return self._decisions(self._positions(n_points))


class MaF3(_DTLZMaF):
    """Convex power-transformed objectives with a multimodal distance."""

    name = "MaF3"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        values = (1 + _multimodal_distance(tail)) * _spherical_objectives(positions)
        values[:, :-1] **= 4
        values[:, -1] **= 2
        return values


class MaF4(_DTLZMaF):
    """Inverted spherical front with exponentially scaled objectives."""

    name = "MaF4"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        scales = 2.0**np.arange(1, self.n_obj + 1)
        return (1 + _multimodal_distance(tail)) * (1 - _spherical_objectives(positions)) * scales


class MaF5(_DTLZMaF):
    """Exponentially scaled spherical objectives with biased positions."""

    name = "MaF5"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        scales = 2.0**np.arange(self.n_obj, 0, -1)
        return (1 + _sphere_distance(tail)) * _spherical_objectives(positions**100) * scales

    def _pareto_set(self, n_points):
        return self._decisions(_pareto_positions(n_points, self.n_obj)**0.01)


class MaF6(_DTLZMaF):
    """Degenerate spherical front controlled by one angle at zero distance."""

    name = "MaF6"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        distance = _sphere_distance(tail)
        collapsed = (0.5 + distance * positions[:, 1:]) / (1 + distance)
        shape = _spherical_objectives(np.column_stack((positions[:, 0], collapsed)))
        return (1 + 100 * distance) * shape

    def _pareto_set(self, n_points):
        positions = np.full((n_points, self.n_obj - 1), 0.5)
        positions[:, 0] = np.linspace(0, 1, n_points)
        return self._decisions(positions)


class MaF7(_MaF):
    """Disconnected Pareto front with two intervals per position variable."""

    name = "MaF7"
    _extra_variables = 19

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        scale = 2 + 9 * np.mean(tail, axis=1)
        ridge = np.sum(positions * (1 + np.sin(3 * np.pi * positions)), axis=1)
        return np.column_stack((positions, self.n_obj * scale - ridge))

    def _pareto_set(self, n_points):
        first_end = 0.2514118360889171
        second_start, second_end = 0.6316265307000614, 0.8594008566447239
        lengths = first_end + second_end - second_start
        positions = self._positions(n_points) * lengths
        positions += np.where(positions > first_end, second_start - first_end, 0)
        return self._decisions(positions, tail=0.)
