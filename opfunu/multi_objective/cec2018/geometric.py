"""Distance and linkage benchmarks from the CEC 2018 MaF suite."""

import numpy as np

from ..dtlz import _pareto_positions, _spherical_objectives
from ._base import _MaF


class _PolygonProblem(_MaF):
    _default_objectives = 10

    def __init__(self, ndim=None, n_obj=None):
        super().__init__(ndim, n_obj)
        angles = np.pi / 2 - 2 * np.pi * np.arange(1, self.n_obj + 1) / self.n_obj
        self._vertices = np.column_stack((np.cos(angles), np.sin(angles)))

    @classmethod
    def _default_dimension(cls, n_obj):
        return 2

    @classmethod
    def _valid_dimension(cls, ndim, n_obj):
        return ndim == 2

    def _search_bounds(self, ndim, n_obj):
        return -10000, 10000

    def _pareto_set(self, n_points):
        rng = np.random.RandomState(0)
        i = rng.randint(self.n_obj, size=n_points)
        radius = np.sqrt(rng.uniform(size=(n_points, 1)))
        blend = rng.uniform(size=(n_points, 1))
        return radius * ((1 - blend) * self._vertices[i] + blend * self._vertices[(i + 1) % self.n_obj])


class MaF8(_PolygonProblem):
    """Distances to the vertices of a regular polygon."""

    name = "MaF8"

    def _evaluate(self, X):
        return np.linalg.norm(X[:, None] - self._vertices, axis=2)


def _polygon_contains(X, polygon):
    starts = polygon
    ends = np.roll(polygon, -1, axis=0)
    step = ends - starts
    relative = X[:, None, :] - starts
    crossing_height = (starts[:, 1] > X[:, 1:2]) != (ends[:, 1] > X[:, 1:2])
    intercept = np.divide(step[:, 0] * relative[:, :, 1], step[:, 1],
                          out=np.zeros_like(relative[:, :, 1]), where=step[:, 1] != 0)
    inside = np.count_nonzero(crossing_height & (relative[:, :, 0] < intercept), axis=1) % 2 == 1
    cross = relative[:, :, 0] * step[:, 1] - relative[:, :, 1] * step[:, 0]
    progress = np.sum(relative * step, axis=2)
    tol = 1e-12
    on_edge = (np.abs(cross) <= tol) & (progress >= -tol) & (progress <= np.sum(step**2, axis=1) + tol)
    return inside | np.any(on_edge, axis=1)


class MaF9(_PolygonProblem):
    """Distances to polygon edge lines with an explicit exclusion constraint."""

    name = "MaF9"
    _constraints_count = 1

    def __init__(self, ndim=None, n_obj=None):
        super().__init__(ndim, n_obj)
        self._edges = np.roll(self._vertices, -1, axis=0) - self._vertices
        self._edge_lengths = np.linalg.norm(self._edges, axis=1)
        self._exclusions = [
            self._excluded_polygon(start, width)
            for width in range(1, (self.n_obj + 1) // 2 - 1)
            for start in range(self.n_obj)
        ]

    def _excluded_polygon(self, start, width):
        indices = np.arange(start, start + width + 1) % self.n_obj
        path = self._vertices[indices]
        previous = self._edges[(start - 1) % self.n_obj]
        following = self._edges[indices[-1]]
        fraction = np.linalg.solve(np.column_stack((previous, -following)), path[-1] - path[0])[0]
        intersection = path[0] + fraction * previous
        return np.vstack((path, 2 * intersection - path))

    def _evaluate(self, X):
        delta = X[:, None, :] - self._vertices
        cross = delta[:, :, 0] * self._edges[:, 1] - delta[:, :, 1] * self._edges[:, 0]
        return np.abs(cross) / self._edge_lengths

    def _evaluate_constraints(self, X):
        excluded = np.zeros(len(X), dtype=bool)
        for polygon in self._exclusions:
            excluded |= _polygon_contains(X, polygon)
        excluded &= ~_polygon_contains(X, self._vertices)
        return np.where(excluded[:, None], 1., -1.), None


class MaF13(_MaF):
    """Three linked spherical objectives and optional dependent objectives."""

    name = "MaF13"

    @classmethod
    def _default_dimension(cls, n_obj):
        return 5

    @classmethod
    def _valid_dimension(cls, ndim, n_obj):
        return ndim >= 5

    def _search_bounds(self, ndim, n_obj):
        return np.r_[0., 0., np.full(ndim - 2, -2.)], np.r_[1., 1., np.full(ndim - 2, 2.)]

    def _target(self, positions):
        variable_phase = np.pi * np.arange(3, self.ndim + 1) / self.ndim
        phase = 2 * np.pi * positions[:, :1] + variable_phase
        return 2 * positions[:, 1:2] * np.sin(phase)

    def _evaluate(self, X):
        squared = (X[:, 2:] - self._target(X[:, :2]))**2
        base = _spherical_objectives(X[:, :2])[:, ::-1]
        penalties = [np.mean(squared[:, i::3], axis=1) for i in (1, 2, 0)]
        first = base + 2 * np.column_stack(penalties)
        dependent = first[:, 0]**2 + first[:, 1]**10 + first[:, 2]**10 + 2 * np.mean(squared[:, 1:], axis=1)
        return np.column_stack((first, np.repeat(dependent[:, None], self.n_obj - 3, axis=1)))

    def _pareto_set(self, n_points):
        positions = _pareto_positions(n_points, 3)
        return np.column_stack((positions, self._target(positions)))
