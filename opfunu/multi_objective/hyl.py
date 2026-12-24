"""Multimodal benchmarks with infinite equivalent decision sets.

Hisao Ishibuchi, Yiming Peng, and Lie Meng Pang (2022).
Multi-Modal Multi-Objective Test Problems with an Infinite Number of
Equivalent Pareto Sets. IEEE Congress on Evolutionary Computation.
https://doi.org/10.1109/CEC55065.2022.9870307
"""

import numpy as np

from .benchmark import MultiObjectiveBenchmark, _integer


class _HYL(MultiObjectiveBenchmark):
    _dimension = 2
    _objectives_count = 2
    _radius = 10

    def __init__(self, ndim=None, n_obj=None):
        ndim = self._dimension if ndim is None else _integer("ndim", ndim, 1)
        n_obj = self._objectives_count if n_obj is None else _integer("n_obj", n_obj, 2)
        if ndim != self._dimension:
            raise ValueError(f"{self.name} requires ndim={self._dimension}")
        if n_obj != self._objectives_count:
            raise ValueError(f"{self.name} requires n_obj={self._objectives_count}")
        super().__init__(ndim, n_obj, (-self._radius, self._radius))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim == cls._dimension) and (n_obj is None or n_obj == cls._objectives_count)


class HYL1(_HYL):
    """Two squared objectives with a diagonal band of Pareto decisions."""

    name = "HYL1"
    _radius = 5

    def _evaluate(self, X):
        total = X.sum(axis=1)
        return np.column_stack((total**2, (total - 2)**2))

    def _pareto_set(self, n_points):
        total = np.sqrt(np.linspace(0, 4, n_points))
        x2 = np.random.default_rng(42).uniform(total - 5, 5)
        return np.column_stack((total - x2, x2))


class HYL2(_HYL):
    """Two disconnected Pareto decision strips with an identical linear front."""

    name = "HYL2"

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((np.minimum(abs(x1 + 8), abs(x1 - 4)),
                                np.minimum(abs(x1 + 4), abs(x1 - 8))))

    def _pareto_set(self, n_points):
        offset = np.linspace(0, 4, n_points)
        x1 = np.where(np.arange(n_points) % 2, 4., -8.) + offset
        x2 = np.random.default_rng(42).uniform(-10, 10, n_points)
        return np.column_stack((x1, x2))


class _PolygonHYL(_HYL):
    _dimension = 3

    def __init__(self, ndim=None, n_obj=None):
        super().__init__(ndim, n_obj)
        self._vertices = np.asarray(self._centers)[:, None, :] + np.asarray(self._offsets)

    def _evaluate(self, X):
        delta = X[:, None, None, :2] - self._vertices
        return np.linalg.norm(delta, axis=3).min(axis=1)

    def _pareto_set(self, n_points):
        rng = np.random.default_rng(42)
        regions = np.arange(n_points) % len(self._centers)
        coords = self._sample_polygons(regions, rng)
        return np.column_stack((coords, rng.uniform(-10, 10, n_points)))


class HYL3(_PolygonHYL):
    """Three nearest-landmark objectives with two equivalent triangular prisms."""

    name = "HYL3"
    _objectives_count = 3
    _centers = ((-6, 6), (6, -6))
    _offsets = ((0, 2), (np.sqrt(3), -1), (-np.sqrt(3), -1))

    def _sample_polygons(self, regions, rng):
        uv = rng.random((len(regions), 2))
        uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
        vertices = self._vertices[regions]
        return vertices[:, 0] + np.sum(uv[:, :, None] * (vertices[:, 1:] - vertices[:, :1]), axis=1)


class HYL4(_PolygonHYL):
    """Four nearest-landmark objectives with four equivalent square prisms."""

    name = "HYL4"
    _objectives_count = 4
    _centers = ((-7, 7), (7, 7), (7, -7), (-7, -7))
    _half_side = np.sqrt(2)
    _offsets = ((-_half_side, _half_side), (_half_side, _half_side),
                (_half_side, -_half_side), (-_half_side, -_half_side))

    def _sample_polygons(self, regions, rng):
        centers = np.asarray(self._centers)[regions]
        return centers + rng.uniform(-self._half_side, self._half_side, (len(regions), 2))


class HYL5(_HYL):
    """Two Manhattan-distance objectives with equivalent square decision sets."""

    name = "HYL5"
    _landmarks = np.array([[[-6., -2.], [-2., -6.]],
                           [[2., 6.], [6., 2.]]])

    def _evaluate(self, X):
        delta = X[:, None, None, :] - self._landmarks
        return np.sum(abs(delta), axis=3).min(axis=1)

    def _pareto_set(self, n_points):
        distance = np.linspace(0, 8, n_points)
        horizontal = np.random.default_rng(42).uniform(np.maximum(distance - 4, 0), np.minimum(distance, 4))
        start = self._landmarks[np.arange(n_points) % 2, 0]
        return start + np.column_stack((horizontal, horizontal - distance))


_BENCHMARKS = (HYL1, HYL2, HYL3, HYL4, HYL5)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
