"""The three five-objective problems from the CEC 2009 competition."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from ..benchmark import MultiObjectiveBenchmark, _integer
from ..dtlz import _pareto_positions, _spherical_objectives


@lru_cache(maxsize=4)
def _rotation_data(name, ndim):
    with np.load(Path(__file__).with_name("rotation.npz"), allow_pickle=False) as data:
        return data[f"{name}_{ndim}"], data[f"bound_{ndim}"], data[f"lamda_{ndim}"]


class _RotatedDTLZ(MultiObjectiveBenchmark):
    _dimensions = (10, 30)
    _shape_size = 4

    def __init__(self, ndim=30):
        ndim = _integer("ndim", ndim, 1)
        if ndim not in self._dimensions:
            raise ValueError(f"ndim must be one of {self._dimensions}")
        self._rotation, bounds, self._compression = _rotation_data(self._matrix_name, ndim)
        super().__init__(ndim, 5, bounds)

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim in cls._dimensions) and (n_obj is None or n_obj == 5)

    def _evaluate(self, X):
        rotated = X @ self._rotation.T
        low = np.maximum(-rotated, 0)
        high = np.maximum(rotated - 1, 0)
        corrected = np.clip(rotated, 0, 1) + self._compression * (low - high)
        violation = (low + high)**2
        head, tail = corrected[:, :self._shape_size], corrected[:, self._shape_size:]
        tail_violation = np.sum(violation[:, self._shape_size:], axis=1, keepdims=True)
        head_violation = np.cumsum(violation[:, :self._shape_size], axis=1)
        ordered_violation = head_violation[:, [3, 3, 2, 1, 0]]
        penalty = 2 / (1 + np.exp(-np.sqrt(tail_violation + ordered_violation)))
        distance = self._distance(tail)
        return penalty * (1 + (1 + distance[:, None]) * _spherical_objectives(head))

    def _pareto_set(self, n_points):
        rotated = np.full((n_points, self.ndim), 0.5)
        rotated[:, :self._shape_size] = _pareto_positions(n_points, self.n_obj)
        corners = np.full((2**self._shape_size, self.ndim), 0.5)
        corners[:, :self._shape_size] = list(product((0., 1.), repeat=self._shape_size))
        decisions = np.linalg.solve(self._rotation, np.vstack((corners, rotated)).T).T
        vertices, targets = np.split(decisions, [len(corners)])
        lower, upper = self._bounds.T
        anchor = np.mean(vertices[np.all((vertices >= lower) & (vertices <= upper), axis=1)], axis=0)
        delta = targets - anchor
        room = np.where(delta > 0, upper - anchor, anchor - lower)
        fraction = np.divide(room, np.abs(delta), out=np.ones_like(delta), where=delta != 0)
        inside = anchor + np.minimum(1, fraction.min(axis=1, keepdims=True)) * delta
        return np.clip(inside, lower, upper)


class R2_DTLZ2_M5(_RotatedDTLZ):
    """CEC 2009 R2_DTLZ2_M5, a rotated five-objective DTLZ2 variant."""

    name = "R2_DTLZ2_M5"
    _matrix_name = "R2_DTLZ2"

    def _distance(self, tail):
        return np.sum((tail - 0.5)**2, axis=1)


class R3_DTLZ3_M5(_RotatedDTLZ):
    """CEC 2009 R3_DTLZ3_M5, a rotated five-objective DTLZ3 variant."""

    name = "R3_DTLZ3_M5"
    _matrix_name = "R2_DTLZ3"

    def _distance(self, tail):
        offset = tail - 0.5
        return 100 * np.sum(offset**2 + (1 - np.cos(20 * np.pi * offset)), axis=1)


class WFG1_M5(MultiObjectiveBenchmark):
    """CEC 2009 WFG1_M5, with eight position variables and five objectives."""

    name = "WFG1_M5"
    _position_count = 8

    def __init__(self, ndim=30):
        ndim = _integer("ndim", ndim, self._position_count + 1)
        self._scales = 2 * np.arange(1, ndim + 1)
        super().__init__(ndim, 5, (0, self._scales))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim > cls._position_count) and (n_obj is None or n_obj == 5)

    def _evaluate(self, X):
        normalized = X / self._scales
        k = self._position_count
        position, distance = normalized[:, :k], normalized[:, k:]
        delta = np.abs(X[:, k:] - 0.35 * self._scales[k:]) / self._scales[k:]
        linear = delta / np.where(distance <= 0.35, 0.35, 0.65)
        flat = 0.8 * np.minimum(linear / 0.75, 1) + (0.2 / 0.15) * np.maximum(linear - 0.85, 0)
        pairs = (position**0.02).reshape(len(X), -1, 2)
        weights = self._scales[:k].reshape(-1, 2)
        positions = np.sum(pairs * weights, axis=2) / weights.sum(axis=1)
        distance = np.average(flat**0.02, axis=1, weights=self._scales[k:])
        angles = (np.pi / 2) * positions
        products = np.cumprod(1 - np.cos(angles), axis=1)
        convex = products[:, ::-1] * np.column_stack((np.ones(len(X)), 1 - np.sin(angles[:, :0:-1])))
        first = positions[:, 0]
        mixed = 1 - first + np.sin(10 * np.pi * first) / (10 * np.pi)
        return distance[:, None] + np.column_stack((convex, mixed)) * self._scales[:5]

    def _pareto_set(self, n_points):
        rng = np.random.RandomState(0)
        decisions = np.full((n_points, self.ndim), 0.35)
        decisions[:, :self._position_count] = rng.uniform(size=(n_points, self._position_count))**50
        return decisions * self._scales
