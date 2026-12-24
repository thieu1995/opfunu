"""Shared decision-variable linkages and penalties for CEC 2009."""

import numpy as np

from ..benchmark import MultiObjectiveBenchmark, _integer


def _rastrigin(residual, scale=2):
    return scale * residual**2 + (1 - np.cos(2 * scale * np.pi * residual))


def _intervals(n_points, *intervals):
    count, remainder = divmod(n_points, len(intervals))
    return np.concatenate([
        np.linspace(start, stop, count + (i < remainder))
        for i, (start, stop) in enumerate(intervals)
    ])


def _with_origin(n_points, *intervals):
    return np.r_[0., _intervals(n_points - 1, *intervals)]


def _discrete_line(n_points):
    return np.linspace(0, 20, min(n_points, 21), dtype=int) / 20


def _surface(n_points, first_axis, second_axis):
    side = int(np.ceil(np.sqrt(n_points)))
    first, second = np.meshgrid(first_axis(side), second_axis(side))
    indices = np.linspace(0, side**2 - 1, n_points, dtype=int)
    return np.column_stack((first.ravel()[indices], second.ravel()[indices]))


def _spherical(X):
    angles = (np.pi / 2) * X[:, :2]
    radius = np.where(X[:, 0] == 1, 0, np.cos(angles[:, 0]))
    cosine = np.where(X[:, 1] == 1, 0, np.cos(angles[:, 1]))
    return np.column_stack((radius * cosine,
                            radius * np.sin(angles[:, 1]), np.sin(angles[:, 0])))


class _LinkedProblem(MultiObjectiveBenchmark):
    _objectives_count = 2
    _min_dim = 3
    _constraints_count = 0
    _tail_bounds = (-1, 1)

    def __init__(self, ndim):
        ndim = _integer("ndim", ndim, self._min_dim)
        self._head_size = self._objectives_count - 1
        self._indices = np.arange(self._head_size + 1, ndim + 1)
        self._groups = tuple(slice(group, None, self._objectives_count)
                             for group in (*range(1, self._objectives_count), 0))
        lower = np.full(ndim, self._tail_bounds[0], dtype=float)
        upper = np.full(ndim, self._tail_bounds[1], dtype=float)
        lower[:self._head_size], upper[:self._head_size] = 0, 1
        super().__init__(ndim, self._objectives_count, (lower, upper), n_ieq_constr=self._constraints_count)

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim >= cls._min_dim) and (n_obj is None or n_obj == cls._objectives_count)

    def _phase(self, X):
        return 2 * np.pi * X[:, :1] * (3 if self._head_size == 1 else 1) + self._indices * np.pi / self.ndim

    def _target(self, X):
        phase = np.sin(self._phase(X))
        return phase if self._head_size == 1 else 2 * X[:, 1:2] * phase

    def _power_target(self, X):
        return X[:, :1] ** (0.5 + 1.5 * (self._indices - 2) / (self.ndim - 2))

    def _alternating_target(self, phase, *, sine_for_odd):
        use_sine = (self._indices % 2 == 1) == sine_for_odd
        return np.where(use_sine, np.sin(phase), np.cos(phase))

    def _residual(self, X):
        return X[:, self._head_size:] - self._target(X)

    def _group_sum(self, values):
        return np.column_stack([np.sum(values[:, group], axis=1) for group in self._groups])

    def _group_penalty(self, values):
        return 2 * np.column_stack([np.mean(values[:, group], axis=1) for group in self._groups])

    def _product_penalty(self, residual):
        cosine = np.cos(20 * np.pi * residual / np.sqrt(self._indices))
        products = np.column_stack([np.prod(cosine[:, group], axis=1) for group in self._groups])
        sizes = np.array([self._indices[group].size for group in self._groups])
        return (8 * self._group_sum(residual**2) + 4 * (1 - products)) / sizes

    def _linked_decisions(self, head):
        head = head.reshape(-1, self._head_size)
        return np.column_stack((head, self._target(head)))
