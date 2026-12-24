"""CEC 2024 MaOP1–MaOP6 with inverted, spherical, and mixed objective shapes."""

import numpy as np

from ..dtlz import _linear_shape, _spherical_objectives
from ._base import _LinkedMaOP, _MaOP


class MaOP1(_MaOP):
    """Inverted linear objectives with increasing scales and multimodal distance."""

    name = "MaOP1"

    def _evaluate(self, X):
        positions, offset = X[:, :self.n_obj - 1], X[:, self.n_obj - 1:] - 0.5
        distance = np.sum(offset**2 + (1 - np.cos(20 * np.pi * offset)), axis=1, keepdims=True) / self.ndim
        scales = 0.1 + 10 * np.arange(1, self.n_obj + 1)
        return scales * (1 + distance) * (1 - _linear_shape(positions))


class MaOP2(_LinkedMaOP):
    """Linked spherical shapes with alternating second and fourth powers."""

    name = "MaOP2"

    def _evaluate(self, X):
        positions, residual = self._position_and_residual(X)
        distance = 200 * np.sum(residual**2, axis=1, keepdims=True)
        powers = np.tile([4, 2], (self.n_obj + 1) // 2)[:self.n_obj]
        return (1 + distance) * _spherical_objectives(positions)**powers


class MaOP3(_LinkedMaOP):
    """Spherical objectives with weighted fractional-power distances."""

    name = "MaOP3"

    def _evaluate(self, X):
        positions, residual = self._position_and_residual(X)
        distance = np.sum(self._indices * np.abs(residual)**0.1, axis=1, keepdims=True)
        return (1 + distance) * _spherical_objectives(positions)


class MaOP4(_LinkedMaOP):
    """Spherical objectives with distance penalties modulated by the first position."""

    name = "MaOP4"

    def _evaluate(self, X):
        positions, residual = self._position_and_residual(X)
        weights = 20 * np.sin(np.pi * positions[:, :1])
        distance = weights * np.sum(0.9 * residual**2 + np.abs(residual)**0.6, axis=1, keepdims=True)
        return (1 + distance) * _spherical_objectives(positions)


class _MixedMaOP(_MaOP):
    def _evaluate(self, X):
        x1 = X[:, 0]
        base = self._shape(X[:, :2])
        squared = (X[:, 2:] - X[:, :1] * X[:, 1:2])**2
        common = np.sum(squared, axis=1) + self._ripple(x1)
        first = (1 + 10 * common[:, None]) * base * self._first_scales

        blend = np.arange(4, self.n_obj + 1) / self.n_obj
        extra_shape = (base[:, :1] * blend + base[:, 1:2] * (1 - blend)
                       + base[:, 2:3] * np.sin(np.pi / 2 * blend))
        extra_distance = np.expm1(squared[:, 1:self.n_obj - 2])
        return np.column_stack((first, (1 + 10 * extra_distance) * extra_shape))


class MaOP5(_MixedMaOP):
    """Three spherical objectives with scaled and dependent objective components."""

    name = "MaOP5"
    _first_scales = (1, 4, 1)

    def _shape(self, positions):
        return _spherical_objectives(positions)

    def _ripple(self, x1):
        return np.maximum(0, -1.4 * np.cos(2 * np.pi * x1))


class MaOP6(_MixedMaOP):
    """Three linear objectives with scaled and dependent objective components."""

    name = "MaOP6"
    _first_scales = (1, 2, 6)

    def _shape(self, positions):
        return _linear_shape(positions)

    def _ripple(self, x1):
        return np.maximum(0, 1.4 * np.sin(4 * np.pi * x1))
