"""CEC 2024 MaOP7–MaOP10 with paired objective shapes."""

import numpy as np

from ._base import _LinkedMaOP


class _PairedMaOP(_LinkedMaOP):
    def _evaluate(self, X):
        positions, residual = self._position_and_residual(X)
        distance = 100 * np.sum(residual**2, axis=1, keepdims=True)
        x1 = positions[:, :1]
        pair_count = (self.n_obj - 1) // 2
        paired = positions[:, 1:1 + pair_count]
        tau = np.sqrt(0.5)
        ripple = tau * self._wave(paired)**self._power(x1, paired)
        first = (1 - (2 * x1 - 1)**3)
        values = np.empty((len(X), self.n_obj))
        values[:, :1] = first
        values[:, 1:2 * pair_count + 1:2] = x1 + 2 * tau * paired + ripple
        values[:, 2:2 * pair_count + 1:2] = x1 + 2 * tau * (1 - paired) + ripple
        if self.n_obj % 2 == 0:
            values[:, -1:] = 1 - first
        return (1 + distance) * values

    def _wave(self, paired):
        return np.abs(2 * paired - 1)

    def _power(self, x1, paired):
        return 0.5 + x1


class MaOP7(_PairedMaOP):
    """Objective pairs with first-position-dependent curvature."""

    name = "MaOP7"


class MaOP8(_PairedMaOP):
    """Objective pairs with sinusoidally varying curvature."""

    name = "MaOP8"

    def _power(self, x1, paired):
        return 1 - 0.5 * np.sin(4 * np.pi * x1)


class MaOP9(_PairedMaOP):
    """Objective pairs with two wave periods per position variable."""

    name = "MaOP9"

    def _wave(self, paired):
        return np.abs(2 * np.remainder(2 * paired, 1) - 1)


class MaOP10(MaOP9):
    """Objective pairs with different curvature on either side of the midpoint."""

    name = "MaOP10"

    def _power(self, x1, paired):
        return np.where(paired < 0.5, 0.5 + x1, 1.5 - x1)
