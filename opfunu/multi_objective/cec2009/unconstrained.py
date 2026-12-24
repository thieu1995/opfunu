"""Unconstrained two- and three-objective problems from CEC 2009."""

import numpy as np

from ._base import _LinkedProblem, _discrete_line, _intervals, _rastrigin, _spherical, _surface, _with_origin


class _UF(_LinkedProblem):
    def __init__(self, ndim=30):
        super().__init__(ndim)

    def _pareto_set(self, n_points):
        return self._linked_decisions(np.linspace(0, 1, n_points))


class UF1(_UF):
    """CEC 2009 UF1 with sinusoidally linked decision variables."""

    name = "UF1"

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((x1, 1 - np.sqrt(x1))) + self._group_penalty(self._residual(X)**2)


class UF2(UF1):
    """CEC 2009 UF2 with alternating sine and cosine linkages."""

    name = "UF2"

    def _target(self, X):
        phase = self._phase(X)
        x1 = X[:, :1]
        amplitude = 0.3 * x1 * (x1 * np.cos(4 * phase) + 2)
        return amplitude * self._alternating_target(phase, sine_for_odd=False)


class UF3(_UF):
    """CEC 2009 UF3 with a power linkage and a cosine-product penalty."""

    name = "UF3"
    _tail_bounds = (0, 1)

    def _target(self, X):
        return self._power_target(X)

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((x1, 1 - np.sqrt(x1))) + self._product_penalty(self._residual(X))


class UF4(_UF):
    """CEC 2009 UF4 with a concave front and a bounded linkage penalty."""

    name = "UF4"
    _tail_bounds = (-2, 2)

    def _evaluate(self, X):
        x1 = X[:, 0]
        residual = np.abs(self._residual(X))
        weight = np.exp(-2 * residual)
        return np.column_stack((x1, 1 - x1**2)) + self._group_penalty(residual * weight / (1 + weight))


class UF5(_UF):
    """CEC 2009 UF5 with 21 isolated Pareto-optimal points."""

    name = "UF5"

    def _evaluate(self, X):
        x1 = X[:, 0]
        ripple = 0.15 * np.abs(np.sin(20 * np.pi * x1))
        return (np.column_stack((x1, 1 - x1)) + ripple[:, None]
                + self._group_penalty(_rastrigin(self._residual(X))))

    def _pareto_set(self, n_points):
        return self._linked_decisions(_discrete_line(n_points))


class UF6(_UF):
    """CEC 2009 UF6 with an isolated Pareto point and two front segments."""

    name = "UF6"

    def _evaluate(self, X):
        x1 = X[:, 0]
        ripple = 0.7 * np.maximum(np.sin(4 * np.pi * x1), 0)
        return np.column_stack((x1, 1 - x1)) + ripple[:, None] + self._product_penalty(self._residual(X))

    def _pareto_set(self, n_points):
        return self._linked_decisions(_with_origin(n_points, (0.25, 0.5), (0.75, 1)))


class UF7(_UF):
    """CEC 2009 UF7 with a fifth-root term and a linear Pareto front."""

    name = "UF7"

    def _evaluate(self, X):
        root = X[:, 0]**0.2
        return np.column_stack((root, 1 - root)) + self._group_penalty(self._residual(X)**2)

    def _pareto_set(self, n_points):
        return self._linked_decisions(np.linspace(0, 1, n_points)**5)


class UF8(_UF):
    """CEC 2009 UF8 with three objectives on a spherical Pareto front."""

    name = "UF8"
    _objectives_count = 3
    _min_dim = 5
    _tail_bounds = (-2, 2)

    def _evaluate(self, X):
        return _spherical(X) + self._group_penalty(self._residual(X)**2)

    def _pareto_set(self, n_points):
        head = _surface(n_points, lambda n: np.linspace(0, 1, n, endpoint=False), lambda n: np.linspace(0, 1, n))
        head[-1] = (1, 0) if n_points > 1 else (0, 0)
        return self._linked_decisions(head)


class UF9(UF8):
    """CEC 2009 UF9 with a three-objective front split across two regions."""

    name = "UF9"

    def _evaluate(self, X):
        x1, x2 = X[:, :2].T
        ridge = 1.1 * np.maximum(1 - 4 * (2 * x1 - 1)**2, 0)
        base = np.column_stack(((x1 + ridge / 2) * x2, (1 - x1 + ridge / 2) * x2, 1 - x2))
        return base + self._group_penalty(self._residual(X)**2)

    def _pareto_set(self, n_points):
        head = _surface(n_points, lambda n: _intervals(n, (0, 0.25), (0.75, 1)),
                        lambda n: np.linspace(1 / n, 1, n))
        head[0] = (0, 0)
        return self._linked_decisions(head)


class UF10(UF8):
    """CEC 2009 UF10 with a spherical front and multimodal distances."""

    name = "UF10"

    def _evaluate(self, X):
        return _spherical(X) + self._group_penalty(_rastrigin(self._residual(X), scale=4))
