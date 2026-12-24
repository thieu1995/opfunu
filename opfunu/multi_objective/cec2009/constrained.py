"""Constrained two- and three-objective problems from CEC 2009."""

import numpy as np

from ._base import _LinkedProblem, _discrete_line, _intervals, _rastrigin, _spherical, _surface, _with_origin


def _smooth_constraint(value):
    weight = np.exp(-4 * np.abs(value))
    return value * weight / (1 + weight)


def _polar_positions(n_points):
    heights = np.linspace(0, 1, n_points, endpoint=False)
    return (2 / np.pi) * np.arcsin(heights)


class _CF(_LinkedProblem):
    _constraints_count = 1

    def __init__(self, ndim=10):
        super().__init__(ndim)


class _ObjectiveConstraint(_CF):
    def _evaluate_with_constraints(self, X):
        objectives = self._evaluate(X)
        return objectives, -self._competition_constraint(objectives)[:, None], None


class CF1(_ObjectiveConstraint):
    """CEC 2009 CF1 with a discrete constrained Pareto front."""

    name = "CF1"
    _tail_bounds = (0, 1)

    def _target(self, X):
        return self._power_target(X)

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((x1, 1 - x1)) + self._group_penalty(self._residual(X)**2)

    def _competition_constraint(self, F):
        first, second = F.T
        return first + second - np.abs(np.sin(10 * np.pi * (first - second + 1))) - 1

    def _pareto_set(self, n_points):
        return self._linked_decisions(_discrete_line(n_points))


class CF2(_ObjectiveConstraint):
    """CEC 2009 CF2 with an isolated point and two convex front segments."""

    name = "CF2"

    def _target(self, X):
        return self._alternating_target(self._phase(X), sine_for_odd=True)

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((x1, 1 - np.sqrt(x1))) + self._group_penalty(self._residual(X)**2)

    def _competition_constraint(self, F):
        root, second = np.sqrt(F[:, 0]), F[:, 1]
        return _smooth_constraint(root + second - np.sin(2 * np.pi * (root - second + 1)) - 1)

    def _pareto_set(self, n_points):
        return self._linked_decisions(_with_origin(n_points, (1 / 16, 1 / 4), (9 / 16, 1)))


class CF3(_ObjectiveConstraint):
    """CEC 2009 CF3 with a cosine-product penalty and a disconnected front."""

    name = "CF3"
    _tail_bounds = (-2, 2)

    def _evaluate(self, X):
        x1 = X[:, 0]
        return np.column_stack((x1, 1 - x1**2)) + self._product_penalty(self._residual(X))

    def _competition_constraint(self, F):
        first_squared, second = F[:, 0]**2, F[:, 1]
        return first_squared + second - np.sin(2 * np.pi * (first_squared - second + 1)) - 1

    def _pareto_set(self, n_points):
        return self._linked_decisions(_with_origin(n_points, (0.5, np.sqrt(0.5)), (np.sqrt(0.75), 1)))


class _DecisionConstraint(_CF):
    _tail_bounds = (-2, 2)

    def _evaluate(self, X):
        return self._objectives_from_residual(X[:, 0], self._residual(X))

    def _evaluate_with_constraints(self, X):
        x1, residual = X[:, 0], self._residual(X)
        return self._objectives_from_residual(x1, residual), self._inequalities(x1, residual), None

    def _pareto_set(self, n_points):
        return self._linked_decisions(np.linspace(0, 1, n_points))


class CF4(_DecisionConstraint):
    """CEC 2009 CF4 with a piecewise front and a smoothed constraint."""

    name = "CF4"

    def _penalties(self, residual):
        return residual**2

    def _objectives_from_residual(self, x1, residual):
        penalties = self._penalties(residual)
        y2 = residual[:, 0]
        penalties[:, 0] = np.where(y2 < 1.5 - 0.75 * np.sqrt(2), np.abs(y2), 0.125 + (y2 - 1)**2)
        return np.column_stack((x1, 1 - x1)) + self._group_sum(penalties)

    def _inequalities(self, x1, residual):
        return -_smooth_constraint(residual[:, :1] - (0.5 * x1 - 0.25)[:, None])

    def _pareto_set(self, n_points):
        decisions = super()._pareto_set(n_points)
        x1 = decisions[:, 0]
        decisions[:, 1] += np.where(x1 > 0.75, 1, np.maximum(0.5 * x1 - 0.25, 0))
        return decisions


class CF5(CF4):
    """CEC 2009 CF5 with multimodal distances and the same front as CF4."""

    name = "CF5"

    def _target(self, X):
        return 0.8 * X[:, :1] * self._alternating_target(self._phase(X), sine_for_odd=False)

    def _penalties(self, residual):
        return _rastrigin(residual)

    def _inequalities(self, x1, residual):
        return (0.5 * x1 - 0.25)[:, None] - residual[:, :1]


class CF6(_DecisionConstraint):
    """CEC 2009 CF6 with two inequalities on linked decision variables."""

    name = "CF6"
    _constraints_count = 2
    _min_dim = 4

    def _target(self, X):
        return 0.8 * X[:, :1] * self._alternating_target(self._phase(X), sine_for_odd=False)

    def _penalties(self, residual):
        return residual**2

    def _objectives_from_residual(self, x1, residual):
        return np.column_stack((x1, (1 - x1)**2)) + self._group_sum(self._penalties(residual))

    @staticmethod
    def _thresholds(x1):
        gap = 1 - x1
        values = np.column_stack(((x1 - 0.5) * gap, 0.25 * np.sqrt(gap) - 0.5 * gap))
        return np.copysign(np.sqrt(np.abs(values)), values)

    def _inequalities(self, x1, residual):
        return self._thresholds(x1) - residual[:, [0, 2]]

    def _pareto_set(self, n_points):
        decisions = super()._pareto_set(n_points)
        decisions[:, [1, 3]] += np.maximum(self._thresholds(decisions[:, 0]), 0)
        return decisions


class CF7(CF6):
    """CEC 2009 CF7 with two inequalities and multimodal distances."""

    name = "CF7"

    def _target(self, X):
        return self._alternating_target(self._phase(X), sine_for_odd=False)

    def _penalties(self, residual):
        penalties = _rastrigin(residual)
        penalties[:, [0, 2]] = residual[:, [0, 2]]**2
        return penalties


class _SphericalConstraint(_ObjectiveConstraint):
    _objectives_count = 3
    _min_dim = 5
    _tail_bounds = (-2, 2)
    _amplitude = 1

    def _evaluate(self, X):
        return _spherical(X) + self._group_penalty(self._residual(X)**2)

    def _wave(self, phase):
        return np.sin(phase)

    def _competition_constraint(self, F):
        a, b = F[:, :2].T**2
        denom = (1 - F[:, 2]) * (1 + F[:, 2])
        regular = denom != 0
        total = np.divide(a + b, denom, out=np.zeros_like(denom), where=regular)
        difference = np.divide(a - b, denom, out=np.zeros_like(denom), where=regular)
        constraint = total - self._amplitude * self._wave(2 * np.pi * (difference + 1)) - 1
        pole = np.where(a + b == 0, 0., -np.inf)
        return np.where(regular, constraint, pole)


class CF8(_SphericalConstraint):
    """CEC 2009 CF8 with five curves on the spherical Pareto front."""

    name = "CF8"
    _tail_bounds = (-4, 4)
    _amplitude = 4

    def _wave(self, phase):
        return np.abs(np.sin(phase))

    def _pareto_set(self, n_points):
        count, remainder = divmod(n_points - 1, 5)
        first = np.concatenate([
            _polar_positions(count + (i < remainder)) for i in range(5)
        ])
        second = np.repeat(2 / np.pi * np.arccos(np.sqrt(np.arange(5) / 4)),
                           count + (np.arange(5) < remainder))
        return self._linked_decisions(np.column_stack((np.r_[first, 1.], np.r_[second, 0.])))


class CF9(_SphericalConstraint):
    """CEC 2009 CF9 with two spherical bands and a separate Pareto curve."""

    name = "CF9"
    _amplitude = 3

    def _pareto_set(self, n_points):
        curve_count = (n_points + 2) // 3
        curve = np.column_stack((_polar_positions(curve_count), np.ones(curve_count)))
        if n_points == curve_count:
            return self._linked_decisions(curve)
        bands = _surface(n_points - curve_count, _polar_positions,
                         lambda n: _intervals(n, (0.25, 0.5), (0.75, 1)))
        bands[:, 1] = 2 / np.pi * np.arccos(np.sqrt(bands[:, 1]))
        curve[-1] = (1, 0)
        return self._linked_decisions(np.concatenate((curve, bands)))


class CF10(CF9):
    """CEC 2009 CF10 with multimodal distances and spherical constraints."""

    name = "CF10"
    _amplitude = 1

    def _evaluate(self, X):
        return _spherical(X) + self._group_penalty(_rastrigin(self._residual(X), scale=4))
