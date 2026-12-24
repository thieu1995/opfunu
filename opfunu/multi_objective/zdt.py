"""Two-objective continuous benchmarks from the ZDT family."""

import numpy as np

from .benchmark import MultiObjectiveBenchmark, _integer


_ZDT3_INTERVALS = (
    (0.0, 0.08300153492691163),
    (0.1822287280293998, 0.2577623633878302),
    (0.4093136748086568, 0.4538821040888302),
    (0.6183967944392659, 0.6525117038046626),
    (0.8233317983266327, 0.8518328654364141),
)


class ZDT1(MultiObjectiveBenchmark):
    """Two-objective ZDT benchmark with a convex Pareto front."""

    name = "ZDT1"

    def __init__(self, ndim=30):
        ndim = _integer("ndim", ndim, 2)
        super().__init__(ndim=ndim, n_obj=2, bounds=self._decision_bounds(ndim))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim >= 2) and (n_obj is None or n_obj == 2)

    def _decision_bounds(self, ndim):
        return 0, 1

    def _evaluate(self, X):
        first = self._first_objective(X[:, 0])
        scale = self._distance(X[:, 1:])
        return np.column_stack((first, self._second_objective(first, scale)))

    def _first_objective(self, first_variable):
        return first_variable

    def _distance(self, tail):
        return 1 + 9 * np.mean(tail, axis=1)

    def _second_objective(self, first, scale):
        return scale * (1 - np.sqrt(first / scale))

    def _pareto_decisions(self, first):
        decisions = np.zeros((len(first), self.ndim))
        decisions[:, 0] = first
        return decisions

    def _pareto_set(self, n_points):
        return self._pareto_decisions(np.linspace(0, 1, n_points))


class ZDT2(ZDT1):
    """Two-objective ZDT benchmark with a concave Pareto front."""

    name = "ZDT2"

    def _second_objective(self, first, scale):
        return scale * (1 - (first / scale)**2)


class ZDT3(ZDT1):
    """Two-objective ZDT benchmark whose Pareto front has five disconnected segments."""

    name = "ZDT3"

    def _second_objective(self, first, scale):
        return super()._second_objective(first, scale) - first * np.sin(10 * np.pi * first)

    def _pareto_set(self, n_points):
        intervals = np.array(_ZDT3_INTERVALS)
        if n_points < len(intervals):
            indices = np.linspace(0, len(intervals) - 1, n_points, dtype=int)
            return self._pareto_decisions(intervals[indices].mean(axis=1))

        per_segment, extra = divmod(n_points, len(intervals))
        # A later segment's left boundary ties the preceding minimum in f2 and is dominated.
        intervals[1:, 0] += 1e-12
        first = np.concatenate([
            np.linspace(lower, upper, per_segment + (index < extra))
            for index, (lower, upper) in enumerate(intervals)
        ])
        return self._pareto_decisions(first)


class ZDT4(ZDT1):
    """Two-objective ZDT benchmark with many local Pareto fronts."""

    name = "ZDT4"

    def __init__(self, ndim=10):
        super().__init__(ndim)

    def _decision_bounds(self, ndim):
        lower = np.full(ndim, -5.)
        upper = np.full(ndim, 5.)
        lower[0], upper[0] = 0, 1
        return lower, upper

    def _distance(self, tail):
        return 1 + np.sum(tail**2 + 10 * (1 - np.cos(4 * np.pi * tail)), axis=1)


class ZDT6(ZDT2):
    """Two-objective ZDT benchmark with a nonuniform density of optimal objectives."""

    name = "ZDT6"

    def __init__(self, ndim=10):
        super().__init__(ndim)

    def _first_objective(self, first_variable):
        return 1 - np.exp(-4 * first_variable) * np.sin(6 * np.pi * first_variable)**6

    def _distance(self, tail):
        return 1 + 9 * np.mean(tail, axis=1)**0.25

    def _pareto_set(self, n_points):
        minimum_location = np.arctan(9 * np.pi) / (6 * np.pi)
        return self._pareto_decisions(np.linspace(minimum_location, 0, n_points))
