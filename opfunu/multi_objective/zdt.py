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
        super().__init__(ndim=_integer("ndim", ndim, 2), n_obj=2, bounds=(0, 1))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim >= 2) and (n_obj is None or n_obj == 2)

    def _evaluate(self, X):
        first = X[:, 0]
        scale = 1 + 9 * np.mean(X[:, 1:], axis=1)
        return np.column_stack((first, self._second_objective(first, scale)))

    def _second_objective(self, first, scale):
        return scale * (1 - np.sqrt(first / scale))

    def _pareto_decisions(self, first):
        decisions = np.zeros((len(first), self.ndim))
        decisions[:, 0] = first
        return decisions

    def _pareto_set(self, n_points):
        return self._pareto_decisions(np.linspace(0, 1, n_points))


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
