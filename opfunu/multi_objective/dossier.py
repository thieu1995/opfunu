"""The five diagnostics studied by Shahbandegan, Hernandez, and Dolson (2026).

The impact of objective interactions on the performance of massive objective
optimization algorithms. https://arxiv.org/abs/2607.13377v1
The original DOSSIER suite was introduced by Hernandez, Lalejini, and Ofria.
https://arxiv.org/abs/2204.13839
"""

import numpy as np

from .benchmark import MultiObjectiveBenchmark, _integer


class _Diagnostic(MultiObjectiveBenchmark):
    """Continuous diagnostic with one objective per variable and bounds [0, 100]."""

    def __init__(self, ndim=None, n_obj=None):
        if ndim is None:
            ndim = 100 if n_obj is None else n_obj
        ndim = _integer("ndim", ndim, 2)
        n_obj = ndim if n_obj is None else _integer("n_obj", n_obj, 2)
        if ndim != n_obj:
            raise ValueError("ndim must equal n_obj for a DOSSIER diagnostic")
        super().__init__(ndim, n_obj, (0, 100))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        return (ndim is None or ndim >= 2) and (ndim is None or n_obj is None or ndim == n_obj)

    def _axis_optima(self, n_points):
        count = min(n_points, self.ndim)
        columns = np.linspace(0, self.ndim - 1, count, dtype=int)
        decisions = np.zeros((count, self.ndim))
        decisions[np.arange(count), columns] = 100.
        return decisions


class ExploitationRate(_Diagnostic):
    """Independent objectives with one jointly optimal decision."""

    name = "Exploitation Rate"

    def _evaluate(self, X):
        return -X

    def _pareto_set(self, n_points):
        return np.full((1, self.ndim), 100.)


class MultiPathExploration(ExploitationRate):
    """The first maximum activates the following non-increasing run."""

    name = "Multi-path Exploration"

    def _evaluate(self, X):
        start = np.argmax(X, axis=1, keepdims=True)
        columns = np.arange(self.ndim)
        increases = np.column_stack((np.zeros(len(X), dtype=bool), X[:, 1:] > X[:, :-1]))
        ended = np.maximum.accumulate((columns > start) & increases, axis=1)
        return np.where((columns >= start) & ~ended, -X, 0.)


class ContradictoryObjectives(_Diagnostic):
    """Only the first largest decision variable contributes an objective score."""

    name = "Contradictory Objectives"

    def _evaluate(self, X):
        rows = np.arange(len(X))
        largest = np.argmax(X, axis=1)
        values = np.zeros_like(X)
        values[rows, largest] = -X[rows, largest]
        return values

    def _pareto_set(self, n_points):
        return self._axis_optima(n_points)


class DiversityDiagnostic(ContradictoryObjectives):
    """The largest variable contributes directly and others use a half-gap score."""

    name = "Diversity Diagnostic"

    def _evaluate(self, X):
        rows = np.arange(len(X))
        largest = np.argmax(X, axis=1)
        maximum = X[rows, largest]
        values = 0.5 * (X - maximum[:, None])
        values[rows, largest] = -maximum
        return values


class AntagonisticContradictoryObjectives(_Diagnostic):
    """Every variable improves its own score and degrades every other score."""

    name = "Antagonistic Contradictory Objectives"

    def _evaluate(self, X):
        return X.sum(axis=1, keepdims=True) - 2 * X

    def _pareto_set(self, n_points):
        X = np.zeros((n_points, self.ndim))
        count = n_points - 1
        if count:
            axes = min(count, self.ndim)
            columns = np.linspace(0, self.ndim - 1, axes, dtype=int)
            rows = np.arange(count)
            axis = rows % axes
            samples_per_axis = np.bincount(axis)
            X[1 + rows, columns[axis]] = 100 * (1 + rows // axes) / samples_per_axis[axis]
        return X


_BENCHMARKS = (
    ExploitationRate, MultiPathExploration, ContradictoryObjectives, DiversityDiagnostic,
    AntagonisticContradictoryObjectives,
)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
