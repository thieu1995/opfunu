"""Evaluation and metadata for multi-objective benchmarks."""

from abc import ABC, abstractmethod
from typing import NamedTuple, Optional

import numpy as np


class EvaluationResult(NamedTuple):
    """Objective values, inequality residuals, and equality residuals."""

    F: np.ndarray
    G: np.ndarray
    H: np.ndarray


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _checked_output(values, rows, columns, name):
    if values is None and columns == 0:
        return np.empty((rows, 0))
    values = np.asarray(values, dtype=float)
    if values.shape != (rows, columns):
        raise ValueError(f"{name} must have shape ({rows}, {columns}), got {values.shape}")
    return values


class MultiObjectiveBenchmark(ABC):
    """A continuous search problem whose objectives are all minimized.

    Each item of the constructor's `bounds=(lower, upper)` may be a scalar
    or a vector of length `ndim`. The `bounds` property returns an array
    with one row per variable and two columns for its lower and upper
    bounds. Evaluation checks candidate shape and finiteness. The caller
    handles search bounds and constraint violations.

    Subclasses implement vectorized `_evaluate(X)`. They may also implement
    `_evaluate_constraints(X)` or override `_evaluate_with_constraints(X)`
    when objectives and constraints share expensive calculations.
    """

    name = "Multi-objective benchmark"

    def __init__(self, ndim, n_obj, bounds, *, n_ieq_constr=0, n_eq_constr=0):
        self._ndim = _integer("ndim", ndim, 1)
        self.n_obj = _integer("n_obj", n_obj, 2)
        self.n_ieq_constr = _integer("n_ieq_constr", n_ieq_constr, 0)
        self.n_eq_constr = _integer("n_eq_constr", n_eq_constr, 0)
        self.n_fe = 0

        lower, upper = (np.asarray(bound, dtype=float) for bound in bounds)
        valid_shapes = ((), (self.ndim,))
        if lower.shape not in valid_shapes or upper.shape not in valid_shapes:
            raise ValueError(f"lower and upper bounds must be scalars or vectors of length {self.ndim}")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()) or np.any(lower >= upper):
            raise ValueError("bounds must be finite and each lower bound must be less than its upper bound")
        self._bounds = np.column_stack((np.broadcast_to(lower, self.ndim), np.broadcast_to(upper, self.ndim)))

    @property
    def ndim(self):
        """Number of decision variables."""
        return self._ndim

    @property
    def bounds(self):
        """A copy of the bounds with shape `(ndim, 2)`."""
        return self._bounds.copy()

    @property
    def lb(self):
        """A copy of the lower bounds."""
        return self._bounds[:, 0].copy()

    @property
    def ub(self):
        """A copy of the upper bounds."""
        return self._bounds[:, 1].copy()

    def create_solution(self):
        """Sample within the bounds. Additional constraints may be violated."""
        return np.random.uniform(*self._bounds.T)

    def evaluate(self, x) -> np.ndarray:
        """Evaluate one candidate of shape `(ndim,)` and return `(n_obj,)`."""
        return self.evaluate_batch(self._single_candidate(x))[0]

    def evaluate_batch(self, X) -> np.ndarray:
        """Evaluate rows of `X` of shape `(N, ndim)` and return `(N, n_obj)`."""
        candidates = self._candidate_batch(X)
        values = self._objectives(candidates)
        self.n_fe += len(candidates)
        return values

    def evaluate_with_constraints(self, x) -> EvaluationResult:
        """Evaluate one candidate and return the objective and constraint vectors."""
        result = self.evaluate_batch_with_constraints(self._single_candidate(x))
        return EvaluationResult(result.F[0], result.G[0], result.H[0])

    def evaluate_batch_with_constraints(self, X) -> EvaluationResult:
        """Return objectives and raw constraints with one row per candidate."""
        candidates = self._candidate_batch(X)
        rows = len(candidates)
        if rows == 0:
            return EvaluationResult(np.empty((0, self.n_obj)), np.empty((0, self.n_ieq_constr)),
                                    np.empty((0, self.n_eq_constr)))
        objectives, inequalities, equalities = self._evaluate_with_constraints(candidates)
        result = EvaluationResult(
            _checked_output(objectives, rows, self.n_obj, "F"),
            _checked_output(inequalities, rows, self.n_ieq_constr, "G"),
            _checked_output(equalities, rows, self.n_eq_constr, "H"),
        )
        self.n_fe += rows
        return result

    def _single_candidate(self, x):
        candidate = np.asarray(x, dtype=float)
        if candidate.shape != (self.ndim,):
            raise ValueError(f"x must have shape ({self.ndim},)")
        return candidate[None, :]

    def _candidate_batch(self, X):
        candidates = np.asarray(X, dtype=float)
        if candidates.ndim != 2 or candidates.shape[1] != self.ndim:
            raise ValueError(f"X must have shape (N, {self.ndim})")
        if not np.isfinite(candidates).all():
            raise ValueError("candidates must be finite")
        return candidates

    def _objectives(self, X):
        if len(X) == 0:
            return np.empty((0, self.n_obj))
        return _checked_output(self._evaluate(X), len(X), self.n_obj, "F")

    @abstractmethod
    def _evaluate(self, X):
        """Return the objective matrix for a batch of candidates."""
        raise NotImplementedError

    def _evaluate_constraints(self, X):
        """Return `(G, H)` with one row per candidate and `None` for an empty group."""
        if self.n_ieq_constr or self.n_eq_constr:
            raise NotImplementedError("implement constraint evaluation for this benchmark")
        return None, None

    def _evaluate_with_constraints(self, X):
        """Return `(F, G, H)` for a batch, optionally sharing intermediate results."""
        inequalities, equalities = self._evaluate_constraints(X)
        return self._evaluate(X), inequalities, equalities

    def pareto_set(self, n_points=100) -> Optional[np.ndarray]:
        """Sample known Pareto-optimal decisions, or return `None` when unavailable."""
        n_points = _integer("n_points", n_points, 1)
        points = self._pareto_set(n_points)
        return None if points is None else self._candidate_batch(points)

    def pareto_front(self, n_points=100) -> Optional[np.ndarray]:
        """Sample known Pareto-optimal objective values without increasing `n_fe`."""
        n_points = _integer("n_points", n_points, 1)
        values = self._pareto_front(n_points)
        if values is None:
            return None
        front = np.asarray(values, dtype=float)
        if front.ndim != 2 or front.shape[1] != self.n_obj:
            raise ValueError(f"Pareto front must have shape (N, {self.n_obj})")
        return front

    def plot_pareto_front(self, n_points=200, **kwargs):
        """Return a Pareto-front figure. See :func:`~opfunu.multi_objective.plot_pareto_front`."""
        from .visualize import plot_pareto_front

        return plot_pareto_front(self, n_points, **kwargs)

    def plot_pareto_set(self, n_points=200, **kwargs):
        """Return a decision-space figure. See :func:`~opfunu.multi_objective.plot_pareto_set`."""
        from .visualize import plot_pareto_set

        return plot_pareto_set(self, n_points, **kwargs)

    def _pareto_front(self, n_points):
        """Return a known front, using the Pareto set when available."""
        points = self.pareto_set(n_points)
        return None if points is None else self._objectives(points)

    def _pareto_set(self, n_points):
        """Return known optimal decisions from an analytic or tabulated Pareto set."""
        return None
