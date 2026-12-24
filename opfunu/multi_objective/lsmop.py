"""LSMOP benchmarks from Cheng, Jin, Olhofer, and Sendhoff (2017).

Test Problems for Large-Scale Multiobjective and Many-Objective Optimization,
IEEE Transactions on Cybernetics, doi:10.1109/TCYB.2016.2600577.
"""

import numpy as np

from .benchmark import MultiObjectiveBenchmark, _integer
from .dtlz import _linear_shape, _pareto_positions, _spherical_objectives


def _group_widths(n_obj, n_distance, nk, variant):
    weights = np.empty(n_obj)
    value = 0.1
    for i in range(n_obj):
        value = 3.8 * value * (1 - value)
        weights[i] = value
    shares = (weights / weights.sum()) * n_distance
    if variant == "original":
        rounded = np.floor(shares + 0.5).astype(int)
        return (rounded + nk - 1) // nk
    return np.floor(shares / nk).astype(int)


def _sphere(x):
    return np.sum(x**2, axis=-1)


def _schwefel(x):
    return np.max(np.abs(x), axis=-1)


def _rosenbrock(x):
    left, right = x[..., :-1], x[..., 1:]
    return np.sum(100 * (left**2 - right)**2 + (left - 1)**2, axis=-1)


def _rastrigin(x):
    return np.sum(x**2 + 10 * (1 - np.cos(2 * np.pi * x)), axis=-1)


def _griewank(x):
    factors = np.cos(x / np.sqrt(np.arange(1, x.shape[-1] + 1)))
    return _sphere(x) / 4000 + (1 - np.prod(factors, axis=-1))


def _ackley(x):
    radial = np.sqrt(np.mean(x**2, axis=-1))
    periodic = np.mean(np.sin(np.pi * x)**2, axis=-1)
    return -20 * np.expm1(-0.2 * radial) - np.e * np.expm1(-2 * periodic)


class _LSMOP(MultiObjectiveBenchmark):
    """LSMOP objectives with the original grouping or PlatEMO's fixed-size grouping.

    ``n_obj`` defaults to three and ``nk`` is the number of subcomponents per
    group. The original implementation rounds the shares of ``100 * n_obj``
    distance variables up to complete groups. Pass ``variant="platemo"`` to
    set an exact ``ndim`` with PlatEMO's downward rounding instead.
    """

    _nonlinear_linkage = False
    _landscapes = (_sphere, _sphere)

    def __init__(self, ndim=None, n_obj=3, *, nk=5, variant="original"):
        n_obj = _integer("n_obj", n_obj, 2)
        nk = _integer("nk", nk, 1)
        if variant not in ("original", "platemo"):
            raise ValueError("variant must be 'original' or 'platemo'")
        if ndim is not None:
            ndim = _integer("ndim", ndim, n_obj)
        if variant == "original":
            widths = _group_widths(n_obj, 100 * n_obj, nk, variant)
            actual_dim = n_obj - 1 + nk * int(widths.sum())
            if ndim is not None and ndim != actual_dim:
                raise ValueError(f"ndim must be {actual_dim} for the original grouping; use variant='platemo' for an exact size")
            ndim = actual_dim
        else:
            ndim = 100 * n_obj if ndim is None else ndim
            widths = _group_widths(n_obj, ndim - n_obj + 1, nk, variant)
        if np.any(widths == 0):
            raise ValueError("ndim and nk must allow at least one variable per subcomponent")

        self.nk = nk
        self.variant = variant
        self._widths = tuple(widths)
        edges = np.r_[0, np.cumsum(nk * widths)]
        self._groups = tuple(slice(start, stop) for start, stop in zip(edges, edges[1:]))
        index = np.arange(n_obj, n_obj + edges[-1]) / ndim
        self._link = 1 + (np.cos(np.pi / 2 * index) if self._nonlinear_linkage else index)

        upper = np.r_[np.ones(n_obj - 1), np.full(ndim - n_obj + 1, 10.)]
        super().__init__(ndim, n_obj, bounds=(0, upper))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        n_obj = 3 if n_obj is None else n_obj
        if ndim is None:
            return True
        widths = _group_widths(n_obj, 100 * n_obj, 5, "original")
        return ndim == n_obj - 1 + 5 * int(widths.sum())

    def _distance(self, X):
        distance = np.empty((len(X), self.n_obj))
        linked = self._link * X[:, self.n_obj - 1:self.n_obj - 1 + len(self._link)] - 10 * X[:, :1]
        for i, (group, width) in enumerate(zip(self._groups, self._widths)):
            components = linked[:, group].reshape(len(X), self.nk, width)
            distance[:, i] = self._landscapes[i % 2](components).mean(axis=1) / width
        return distance

    def _evaluate(self, X):
        return self._objectives_at(X[:, :self.n_obj - 1], self._distance(X))

    def _objectives_at(self, positions, distance):
        return (1 + distance) * _linear_shape(positions)

    def _front_positions(self, n_points):
        if self.n_obj == 2:
            return np.linspace(0, 1, n_points)[:, None]
        return _pareto_positions(n_points, self.n_obj)

    def _pareto_front(self, n_points):
        return self._objectives_at(self._front_positions(n_points), np.zeros((n_points, self.n_obj)))

    def _pareto_set(self, n_points):
        positions = self._front_positions(n_points)
        offsets = np.zeros(len(self._link))
        for i, (group, width) in enumerate(zip(self._groups, self._widths)):
            if self._landscapes[i % 2] is _rosenbrock and width > 1:
                offsets[group] = 1
        limit = min(1., np.min(self._link - offsets / 10))
        positions[:, 0] *= limit
        decisions = np.zeros((n_points, self.ndim))
        decisions[:, :self.n_obj - 1] = positions
        tail = (10 * positions[:, :1] + offsets) / self._link
        decisions[:, self.n_obj - 1:self.n_obj - 1 + len(self._link)] = np.minimum(tail, 10.)
        return decisions


class _SphericalLSMOP(_LSMOP):
    _nonlinear_linkage = True

    def _objectives_at(self, positions, distance):
        adjacent = np.column_stack((distance[:, 1:], np.zeros(len(distance))))
        return (1 + distance + adjacent) * _spherical_objectives(positions)

    def _front_positions(self, n_points):
        positions = super()._front_positions(n_points)
        if self.n_obj == 2:
            return np.arctan2(1 - positions, positions) * (2 / np.pi)
        return positions


class LSMOP1(_LSMOP):
    """Independent sphere groups with a linear Pareto front."""

    name = "LSMOP1"


class LSMOP2(_LSMOP):
    """Independent Griewank and Schwefel 2.21 groups with a linear front."""

    name = "LSMOP2"
    _landscapes = (_griewank, _schwefel)


class LSMOP3(_LSMOP):
    """Independent Rastrigin and Rosenbrock groups with a linear front."""

    name = "LSMOP3"
    _landscapes = (_rastrigin, _rosenbrock)


class LSMOP4(_LSMOP):
    """Independent Ackley and Griewank groups with a linear front."""

    name = "LSMOP4"
    _landscapes = (_ackley, _griewank)


class LSMOP5(_SphericalLSMOP):
    """Overlapping sphere groups with a spherical Pareto front."""

    name = "LSMOP5"


class LSMOP6(_SphericalLSMOP):
    """Overlapping Rosenbrock and Schwefel 2.21 groups with a spherical front."""

    name = "LSMOP6"
    _landscapes = (_rosenbrock, _schwefel)


class LSMOP7(_SphericalLSMOP):
    """Overlapping Ackley and Rosenbrock groups with a spherical front."""

    name = "LSMOP7"
    _landscapes = (_ackley, _rosenbrock)


class LSMOP8(_SphericalLSMOP):
    """Overlapping Griewank and sphere groups with a spherical front."""

    name = "LSMOP8"
    _landscapes = (_griewank, _sphere)


class LSMOP9(_LSMOP):
    """Sphere and Ackley groups with full correlation and a disconnected front."""

    name = "LSMOP9"
    _nonlinear_linkage = True
    _landscapes = (_sphere, _ackley)

    def _objectives_at(self, positions, distance):
        waves = np.sum(positions * (1 + np.sin(3 * np.pi * positions)), axis=1)
        last = self.n_obj * (2 + distance.sum(axis=1)) - waves
        return np.column_stack((positions, last))

    def _front_positions(self, n_points):
        first_end, second_start, second_end = 0.251412, 0.631627, 0.859401
        first_fraction = first_end / (first_end + second_end - second_start)
        grid = np.linspace(0, 1, n_points)
        rng = np.random.RandomState(0)
        unit = np.column_stack([grid] + [rng.permutation(grid) for _ in range(self.n_obj - 2)])
        return np.where(unit <= first_fraction, unit * first_end / first_fraction,
                        second_start + (unit - first_fraction) * (second_end - second_start) / (1 - first_fraction))


_BENCHMARKS = (LSMOP1, LSMOP2, LSMOP3, LSMOP4, LSMOP5, LSMOP6, LSMOP7, LSMOP8, LSMOP9)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
