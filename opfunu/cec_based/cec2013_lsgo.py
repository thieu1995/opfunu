"""Single-objective benchmarks from the CEC 2013 Large-Scale Global Optimization competition.

Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, and K. Qin, *Benchmark Functions
for the CEC'2013 Special Session and Competition on Large-Scale Global
Optimization*, RMIT University technical report, 2013.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from opfunu.cec_based.cec import CecBenchmark
from opfunu.utils import operator

__all__ = [
    "F12013LSGO", "F22013LSGO", "F32013LSGO", "F42013LSGO", "F52013LSGO",
    "F62013LSGO", "F72013LSGO", "F82013LSGO", "F92013LSGO", "F102013LSGO",
    "F112013LSGO", "F122013LSGO", "F132013LSGO", "F142013LSGO", "F152013LSGO",
]

_DATA_FILE = Path(__file__).with_name("data_2013_lsgo") / "suite.npz"


@lru_cache(maxsize=15)
def _load_problem(problem_id, overlap, conflicting_shifts):
    prefix = f"f{problem_id}_"
    with np.load(_DATA_FILE, allow_pickle=False) as data:
        shift = data[prefix + "shift"]
        if prefix + "sizes" not in data:
            return shift, (), None

        sizes = data[prefix + "sizes"]
        permutation = data[prefix + "permutation"]
        weights = data[prefix + "weights"]
        rotations = {size: data[f"{prefix}rotation_{size}"] for size in np.unique(sizes)}

    groups = []
    offset = 0
    for i, (size, weight) in enumerate(zip(sizes, weights)):
        start = offset - i * overlap
        indices = permutation[start:start + size]
        shift_indices = slice(offset, offset + size) if conflicting_shifts else indices
        groups.append((indices, shift_indices, rotations[size], weight))
        offset += size
    return shift, tuple(groups), permutation[offset:]


def _oscillate(x):
    """Apply the oscillatory transformation to every coordinate."""
    positive = x > 0
    magnitude = np.abs(x)
    log_magnitude = np.log(np.where(magnitude == 0, 1., magnitude))
    c1 = np.where(positive, 10., 5.5)
    c2 = np.where(positive, 7.9, 3.1)
    return np.sign(x) * np.exp(log_magnitude + 0.049 * (np.sin(c1 * log_magnitude) + np.sin(c2 * log_magnitude)))


def _condition(x):
    asymmetric = operator.tasy_func(_oscillate(x), beta=0.2)
    return asymmetric * 10. ** np.linspace(0., 0.5, len(x))


def _elliptic(x):
    return operator.elliptic_func(_oscillate(x))


def _rastrigin(x):
    return operator.rastrigin_func(_condition(x))


def _ackley(x):
    return operator.ackley_func(_condition(x))


def _schwefel(x):
    asymmetric = operator.tasy_func(_oscillate(x), beta=0.2)
    return np.sum(np.cumsum(asymmetric) ** 2)


class _Cec2013LSGO(CecBenchmark):
    """A CEC 2013 LSGO problem with its competition dimension and data."""

    dim_changeable = False
    dim_min = dim_default = dim_max = 1000
    scalable = False
    convex = False
    max_evals = 3_000_000
    latex_formula_dimension = r"D = 1000"
    latex_formula_global_optimum = r"f(x^*) = 0"
    _limit = 100.
    _overlap = 0
    _conflicting_shifts = False
    _minimum_offset = 0.

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        if not self.supports_dimension(ndim):
            raise ValueError(f"{type(self).__name__} requires {self.dim_default} variables")
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (2, self.dim_default):
                raise ValueError(f"bounds must contain lower and upper vectors with {self.dim_default} variables")
            if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
                raise ValueError("bounds must be finite with lower < upper")
        default_bounds = np.tile((-self._limit, self._limit), (self.dim_default, 1))
        self.check_ndim_and_bounds(ndim, self.dim_max, bounds, default_bounds)
        self.latex_formula_bounds = rf"x_i \in [-{self._limit:g}, {self._limit:g}]"

        shift, self._groups, self._remainder = _load_problem(self.problem_id, self._overlap, self._conflicting_shifts)
        self.f_shift = shift.copy()
        self.paras = {"f_shift": self.f_shift}
        if not self._conflicting_shifts:
            self.x_global = self.f_shift + self._minimum_offset
            self.f_global = 0.

    def evaluate(self, x, *args):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("x must be a one-dimensional candidate")
        self.check_solution(x)
        self.n_fe += 1
        return np.float64(self._evaluate(x))

    def _evaluate(self, x):
        return self._component(x - self.f_shift)


class _GroupedLSGO(_Cec2013LSGO):
    rotated = True

    def _evaluate(self, x):
        value = 0.
        for indices, shift_indices, rotation, weight in self._groups:
            rotated = np.einsum("ij,j->i", rotation, x[indices] - self.f_shift[shift_indices])
            value += weight * self._component(rotated)
        if self._remainder.size:
            value += self._remainder_component(x[self._remainder] - self.f_shift[self._remainder])
        return value


class F12013LSGO(_Cec2013LSGO):
    """Shifted elliptic function with oscillatory distortion."""

    name = "F1: Shifted Elliptic Function (CEC 2013 LSGO)"
    problem_id = 1
    separable = True
    unimodal = True
    _component = staticmethod(_elliptic)


class F22013LSGO(_Cec2013LSGO):
    """Shifted Rastrigin function with asymmetry and ill-conditioning."""

    name = "F2: Shifted Rastrigin Function (CEC 2013 LSGO)"
    problem_id = 2
    separable = True
    _limit = 5.
    _component = staticmethod(_rastrigin)


class F32013LSGO(_Cec2013LSGO):
    """Shifted Ackley function with asymmetry and ill-conditioning."""

    name = "F3: Shifted Ackley Function (CEC 2013 LSGO)"
    problem_id = 3
    separable = True
    _limit = 32.
    _component = staticmethod(_ackley)


class F42013LSGO(_GroupedLSGO):
    """Elliptic function with seven rotated groups and an unrotated remainder."""

    name = "F4: Partially Separable Elliptic Function (CEC 2013 LSGO)"
    problem_id = 4
    unimodal = True
    _component = _remainder_component = staticmethod(_elliptic)


class F52013LSGO(_GroupedLSGO):
    """Rastrigin function with seven rotated groups and an unrotated remainder."""

    name = "F5: Partially Separable Rastrigin Function (CEC 2013 LSGO)"
    problem_id = 5
    _limit = 5.
    _component = _remainder_component = staticmethod(_rastrigin)


class F62013LSGO(_GroupedLSGO):
    """Ackley function with seven rotated groups and an unrotated remainder."""

    name = "F6: Partially Separable Ackley Function (CEC 2013 LSGO)"
    problem_id = 6
    _limit = 32.
    _component = _remainder_component = staticmethod(_ackley)


class F72013LSGO(_GroupedLSGO):
    """Schwefel 1.2 with seven rotated groups and a sphere remainder."""

    name = "F7: Partially Separable Schwefel Function (CEC 2013 LSGO)"
    problem_id = 7
    unimodal = True
    _component = staticmethod(_schwefel)
    _remainder_component = staticmethod(operator.sphere_func)


class F82013LSGO(_GroupedLSGO):
    """Weighted elliptic function with 20 disjoint rotated groups."""

    name = "F8: Grouped Elliptic Function (CEC 2013 LSGO)"
    problem_id = 8
    unimodal = True
    _component = staticmethod(_elliptic)


class F92013LSGO(_GroupedLSGO):
    """Weighted Rastrigin function with 20 disjoint rotated groups."""

    name = "F9: Grouped Rastrigin Function (CEC 2013 LSGO)"
    problem_id = 9
    _limit = 5.
    _component = staticmethod(_rastrigin)


class F102013LSGO(_GroupedLSGO):
    """Weighted Ackley function with 20 disjoint rotated groups."""

    name = "F10: Grouped Ackley Function (CEC 2013 LSGO)"
    problem_id = 10
    _limit = 32.
    _component = staticmethod(_ackley)


class F112013LSGO(_GroupedLSGO):
    """Weighted Schwefel 1.2 with 20 disjoint rotated groups."""

    name = "F11: Grouped Schwefel Function (CEC 2013 LSGO)"
    problem_id = 11
    unimodal = True
    _component = staticmethod(_schwefel)


class F122013LSGO(_Cec2013LSGO):
    """Shifted Rosenbrock function with its minimum one unit above the shift."""

    name = "F12: Shifted Rosenbrock Function (CEC 2013 LSGO)"
    problem_id = 12
    _minimum_offset = 1.
    _component = staticmethod(operator.rosenbrock_func)


class F132013LSGO(_GroupedLSGO):
    """Schwefel 1.2 with a common shift across overlapping groups."""

    name = "F13: Conforming Overlapping Schwefel Function (CEC 2013 LSGO)"
    problem_id = 13
    unimodal = True
    dim_min = dim_default = dim_max = 905
    latex_formula_dimension = r"D = 905"
    _overlap = 5
    _component = staticmethod(_schwefel)


class F142013LSGO(F132013LSGO):
    """Schwefel 1.2 with conflicting group shifts and an unknown global minimum."""

    name = "F14: Conflicting Overlapping Schwefel Function (CEC 2013 LSGO)"
    problem_id = 14
    latex_formula_global_optimum = r"f(x^*)\ \mathrm{unknown}"
    _conflicting_shifts = True


class F152013LSGO(_Cec2013LSGO):
    """Fully nonseparable shifted Schwefel 1.2 without group rotations."""

    name = "F15: Shifted Schwefel Function (CEC 2013 LSGO)"
    problem_id = 15
    unimodal = True
    _component = staticmethod(_schwefel)
