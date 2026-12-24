"""Single-objective benchmarks from the IEEE CEC 2026 Niching competition."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from opfunu.cec_based.cec import CecBenchmark

__all__ = [
    "F12026", "F22026", "F32026", "F42026", "F52026", "F62026", "F72026", "F82026",
    "F92026", "F102026", "F112026", "F122026", "F132026", "F142026", "F152026", "F162026",
]

_WEIERSTRASS_LEVELS = np.arange(21, dtype=float)
_WEIERSTRASS_AMPLITUDES = 0.5 ** _WEIERSTRASS_LEVELS
_WEIERSTRASS_FREQUENCIES = 2 * np.pi * 3 ** _WEIERSTRASS_LEVELS
_WEIERSTRASS_AT_ZERO = _WEIERSTRASS_AMPLITUDES @ np.cos(0.5 * _WEIERSTRASS_FREQUENCIES)


@lru_cache(maxsize=32)
def _load_case(path, problem_id, instance):
    with np.load(path, allow_pickle=False) as archive:
        case = archive[f"f{problem_id}_i{instance}"]
    case.setflags(write=False)
    return case


def _elliptic(points, hardness):
    axis = np.linspace(0, 1, points.shape[1])
    powers = 10 ** (6 * hardness[:, None] * axis)
    return 10000 ** (0.5 - hardness) * np.sum(powers * points**2, axis=1)


def _different_powers(points, hardness):
    axis = np.linspace(0, 1, points.shape[1])
    powers = 2 + 4 * hardness[:, None] * axis
    return np.sqrt(np.sum(np.abs(points) ** powers, axis=1))


def _skew(points, hardness):
    return points * 5 ** (np.sign(points) * hardness[:, None])


def _schwefel_12(points, hardness):
    cumulative = np.cumsum(_skew(points, hardness), axis=1)
    return np.sum(cumulative**2, axis=1)


def _rosenbrock(points, hardness):
    shifted = 1 + points
    valleys = 100 * np.sum((shifted[:, 1:] - shifted[:, :-1]**2)**2, axis=1)
    valleys += np.sum(points[:, :-1]**2, axis=1)
    sphere = 20 * np.sum(points**2, axis=1)
    return hardness * valleys + (1 - hardness) * sphere


def _ackley(points, hardness):
    skewed = _skew(points, hardness)
    radial = np.sqrt(np.mean(skewed**2, axis=1))
    periodic = np.mean(np.cos(2 * np.pi * skewed), axis=1)
    return 20 * (1 - np.exp(-0.2 * radial)) + np.e - np.exp(periodic)


def _rastrigin(points, hardness):
    weight = (5**hardness - 1) / 4
    periodic = np.sum(1 - np.cos(2 * np.pi * points), axis=1)
    return np.sum(points**2, axis=1) + 10 * weight * periodic


def _weierstrass(points, hardness):
    weight = (5**hardness - 1) / 4
    angles = (points[..., None] + 0.5) * _WEIERSTRASS_FREQUENCIES
    oscillations = np.cos(angles) @ _WEIERSTRASS_AMPLITUDES
    penalty = np.maximum(np.abs(points) - 0.5, 0)
    valleys = np.sum(oscillations - _WEIERSTRASS_AT_ZERO + penalty, axis=1)
    return weight * valleys + (1 - weight) * np.sum(np.abs(points), axis=1)


def _schwefel_26(points, hardness):
    weight = (5**hardness - 1) / 4
    shifted = points + 420.968746359982
    penalty = np.where(shifted < -500, -300 - shifted, 0)
    penalty += np.where(shifted > 500, shifted - 420, 0)
    valleys = np.sum(418.9828872724337 - shifted * np.sin(np.sqrt(np.abs(shifted))) + 1.5 * penalty, axis=1)
    return weight * valleys + (1 - weight) * np.sum(np.abs(points), axis=1)


class _Cec2026Niching(CecBenchmark):
    """A CEC 2026 Niching problem at one of the official dimensions and instances."""

    latex_formula = r"f(x)=f^\star+\frac{\sum_i w_i(x)\, g_i((x-o_i)R_i/\lambda)}{\sum_i w_i(x)}"
    latex_formula_dimension = r"D \in \{2,5,10,20\}"
    latex_formula_bounds = r"x_i \in [-5,5]"
    latex_formula_global_optimum = r"f(o_i) = f^\star"
    continuous = False
    convex = False
    differentiable = False
    rotated = True
    dim_default = 10
    dim_max = 20
    dim_supported = (2, 5, 10, 20)

    def __init__(self, ndim=None, bounds=None, *, instance=1):
        super().__init__()
        if type(instance) is not int or not 1 <= instance <= 15:
            raise ValueError("instance must be an integer from 1 to 15")
        if not self.supports_dimension(ndim):
            raise ValueError(f"{type(self).__name__} supports only ndim in {self.dim_supported}")
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if (bounds.ndim != 2 or bounds.shape[0] != 2
                    or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1])):
                raise ValueError("bounds must contain finite lower and upper vectors with lower < upper")
            if ndim is not None and bounds.shape[1] != ndim:
                raise ValueError("bounds and ndim must describe the same number of variables")
        default_bounds = np.tile((-5., 5.), (self.dim_default, 1))
        self.check_ndim_and_bounds(ndim, self.dim_max, bounds, default_bounds)
        self.make_support_data_path("data_2026")
        path = Path(self.support_path) / f"niching_{self.ndim}.npz"
        self._case = _load_case(path, self.problem_id, instance)

        self.instance = instance
        self.rotated = bool(self._case["rotated"])
        self.max_evals = 20_000 * self.ndim
        self.f_global = float(self._case["minimum"])
        self.x_global = self._case["minima"][0].copy()
        self.paras = {"problem_id": self.problem_id, "instance": self.instance}

    @property
    def global_minima(self):
        """A copy of the complete set of known global minimizers, one per row."""
        return self._case["minima"].copy()

    def evaluate(self, x, *args):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("x must be a one-dimensional candidate")
        self.check_solution(x)
        self.n_fe += 1

        offsets = x - self._case["minima"]
        rotated = np.einsum("mi,mij->mj", offsets, self._case["rotations"])
        values = self._component(rotated / self._case["scale"], self._case["hardness"])

        distances = np.linalg.norm(offsets, axis=1) / (0.5 * self._case["radii"])
        squared = distances**2
        weights = np.exp(np.maximum(squared.min() - 1, 0) - squared)
        highest = weights.max()
        strongest = highest - weights < 1e-14
        weights[~strongest] *= 1 - highest**10
        return np.dot(values, weights) / weights.sum() + self.f_global


class F12026(_Cec2026Niching):
    """Elliptic composition with 20 global minima."""

    name = "F1: Elliptic Niching Composition"
    problem_id = 1
    _component = staticmethod(_elliptic)


class F22026(_Cec2026Niching):
    """Different powers composition with 20 global minima."""

    name = "F2: Different Powers Niching Composition"
    problem_id = 2
    _component = staticmethod(_different_powers)


class F32026(_Cec2026Niching):
    """Skewed Schwefel 1.2 composition with 20 global minima."""

    name = "F3: Skewed Schwefel 1.2 Niching Composition"
    problem_id = 3
    _component = staticmethod(_schwefel_12)


class F42026(_Cec2026Niching):
    """Rosenbrock composition with 20 global minima."""

    name = "F4: Rosenbrock Niching Composition"
    problem_id = 4
    _component = staticmethod(_rosenbrock)


class F52026(_Cec2026Niching):
    """Skewed Ackley composition with 20 global minima."""

    name = "F5: Skewed Ackley Niching Composition"
    problem_id = 5
    _component = staticmethod(_ackley)


class F62026(_Cec2026Niching):
    """Rastrigin composition with 20 global minima."""

    name = "F6: Rastrigin Niching Composition"
    problem_id = 6
    _component = staticmethod(_rastrigin)


class F72026(_Cec2026Niching):
    """Weierstrass composition with 20 global minima."""

    name = "F7: Weierstrass Niching Composition"
    problem_id = 7
    _component = staticmethod(_weierstrass)


class F82026(_Cec2026Niching):
    """Schwefel 2.26 composition with 20 global minima."""

    name = "F8: Schwefel 2.26 Niching Composition"
    problem_id = 8
    _component = staticmethod(_schwefel_26)


class F92026(F12026):
    """Elliptic composition with 10 global minima."""

    name = "F9: Elliptic Niching Composition"
    problem_id = 9


class F102026(F22026):
    """Different powers composition with 10 global minima."""

    name = "F10: Different Powers Niching Composition"
    problem_id = 10


class F112026(F32026):
    """Skewed Schwefel 1.2 composition with 10 global minima."""

    name = "F11: Skewed Schwefel 1.2 Niching Composition"
    problem_id = 11


class F122026(F42026):
    """Rosenbrock composition with 10 global minima."""

    name = "F12: Rosenbrock Niching Composition"
    problem_id = 12


class F132026(F52026):
    """Skewed Ackley composition with 10 global minima."""

    name = "F13: Skewed Ackley Niching Composition"
    problem_id = 13


class F142026(F62026):
    """Rastrigin composition with 10 global minima."""

    name = "F14: Rastrigin Niching Composition"
    problem_id = 14


class F152026(F72026):
    """Weierstrass composition with 10 global minima."""

    name = "F15: Weierstrass Niching Composition"
    problem_id = 15


class F162026(F82026):
    """Schwefel 2.26 composition with 10 global minima."""

    name = "F16: Schwefel 2.26 Niching Composition"
    problem_id = 16
