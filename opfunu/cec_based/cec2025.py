"""The 24 fixed GNBG-II problems from the IEEE CEC 2025 competition.

References: *A Generalized and Configurable Benchmark Generator for Continuous
Unconstrained Numerical Optimization* (arXiv:2312.07083) and *Numerical Global
Optimization Competition on GNBG-II generated Test Suite*
(doi:10.1145/3712255.3734271).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from opfunu.cec_based.cec import CecBenchmark

__all__ = [f"F{problem_id}2025" for problem_id in range(1, 25)]


@lru_cache(maxsize=24)
def _load_problem(path, problem_id):
    with np.load(path, allow_pickle=False) as archive:
        case = archive[f"f{problem_id}"]
    case.setflags(write=False)
    return case


def _oscillate(points, amplitudes, frequencies):
    negative = points < 0
    magnitude = np.abs(points)
    log_magnitude = np.log(np.where(magnitude == 0, 1., magnitude))
    amplitude = np.where(negative, amplitudes[:, 1, None], amplitudes[:, 0, None])
    first = np.where(negative, frequencies[:, 2, None], frequencies[:, 0, None])
    second = np.where(negative, frequencies[:, 3, None], frequencies[:, 1, None])
    waves = np.sin(first * log_magnitude) + np.sin(second * log_magnitude)
    return points * np.exp(amplitude * waves)


class _GNBG2025(CecBenchmark):
    """A 30-variable GNBG-II instance with the official competition parameters."""

    dim_changeable = False
    dim_min = dim_default = dim_max = 30
    scalable = False
    convex = False
    differentiable = False
    rotated = True
    latex_formula = r"f(x)=\min_k\left\{\sigma_k + \left[T_k(R_k(x-o_k))^\top H_k T_k(R_k(x-o_k))\right]^{\lambda_k}\right\}"
    latex_formula_dimension = r"D = 30"
    latex_formula_bounds = r"x_i \in [-100, 100]"
    latex_formula_global_optimum = r"f^* = \min_k \sigma_k"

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

        self.make_support_data_path("data_2025")
        self._case = _load_problem(Path(self.support_path) / "gnbg_ii.npz", self.problem_id)
        default_bounds = np.tile((self._case["lower"], self._case["upper"]), (self.dim_default, 1))
        self.check_ndim_and_bounds(ndim, self.dim_max, bounds, default_bounds)
        self._has_oscillations = np.any(self._case["amplitudes"])
        self.n_components = len(self._case["biases"])
        self.f_global = float(self._case["minimum"])
        self.x_global = self._case["optimum"].copy()
        self.max_evals = int(self._case["max_evals"])
        self.epsilon = float(self._case["threshold"])
        self.paras = {"problem_id": self.problem_id, "n_components": self.n_components}

    @property
    def global_minima(self):
        """Known global minimizers as rows, with one row per tied component."""
        return self._case["centers"][self._case["biases"] == self._case["minimum"]]

    def evaluate(self, x, *args):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("x must be a one-dimensional candidate")
        self.check_solution(x)
        self.n_fe += 1

        case = self._case
        points = x - case["centers"]
        if self.rotated:
            points = np.einsum("kij,kj->ki", case["rotations"], points)
        if self._has_oscillations:
            points = _oscillate(points, case["amplitudes"], case["frequencies"])
        distances = np.sum(case["weights"] * points**2, axis=1)
        return np.min(case["biases"] + distances ** case["powers"])


class _UnimodalGNBG2025(_GNBG2025):
    unimodal = True


class F12025(_UnimodalGNBG2025):
    """GNBG-II F1, a shifted sphere."""

    name = "F1: Shifted Sphere (GNBG-II)"
    problem_id = 1
    rotated = False
    convex = True
    differentiable = True
    separable = True


class F22025(_UnimodalGNBG2025):
    """GNBG-II F2, shifted Euclidean distance."""

    name = "F2: Shifted Euclidean Distance (GNBG-II)"
    problem_id = 2
    rotated = False
    convex = True


class F32025(_UnimodalGNBG2025):
    """GNBG-II F3, a rotated radial basin."""

    name = "F3: Rotated Radial Basin (GNBG-II)"
    problem_id = 3


class F42025(_UnimodalGNBG2025):
    """GNBG-II F4, a rotated and conditioned basin."""

    name = "F4: Rotated Conditioned Basin (GNBG-II)"
    problem_id = 4


class F52025(_UnimodalGNBG2025):
    """GNBG-II F5, a rotated convex basin."""

    name = "F5: Rotated Convex Basin (GNBG-II)"
    problem_id = 5
    convex = True
    differentiable = True


class F62025(_UnimodalGNBG2025):
    """GNBG-II F6, a rotated basin with an exponent of 0.05."""

    name = "F6: Rotated Conditioned Basin (GNBG-II)"
    problem_id = 6


class F72025(_GNBG2025):
    """GNBG-II F7, an oscillatory single-component problem."""

    name = "F7: Single-Component Multimodal (GNBG-II)"
    problem_id = 7
    rotated = False


class F82025(_GNBG2025):
    """GNBG-II F8, an oscillatory single-component problem."""

    name = "F8: Single-Component Multimodal (GNBG-II)"
    problem_id = 8
    rotated = False


class F92025(_GNBG2025):
    """GNBG-II F9, a rotated single-component problem."""

    name = "F9: Single-Component Multimodal (GNBG-II)"
    problem_id = 9


class F102025(_GNBG2025):
    """GNBG-II F10, a separable oscillatory problem."""

    name = "F10: Single-Component Multimodal (GNBG-II)"
    problem_id = 10
    rotated = False
    differentiable = True
    separable = True


class F112025(_GNBG2025):
    """GNBG-II F11, a rotated single-component problem."""

    name = "F11: Single-Component Multimodal (GNBG-II)"
    problem_id = 11
    differentiable = True


class F122025(_GNBG2025):
    """GNBG-II F12, a rotated single-component problem."""

    name = "F12: Single-Component Multimodal (GNBG-II)"
    problem_id = 12


class F132025(_GNBG2025):
    """GNBG-II F13, a rotated single-component problem."""

    name = "F13: Single-Component Multimodal (GNBG-II)"
    problem_id = 13


class F142025(_GNBG2025):
    """GNBG-II F14, a rotated single-component problem."""

    name = "F14: Single-Component Multimodal (GNBG-II)"
    problem_id = 14
    differentiable = True


class F152025(_GNBG2025):
    """GNBG-II F15, a rotated single-component problem."""

    name = "F15: Single-Component Multimodal (GNBG-II)"
    problem_id = 15
    differentiable = True


class F162025(_GNBG2025):
    """GNBG-II F16, with five unrotated components."""

    name = "F16: Multi-Component Multimodal (GNBG-II)"
    problem_id = 16
    rotated = False


class F172025(_GNBG2025):
    """GNBG-II F17, with five rotated components."""

    name = "F17: Multi-Component Multimodal (GNBG-II)"
    problem_id = 17


class F182025(_GNBG2025):
    """GNBG-II F18, with five rotated components."""

    name = "F18: Multi-Component Multimodal (GNBG-II)"
    problem_id = 18


class F192025(_GNBG2025):
    """GNBG-II F19, with five rotated components."""

    name = "F19: Multi-Component Multimodal (GNBG-II)"
    problem_id = 19


class F202025(_GNBG2025):
    """GNBG-II F20, with two components and one global minimizer."""

    name = "F20: Multi-Component Multimodal (GNBG-II)"
    problem_id = 20


class F212025(_GNBG2025):
    """GNBG-II F21, with five rotated components."""

    name = "F21: Multi-Component Multimodal (GNBG-II)"
    problem_id = 21


class F222025(_GNBG2025):
    """GNBG-II F22, with five rotated components."""

    name = "F22: Multi-Component Multimodal (GNBG-II)"
    problem_id = 22


class F232025(_GNBG2025):
    """GNBG-II F23, with five rotated components."""

    name = "F23: Multi-Component Multimodal (GNBG-II)"
    problem_id = 23


class F242025(_GNBG2025):
    """GNBG-II F24, with seven rotated components."""

    name = "F24: Multi-Component Multimodal (GNBG-II)"
    problem_id = 24
