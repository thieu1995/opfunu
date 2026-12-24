"""Shared landscape evaluation for the GNBG competition suites."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from opfunu.cec_based.cec import CecBenchmark


@lru_cache(maxsize=48)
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


class _GNBG(CecBenchmark):
    """Shared evaluator for the fixed 30-variable GNBG competition instances."""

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

        self.make_support_data_path(self._data_directory)
        self._case = _load_problem(Path(self.support_path) / self._data_filename, self.problem_id)
        self._centers = self._case["centers"]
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
        return self._centers[self._case["biases"] == self._case["minimum"]]

    def evaluate(self, x, *args):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("x must be a one-dimensional candidate")
        self.check_solution(x)
        value = self._evaluate(x)
        self.n_fe += 1
        return value

    def _evaluate(self, x, centers=None):
        case = self._case
        points = x - (self._centers if centers is None else centers)
        if self.rotated:
            points = np.einsum("kij,kj->ki", case["rotations"], points)
        if self._has_oscillations:
            points = _oscillate(points, case["amplitudes"], case["frequencies"])
        distances = np.sum(case["weights"] * points**2, axis=1)
        return np.min(case["biases"] + distances ** case["powers"])
