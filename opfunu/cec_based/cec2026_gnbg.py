"""The GNBG-III property-aware benchmark suite from IEEE CEC 2026.

Reference: Salgotra, Deb, and Gandomi, *GNBG-III: A Property-Aware Benchmark
Suite for Diagnosing Continuous Black-Box Optimizers*, GECCO Companion, 2026.
"""

import numpy as np

from ._gnbg import _GNBG

__all__ = [f"F{problem_id}2026GNBG" for problem_id in range(1, 25)]


class _GNBG2026(_GNBG):
    _data_directory = "data_2026"
    _data_filename = "gnbg_iii.npz"


class _UnimodalGNBG2026(_GNBG2026):
    unimodal = True


class F12026GNBG(_UnimodalGNBG2026):
    """GNBG-III F1, the unrotated unimodal baseline."""

    name = "F1: Unimodal Separable (GNBG-III)"
    problem_id = 1
    rotated = False
    separable = True


class F22026GNBG(_UnimodalGNBG2026):
    """GNBG-III F2, the fully coupled unimodal baseline."""

    name = "F2: Unimodal Fully Coupled (GNBG-III)"
    problem_id = 2


class F32026GNBG(_UnimodalGNBG2026):
    """GNBG-III F3, the unrotated ill-conditioned instance."""

    name = "F3: Ill-Conditioned Separable (GNBG-III)"
    problem_id = 3
    rotated = False
    separable = True


class F42026GNBG(_UnimodalGNBG2026):
    """GNBG-III F4, a coupled ill-conditioned landscape."""

    name = "F4: Ill-Conditioned Coupled (GNBG-III)"
    problem_id = 4


class F52026GNBG(_UnimodalGNBG2026):
    """GNBG-III F5, with a chain of variable interactions."""

    name = "F5: Chain Structure (GNBG-III)"
    problem_id = 5


class F62026GNBG(_UnimodalGNBG2026):
    """GNBG-III F6, the superlinear ill-conditioned basin."""

    name = "F6: Superlinear Basin (GNBG-III)"
    problem_id = 6
    convex = True
    differentiable = True


class F72026GNBG(_UnimodalGNBG2026):
    """GNBG-III F7, with partially separable interactions."""

    name = "F7: Partial Separability (GNBG-III)"
    problem_id = 7


class F82026GNBG(_UnimodalGNBG2026):
    """GNBG-III F8, with sparse variable coupling."""

    name = "F8: Sparse Coupling (GNBG-III)"
    problem_id = 8


class F92026GNBG(_UnimodalGNBG2026):
    """GNBG-III F9, with dense variable coupling."""

    name = "F9: Dense Coupling (GNBG-III)"
    problem_id = 9


class F102026GNBG(_UnimodalGNBG2026):
    """GNBG-III F10, with mixed conditioning."""

    name = "F10: Mixed Conditioning (GNBG-III)"
    problem_id = 10


class F112026GNBG(_GNBG2026):
    """GNBG-III F11, an unrotated symmetric multimodal instance."""

    name = "F11: Symmetric Multimodal Separable (GNBG-III)"
    problem_id = 11
    rotated = False
    separable = True


class F122026GNBG(_GNBG2026):
    """GNBG-III F12, a rotated symmetric multimodal instance."""

    name = "F12: Symmetric Multimodal Coupled (GNBG-III)"
    problem_id = 12


class F132026GNBG(_GNBG2026):
    """GNBG-III F13, an unrotated asymmetric multimodal instance."""

    name = "F13: Asymmetric Multimodal Separable (GNBG-III)"
    problem_id = 13
    rotated = False
    separable = True


class F142026GNBG(_GNBG2026):
    """GNBG-III F14, a rotated asymmetric multimodal instance."""

    name = "F14: Asymmetric Multimodal Coupled (GNBG-III)"
    problem_id = 14


class F152026GNBG(_GNBG2026):
    """GNBG-III F15, an ill-conditioned multimodal landscape."""

    name = "F15: Ill-Conditioned Multimodal (GNBG-III)"
    problem_id = 15


class F162026GNBG(_GNBG2026):
    """GNBG-III F16, with a small exponent and oscillatory distortion."""

    name = "F16: Deceptive Multimodal (GNBG-III)"
    problem_id = 16


class F172026GNBG(_GNBG2026):
    """GNBG-III F17, with four overlapping components."""

    name = "F17: Overlapping Components (GNBG-III)"
    problem_id = 17


class F182026GNBG(_GNBG2026):
    """GNBG-III F18, with four components of mixed conditioning."""

    name = "F18: Mixed-Conditioning Components (GNBG-III)"
    problem_id = 18


class F192026GNBG(_GNBG2026):
    """GNBG-III F19, with seven asymmetric components."""

    name = "F19: Asymmetric Components (GNBG-III)"
    problem_id = 19


class F202026GNBG(_GNBG2026):
    """GNBG-III F20, with five components of mixed basin shapes."""

    name = "F20: Mixed Basins (GNBG-III)"
    problem_id = 20


class F212026GNBG(_GNBG2026):
    """GNBG-III F21, with five partially separable components."""

    name = "F21: Partially Separable Components (GNBG-III)"
    problem_id = 21


class F222026GNBG(_GNBG2026):
    """GNBG-III F22, with ten components of mixed properties."""

    name = "F22: Hybrid Components (GNBG-III)"
    problem_id = 22


class F232026GNBG(_GNBG2026):
    """GNBG-III F23, with Gaussian observation noise and an optional RNG seed."""

    name = "F23: Noisy (GNBG-III)"
    problem_id = 23
    randomized_term = True

    def __init__(self, ndim=None, bounds=None, *, seed=None):
        super().__init__(ndim, bounds)
        self.noise_std = float(self._case["noise_std"])
        self._rng = np.random.default_rng(seed)

    def _evaluate(self, x):
        return super()._evaluate(x) + self.noise_std * self._rng.standard_normal()

    def is_succeed(self, x, tol=1.e-5):
        """Compare a noisy observation to the noise-free optimum by absolute error."""
        x = np.squeeze(x)
        if self.bounds_are_constraints and (np.any(x > self.ub) or np.any(x < self.lb)):
            return False
        return abs(self.evaluate(x) - self.f_global) < tol


class F242026GNBG(_GNBG2026):
    """GNBG-III F24, with periodically shifting component centers and an optional RNG seed."""

    name = "F24: Dynamic (GNBG-III)"
    problem_id = 24
    randomized_term = True

    def __init__(self, ndim=None, bounds=None, *, seed=None):
        super().__init__(ndim, bounds)
        self.dynamic_period = int(self._case["shift_period"])
        self.dynamic_shift = float(self._case["shift_std"])
        self._rng = np.random.default_rng(seed)

    def _evaluate(self, x):
        if not self.n_fe or self.n_fe % self.dynamic_period:
            return super()._evaluate(x)

        case = self._case
        shifts = self.dynamic_shift * self._rng.standard_normal(self._centers.shape)
        centers = np.clip(self._centers + shifts, case["shift_lower"], case["shift_upper"])
        value = super()._evaluate(x, centers)
        self._centers = centers
        self.x_global = centers[np.argmin(case["biases"])].copy()
        return value
