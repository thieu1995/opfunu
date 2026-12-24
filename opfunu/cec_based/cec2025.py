"""The 24 fixed GNBG-II problems from the IEEE CEC 2025 competition.

References: *A Generalized and Configurable Benchmark Generator for Continuous
Unconstrained Numerical Optimization* (arXiv:2312.07083) and *Numerical Global
Optimization Competition on GNBG-II generated Test Suite*
(doi:10.1145/3712255.3734271).
"""

from ._gnbg import _GNBG

__all__ = [f"F{problem_id}2025" for problem_id in range(1, 25)]


class _GNBG2025(_GNBG):
    _data_directory = "data_2025"
    _data_filename = "gnbg_ii.npz"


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
