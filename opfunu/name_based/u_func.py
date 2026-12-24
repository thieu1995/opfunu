#!/usr/bin/env python
# Created by "Thieu" at 17:31, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark


class Ursem01(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

         f_{\text{Ursem01}}(x) = - \sin(2x_1 - 0.5 \pi) - 3 \cos(x_2) - 0.5 x_1

    with :math:`x_1 \in [-2.5, 3]` and :math:`x_2 \in [-2, 2]`.

    *Global optimum*: :math:`f(x) = -4.81681406371` for :math:`x = [1.69714, 0.0]`
    """
    name = "Ursem 1 Function"
    latex_formula = r'f_{\text{Ursem01}}(x) = - \sin(2x_1 - 0.5 \pi) - 3 \cos(x_2) - 0.5 x_1'
    latex_formula_dimension = r'd = n'
    latex_formula_bounds = r'x_i \in [-10, 10, ..., 10]'
    latex_formula_global_optimum = r'f(0, 0, ...,0) = 1.0'
    continuous = True
    linear = False
    convex = True
    unimodal = False
    separable = True

    differentiable = True
    scalable = False
    randomized_term = False
    parametric = False

    modality = True  # Number of ambiguous peaks, unknown # peaks

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_changeable = False
        self.dim_default = 2
        self.check_ndim_and_bounds(ndim, bounds, np.array([(-2.5, 3.0), (-2.0, 2.0)]))
        self.f_global = -4.81681406371
        self.x_global = np.array([1.69714, 0.0])

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        return -np.sin(2 * x[0] - 0.5 * np.pi) - 3.0 * np.cos(x[1]) - 0.5 * x[0]


class Ursem03(_CatalogBenchmark):
    """Ursem 03 objective function."""

    name = "Ursem 03 Function"
    latex_formula = r"f(x)=-\tfrac14\sum_i(2-|x_i|)(3-|x_i|)\cos(2.2\pi x_i)"
    separable = True
    differentiable = False
    _default_bounds = ((-2, 2), (-1.5, 1.5))
    _minimum = -3.0

    def _evaluate(self, x):
        envelope = (2 - np.abs(x)) * (3 - np.abs(x)) / 4
        return -envelope @ np.cos(2.2 * np.pi * x)


class Ursem04(_CatalogBenchmark):
    """Ursem 04 objective function."""

    name = "Ursem 04 Function"
    latex_formula = r"f(x)=-\tfrac32 (1-\|x\|_2/2)\cos(\pi x_1/2)"
    differentiable = False
    _default_bounds = (-2.0, 2.0)
    _minimum = -1.5

    def _evaluate(self, x):
        envelope = 1 - np.hypot(*x) / 2
        return -1.5 * envelope * np.cos(np.pi * x[0] / 2)


class UrsemWaves(_CatalogBenchmark):
    """Ursem Waves objective function."""

    name = "Ursem Waves Function"
    latex_formula = r"f(x)=-x_1(0.9x_1+3.5x_2^3)+4.7\cos[3x_1-(2+x_1)x_2^2]\sin(2.5\pi x_1)"
    _default_bounds = ((-0.9, 1.2), (-1.2, 1.2))
    _optimal_point = 1.2
    _minimum = -8.5536

    def _evaluate(self, x):
        first, second = x
        second_squared = second * second
        angle = 3 * first - second_squared * (2 + first)
        slope = -first * (0.9 * first + 3.5 * second_squared * second)
        return slope + 4.7 * np.cos(angle) * np.sin(2.5 * np.pi * first)
