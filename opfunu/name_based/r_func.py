#!/usr/bin/env python
# Created by "Thieu" at 17:31, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class Rana(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

        f_{\text{Rana}}(x) = \sum_{i=1}^{n} \left[x_{i} \sin\left(\sqrt{\lvert{x_{1} - x_{i} + 1}\rvert}\right)
        \cos\left(\sqrt{\lvert{x_{1} + x_{i} + 1}\rvert}\right) + \left(x_{1} + 1\right) \sin\left(\sqrt{\lvert{x_{1} + x_{i} +
        1}\rvert}\right) \cos\left(\sqrt{\lvert{x_{1} - x_{i} +1}\rvert}\right)\right]

    Here, :math:`n` represents the number of dimensions and :math:`x_i \in [-500.0, 500.0]` for :math:`i = 1, ..., n`.

    *Global optimum*: :math:`f(x_i) = -928.5478` for :math:`x = [-300.3376, 500]`.
    """
    name = "Rana Function"
    latex_formula = r'f_{\text{Rana}}(x) = '
    latex_formula_dimension = r'd = n'
    latex_formula_bounds = r'x_i \in [-10, 10, ..., 10]'
    latex_formula_global_optimum = r'f(0, 0, ...,0) = 1.0'
    continuous = True
    linear = False
    convex = True
    unimodal = False
    separable = False

    differentiable = True
    scalable = True
    randomized_term = False
    parametric = False

    modality = True  # Number of ambiguous peaks, unknown # peaks

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_changeable = True
        self.dim_default = 2
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-500., 500.] for _ in range(self.dim_default)]))
        self.f_global = -500.8021602966615
        self.x_global = np.array([-300.3376, 500.])

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        t1 = np.sqrt(np.abs(x[1:] + x[: -1] + 1))
        t2 = np.sqrt(np.abs(x[1:] - x[: -1] + 1))
        v = (x[1:] + 1) * np.cos(t2) * np.sin(t1) + x[:-1] * np.cos(t1) * np.sin(t2)
        return np.sum(v)


class Rastrigin(_CatalogBenchmark):
    """Rastrigin objective function."""

    name = "Rastrigin Function"
    latex_formula = r"f(x)=\|x\|_2^2+10\sum_i[1-\cos(2\pi x_i)]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-5.12, 5.12)

    def _evaluate(self, x):
        return _operator.rastrigin_func(x)


class Ratkowsky01(_CatalogBenchmark):
    """Four-parameter growth curve using the NIST StRD Rat43 dataset."""

    name = "Ratkowsky 01 Function"
    latex_formula = r"f(x)=\sum_j(a_j-h_j)^2,\quad h_j=x_1[1+e^{x_2-x_3 b_j}]^{-1/x_4}"
    dim_default = 4
    latex_formula_dimension = r"d = 4"
    _default_bounds = ((0.0, 1000), (1.0, 20.0), (0.0, 3.0), (0.1, 6.0))
    _optimal_point = (699.6415127, 5.2771253025, 0.75962938329, 1.2792483859)
    _minimum = 8786.404907963166
    _observed = np.array([
        16.08, 33.83, 65.8, 97.2, 191.55, 326.2, 386.87, 520.53, 590.03, 651.92, 724.93, 699.56, 689.96,
        637.56, 717.41
    ])
    _predictors = np.arange(1, 16.0)

    def _evaluate(self, x):
        amplitude, intercept, rate, shape = x
        log_denominator = np.logaddexp(0., intercept - rate * self._predictors)
        fitted = amplitude * np.exp(-log_denominator / shape)
        return _operator.sphere_func(self._observed - fitted)


class Ratkowsky02(_CatalogBenchmark):
    """Three-parameter growth curve using the NIST StRD Rat42 dataset."""

    name = "Ratkowsky 02 Function"
    latex_formula = r"f(x)=\sum_j(a_j-h_j)^2,\quad h_j=x_1[1+e^{x_2-x_3 b_j}]^{-1}"
    dim_default = 3
    latex_formula_dimension = r"d = 3"
    _default_bounds = ((10, 200), (0.5, 5.0), (0.01, 0.5))
    _optimal_point = (72.462237576, 2.6180768402, 0.067359200066)
    _minimum = 8.0565229338
    _observed = np.array([8.93, 10.8, 18.59, 22.33, 39.35, 56.11, 61.73, 64.62, 67.08])
    _predictors = np.array([9.0, 14.0, 21.0, 28.0, 42.0, 57.0, 63.0, 70.0, 79.0])

    def _evaluate(self, x):
        amplitude, intercept, rate = x
        log_denominator = np.logaddexp(0., intercept - rate * self._predictors)
        fitted = amplitude * np.exp(-log_denominator)
        return _operator.sphere_func(self._observed - fitted)


class Ripple01(_CatalogBenchmark):
    """Ripple 01 objective function."""

    name = "Ripple 01 Function"
    latex_formula = (
        r"f(x)=-\sum_i w_i\left[\sin^6(5\pi x_i)+\tfrac1{10}\cos^2(500\pi x_i)\right],"
        r"\quad w_i=2^{-2((x_i-0.1)/0.8)^2}"
    )
    separable = True
    _default_bounds = (0.0, 1.0)
    _optimal_point = 0.1
    _minimum = -2.2

    def _evaluate(self, x):
        displacement = (x - 0.1) / 0.8
        weights = np.exp2(-2 * displacement**2)
        peaks = np.sin(5 * np.pi * x)**6 + np.cos(500 * np.pi * x)**2 / 10
        return -weights @ peaks


class Ripple25(_CatalogBenchmark):
    """Ripple 25 objective function."""

    name = "Ripple 25 Function"
    latex_formula = r"f(x)=-\sum_i 2^{-2((x_i-0.1)/0.8)^2}\sin^6(5\pi x_i)"
    separable = True
    _default_bounds = (0.0, 1.0)
    _optimal_point = 0.1
    _minimum = -2.0

    def _evaluate(self, x):
        displacement = (x - 0.1) / 0.8
        weights = np.exp2(-2 * displacement**2)
        return -weights @ (np.sin(5 * np.pi * x)**6)


class Rosenbrock(_CatalogBenchmark):
    """Rosenbrock objective function."""

    name = "Rosenbrock Function"
    latex_formula = r"f(x)=\sum_{i=1}^{n-1}[(1-x_i)^2+100(x_{i+1}-x_i^2)^2]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-30.0, 30.0)
    _optimal_point = 1.0

    def _evaluate(self, x):
        return _operator.rosenbrock_func(x)


class RosenbrockModified(_CatalogBenchmark):
    """Modified Rosenbrock objective function."""

    name = "Modified Rosenbrock Function"
    latex_formula = r"f(x)=74+(1-x_1)^2+100(x_2-x_1^2)^2-400e^{-10[(x_1+1)^2+(x_2+1)^2]}"
    _default_bounds = (-2.0, 2.0)
    _optimal_point = (-0.90955374, -0.95057172)
    _minimum = 34.040243106640844

    def _evaluate(self, x):
        displacement = x + 1
        depression = 400 * np.exp(-10 * (displacement @ displacement))
        return 74 + _operator.rosenbrock_func(x) - depression


class RotatedEllipse01(_CatalogBenchmark):
    """Rotated Ellipse 01 objective function."""

    name = "Rotated Ellipse 01 Function"
    latex_formula = r"f(x)=4\|x\|_2^2+(\sqrt{3}x_1-3x_2)^2"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-500.0, 500.0)
    _optimal_point = (0.0, 0.0)

    def _evaluate(self, x):
        first, second = x
        return (np.sqrt(3) * first - 3 * second)**2 + 4 * (x @ x)


class RotatedEllipse02(_CatalogBenchmark):
    """Rotated Ellipse 02 objective function."""

    name = "Rotated Ellipse 02 Function"
    latex_formula = r"f(x)=\tfrac12\left[\|x\|_2^2+(x_1-x_2)^2\right]"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-500.0, 500.0)
    _optimal_point = (0.0, 0.0)

    def _evaluate(self, x):
        first, second = x
        return ((first - second)**2 + x @ x) / 2
