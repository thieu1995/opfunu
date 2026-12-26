#!/usr/bin/env python
# Created by "Thieu" at 17:31, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class Parsopoulos(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

        f_{\text{Parsopoulos}}(x) = \cos(x_1)^2 + \sin(x_2)^2

    with :math:`x_i \in [-5, 5]` for :math:`i = 1, 2`.

    *Global optimum*: This function has infinite number of global minima in R2, at points
    :math:`\left(k\frac{\pi}{2}, \lambda \pi \right)`, where :math:`k = \pm1, \pm3, ...` and :math:`\lambda = 0, \pm1, \pm2, ...`

    In the given domain problem, function has 12 global minima all equal to zero.
    """
    name = "Parsopoulos Function"
    latex_formula = r'f_{\text{Parsopoulos}}(x) = \cos(x_1)^2 + \sin(x_2)^2'
    latex_formula_dimension = r'd = n'
    latex_formula_bounds = r'x_i \in [-5, 5]'
    latex_formula_global_optimum = r'f(\pi/2, 0) = 0'
    continuous = True
    linear = False
    convex = True
    unimodal = False
    separable = True

    differentiable = True
    scalable = True
    randomized_term = False
    parametric = False

    modality = False  # Number of ambiguous peaks, unknown # peaks

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_changeable = True
        self.dim_default = 2
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-5., 5.] for _ in range(self.dim_default)]))
        self.f_global = 0.
        self.x_global = np.zeros(self.ndim)
        self.x_global[0] = np.pi / 2

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        return np.cos(x[0]) ** 2.0 + np.sin(x[1]) ** 2.0


class Pathological(_CatalogBenchmark):
    """Pathological objective function."""

    name = "Pathological Function"
    latex_formula = (
        r"f(x)=\sum_{i=1}^{n-1}\left[\frac12-\frac{\cos(2r_i)}{2[1+0.001(x_i-x_{i+1})^4]}\right],"
        r"\quad r_i=\sqrt{100x_i^2+x_{i+1}^2}"
    )
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        left, right = x[:-1], x[1:]
        angle = np.hypot(10 * left, right)
        denominator = 1 + 0.001 * np.power(left - right, 4)
        return np.sum(0.5 - 0.5 * np.cos(2 * angle) / denominator)


class Paviani(_CatalogBenchmark):
    """Paviani objective function."""

    name = "Paviani Function"
    latex_formula = r"f(x)=\sum_i[\log^2(x_i-2)+\log^2(10-x_i)]-\left(\prod_i x_i\right)^{1/5}"
    dim_default = 10
    latex_formula_dimension = r"d = 10"
    _default_bounds = (2.001, 9.999)
    _optimal_point = 9.35026583306938
    _minimum = -45.77846970744627

    def _evaluate(self, x):
        lower_distance = np.log(x - 2)
        upper_distance = np.log(10 - x)
        return lower_distance @ lower_distance + upper_distance @ upper_distance - np.prod(x)**0.2


class Penalty01(_CatalogBenchmark):
    """Penalty 01 objective function."""

    name = "Penalty 01 Function"
    latex_formula = (
        r"f(x)=100\sum_i\max(|x_i|-10,0)^4+\frac{\pi}{30}\left[10s_1+\sum_{i=1}^{n-1}z_i^2(1+10s_{i+1})+z_n^2\right],"
        r"\quad z_i=(x_i+1)/4,\quad s_i=\sin^2(\pi z_i)"
    )
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-50.0, 50.0)
    _optimal_point = -1.0

    def _evaluate(self, x):
        shifted = (x + 1) / 4
        oscillation = np.square(np.sin(np.pi * shifted))
        inner = np.dot(shifted[:-1]**2, 1 + 10 * oscillation[1:])
        boundary_penalty = 100 * np.sum(np.clip(np.abs(x) - 10, 0, None)**4)
        return boundary_penalty + (np.pi / 30) * (10 * oscillation[0] + inner + shifted[-1]**2)


class Penalty02(_CatalogBenchmark):
    """Penalty 02 objective function."""

    name = "Penalty 02 Function"
    latex_formula = (
        r"f(x)=100\sum_i\max(|x_i|-5,0)^4+\frac1{10}\left[10s_1+\sum_{i=1}^{n-1}(x_i-1)^2(1+s_{i+1})"
        r"+(x_n-1)^2[1+\sin^2(2\pi x_n)]\right],\quad s_i=\sin^2(3\pi x_i)"
    )
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-50.0, 50.0)
    _optimal_point = 1.0

    def _evaluate(self, x):
        displacement = np.square(x - 1)
        oscillation = np.square(np.sin(3 * np.pi * x))
        inner = np.dot(displacement[:-1], 1 + oscillation[1:])
        tail = displacement[-1] * (1 + np.sin(2 * np.pi * x[-1])**2)
        boundary_penalty = 100 * np.sum(np.clip(np.abs(x) - 5, 0, None)**4)
        return boundary_penalty + (10 * oscillation[0] + inner + tail) / 10


class PenHolder(_CatalogBenchmark):
    """Pen Holder objective function."""

    name = "Pen Holder Function"
    latex_formula = r"f(x)=-\exp\left[-\frac{e^{-|1-\|x\|_2/\pi|}}{|\cos(x_1)\cos(x_2)|}\right]"
    differentiable = False
    _default_bounds = (-11.0, 11.0)
    _optimal_point = (-9.646167708, 9.646167708)
    _minimum = -0.9635348327265058

    def _evaluate(self, x):
        radial_weight = np.exp(-abs(1 - np.hypot(*x) / np.pi))
        cosine_product = abs(np.cos(x).prod())
        return -np.exp(-radial_weight / cosine_product) if cosine_product else 0.0


class PermFunction01(_CatalogBenchmark):
    """Perm Function 01 objective function."""

    name = "Perm Function 01 Function"
    latex_formula = r"f(x)=\sum_{k=1}^n r_k^2,\quad r_k=\sum_{j=1}^n(j^k+0.5)\left[(x_j/j)^k-1\right]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"

    def _get_default_bounds(self, ndim):
        return np.tile((-ndim, ndim + 1), (ndim, 1)).astype(float)

    def _global_minimum(self):
        return np.arange(1., self.ndim + 1), 0.0

    def _evaluate(self, x):
        positions = np.arange(1., self.ndim + 1)
        exponents = positions[:, np.newaxis]
        residuals = np.sum((positions**exponents + 0.5) * ((x / positions)**exponents - 1), axis=1)
        return residuals @ residuals


class PermFunction02(_CatalogBenchmark):
    """Perm Function 02 objective function."""

    name = "Perm Function 02 Function"
    latex_formula = r"f(x)=\sum_{k=1}^n r_k^2,\quad r_k=\sum_{j=1}^n(j+10)(x_j^k-j^{-k})"
    scalable = True
    latex_formula_dimension = r"d \ge 2"

    def _get_default_bounds(self, ndim):
        return np.tile((-ndim, ndim + 1), (ndim, 1)).astype(float)

    def _global_minimum(self):
        return 1.0 / np.arange(1., self.ndim + 1), 0.0

    def _evaluate(self, x):
        positions = np.arange(1., self.ndim + 1)
        powers = positions[:, np.newaxis]
        residuals = (x**powers - (1 / positions)**powers) @ (positions + 10)
        return residuals @ residuals


class Pinter(_CatalogBenchmark):
    """Cyclic Pinter objective, with the first and last coordinates treated as neighbors."""

    name = "Pinter Function"
    latex_formula = (
        r"f(x)=\sum_i i\left[x_i^2+20\sin^2(A_i)+\log_{10}(1+iB_i^2)\right],"
        r"\quad A_i=x_{i-1}\sin(x_i)+\sin(x_{i+1}),\quad B_i=x_{i-1}^2+3x_{i+1}-2x_i+1-\cos(x_i)"
    )
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-10.0, 10.0)

    def _evaluate(self, x):
        weights = np.arange(1, self.ndim + 1)
        previous, following = np.roll(x, 1), np.roll(x, -1)
        oscillation = previous * np.sin(x) + np.sin(following)
        residual = np.square(previous) + 3 * following - 2 * x + (1 - np.cos(x))
        return weights @ (np.square(x) + 20 * np.sin(oscillation)**2 + np.log10(1 + weights * residual**2))


class Plateau(_CatalogBenchmark):
    """Plateau objective function."""

    name = "Plateau Function"
    latex_formula = r"f(x)=30+\sum_i \lfloor |x_i| \rfloor"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    differentiable = False
    continuous = False
    _default_bounds = (-5.12, 5.12)
    _minimum = 30.0

    def _evaluate(self, x):
        return np.floor(np.abs(x)).sum() + 30


class Powell(_CatalogBenchmark):
    """Powell objective function."""

    name = "Powell Function"
    latex_formula = r"f(x)=(x_1+10x_2)^2+5(x_3-x_4)^2+(x_2-2x_3)^4+10(x_1-x_4)^4"
    dim_default = 4
    latex_formula_dimension = r"d = 4"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-4.0, 5.0)
    _optimal_point = (0.0, 0.0, 0.0, 0.0)

    def _evaluate(self, x):
        first, second, third, fourth = x
        quadratic = (first + 10 * second)**2 + 5 * (third - fourth)**2
        quartic = (second - 2 * third)**4 + 10 * (first - fourth)**4
        return quadratic + quartic


class PowerSum(_CatalogBenchmark):
    """Least-squares fit to four target power sums."""

    name = "Power Sum Function"
    latex_formula = r"f(x)=\sum_{k=1}^4\left(\sum_i x_i^k-b_k\right)^2,\quad b=(8,18,44,114)"
    dim_default = 4
    latex_formula_dimension = r"d = 4"
    _default_bounds = (0.0, 4.0)
    _optimal_point = (1.0, 2.0, 2.0, 3.0)

    def _evaluate(self, x):
        powers = np.arange(1, 5)[:, np.newaxis]
        moments = np.power(x, powers).sum(axis=1)
        return _operator.sphere_func(moments - [8, 18, 44, 114])


class Price01(_CatalogBenchmark):
    """Price 01 objective function."""

    name = "Price 01 Function"
    latex_formula = r"f(x)=\sum_{i=1}^2(|x_i|-5)^2"
    separable = True
    differentiable = False
    _default_bounds = (-500.0, 500.0)
    _optimal_point = (5.0, 5.0)

    def _evaluate(self, x):
        return _operator.sphere_func(np.abs(x) - 5)


class Price02(_CatalogBenchmark):
    """Price 02 objective function."""

    name = "Price 02 Function"
    latex_formula = r"f(x)=1-\tfrac1{10}e^{-\|x\|_2^2}+\sum_i\sin^2(x_i)"
    _default_bounds = (-10.0, 10.0)
    _optimal_point = (0.0, 0.0)
    _minimum = 0.9

    def _evaluate(self, x):
        radius_squared = x @ x
        ripples = np.sin(x)
        return (ripples @ ripples) + (1 - np.exp(-radius_squared) / 10)


class Price03(_CatalogBenchmark):
    """Price 03 objective function."""

    name = "Price 03 Function"
    latex_formula = r"f(x)=[10(x_2-x_1^2)]^2+[6.4(x_2-0.5)^2-(x_1+0.6)]^2"
    _default_bounds = (-5.0, 5.0)
    _optimal_point = (1.0, 1.0)

    def _evaluate(self, x):
        first, second = x
        valley_residual = 10 * (second - first**2)
        circle_residual = 6.4 * (second - 0.5)**2 - (first + 0.6)
        return valley_residual**2 + circle_residual**2


class Price04(_CatalogBenchmark):
    """Price 04 objective function."""

    name = "Price 04 Function"
    latex_formula = r"f(x)=[x_2(2x_1^3-x_2^2)]^2+[6x_1+x_2(1-x_2)]^2"
    _default_bounds = (-50.0, 50.0)
    _optimal_point = (2.0, 4.0)

    def _evaluate(self, x):
        first, second = x
        cubic_residual = second * (2 * first**3 - second**2)
        quadratic_residual = 6 * first + second * (1 - second)
        return cubic_residual**2 + quadratic_residual**2
