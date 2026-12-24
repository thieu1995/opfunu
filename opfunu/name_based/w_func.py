#!/usr/bin/env python
# Created by "Thieu" at 17:32, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class Watson(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

         f(x) = \sum_{i=0}^{29} \left\{\sum_{j=0}^4 ((j + 1)a_i^j x_{j+1}) - \left[ \sum_{j=0}^5 a_i^j x_{j+1} \right ]^2 - 1 \right\}^2 + x_1^2

    Where, in this exercise, :math:`a_i = i/29`. with :math:`x_i \in [-5, 5]` for :math:`i = 1, ..., 6`.

    *Global optimum*: :math:`f(x) = 0.002288` for :math:`x = [-0.0158, 1.012, -0.2329, 1.260, -1.513, 0.9928]`
    """
    name = "Watson Function"
    latex_formula = r'f(x) = \sum_{i=0}^{29} \left\{\sum_{j=0}^4 ((j + 1)a_i^j x_{j+1}) - \left[ \sum_{j=0}^5 a_i^j x_{j+1} \right ]^2 - 1 \right\}^2 + x_1^2'
    latex_formula_dimension = r'd = n'
    latex_formula_bounds = r'x_i \in [-10, 10, ..., 10]'
    latex_formula_global_optimum = r'f(0, 0, ...,0) = 1.0'
    continuous = True
    linear = False
    convex = True
    unimodal = True
    separable = False

    differentiable = True
    scalable = False
    randomized_term = False
    parametric = False

    modality = True  # Number of ambiguous peaks, unknown # peaks

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_changeable = False
        self.dim_default = 6
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-5., 5.] for _ in range(self.dim_default)]))
        self.f_global = 0.002288
        self.x_global = np.array([-0.0158, 1.012, -0.2329, 1.260, -1.513, 0.9928])

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        i = np.atleast_2d(np.arange(30.)).T
        a = i / 29.
        j = np.arange(5.)
        k = np.arange(6.)
        t1 = np.sum((j + 1) * a ** j * x[1:], axis=1)
        t2 = np.sum(a ** k * x, axis=1)
        inner = (t1 - t2 ** 2 - 1) ** 2
        return np.sum(inner) + x[0] ** 2


class Wavy(_CatalogBenchmark):
    """Wavy objective function."""

    name = "Wavy Function"
    latex_formula = r"f(x)=1-\tfrac1n\sum_i e^{-x_i^2/2}\cos(10 x_i)"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-np.pi, np.pi)

    def _evaluate(self, x):
        weighted_cosines = np.cos(10 * x) * np.exp(-np.square(x) / 2)
        return 1 - weighted_cosines.mean()


class WayburnSeader01(_CatalogBenchmark):
    """Wayburn Seader 01 objective function."""

    name = "Wayburn Seader 01 Function"
    latex_formula = r"f(x)=(x_1^6+x_2^4-17)^2+(2x_1+x_2-4)^2"
    _default_bounds = (-5.0, 5.0)
    _optimal_point = (1.0, 2.0)

    def _evaluate(self, x):
        first, second = x
        power_residual = first**6 + second**4 - 17
        line_residual = 2 * first + second - 4
        return power_residual**2 + line_residual**2


class WayburnSeader02(_CatalogBenchmark):
    """Wayburn Seader 02 objective function."""

    name = "Wayburn Seader 02 Function"
    latex_formula = r"f(x)=[1.613-4\|x-(0.3125,1.625)\|_2^2]^2+(x_2-1)^2"
    _default_bounds = (-500.0, 500.0)
    _optimal_point = (0.20013897472881403, 1.0)

    def _evaluate(self, x):
        displacement = x - [0.3125, 1.625]
        ellipse_residual = 1.613 - 4 * (displacement @ displacement)
        return ellipse_residual**2 + (x[1] - 1)**2


class Weierstrass(_CatalogBenchmark):
    """Weierstrass objective function."""

    name = "Weierstrass Function"
    latex_formula = r"f(x)=\sum_i[g(x_i)-g(0)],\quad g(t)=\sum_{k=0}^{20}2^{-k}\cos[2\pi\,3^k(t+1/2)]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    differentiable = False
    _default_bounds = (-0.5, 0.5)

    def _evaluate(self, x):
        return _operator.weierstrass_func(x)


class Whitley(_CatalogBenchmark):
    """Whitley objective function."""

    name = "Whitley Function"
    latex_formula = r"f(x)=\sum_{i,j}[q_{ij}^2/4000+1-\cos(q_{ij})],\quad q_{ij}=100(x_i^2-x_j)+(1-x_j)^2"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-10.24, 10.24)
    _optimal_point = 1.0

    def _evaluate(self, x):
        difference = np.subtract.outer(x**2, x)
        terms = 100 * difference + np.square(1 - x)[np.newaxis, :]
        return np.sum(np.square(terms) / 4000 + (1 - np.cos(terms)))


class Wolfe(_CatalogBenchmark):
    """Wolfe objective function."""

    name = "Wolfe Function"
    latex_formula = r"f(x)=\tfrac43(x_1^2+x_2^2-x_1x_2)^{3/4}+x_3"
    dim_default = 3
    latex_formula_dimension = r"d = 3"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (0.0, 2.0)

    def _evaluate(self, x):
        first, second, third = x
        radial_squared = ((first - second)**2 + first**2 + second**2) / 2
        return 4 * radial_squared**0.75 / 3 + third
