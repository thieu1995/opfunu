#!/usr/bin/env python
# Created by "Thieu" at 17:31, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class TestTubeHolder(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

        f_{\text{TestTubeHolder}}(x) = - 4 \left | {e^{\left|{\cos \left(\frac{1}{200} x_{1}^{2} +
        \frac{1}{200} x_{2}^{2}\right)} \right|}\sin\left(x_{1}\right) \cos\left(x_{2}\right)}\right|

    with :math:`x_i \in [-10, 10]` for :math:`i = 1, 2`.

    *Global optimum*: :math:`f(x) = -10.872299901558` for :math:`x= [-\pi/2, 0]`
    """
    name = "TestTubeHolder Function"
    latex_formula = r'f_{\text{TestTubeHolder}}(x)='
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
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-10., 10.] for _ in range(self.dim_default)]))
        self.f_global = -10.87229990155800
        self.x_global = np.array([-np.pi / 2, 0.0])

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        u = np.sin(x[0]) * np.cos(x[1])
        v = (x[0] ** 2 + x[1] ** 2) / 200
        return -4 * np.abs(u * np.exp(np.abs(np.cos(v))))


class Thurber(_CatalogBenchmark):
    """Cubic rational regression using the NIST StRD Thurber dataset."""

    name = "Thurber Function"
    latex_formula = (
        r"f(x)=\sum_j(a_j-h_j)^2,"
        r"\quad h_j=\frac{x_1+x_2b_j+x_3b_j^2+x_4b_j^3}{1+x_5b_j+x_6b_j^2+x_7b_j^3}"
    )
    dim_default = 7
    latex_formula_dimension = r"d = 7"
    _default_bounds = ((500.0, 2000.0), (500.0, 2000.0), (100.0, 1000.0), (10.0, 150.0), (0.1, 2.0), (0.1, 1.0), (0.0, 0.2))
    _optimal_point = (1288.13968, 1491.0792535, 583.23836877, 75.416644291, 0.96629502864, 0.39797285797, 0.049727297349)
    _minimum = 5642.708239667105
    _observed = np.array([
        80.574, 84.248, 87.264, 87.195, 89.076, 89.608, 89.868, 90.101, 92.405, 95.854, 100.696, 101.06,
        401.672, 390.724, 567.534, 635.316, 733.054, 759.087, 894.206, 990.785, 1090.109, 1080.914,
        1122.643, 1178.351, 1260.531, 1273.514, 1288.339, 1327.543, 1353.863, 1414.509, 1425.208,
        1421.384, 1442.962, 1464.35, 1468.705, 1447.894, 1457.628
    ])
    _predictors = np.array([
        -3.067, -2.981, -2.921, -2.912, -2.84, -2.797, -2.702, -2.699, -2.633, -2.481, -2.363, -2.322,
        -1.501, -1.46, -1.274, -1.212, -1.1, -1.046, -0.915, -0.714, -0.566, -0.545, -0.4, -0.309,
        -0.109, -0.103, 0.01, 0.119, 0.377, 0.79, 0.963, 1.006, 1.115, 1.572, 1.841, 2.047, 2.2
    ])

    def _evaluate(self, x):
        numerator = np.polynomial.polynomial.polyval(self._predictors, x[:4])
        denominator = np.polynomial.polynomial.polyval(self._predictors, np.r_[1, x[4:]])
        return _operator.sphere_func(self._observed - numerator / denominator)


class Treccani(_CatalogBenchmark):
    """Treccani objective function."""

    name = "Treccani Function"
    latex_formula = r"f(x)=[x_1(x_1+2)]^2+x_2^2"
    _default_bounds = (-5.0, 5.0)
    _optimal_point = (-2.0, 0.0)

    def _evaluate(self, x):
        first, second = x
        return (first * (first + 2))**2 + second**2


class Trefethen(_CatalogBenchmark):
    """Trefethen objective function."""

    name = "Trefethen Function"
    latex_formula = (
        r"f(x)=\tfrac14\|x\|_2^2+e^{\sin(50x_1)}-\sin[10(x_1+x_2)]"
        r"+\sin(60e^{x_2})+\sin(70\sin x_1)+\sin(\sin(80x_2))"
    )
    _default_bounds = (-10.0, 10.0)
    _optimal_point = (-0.02440307923, 0.2106124261)
    _minimum = -3.3068686474

    def _evaluate(self, x):
        first, second = x
        baseline = (x @ x) / 4
        across_axes = np.exp(np.sin(50 * first)) - np.sin(10 * first + 10 * second)
        along_first = np.sin(70 * np.sin(first))
        along_second = np.sin(60 * np.exp(second)) + np.sin(np.sin(80 * second))
        return baseline + across_axes + along_first + along_second


class Trid(_CatalogBenchmark):
    """Tridiagonal quadratic benchmark with a dimension-dependent solution."""

    name = "Trid Function"
    latex_formula = r"f(x)=\|x-\mathbf{1}\|_2^2-\sum_{i=1}^{n-1}x_i x_{i+1}"
    dim_default = 6
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False

    def _get_default_bounds(self, ndim):
        limit = 20 if ndim == 6 else ndim**2
        return np.tile((-limit, limit), (ndim, 1)).astype(float)

    def _global_minimum(self):
        indices = np.arange(1., self.ndim + 1)
        point = indices * (self.ndim + 1 - indices)
        return point, -self.ndim * (self.ndim + 4) * (self.ndim - 1) / 6

    def _evaluate(self, x):
        displacement = x - 1
        return displacement @ displacement - x[1:] @ x[:-1]


class Trigonometric01(_CatalogBenchmark):
    """Trigonometric 01 objective function."""

    name = "Trigonometric 01 Function"
    latex_formula = r"f(x)=\sum_{i=1}^n(A+iB)^2,\quad A=\sum_j[1-\cos(x_j)],\quad B=\sum_j[\sin(x_j)+\cos(x_j)-1]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (0.0, np.pi)

    def _evaluate(self, x):
        difference = 1 - np.cos(x)
        weights = np.arange(1, self.ndim + 1)
        residual = difference.sum() + weights * (np.sin(x) - difference).sum()
        return residual @ residual


class Trigonometric02(_CatalogBenchmark):
    """Trigonometric 02 objective function."""

    name = "Trigonometric 02 Function"
    latex_formula = r"f(x)=1+\sum_i [z_i+8\sin^2(7z_i)+6\sin^2(14z_i)],\quad z_i=(x_i-0.9)^2"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-500.0, 500.0)
    _optimal_point = 0.9
    _minimum = 1.0

    def _evaluate(self, x):
        displacement = np.square(x - 0.9)
        phase = 7 * displacement
        return 1 + np.sum(displacement + 8 * np.sin(phase)**2 + 6 * np.sin(2 * phase)**2)


class Tripod(_CatalogBenchmark):
    """Tripod objective function."""

    name = "Tripod Function"
    latex_formula = (
        r"f(x)=\begin{cases}|x_1|+|x_2+50|,&x_2<0,\\"
        r"1+|x_1+50|+|x_2-50|,&x_2\ge0,\ x_1<0,\\"
        r"2+|x_1-50|+|x_2-50|,&x_2\ge0,\ x_1\ge0.\end{cases}"
    )
    differentiable = False
    continuous = False
    _default_bounds = (-100.0, 100.0)
    _optimal_point = (0.0, -50.0)

    def _evaluate(self, x):
        first, second = x
        if second < 0:
            return abs(first) + abs(second + 50)
        if first < 0:
            return 1 + abs(first + 50) + abs(second - 50)
        return 2 + abs(first - 50) + abs(second - 50)
