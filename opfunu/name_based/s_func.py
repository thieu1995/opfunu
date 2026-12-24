#!/usr/bin/env python
# Created by "Thieu" at 17:31, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class Salomon(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

        f_{\text{Salomon}}(x) = 1 - \cos \left (2 \pi \sqrt{\sum_{i=1}^{n} x_i^2} \right) + 0.1 \sqrt{\sum_{i=1}^n x_i^2}


    Here, :math:`n` represents the number of dimensions and :math:`x_i \in [-100, 100]` for :math:`i = 1, ..., n`.

    *Global optimum*: :math:`f(x) = 0` for :math:`x_i = 0` for :math:`i = 1, ..., n`
    """
    name = "Salomon Function"
    latex_formula = r'f_{\text{Salomon}}(x) = 1 - \cos \left (2 \pi \sqrt{\sum_{i=1}^{n} x_i^2} \right) + 0.1 \sqrt{\sum_{i=1}^n x_i^2}'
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
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-100., 100.] for _ in range(self.dim_default)]))
        self.f_global = 0.
        self.x_global = np.zeros(self.ndim)

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        u = np.sqrt(np.sum(x ** 2))
        return 1 - np.cos(2 * np.pi * u) + 0.1 * u


class Sargan(_CatalogBenchmark):
    """Sargan objective function."""

    name = "Sargan Function"
    latex_formula = r"f(x)=n\left[\tfrac35\|x\|_2^2+\tfrac25\left(\sum_i x_i\right)^2\right]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        norm_squared = x @ x
        coordinate_sum = x.sum()
        return self.ndim * (0.6 * norm_squared + 0.4 * coordinate_sum**2)


class Schaffer01(_CatalogBenchmark):
    """Schaffer 01 objective function."""

    name = "Schaffer 01 Function"
    latex_formula = r"f(x)=\tfrac12-\frac{\cos(2r)}{2(1+0.001r)^2},\quad r=x_1^2+x_2^2"
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        radius_squared = x @ x
        return 0.5 - np.cos(2 * radius_squared) / (2 * (1 + 0.001 * radius_squared)**2)


class Schaffer02(_CatalogBenchmark):
    """Schaffer 02 objective function."""

    name = "Schaffer 02 Function"
    latex_formula = r"f(x)=\tfrac12-\frac{\cos[2(x_1^2-x_2^2)]}{2[1+0.001(x_1^2+x_2^2)]^2}"
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        first, second = np.square(x)
        scale = (1 + (first + second) / 1000)**2
        return 0.5 - np.cos(2 * (first - second)) / (2 * scale)


class Schaffer03(_CatalogBenchmark):
    """Schaffer 03 objective function."""

    name = "Schaffer 03 Function"
    latex_formula = r"f(x)=\tfrac12-\frac{\cos[2\cos(x_1^2-x_2^2)]}{2[1+0.001(x_1^2+x_2^2)]^2}"
    differentiable = False
    _default_bounds = (-100.0, 100.0)
    _optimal_point = (0.0, 1.2531149632354555)
    _minimum = 0.001566854526004302

    def _evaluate(self, x):
        first, second = np.square(x)
        scale = (1 + (first + second) / 1000)**2
        angle = np.cos(first - second)
        return 0.5 - np.cos(2 * angle) / (2 * scale)


class Schaffer04(_CatalogBenchmark):
    """Schaffer 04 objective function."""

    name = "Schaffer 04 Function"
    latex_formula = r"f(x)=\tfrac12+\frac{\cos[2\sin(x_1^2-x_2^2)]}{2[1+0.001(x_1^2+x_2^2)]^2}"
    differentiable = False
    _default_bounds = (-100.0, 100.0)
    _optimal_point = (0.0, 1.2531318336770179)
    _minimum = 0.29257863203598056

    def _evaluate(self, x):
        first, second = np.square(x)
        scale = (1 + (first + second) / 1000)**2
        angle = np.sin(first - second)
        return 0.5 + np.cos(2 * angle) / (2 * scale)


class Schwefel01(_CatalogBenchmark):
    """Schwefel 01 objective function."""

    name = "Schwefel 01 Function"
    latex_formula = r"f(x)=\|x\|_2^{2\sqrt{\pi}}"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        return np.linalg.norm(x)**(2 * np.sqrt(np.pi))


class Schwefel02(_CatalogBenchmark):
    """Schwefel 02 objective function."""

    name = "Schwefel 02 Function"
    latex_formula = r"f(x)=\sum_i p_i^2,\quad p_i=\sum_{j=1}^i x_j"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        partial_sums = np.add.accumulate(x)
        return partial_sums @ partial_sums


class Schwefel04(_CatalogBenchmark):
    """Schwefel 04 objective function."""

    name = "Schwefel 04 Function"
    latex_formula = r"f(x)=\sum_i[(1-x_i)^2+(x_i^2-x_1)^2]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (0.0, 10.0)
    _optimal_point = 1.0

    def _evaluate(self, x):
        target_residuals = x - 1
        coupling_residuals = np.square(x) - x[0]
        return target_residuals @ target_residuals + coupling_residuals @ coupling_residuals


class Schwefel06(_CatalogBenchmark):
    """Schwefel 06 objective function."""

    name = "Schwefel 06 Function"
    latex_formula = r"f(x)=\max\{|x_1+2x_2-7|,\ |2x_1+x_2-5|\}"
    convex = True
    unimodal = True
    modality = False
    differentiable = False
    _default_bounds = (-100.0, 100.0)
    _optimal_point = (1.0, 3.0)

    def _evaluate(self, x):
        first, second = x
        return max(abs(first + 2 * second - 7), abs(2 * first + second - 5))


class Schwefel20(_CatalogBenchmark):
    """Schwefel 20 objective function."""

    name = "Schwefel 20 Function"
    latex_formula = r"f(x)=\|x\|_1"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    separable = True
    differentiable = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        return np.linalg.norm(x, ord=1)


class Schwefel21(_CatalogBenchmark):
    """Schwefel 21 objective function."""

    name = "Schwefel 21 Function"
    latex_formula = r"f(x)=\|x\|_\infty"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    differentiable = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        return np.linalg.norm(x, ord=np.inf)


class Schwefel22(_CatalogBenchmark):
    """Schwefel 22 objective function."""

    name = "Schwefel 22 Function"
    latex_formula = r"f(x)=\|x\|_1+\prod_i |x_i|"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    differentiable = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        absolute_coordinates = np.abs(x)
        return absolute_coordinates.sum() + absolute_coordinates.prod()


class Schwefel26(_CatalogBenchmark):
    """Schwefel 26 objective function."""

    name = "Schwefel 26 Function"
    latex_formula = r"f(x)=418.9828872724338\,n-\sum_i x_i\sin(\sqrt{|x_i|})"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-500.0, 500.0)
    _optimal_point = 420.9687462275036

    def _evaluate(self, x):
        rewards = np.sin(np.sqrt(np.abs(x)))
        return 418.9828872724338 * self.ndim - x @ rewards


class Schwefel36(_CatalogBenchmark):
    """Schwefel 36 objective function."""

    name = "Schwefel 36 Function"
    latex_formula = r"f(x)=2x_1x_2(x_1+x_2-36)"
    _default_bounds = (0.0, 500.0)
    _optimal_point = (12.0, 12.0)
    _minimum = -3456.0

    def _evaluate(self, x):
        first, second = x
        return 2 * first * second * (first + second - 36)


class _Shekel(_CatalogBenchmark):
    dim_default = 4
    latex_formula_dimension = r"d = 4"
    latex_formula = r"f(x)=-\sum_{j=1}^{m}\frac{1}{\|x-a_j\|_2^2+c_j}"
    _default_bounds = (0.0, 10.0)
    _centers = np.array([
        [4., 4., 4., 4.],
        [1., 1., 1., 1.],
        [8., 8., 8., 8.],
        [6., 6., 6., 6.],
        [3., 7., 3., 7.],
        [2., 9., 2., 9.],
        [5., 5., 3., 3.],
        [8., 1., 8., 1.],
        [6., 2., 6., 2.],
        [7., 3.6, 7., 3.6],
    ])
    _offsets = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])

    def _evaluate(self, x):
        displacements = x - self._centers[:self._term_count]
        squared_distances = np.einsum("ij,ij->i", displacements, displacements)
        return -np.reciprocal(squared_distances + self._offsets[:self._term_count]).sum()


class Shekel05(_Shekel):
    """Shekel 05 objective function."""

    name = "Shekel 05 Function"
    _term_count = 5
    _optimal_point = (4.00003715092, 4.00013327435, 4.00003714871, 4.0001332742)
    _minimum = -10.1531996791


class Shekel07(_Shekel):
    """Shekel 07 objective function."""

    name = "Shekel 07 Function"
    _term_count = 7
    _optimal_point = (4.00057291078, 4.0006893679, 3.99948971076, 3.99960615785)
    _minimum = -10.4029405668


class Shekel10(_Shekel):
    """Shekel 10 objective function."""

    name = "Shekel 10 Function"
    _term_count = 10
    _optimal_point = (4.000746537726627, 4.000592923462141, 3.999663394168097, 3.9995098017834123)
    _minimum = -10.536409816692023


class Shubert01(_CatalogBenchmark):
    """Shubert 01 objective function."""

    name = "Shubert 01 Function"
    latex_formula = r"f(x)=\prod_i g(x_i),\quad g(t)=\sum_{j=1}^5j\cos[(j+1)t+j]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-10.0, 10.0)

    def _global_minimum(self):
        point = np.full(self.ndim, -7.083506413463402)
        point[0] = 4.858056874057588
        return point, self._evaluate(point)

    def _evaluate(self, x):
        harmonics = np.arange(1, 6)
        angles = np.outer(x, harmonics + 1) + harmonics
        return np.prod(np.cos(angles) @ harmonics)


class Shubert03(_CatalogBenchmark):
    """Shubert 03 objective function."""

    name = "Shubert 03 Function"
    latex_formula = r"f(x)=-\sum_i\sum_{j=1}^5j\sin[(j+1)x_i+j]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-10.0, 10.0)

    def _global_minimum(self):
        point = np.full(self.ndim, 5.791794437)
        return point, self._evaluate(point)

    def _evaluate(self, x):
        harmonics = np.arange(1, 6)
        angles = np.outer(x, harmonics + 1) + harmonics
        return -(np.sin(angles) @ harmonics).sum()


class Shubert04(_CatalogBenchmark):
    """Shubert 04 objective function."""

    name = "Shubert 04 Function"
    latex_formula = r"f(x)=-\sum_i\sum_{j=1}^5j\cos[(j+1)x_i+j]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-10.0, 10.0)

    def _global_minimum(self):
        point = np.full(self.ndim, -7.083506413463402)
        return point, self._evaluate(point)

    def _evaluate(self, x):
        harmonics = np.arange(1, 6)
        angles = np.outer(x, harmonics + 1) + harmonics
        return -(np.cos(angles) @ harmonics).sum()


class SineEnvelope(_CatalogBenchmark):
    """Sine Envelope objective function."""

    name = "Sine Envelope Function"
    latex_formula = (
        r"f(x)=\sum_{i=1}^{n-1}\left[\frac12-\frac{\cos(2r_i)}{2(1+0.001r_i^2)^2}\right],"
        r"\quad r_i=\sqrt{x_i^2+x_{i+1}^2}"
    )
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        radii = np.hypot(x[:-1], x[1:])
        envelope = (1 + 0.001 * radii**2)**2
        return np.sum(0.5 - 0.5 * np.cos(2 * radii) / envelope)


class Sodp(_CatalogBenchmark):
    """Sum of Different Powers objective function."""

    name = "Sum of Different Powers Function"
    latex_formula = r"f(x)=\sum_{i=1}^n |x_i|^{i+1}"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    separable = True
    _default_bounds = (-1.0, 1.0)

    def _evaluate(self, x):
        exponents = np.arange(2, self.ndim + 2)
        return np.power(np.abs(x), exponents).sum()


class Sphere(_CatalogBenchmark):
    """Sphere objective function."""

    name = "Sphere Function"
    latex_formula = r"f(x)=\|x\|_2^2"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    separable = True
    _default_bounds = (-5.12, 5.12)

    def _evaluate(self, x):
        return _operator.sphere_func(x)


class Step(_CatalogBenchmark):
    """Step objective function."""

    name = "Step Function"
    latex_formula = r"f(x)=\sum_i \lfloor |x_i| \rfloor"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    differentiable = False
    continuous = False
    _default_bounds = (-100.0, 100.0)

    def _evaluate(self, x):
        return np.floor(np.abs(x)).sum()


class Step2(_CatalogBenchmark):
    """Step 2 objective function."""

    name = "Step 2 Function"
    latex_formula = r"f(x)=\sum_i \left(\tfrac12+\lfloor x_i\rfloor\right)^2"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    differentiable = False
    continuous = False
    _default_bounds = (-100.0, 100.0)

    def _global_minimum(self):
        return np.full(self.ndim, 0.5), 0.25 * self.ndim

    def _evaluate(self, x):
        steps = np.floor(x) + 0.5
        return steps @ steps


class Stochastic(_CatalogBenchmark):
    """Weighted absolute deviations with independent uniform weights at each evaluation."""

    name = "Stochastic Function"
    latex_formula = r"f(x)=\sum_{i=1}^n u_i|x_i-i^{-1}|,\quad u_i\sim \mathrm{Uniform}(0,1)"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    convex = True
    unimodal = True
    modality = False
    separable = True
    differentiable = False
    randomized_term = True
    _default_bounds = (-5.0, 5.0)

    def _global_minimum(self):
        return 1.0 / np.arange(1., self.ndim + 1), 0.0

    def _evaluate(self, x):
        target = np.reciprocal(np.arange(1., self.ndim + 1))
        weights = np.random.uniform(0., 1., size=x.shape)
        return weights @ np.abs(x - target)


class StretchedV(_CatalogBenchmark):
    """Stretched V objective function."""

    name = "Stretched V Function"
    latex_formula = r"f(x)=\sum_{i=1}^{n-1}\sqrt{r_i}\sin^2(1+50r_i^{1/5}),\quad r_i=\sqrt{x_i^2+x_{i+1}^2}"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    differentiable = False
    _default_bounds = (-10, 10)

    def _evaluate(self, x):
        radii = np.hypot(x[:-1], x[1:])
        oscillations = np.sin(1 + 50 * radii**0.2)
        return np.sqrt(radii) @ np.square(oscillations)


class StyblinskiTang(_CatalogBenchmark):
    """Styblinski-Tang objective function."""

    name = "Styblinski-Tang Function"
    latex_formula = r"f(x)=\tfrac12\sum_i (x_i^4-16x_i^2+5x_i)"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    separable = True
    _default_bounds = (-5.0, 5.0)

    def _global_minimum(self):
        return np.full(self.ndim, -2.90353402777118), -39.16616570377142 * self.ndim

    def _evaluate(self, x):
        polynomial = np.polynomial.polynomial.polyval(x, [0, 5, -16, 0, 1])
        return polynomial.sum() / 2
