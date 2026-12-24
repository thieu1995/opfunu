#!/usr/bin/env python
# Created by "Thieu" at 17:32, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from opfunu.benchmark import Benchmark
from opfunu.name_based._catalog import _CatalogBenchmark
from opfunu.utils import operator as _operator


class XinSheYang01(Benchmark):
    r"""
    .. [1]  Jamil, M. & Yang, X.-S. A Literature Survey of Benchmark Functions For Global Optimization Problems
    Int. Journal of Mathematical Modelling and Numerical Optimisation, 2013, 4, 150-194.

    .. math::

         f(x) = \sum_{i=1}^{n} \epsilon_i \lvert x_i \rvert^i

    The variable :math:`\epsilon_i, (i = 1, ..., n)` is a random variable uniformly distributed in :math:`[0, 1]`.

    Here, :math:`n` represents the number of dimensions and :math:`x_i \in [-5, 5]` for :math:`i = 1, ..., n`.

    *Global optimum*: :math:`f(x) = 0` for :math:`x_i = 0` for :math:`i = 1, ..., n`
    """
    name = "Xin-She Yang 1 Function"
    latex_formula = r'f(x) = \sum_{i=1}^{n} \epsilon_i \lvert x_i \rvert^i'
    latex_formula_dimension = r'd = n'
    latex_formula_bounds = r'x_i \in [-10, 10, ..., 10]'
    latex_formula_global_optimum = r'f(0, 0, ...,0) = 1.0'
    continuous = True
    linear = False
    convex = True
    unimodal = False
    separable = True

    differentiable = False
    scalable = True
    randomized_term = False
    parametric = False

    modality = True  # Number of ambiguous peaks, unknown # peaks

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_changeable = True
        self.dim_default = 2
        self.check_ndim_and_bounds(ndim, bounds, np.array([[-5., 5.] for _ in range(self.dim_default)]))
        self.f_global = 0.
        self.x_global = np.zeros(self.ndim)

    def evaluate(self, x, *args):
        self.check_solution(x)
        self.n_fe += 1
        i = np.arange(1.0, self.ndim + 1.0)
        return np.sum(np.random.random(self.ndim) * (np.abs(x) ** i))


class XinSheYang02(_CatalogBenchmark):
    """Xin-She Yang 02 objective function."""

    name = "Xin-She Yang 02 Function"
    latex_formula = r"f(x)=\|x\|_1\exp\left[-\sum_i\sin(x_i^2)\right]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    differentiable = False
    _default_bounds = (-2 * np.pi, 2 * np.pi)

    def _evaluate(self, x):
        radius = np.linalg.norm(x, ord=1)
        return radius * np.exp(-np.sin(np.square(x)).sum())


class XinSheYang03(_CatalogBenchmark):
    """Xin-She Yang 03 objective function."""

    name = "Xin-She Yang 03 Function"
    latex_formula = r"f(x)=\exp\left[-\sum_i(x_i/15)^{10}\right]-2e^{-\|x\|_2^2}\prod_i\cos^2(x_i)"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-20.0, 20.0)
    _minimum = -1.0

    def _evaluate(self, x):
        envelope = np.exp(-np.sum(np.power(x / 15, 10)))
        depression = np.exp(-(x @ x)) * np.prod(np.square(np.cos(x)))
        return envelope - 2 * depression


class XinSheYang04(_CatalogBenchmark):
    """Xin-She Yang 04 objective function."""

    name = "Xin-She Yang 04 Function"
    latex_formula = r"f(x)=\left(\sum_i\sin^2(x_i)-e^{-\|x\|_2^2}\right)\exp\left[-\sum_i\sin^2(\sqrt{|x_i|})\right]"
    scalable = True
    latex_formula_dimension = r"d \ge 2"
    _default_bounds = (-10.0, 10.0)
    _minimum = -1.0

    def _evaluate(self, x):
        oscillation = np.sin(x)
        gaussian = np.exp(-(x @ x))
        attenuation = np.exp(-np.sum(np.square(np.sin(np.sqrt(np.abs(x))))))
        return ((oscillation @ oscillation) - gaussian) * attenuation


class Xor(_CatalogBenchmark):
    """Squared training error of a two-hidden-unit sigmoid network on the XOR truth table."""

    name = "XOR Neural Network Function"
    latex_formula = r"f(x)=\sum_{(u,y)\in D}[\sigma(w^\top\sigma(Wu+b)+c)-y]^2,\quad \sigma(t)=(1+e^{-t})^{-1}"
    dim_default = 9
    latex_formula_dimension = r"d = 9"
    _default_bounds = (-1.0, 1.0)
    _optimal_point = (1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 0.4214571176159054)
    _minimum = 0.9597587570119614

    def _evaluate(self, x):
        predictors = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        targets = np.array([0., 1., 1., 0.])
        hidden_weights = x[:4].reshape(2, 2)
        hidden_biases, output_weights = x[4:6], x[6:8]
        activations = np.exp(-np.logaddexp(0., -(predictors @ hidden_weights.T + hidden_biases)))
        output = np.exp(-np.logaddexp(0., -(activations @ output_weights + x[8])))
        return _operator.sphere_func(output - targets)
