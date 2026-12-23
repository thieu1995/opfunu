#!/usr/bin/env python
# Created by "Thieu" at 16:37, 12/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import opfunu
import pytest


def test_F12019_results():
    ndim = 9
    problem = opfunu.cec_based.F12019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F22019_results():
    ndim = 16
    problem = opfunu.cec_based.F22019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F32019_results():
    ndim = 18
    problem = opfunu.cec_based.F32019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F42019_results():
    ndim = 10
    problem = opfunu.cec_based.F42019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F52019_results():
    ndim = 10
    problem = opfunu.cec_based.F52019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F62019_results():
    ndim = 10
    problem = opfunu.cec_based.F62019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F72019_results():
    ndim = 10
    problem = opfunu.cec_based.F72019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F82019_results():
    ndim = 10
    problem = opfunu.cec_based.F82019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F92019_results():
    ndim = 10
    problem = opfunu.cec_based.F92019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F102019_results():
    ndim = 10
    problem = opfunu.cec_based.F102019(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_all_optimal_results():
    for index in range(1, 11):
        problem = getattr(opfunu.cec_based, f"F{index}2019")()
        assert problem.f_global == 1.0
        assert problem.evaluate(problem.x_global) == pytest.approx(1.0, abs=1e-8, rel=0)
        assert problem.is_succeed(problem.x_global)


# https://github.com/P-N-Suganthan/CEC2019/blob/master/C%20version.zip
@pytest.mark.parametrize("index, ndim, expected", [
    (1, 9, [66639.85228439857, 3601.2733014424953]),
    (2, 16, [135.15238095238092, 27.295238095238094]),
    (3, 18, [13.711547392148322, 13.642471631115624]),
    (4, 2, [43.2228586350939, 43.70138207231675]),
    (4, 10, [201.45636940376312, 163.42959853731648]),
    (5, 2, [21.147530585173335, 18.649004249622305]),
    (5, 10, [219.688492097815, 231.40906665579513]),
    (6, 2, [2.8657720043776336, 3.3380607124598356]),
    (6, 10, [16.50594891215649, 17.273923449795]),
    (7, 2, [45.337287841848706, 338.0044378512267]),
    (7, 10, [3339.3350172588453, 4549.773565718457]),
    (8, 2, [2.0116328584468826, 2.010430889608716]),
    (8, 10, [5.6296798452570735, 5.909692352685939]),
    (9, 2, [5.65388584361641, 5.741708378056309]),
    (9, 10, [8.059551859222674, 7.360474083499981]),
    (10, 2, [20.62269746656351, 20.59143102996926]),
    (10, 10, [23.01488138635744, 22.604068555633507]),
])
def test_cec2019_matches_reference(index, ndim, expected):
    problem = getattr(opfunu.cec_based, f"F{index}2019")(ndim=ndim)
    candidates = (np.arange(1., ndim + 1), np.linspace(-4., 3.5, ndim))
    results = [problem.evaluate(x) for x in candidates]
    np.testing.assert_allclose(results, expected, rtol=2e-12, atol=1e-8)
