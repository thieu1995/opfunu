#!/usr/bin/env python
# Created by "Thieu" at 17:54, 08/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from pathlib import Path

import numpy as np
import pytest
import opfunu


@pytest.mark.parametrize("class_number", range(1, 30))
def test_cec2017_defaults_follow_original_competition_indices(class_number):
    benchmark = getattr(opfunu.cec_based, f"F{class_number}2017")(ndim=10)
    official_number = class_number if class_number == 1 else class_number + 1
    data = Path(benchmark.support_path)
    shifts = np.loadtxt(data / f"shift_data_{official_number}.txt")[..., :10]
    matrix = np.loadtxt(data / f"M_{official_number}_D10.txt")
    np.testing.assert_array_equal(benchmark.f_shift, shifts)
    np.testing.assert_array_equal(benchmark.f_matrix, matrix)
    assert benchmark.f_bias == benchmark.f_global == 100 * official_number

    if 10 <= class_number <= 19:
        order = np.loadtxt(data / f"shuffle_data_{official_number}_D10.txt", dtype=int)
        np.testing.assert_array_equal(benchmark.f_shuffle, order - 1)


def test_f92017_reported_candidate_is_above_optimum():
    benchmark = opfunu.cec_based.F92017(ndim=10)
    candidate = [28.65134357093416, 79.89267547797499, 55.14337860489706, -57.019180636897296,
                 -41.90935633243056, 73.93139548679916, -99.03857772878108, 66.30462801394798,
                 65.34292892651949, -5.497987795962517]
    assert benchmark.evaluate(candidate) >= benchmark.f_global


@pytest.mark.parametrize("benchmark", [opfunu.cec_based.F172017, opfunu.cec_based.F292017])
def test_cec2017_reported_hybrid_and_composition_are_finite_at_10d(benchmark):
    problem = benchmark(ndim=10)
    candidate = np.random.RandomState(42).uniform(-100, 100, problem.ndim)
    assert np.isfinite(problem.evaluate(candidate))


@pytest.mark.parametrize("class_number, expected_30d, expected_50d", [
    (1, 111912422233.9204, 219217729305.1408),
    (2, 68824117024813.23, 8472635146162.375),
    (3, 27656.8329381729, 106962.7359429607),
    (4, 1209.503367921885, 1576.611988380716),
    (5, 767.4705505442369, 764.0741566503735),
    (6, 1924.056307589168, 3845.873151099075),
    (7, 1358.202657368855, 2065.548987675635),
    (8, 35848.78865955021, 95857.08664837673),
    (9, 13706.00748525727, 21358.50449769536),
    (10, 8891557620.03018, 37359111.52245799),
    (11, 25742547346.78302, 158686574975.61),
    (12, 38873271035.96428, 139134697848.8239),
    (13, 2452756034.764487, 5899978965.319632),
    (14, 4878035247.627872, 42937104380.42043),
    (15, 46119.813076519, 35967.01839434596),
    (16, 470953.5457341809, 6628191.228036604),
    (17, 4086317665.121603, 3419076196.516879),
    (18, 4217484395.018299, 13895277977.32258),
    (19, 4244.125439970758, 6420.630990720923),
    (20, 3240.787006647573, 4331.635424889299),
    (21, 13463.32851304619, 22154.18702016474),
    (22, 8225.704304413761, 10905.94548033009),
    (23, 5641.548418181083, 7963.332237556165),
    (24, 9776.666976386441, 33199.52677327931),
    (25, 17616.5664074944, 38852.80846683679),
    (26, 9732.750864510414, 21780.63304411677),
    (27, 9742.027980439358, 28820.25146654058),
    (28, 3742077.52242932, 26685973.86203211),
    (29, 12143055533.25358, 25987216123.95102),
])
def test_cec2017_matches_competition_reference(class_number, expected_30d, expected_50d):
    # https://github.com/P-N-Suganthan/CEC2017-BoundContrained/blob/master/CEC17_fast_pow-C%2B%2B.zip
    benchmark = getattr(opfunu.cec_based, f"F{class_number}2017")
    for ndim, expected in ((30, expected_30d), (50, expected_50d)):
        problem = benchmark(ndim=ndim)
        candidate = np.arange(1., ndim + 1)
        np.testing.assert_allclose(problem.evaluate(candidate), expected, rtol=2e-10, atol=1e-8)


def test_F12017_results():
    ndim = 30
    problem = opfunu.cec_based.F12017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F22017_results():
    ndim = 30
    problem = opfunu.cec_based.F22017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F32017_results():
    ndim = 30
    problem = opfunu.cec_based.F32017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F42017_results():
    ndim = 30
    problem = opfunu.cec_based.F42017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F52017_results():
    ndim = 30
    problem = opfunu.cec_based.F52017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F62017_results():
    ndim = 30
    problem = opfunu.cec_based.F62017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F72017_results():
    ndim = 30
    problem = opfunu.cec_based.F72017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F82017_results():
    ndim = 30
    problem = opfunu.cec_based.F82017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F92017_results():
    ndim = 30
    problem = opfunu.cec_based.F92017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F102017_results():
    ndim = 30
    problem = opfunu.cec_based.F102017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F112017_results():
    ndim = 30
    problem = opfunu.cec_based.F112017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F122017_results():
    ndim = 30
    problem = opfunu.cec_based.F122017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F132017_results():
    ndim = 30
    problem = opfunu.cec_based.F132017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F142017_results():
    ndim = 30
    problem = opfunu.cec_based.F142017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F152017_results():
    ndim = 30
    problem = opfunu.cec_based.F152017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F162017_results():
    ndim = 30
    problem = opfunu.cec_based.F162017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F172017_results():
    ndim = 30
    problem = opfunu.cec_based.F172017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F182017_results():
    ndim = 30
    problem = opfunu.cec_based.F182017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F192017_results():
    ndim = 30
    problem = opfunu.cec_based.F192017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F202017_results():
    ndim = 30
    problem = opfunu.cec_based.F202017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F212017_results():
    ndim = 30
    problem = opfunu.cec_based.F212017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F222017_results():
    ndim = 30
    problem = opfunu.cec_based.F222017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F232017_results():
    ndim = 30
    problem = opfunu.cec_based.F232017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F242017_results():
    ndim = 30
    problem = opfunu.cec_based.F242017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F252017_results():
    ndim = 30
    problem = opfunu.cec_based.F252017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F262017_results():
    ndim = 30
    problem = opfunu.cec_based.F262017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F272017_results():
    ndim = 30
    problem = opfunu.cec_based.F272017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F282017_results():
    ndim = 30
    problem = opfunu.cec_based.F282017(ndim=ndim)
    x = np.ones(ndim)
    result = problem.evaluate(x)
    assert type(result) == np.float64
    assert isinstance(problem, opfunu.cec_based.CecBenchmark)
    assert isinstance(problem, opfunu.name_based.Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


def test_F292017_results():
    ndim = 30
    problem = opfunu.cec_based.F292017(ndim=ndim)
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
    ndim = 30
    known_failing = []
    all_functions = [x for x in opfunu.get_all_cec_based_functions()
                     if x.__name__[-4:] == '2017' and x.__name__ not in known_failing]
    for function in all_functions:
        problem = function(ndim=ndim)
        x = problem.x_global
        result = problem.evaluate(x)
        assert abs(result - problem.f_global) <= problem.epsilon, f'{function.__name__} Failed Optimal Test'
