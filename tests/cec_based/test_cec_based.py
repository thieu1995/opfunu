#!/usr/bin/env python
# Created by "Travis" at 10:00, 13/09/2023 ---------%
#       Github: https://github.com/firestrand       %
# --------------------------------------------------%

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from opfunu import cec_based, get_all_cec_based_functions
from opfunu.benchmark import Benchmark


CEC_CLASSES = get_all_cec_based_functions()
TEST_DIMENSIONS = {
    "2005": (10, 10, 10, 10, 10, 11, 30, 30, 30, 30, 30, 30, 30, 30, 35,
             30, 30, 30, 30, 30, 50, 50, 50, 50, 50),
    "2019": (9, 16, 18, 10, 10, 10, 10, 10, 10, 10),
}
SUITE_DIMENSIONS = {
    "2008": 1000, "2010": 1000, "2013": 50, "2014": 50, "2015": 30,
    "2017": 30, "2020": 30, "2021": 10, "2022": 10,
}


def explicit_dimension(benchmark):
    name = benchmark.__name__
    year = name[-4:]
    if year in TEST_DIMENSIONS:
        function_number = int(name[1:-4])
        dimensions = TEST_DIMENSIONS[year]
        if function_number <= len(dimensions):
            return dimensions[function_number - 1]
    return SUITE_DIMENSIONS.get(year)


def test_cec_data_loads_without_pkg_resources(tmp_path):
    source_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=source_root)
    subprocess.run(
        [sys.executable, "-c", "import sys\n"
         "sys.modules['pkg_resources'] = None\n"
         "from opfunu.cec_based import F12022\n"
         "benchmark = F12022(ndim=10)\n"
         "assert benchmark.evaluate(benchmark.x_global) == 300.0\n"],
        cwd=tmp_path, env=env, check=True,
    )


@pytest.mark.parametrize("benchmark, ndim", [
    pytest.param(benchmark, explicit_dimension(benchmark), id=benchmark.__name__)
    for benchmark in CEC_CLASSES
])
def test_cec_evaluation_and_metadata(benchmark, ndim):
    problem = benchmark(ndim=ndim)
    if ndim is None:
        ndim = problem.dim_default
    candidate = np.ones(ndim)
    result = problem.evaluate(candidate)

    assert type(result) is np.float64
    assert isinstance(problem, cec_based.CecBenchmark)
    assert isinstance(problem, Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    if benchmark is cec_based.F72008:
        assert problem.x_global is None and problem.f_global is None
        assert not problem.is_succeed(candidate)
    else:
        assert len(problem.x_global) == ndim


@pytest.mark.parametrize("benchmark", CEC_CLASSES, ids=lambda cls: cls.__name__)
def test_cec_optimum_and_bounded_samples(benchmark):
    problem = benchmark()
    assert problem.ndim == problem.dim_default
    rng = np.random.default_rng(20261223)
    samples = rng.uniform(problem.lb, problem.ub, size=(8, problem.ndim))
    values = np.array([problem.evaluate(x) for x in samples])
    assert np.isfinite(values).all()

    if benchmark is cec_based.F72008:
        return

    assert np.isfinite(problem.f_global)
    assert np.isfinite(problem.x_global).all()
    if problem.bounds_are_constraints:
        assert np.all(problem.x_global >= problem.lb)
        assert np.all(problem.x_global <= problem.ub)

    value = problem.evaluate(problem.x_global)
    assert value == pytest.approx(problem.f_global, abs=problem.epsilon, rel=0)
    assert problem.is_succeed(problem.x_global)
    assert np.all(values >= problem.f_global - problem.epsilon)
