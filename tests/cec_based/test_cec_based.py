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
from opfunu import (
    cec_based, get_all_cec_based_functions, get_cec_based_functions,
    get_functions_based_ndim, get_functions_by_ndim,
)
from opfunu.benchmark import Benchmark


CEC_CLASSES = get_all_cec_based_functions()
UNKNOWN_OPTIMA = {cec_based.F72008, cec_based.F142013LSGO}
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


def test_cec_loads_each_data_file_once_and_keeps_instances_independent(monkeypatch, tmp_path):
    loadtxt = np.loadtxt
    loaded = []

    def track_load(path, *args, **kwargs):
        loaded.append(path)
        return loadtxt(path, *args, **kwargs)

    shift_file = tmp_path / "shift.txt"
    matrix_file = tmp_path / "matrix2.txt"
    np.savetxt(shift_file, [12., -3.])
    np.savetxt(matrix_file, np.eye(2))
    monkeypatch.setattr(cec_based.CecBenchmark, "make_support_data_path",
                        lambda self, _: setattr(self, "support_path", tmp_path))
    monkeypatch.setattr(np, "loadtxt", track_load)

    first = cec_based.F12017(2, f_shift="shift", f_matrix="matrix")
    second = cec_based.F12017(2, f_shift="shift", f_matrix="matrix")
    first.f_shift[0] = 100
    first.f_matrix[0, 0] = 100
    np.testing.assert_array_equal(second.f_shift, [12., -3.])
    np.testing.assert_array_equal(second.f_matrix, np.eye(2))
    assert loaded == [shift_file.resolve(), matrix_file.resolve()]

    shift_file.write_text("200 0\n")
    third = cec_based.F12017(2, f_shift="shift", f_matrix="matrix")
    np.testing.assert_array_equal(third.f_shift, [200., 0.])
    assert loaded == [shift_file.resolve(), matrix_file.resolve(), shift_file.resolve()]


@pytest.mark.parametrize("lookup", [get_cec_based_functions, get_functions_based_ndim])
def test_dimension_lookup_filters_cec_without_reading_data(lookup, monkeypatch):
    def unexpected_read(*args, **kwargs):
        pytest.fail("Dimension lookup should not read benchmark data")

    monkeypatch.setattr(cec_based.CecBenchmark, "_load_numeric_data", unexpected_read)

    two = lookup(ndim=2)
    assert cec_based.F12017 in two
    assert cec_based.F282017 not in two
    assert cec_based.F12019 not in two
    assert cec_based.F42010 not in lookup(ndim=99)

    hundred = lookup(ndim=100)
    assert cec_based.F42010 in hundred
    assert cec_based.F12022 not in hundred

    nine = lookup(ndim=9)
    assert cec_based.F12019 in nine
    assert cec_based.F12017 not in nine
    assert cec_based.F12017 not in lookup(ndim=999)


def test_grouped_cec_benchmark_accepts_a_smaller_custom_group(monkeypatch):
    with pytest.raises(ValueError, match="at least twice m_group"):
        cec_based.F42010(ndim=20)
    monkeypatch.setattr(np.random, "seed", lambda _: None)
    problem = cec_based.F42010(ndim=20, m_group=10)
    assert problem.is_ndim_compatible(20)
    assert not problem.is_ndim_compatible(19)
    assert problem.evaluate(problem.x_global) == 0


def test_fixed_dimension_lookup_does_not_load_cec_data(monkeypatch):
    def unexpected_read(*args, **kwargs):
        pytest.fail("Fixed dimension lookup should not read benchmark data")

    monkeypatch.setattr(cec_based.CecBenchmark, "_load_numeric_data", unexpected_read)
    matches = get_functions_by_ndim(9)
    assert cec_based.F12019 in matches
    assert cec_based.F12017 not in matches


@pytest.mark.parametrize("kwargs", [
    {"ndim": 3},
    {"bounds": ([-100.] * 3, [100.] * 3)},
])
def test_unsupported_cec_dimension_raises_value_error(kwargs):
    with pytest.raises(ValueError, match=r"F12017 supports only ndim"):
        cec_based.F12017(**kwargs)


def test_missing_cec_matrix_raises_file_not_found():
    with pytest.raises(FileNotFoundError, match="missing_matrix10.txt"):
        cec_based.F12017(ndim=10, f_matrix="missing_matrix")


def test_f72008_preserves_the_global_random_state():
    problem = cec_based.F72008(ndim=10)
    candidate = np.linspace(-0.2, 0.2, problem.ndim)
    state = np.random.get_state()

    result = problem.evaluate(candidate)
    assert result == pytest.approx(-12622.848848318352, rel=1e-13)
    assert problem.evaluate(candidate) == result
    np.testing.assert_equal(np.random.get_state(), state)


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
    if benchmark in UNKNOWN_OPTIMA:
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

    if benchmark in UNKNOWN_OPTIMA:
        return

    assert np.isfinite(problem.f_global)
    assert np.isfinite(problem.x_global).all()
    if problem.bounds_are_constraints:
        assert np.all(problem.x_global >= problem.lb)
        assert np.all(problem.x_global <= problem.ub)

    if benchmark is cec_based.F232026GNBG:
        return

    value = problem.evaluate(problem.x_global)
    assert value == pytest.approx(problem.f_global, abs=problem.epsilon, rel=0)
    assert problem.is_succeed(problem.x_global)
    assert np.all(values >= problem.f_global - problem.epsilon)
