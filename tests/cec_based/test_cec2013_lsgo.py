import csv
from pathlib import Path

import numpy as np
import pytest

from opfunu import cec_based, get_functions_by_classname, get_functions_by_ndim
from tests.cec_based._generate_cec2013_lsgo_data import LIMITS, POINT_NAMES, PROBLEM_IDS, reference_points


def load_reference_values():
    with Path(__file__).with_name("cec2013_lsgo_reference.csv").open(encoding="utf-8") as file:
        rows = {int(row["problem"]): row for row in csv.DictReader(file)}
    for pid in PROBLEM_IDS:
        row = rows[pid]
        ndim = int(row["ndim"])
        expected = [float(row[key]) for key in POINT_NAMES if row[key]]
        yield pytest.param(pid, ndim, expected, id=f"F{pid}-d{ndim}")


@pytest.mark.parametrize("pid,ndim,expected", tuple(load_reference_values()))
def test_cec2013_lsgo_matches_cpp(pid, ndim, expected):
    benchmark = getattr(cec_based, f"F{pid}2013LSGO")
    problem = benchmark(ndim=ndim)
    assert problem.ndim == (905 if pid in (13, 14) else 1000)
    np.testing.assert_array_equal(problem.lb, np.full(ndim, -LIMITS[pid - 1]))
    np.testing.assert_array_equal(problem.ub, np.full(ndim, LIMITS[pid - 1]))

    points = reference_points(pid, problem.x_global)
    actual = [problem.evaluate(point) for point in points]
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-8)
    assert problem.n_fe == len(points)

    if pid == 14:
        assert problem.x_global is None and problem.f_global is None
        assert not problem.is_succeed(points[0])
    else:
        assert problem.f_global == 0.
        assert actual[-1] == pytest.approx(problem.f_global, abs=1e-8)
        assert problem.is_succeed(problem.x_global)


def test_cec2013_lsgo_fixed_dimensions_and_catalog():
    overlapping = [cec_based.F132013LSGO, cec_based.F142013LSGO]
    for benchmark in overlapping:
        assert get_functions_by_classname(benchmark.__name__) == [benchmark]
        assert benchmark in get_functions_by_ndim(905)
        assert benchmark not in get_functions_by_ndim(1000)
        problem = benchmark()
        with pytest.raises(ValueError, match="requires 905 variables"):
            benchmark(ndim=1000)
        with pytest.raises(ValueError, match="905 variables"):
            benchmark(bounds=([-100.] * 1000, [100.] * 1000))
        with pytest.raises(ValueError, match="905 variables"):
            problem.evaluate(np.zeros(1000))
        with pytest.raises(ValueError, match="one-dimensional candidate"):
            problem.evaluate(np.zeros((905, 1)))
        assert problem.n_fe == 0

    assert cec_based.F122013LSGO in get_functions_by_ndim(1000)
    assert cec_based.F122013LSGO not in get_functions_by_ndim(905)
    assert get_functions_by_classname("F132013") == [cec_based.F132013]


def test_cec2013_lsgo_reuses_data_across_independent_instances(monkeypatch):
    from opfunu.cec_based import cec2013_lsgo

    load = np.load
    loaded = []

    def track_load(path, *args, **kwargs):
        loaded.append(path)
        return load(path, *args, **kwargs)

    cec2013_lsgo._load_problem.cache_clear()
    monkeypatch.setattr(np, "load", track_load)
    first = cec2013_lsgo.F132013LSGO()
    second = cec2013_lsgo.F132013LSGO(bounds=([-150.] * 905, [150.] * 905))
    first.f_shift[:] = 0.
    first.x_global[:] = 0.
    assert len(loaded) == 1
    assert second.evaluate(second.x_global) == 0.
    np.testing.assert_array_equal(second.lb, np.full(905, -150.))
