import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import cec_based, get_cec_based_functions, get_functions_by_classname, get_functions_by_ndim


REFERENCE = {
    row["problem"]: row for row in json.loads(Path(__file__).with_name("cec2025_reference.json").read_text(encoding="utf-8"))
}


@pytest.mark.parametrize("problem_id", range(1, 25), ids=lambda pid: f"F{pid}")
def test_gnbg_ii_matches_official_matlab(problem_id):
    case = REFERENCE[problem_id]
    problem = getattr(cec_based, f"F{problem_id}2025")(ndim=case["ndim"])
    ndim, optimum = problem.ndim, np.asarray(case["optimum"])
    centers = np.atleast_2d(case["centers"])
    axis = np.arange(ndim)
    signs = (-1.) ** axis
    points = np.vstack((
        np.zeros(ndim), np.full(ndim, case["lower"]), np.full(ndim, case["upper"]),
        np.linspace(-95, 78, ndim), 85 * signs, -96 + 3 * ((13 * axis + axis**2) % 63),
        optimum + signs / 8, optimum + signs / 2**22, centers,
    ))

    values = np.array([problem.evaluate(point) for point in points])
    np.testing.assert_allclose(values, case["values"], rtol=2e-12, atol=2e-9)
    np.testing.assert_array_equal(problem.lb, np.full(ndim, case["lower"]))
    np.testing.assert_array_equal(problem.ub, np.full(ndim, case["upper"]))
    np.testing.assert_array_equal(problem.x_global, optimum)
    assert problem.f_global == case["minimum"]
    assert problem.max_evals == case["budget"]
    assert problem.epsilon == case["threshold"]
    assert problem.n_components == len(centers)
    assert np.all(values >= problem.f_global)
    assert problem.n_fe == len(points)

    global_centers = centers[np.atleast_1d(case["is_global"])]
    np.testing.assert_array_equal(problem.global_minima, global_centers)
    np.testing.assert_array_equal([problem.evaluate(point) for point in global_centers],
                                  np.full(len(global_centers), problem.f_global))
    assert problem.evaluate(problem.x_global) == problem.f_global


def test_gnbg_ii_catalog_uses_fixed_dimensions_and_class_metadata():
    benchmark = cec_based.F172025
    assert get_functions_by_classname("F172025") == [benchmark]
    assert benchmark in get_functions_by_ndim(30)
    assert benchmark not in get_functions_by_ndim(29)
    assert benchmark in get_cec_based_functions(ndim=30, unimodal=False, rotated=True)
    assert cec_based.F12025 in get_cec_based_functions(ndim=30, unimodal=True, rotated=False)


@pytest.mark.parametrize("kwargs", [
    {"ndim": 29}, {"ndim": True}, {"bounds": ([-100.] * 29, [100.] * 29)},
    {"bounds": ([0.] * 30, [0.] * 30)},
])
def test_gnbg_ii_validates_dimension_and_bounds(kwargs):
    with pytest.raises(ValueError):
        cec_based.F12025(**kwargs)


@pytest.mark.parametrize("point", [np.zeros(29), np.zeros((1, 30))])
def test_gnbg_ii_invalid_candidates_do_not_count(point):
    problem = cec_based.F12025()
    with pytest.raises(ValueError):
        problem.evaluate(point)
    assert problem.n_fe == 0


def test_gnbg_ii_reuses_official_data_across_independent_instances(monkeypatch):
    from opfunu.cec_based import cec2025
    from opfunu.cec_based._gnbg import _load_problem

    load = np.load
    loaded = []

    def track_load(path, *args, **kwargs):
        loaded.append(path)
        return load(path, *args, **kwargs)

    _load_problem.cache_clear()
    monkeypatch.setattr(np, "load", track_load)
    first = cec2025.F242025()
    second = cec2025.F242025(bounds=([-150.] * 30, [150.] * 30))
    expected = second.global_minima
    first.global_minima[:] = 0.
    first.x_global[:] = 0.
    np.testing.assert_array_equal(first.global_minima, expected)
    np.testing.assert_array_equal(second.global_minima, expected)
    assert second.evaluate(second.x_global) == second.f_global
    np.testing.assert_array_equal(second.lb, np.full(30, -150.))
    assert len(loaded) == 1
