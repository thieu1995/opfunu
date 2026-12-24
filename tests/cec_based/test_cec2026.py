import csv
from pathlib import Path

import numpy as np
import pytest

from opfunu import cec_based, get_functions_based_ndim, get_functions_by_classname
from tests.cec_based._generate_cec2026_data import reference_points


def load_reference_values():
    with Path(__file__).with_name("cec2026_reference.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            pid, ndim, instance = (int(row[key]) for key in ("problem", "ndim", "instance"))
            values = [float(row[key]) for key in ("zero", "linspace", "alternating", "near_minimum")]
            yield pytest.param(pid, ndim, instance, values, id=f"F{pid}-d{ndim}-i{instance}")


@pytest.mark.parametrize("pid,ndim,instance,expected", tuple(load_reference_values()))
def test_cec2026_matches_official_evaluator(pid, ndim, instance, expected):
    benchmark = getattr(cec_based, f"F{pid}2026")
    problem = benchmark(ndim=ndim, instance=instance)
    points = reference_points(ndim, problem.x_global)
    values = np.array([problem.evaluate(point) for point in points])
    np.testing.assert_allclose(values, expected, rtol=2e-10, atol=2e-9)
    assert np.all(values >= problem.f_global - problem.epsilon)

    minima = problem.global_minima
    assert minima.shape == (20 if pid <= 8 else 10, ndim)
    assert np.all((problem.lb <= minima) & (minima <= problem.ub))
    np.testing.assert_array_equal(problem.x_global, minima[0])
    np.testing.assert_allclose([problem.evaluate(point) for point in minima], problem.f_global,
                               rtol=0, atol=problem.epsilon)
    assert problem.n_fe == len(points) + len(minima)
    assert problem.max_evals == 20_000 * ndim


def test_cec2026_catalog_and_case_isolation():
    benchmark = cec_based.F12026
    assert get_functions_by_classname("F12026") == [benchmark]
    assert benchmark in get_functions_based_ndim(5)
    assert benchmark not in get_functions_based_ndim(3)

    first = benchmark(ndim=5)
    last = benchmark(ndim=5, instance=15)
    assert first.rotated
    assert not last.rotated
    assert not np.array_equal(first.global_minima, last.global_minima)

    original = first.global_minima
    returned = first.global_minima
    returned[0] = 100
    first.x_global[:] = 100
    np.testing.assert_array_equal(first.global_minima, original)
    np.testing.assert_array_equal(benchmark(ndim=5).x_global, original[0])


def test_cec2026_uses_custom_bounds_without_changing_the_case():
    problem = cec_based.F12026(bounds=([-6.] * 5, [6.] * 5))
    np.testing.assert_array_equal(problem.lb, [-6.] * 5)
    np.testing.assert_array_equal(problem.ub, [6.] * 5)
    assert problem.evaluate([0.] * 5) == cec_based.F12026(ndim=5).evaluate([0.] * 5)


@pytest.mark.parametrize("kwargs", [
    {"ndim": 3},
    {"instance": 0},
    {"instance": 16},
    {"instance": 1.0},
    {"instance": True},
    {"bounds": ([0, 0], [1, 0])},
    {"ndim": 2, "bounds": ([-5.] * 5, [5.] * 5)},
])
def test_cec2026_rejects_invalid_cases(kwargs):
    with pytest.raises(ValueError):
        cec_based.F12026(**kwargs)


@pytest.mark.parametrize("point", [[0.], [[0., 0.]]])
def test_cec2026_rejects_invalid_candidates(point):
    problem = cec_based.F12026(ndim=2)
    with pytest.raises(ValueError):
        problem.evaluate(point)
    assert problem.n_fe == 0
