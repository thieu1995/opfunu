import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import lsmop


REFERENCE = json.loads((Path(__file__).parent / "data" / "lsmop_reference.json").read_text(encoding="utf-8"))


def reference_case(case):
    return pytest.param(case, id=f"{case['name']}-{case['variant']}-{case['ndim']}d-{case['n_obj']}obj")


@pytest.mark.parametrize("case", [reference_case(case) for case in REFERENCE])
def test_lsmop_matches_matlab_evaluators(case):
    benchmark = getattr(lsmop, case["name"])
    ndim, n_obj = case["ndim"], case["n_obj"]
    problem = benchmark(ndim=ndim, n_obj=n_obj, nk=case["nk"], variant=case["variant"])
    upper = np.r_[np.ones(n_obj - 1), np.full(ndim - n_obj + 1, 10.)]
    np.testing.assert_array_equal(problem.lb, np.zeros(ndim))
    np.testing.assert_array_equal(problem.ub, upper)

    rows, columns = np.arange(1, 7)[:, None], np.arange(1, ndim + 1)
    fractions = (rows * (13 * columns + 19) + columns**2 + 11 * rows**2) % 63 / 64
    fractions[:3] = np.array([0., 1., 0.5])[:, None]
    candidates = fractions * upper
    result = problem.evaluate_batch_with_constraints(candidates)
    np.testing.assert_allclose(result.F, case["F"], rtol=2e-12, atol=1e-12)
    np.testing.assert_allclose(problem.evaluate_batch(candidates[::-1]), result.F[::-1], atol=1e-12)
    np.testing.assert_allclose(problem.evaluate(candidates[3]), result.F[3], atol=1e-12)
    assert result.G.shape == result.H.shape == (6, 0)
    assert problem.n_fe == 13


@pytest.mark.parametrize("case", [reference_case(case) for case in REFERENCE if case["PF"]])
def test_lsmop_matches_published_fronts(case):
    benchmark = getattr(lsmop, case["name"])
    problem = benchmark(n_obj=2, variant=case["variant"])
    expected = np.asarray(case["PF"])
    if benchmark is lsmop.LSMOP9 and case["variant"] == "original":
        x = expected[:, 0]
        assert np.all((x <= 0.251412) | ((0.631627 <= x) & (x <= 0.859401)))
        np.testing.assert_allclose(expected[:, 1], 4 - x * (1 + np.sin(3 * np.pi * x)), atol=1e-12)
    else:
        actual = problem.pareto_front(len(expected))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert problem.n_fe == 0


@pytest.mark.parametrize("benchmark", [getattr(lsmop, name) for name in lsmop.__all__])
@pytest.mark.parametrize("n_obj", [2, 6])
def test_lsmop_pareto_set_samples_are_feasible_and_on_front(benchmark, n_obj):
    problem = benchmark(n_obj=n_obj)
    decisions = problem.pareto_set(61)
    front = problem.pareto_front(61)
    assert decisions.shape == (61, problem.ndim)
    assert front.shape == (61, n_obj)
    assert np.all((problem.lb <= decisions) & (decisions <= problem.ub))
    assert problem.n_fe == 0
    actual = problem.evaluate_batch(decisions)
    if benchmark in (lsmop.LSMOP3, lsmop.LSMOP6, lsmop.LSMOP7):
        metric = np.sum(actual, axis=1) if benchmark is lsmop.LSMOP3 else np.linalg.norm(actual, axis=1)
        np.testing.assert_allclose(metric, 1, rtol=0, atol=1e-12)
    else:
        np.testing.assert_allclose(actual, front, rtol=0, atol=1e-12)
    if benchmark is lsmop.LSMOP9:
        positions = front[:, :-1]
        assert np.all((positions <= 0.251412) | ((0.631627 <= positions) & (positions <= 0.859401)))
        assert np.all(np.any(positions < 0.25, axis=0) & np.any(positions > 0.64, axis=0))


def test_lsmop_catalog_and_default_grouping():
    original = lsmop.LSMOP1()
    platemo = lsmop.LSMOP1(variant="platemo")
    assert original.ndim == 307
    assert platemo.ndim == 300
    assert {getattr(lsmop, name) for name in lsmop.__all__} <= set(get_multi_objective_functions(ndim=307, n_obj=3))
    assert lsmop.LSMOP1 not in get_multi_objective_functions(ndim=307, n_obj=2)

    points = np.full((2, platemo.ndim), 0.4)
    points[1, -1] = 8.
    values = platemo.evaluate_batch(points)
    np.testing.assert_array_equal(values[0], values[1])


@pytest.mark.parametrize("kwargs,match", [
    ({"ndim": 300}, "ndim must be 307"),
    ({"variant": "platemo", "ndim": 15, "n_obj": 5}, "one variable per subcomponent"),
    ({"variant": "unknown"}, "variant"),
    ({"nk": 0}, "nk"),
    ({"n_obj": 1}, "n_obj"),
])
def test_lsmop_validates_configurations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        lsmop.LSMOP1(**kwargs)
