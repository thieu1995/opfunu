import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import cec2009


# Evaluated with cec09.cpp from the organizers' archive at c0ca91f.
_REFERENCE = json.loads((Path(__file__).parent / "data" / "cec2009_reference.json").read_text())
_BENCHMARKS = [getattr(cec2009, name) for name in cec2009.__all__]


@pytest.mark.parametrize("name,case", [
    pytest.param(name, case, id=f"{name}-{case['ndim']}")
    for name, cases in _REFERENCE.items()
    for case in cases
])
def test_matches_competition_evaluator(name, case):
    ndim = case["ndim"]
    problem = getattr(cec2009, name)(ndim)
    ramp = np.linspace(1 / 8, 7 / 8, ndim)
    fractions = np.stack((ramp, 1 - ramp, np.resize([3 / 8, 1 / 4, 3 / 4, 5 / 8], ndim)))
    points = problem.lb + fractions * (problem.ub - problem.lb)
    result = problem.evaluate_batch_with_constraints(points)
    np.testing.assert_allclose(result.F, case["F"], atol=8e-13, rtol=8e-13)
    np.testing.assert_allclose(result.G, -np.asarray(case["C"]), atol=8e-13, rtol=8e-13)
    assert result.H.shape == (len(points), 0)

    np.testing.assert_allclose(problem.evaluate_batch(points), result.F)
    single = problem.evaluate_with_constraints(points[1])
    np.testing.assert_allclose(problem.evaluate(points[1]), single.F)
    np.testing.assert_allclose(single.F, result.F[1])
    np.testing.assert_allclose(single.G, result.G[1])
    assert problem.n_fe == 2 * len(points) + 2


@pytest.mark.parametrize("benchmark", _BENCHMARKS)
@pytest.mark.parametrize("ndim", (10, 30))
def test_pareto_decisions_are_feasible_and_evaluate_to_front(benchmark, ndim):
    problem = benchmark(ndim)
    count = 21 if benchmark in (cec2009.UF5, cec2009.CF1) else 61
    front = problem.pareto_front(61)
    decisions = problem.pareto_set(61)
    assert problem.n_fe == 0
    assert decisions.shape == (count, ndim)
    assert front.shape == (count, problem.n_obj)
    assert np.all((problem.lb <= decisions) & (decisions <= problem.ub))

    result = problem.evaluate_batch_with_constraints(decisions)
    np.testing.assert_allclose(result.F, front)
    assert np.all(result.G <= 2e-12)
    difference = front[:, None] - front[None, :]
    dominates = np.all(difference <= 1e-12, axis=2) & np.any(difference < -1e-12, axis=2)
    assert not np.any(dominates)

    if benchmark in (cec2009.R2_DTLZ2_M5, cec2009.R3_DTLZ3_M5):
        np.testing.assert_allclose(np.linalg.norm(front - 1, axis=1), 1, atol=1e-12, rtol=0)


@pytest.mark.parametrize("benchmark", (cec2009.UF5, cec2009.CF1))
def test_discrete_front_contains_all_21_known_points(benchmark):
    first = np.arange(21) / 20
    np.testing.assert_allclose(benchmark().pareto_front(100), np.column_stack((first, 1 - first)), atol=1e-14)


@pytest.mark.parametrize("benchmark", (cec2009.CF8, cec2009.CF9, cec2009.CF10))
def test_spherical_constraint_is_defined_at_the_pareto_pole(benchmark):
    problem = benchmark()
    apex = problem.pareto_set(11)[np.argmax(problem.pareto_front(11)[:, 2])]
    result = problem.evaluate_with_constraints(apex)
    np.testing.assert_array_equal(result.F, [0, 0, 1])
    np.testing.assert_array_equal(result.G, [0])
    apex[3] += 0.1
    assert problem.evaluate_with_constraints(apex).G[0] == np.inf


def test_wfg_analytic_boundaries_at_zero_distance():
    problem = cec2009.WFG1_M5()
    low, high = problem.pareto_set(2)
    low[:8], high[:8] = 0, problem.ub[:8]
    np.testing.assert_allclose(problem.evaluate_batch([low, high]), [[0, 0, 0, 0, 10], [2, 0, 0, 0, 0]], atol=1e-14)


def test_catalog_filters_cec2009_by_dimension_and_objectives():
    assert set(_REFERENCE) == set(cec2009.__all__)
    assert [cls for cls in get_multi_objective_functions() if cls in _BENCHMARKS] == _BENCHMARKS
    assert [cls for cls in get_multi_objective_functions(ndim=3, n_obj=2) if cls in _BENCHMARKS] == [
        cec2009.UF1, cec2009.UF2, cec2009.UF3, cec2009.UF4, cec2009.UF5, cec2009.UF6, cec2009.UF7,
        cec2009.CF1, cec2009.CF2, cec2009.CF3, cec2009.CF4, cec2009.CF5,
    ]
    assert [cls for cls in get_multi_objective_functions(ndim=5, n_obj=3) if cls in _BENCHMARKS] == [
        cec2009.UF8, cec2009.UF9, cec2009.UF10, cec2009.CF8, cec2009.CF9, cec2009.CF10,
    ]
    assert [cls for cls in get_multi_objective_functions(ndim=11, n_obj=5) if cls in _BENCHMARKS] == [
        cec2009.WFG1_M5,
    ]


@pytest.mark.parametrize("benchmark,ndim", [
    (cec2009.UF1, 2), (cec2009.UF8, 4), (cec2009.CF6, 3),
    (cec2009.R2_DTLZ2_M5, 11), (cec2009.R3_DTLZ3_M5, 11), (cec2009.WFG1_M5, 8),
])
def test_rejects_unsupported_dimensions(benchmark, ndim):
    with pytest.raises(ValueError, match="ndim"):
        benchmark(ndim)
