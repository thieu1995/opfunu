import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import cec2018


# PlatEMO v1.6.1 MaF evaluators at f1831555098417abd2dc4927158e96227da4a6d2.
_REFERENCE = json.loads((Path(__file__).parent / "data" / "cec2018_maf_reference.json").read_text())
_BENCHMARKS = [getattr(cec2018, name) for name in cec2018.__all__]


@pytest.mark.parametrize("case", [
    pytest.param(case, id=f"{case['name']}-{case['n_obj']}obj") for case in _REFERENCE
])
def test_matches_platemo_maf_evaluator(case):
    name, ndim, n_obj = case["name"], case["ndim"], case["n_obj"]
    problem = getattr(cec2018, name)(n_obj=n_obj)
    assert problem.ndim == ndim

    row, col = np.arange(1, 5)[:, None], np.arange(1, ndim + 1)
    fractions = (row * (col * 13 + 19) + col**2 + 11 * row**2) % 63 / 64
    X = problem.lb + fractions * (problem.ub - problem.lb)
    if name in ("MaF8", "MaF9"):
        X = (fractions - 0.5) * 0.75
    result = problem.evaluate_batch_with_constraints(X)
    np.testing.assert_allclose(result.F, case["F"], atol=2e-10, rtol=3e-11)
    assert np.all(result.G <= 0)
    assert result.H.shape == (len(X), 0)
    np.testing.assert_allclose(problem.evaluate_batch(X), result.F)
    np.testing.assert_allclose(problem.evaluate(X[0]), result.F[0])
    assert problem.n_fe == 2 * len(X) + 1


@pytest.mark.parametrize("benchmark", _BENCHMARKS)
@pytest.mark.parametrize("n_obj", (5, 15))
def test_maf_pareto_decisions_are_feasible_and_nondominated(benchmark, n_obj):
    problem = benchmark(n_obj=n_obj)
    X = problem.pareto_set(61)
    front = problem.pareto_front(61)
    assert X.shape == (61, problem.ndim)
    assert front.shape == (61, n_obj)
    assert problem.n_fe == 0
    assert np.all((problem.lb - 1e-14 <= X) & (X <= problem.ub + 1e-14))
    result = problem.evaluate_batch_with_constraints(X)
    np.testing.assert_allclose(result.F, front)
    assert np.all(result.G <= 0)
    difference = front[:, None] - front[None, :]
    assert not np.any(np.all(difference <= 1e-10, axis=2) & np.any(difference < -1e-10, axis=2))


def test_maf9_exposes_region_violation_without_replacing_decisions():
    problem = cec2018.MaF9(n_obj=10)
    X = np.array([[0, 0], [1.5, 0], [8, 8]])
    result = problem.evaluate_batch_with_constraints(X)
    assert result.G[0, 0] < 0
    assert result.G[1, 0] > 0
    assert result.G[2, 0] < 0
    np.testing.assert_allclose(result.F, problem.evaluate_batch(X))


def test_catalog_discovers_maf_shapes_and_rejects_bad_dimensions():
    assert set(_BENCHMARKS) <= set(get_multi_objective_functions(n_obj=15))
    polygon = get_multi_objective_functions(ndim=2, n_obj=5)
    assert cec2018.MaF8 in polygon and cec2018.MaF9 in polygon and cec2018.MaF1 not in polygon
    with pytest.raises(ValueError, match="ndim"):
        cec2018.MaF8(ndim=5)
    with pytest.raises(ValueError, match="ndim"):
        cec2018.MaF11(ndim=13, n_obj=5)
    with pytest.raises(ValueError, match="n_obj"):
        cec2018.MaF1(n_obj=2)
