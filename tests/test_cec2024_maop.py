import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import cec2024


# Single-row CalObj outputs and POF tables from the organizers at 3f15cc728f52f5864577b75d19feb7e140eb6d48.
_DATA = Path(__file__).parent / "data"
_REFERENCE = json.loads((_DATA / "cec2024_maop_reference.json").read_text())
_FRONTS = json.loads((_DATA / "cec2024_maop_front_reference.json").read_text())


@pytest.mark.parametrize("case", [
    pytest.param(case, id=f"{case['name']}-{case['ndim']}d-{case['n_obj']}obj") for case in _REFERENCE
])
def test_matches_single_candidate_competition_evaluator(case):
    name, ndim, n_obj = case["name"], case["ndim"], case["n_obj"]
    problem = getattr(cec2024, name)(ndim=ndim, n_obj=n_obj)
    row, col = np.arange(1, 7)[:, None], np.arange(1, ndim + 1)
    X = (row * (col * 13 + 19) + col**2 + 11 * row**2) % 63 / 64
    X[:3] = np.array([0, 1, 0.5])[:, None]

    result = problem.evaluate_batch_with_constraints(X)
    assert result.G.shape == result.H.shape == (len(X), 0)
    np.testing.assert_allclose(result.F, case["F"], atol=2e-12, rtol=3e-13)
    np.testing.assert_allclose(problem.evaluate_batch(X[::-1]), result.F[::-1])
    np.testing.assert_allclose(problem.evaluate(X[4]), result.F[4])
    assert problem.n_fe == 2 * len(X) + 1


@pytest.mark.parametrize("case", [
    pytest.param(case, id=f"{case['name']}-{case['n_obj']}obj") for case in _FRONTS
])
def test_samples_published_pareto_front(case):
    problem = getattr(cec2024, case["name"])(n_obj=case["n_obj"])
    front = problem.pareto_front(7)
    np.testing.assert_array_equal(front, case["F"])
    assert problem.pareto_front(case["size"] + 2).shape == (case["size"], case["n_obj"])
    assert problem.pareto_set(7) is None
    assert problem.n_fe == 0


def test_catalog_discovers_maop_and_validates_dimensions():
    found = get_multi_objective_functions(ndim=8, n_obj=8)
    assert {getattr(cec2024, name) for name in cec2024.__all__} <= set(found)
    assert cec2024.MaOP1 not in get_multi_objective_functions(ndim=7, n_obj=8)
    assert cec2024.MaOP1(n_obj=5).ndim == 9
    assert cec2024.MaOP1(n_obj=4).pareto_front() is None
    with pytest.raises(ValueError, match="ndim"):
        cec2024.MaOP1(ndim=7, n_obj=8)
    with pytest.raises(ValueError, match="n_obj"):
        cec2024.MaOP1(n_obj=2)
