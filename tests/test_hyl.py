import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import hyl


# PlatEMO's HYL1–HYL5 classes by Yiming Peng, at ed96f505722f0559a702db02462c9823fb7345e3.
_REFERENCE = json.loads((Path(__file__).parent / "data" / "hyl_reference.json").read_text())
_BENCHMARKS = [getattr(hyl, name) for name in hyl.__all__]


@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in _REFERENCE])
def test_hyl_matches_the_reference_evaluator(case):
    problem = getattr(hyl, case["name"])(ndim=case["ndim"], n_obj=case["n_obj"])
    row, col = np.arange(1, 11)[:, None], np.arange(1, problem.ndim + 1)
    unit = ((13 * col + 19) * row + col**2 + 11 * row**2) % 63 / 64
    unit[:3] = np.array([0., 1., 0.5])[:, None]
    X = problem.lb + unit * (problem.ub - problem.lb)
    result = problem.evaluate_batch_with_constraints(X)
    assert result.G.shape == result.H.shape == (len(X), 0)
    np.testing.assert_allclose(result.F, case["F"], atol=5e-14)
    np.testing.assert_allclose(problem.evaluate(X[3]), result.F[3])


@pytest.mark.parametrize("benchmark", _BENCHMARKS)
def test_hyl_pareto_set_evaluates_to_a_nondominated_front(benchmark):
    problem = benchmark()
    X = problem.pareto_set(63)
    front = problem.pareto_front(63)
    assert X.shape == (63, problem.ndim)
    assert np.all((problem.lb <= X) & (X <= problem.ub))
    assert problem.n_fe == 0
    np.testing.assert_allclose(problem.evaluate_batch(X), front)
    delta = front[:, None] - front[None, :]
    assert not np.any(np.all(delta <= 1e-12, axis=2) & np.any(delta < -1e-12, axis=2))


@pytest.mark.parametrize("benchmark,examples", [
    (hyl.HYL1, ((0., 1.), (1., 0.), (3., -2.))),
    (hyl.HYL2, ((-6., 0.), (6., 2.), (6., -2.))),
    (hyl.HYL3, ((-6., 6., 0.), (6., -6., 1.), (6., -6., -1.))),
    (hyl.HYL4, ((-7., 7., 0.), (7., 7., 1.), (7., -7., -1.), (-7., -7., 6.))),
    (hyl.HYL5, ((-4., -4.), (4., 4.), (3., 3.))),
])
def test_hyl_distinct_decisions_can_map_to_the_same_front_point(benchmark, examples):
    values = benchmark().evaluate_batch(examples)
    np.testing.assert_allclose(values, np.broadcast_to(values[0], values.shape), atol=1e-13)


def test_hyl_catalog_reports_fixed_dimensions():
    assert hyl.HYL4 in get_multi_objective_functions(ndim=3, n_obj=4)
    assert hyl.HYL4 not in get_multi_objective_functions(ndim=4, n_obj=4)
    with pytest.raises(ValueError, match="ndim"):
        hyl.HYL2(ndim=3)
    with pytest.raises(ValueError, match="n_obj"):
        hyl.HYL3(n_obj=2)
