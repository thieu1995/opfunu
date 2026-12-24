import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import zcat


# Objective values from the authors' C evaluator at 108fc3687b3e5cb54643b50bb264133c541b4ed3.
_REFERENCE = json.loads((Path(__file__).parent / "data" / "zcat_reference.json").read_text())
_BENCHMARKS = [getattr(zcat, name) for name in zcat.__all__]


@pytest.mark.parametrize("case", [
    pytest.param(case, id=f"zcat{case['number']}-{case['ndim']}d-{case['n_obj']}obj-level{case.get('level', 1)}")
    for case in _REFERENCE
])
def test_zcat_matches_c_evaluator(case):
    benchmark = getattr(zcat, f"ZCAT{case['number']}")
    settings = {key: value for key, value in case.items() if key not in ("number", "F")}
    problem = benchmark(**settings)
    row, col = np.arange(1, 8)[:, None], np.arange(1, problem.ndim + 1)
    unit = ((13 * col + 19) * row + col**2 + 11 * row**2) % 63 / 64
    unit[:, 0] = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.]
    X = (unit - 0.5) * col
    np.testing.assert_array_equal(problem.bounds, np.column_stack((-col / 2, col / 2)))
    result = problem.evaluate_batch_with_constraints(X)
    assert result.G.shape == result.H.shape == (len(X), 0)
    np.testing.assert_allclose(result.F, case["F"], atol=2e-10, rtol=8e-11)
    np.testing.assert_allclose(problem.evaluate(X[2]), result.F[2])


@pytest.mark.parametrize("benchmark", _BENCHMARKS)
@pytest.mark.parametrize("complicated_ps", (False, True))
def test_zcat_pareto_samples_are_feasible_and_independent_of_distance(benchmark, complicated_ps):
    default = benchmark(ndim=17, n_obj=5, complicated_ps=complicated_ps)
    biased = benchmark(ndim=17, n_obj=5, complicated_ps=complicated_ps, level=6, bias=True)
    X = biased.pareto_set(54)
    front = biased.pareto_front(54)
    assert X.shape == (54, 17)
    assert np.all((biased.lb <= X) & (X <= biased.ub))
    assert biased.n_fe == 0
    np.testing.assert_allclose(front, default.pareto_front(54), atol=2e-11, rtol=0)
    assert np.all(front >= -1e-12)
    assert np.all(front <= np.arange(1, 6)**2 + 1e-11)
    delta = front[:, None] - front[None, :]
    dominates = np.all(delta <= 1e-9, axis=2) & np.any(delta < -1e-9, axis=2)
    assert not np.any(dominates)


def test_zcat_default_and_catalog_configuration():
    problem = zcat.ZCAT19()
    assert problem.ndim == 30
    assert problem.n_obj == 3
    assert set(_BENCHMARKS) <= set(get_multi_objective_functions(ndim=10, n_obj=11))
    assert not (set(_BENCHMARKS) & set(get_multi_objective_functions(ndim=9, n_obj=11)))
    with pytest.raises(ValueError, match="level"):
        zcat.ZCAT1(level=7)
    with pytest.raises(ValueError, match="ndim"):
        zcat.ZCAT1(ndim=5, n_obj=7)
    with pytest.raises(ValueError, match="bias"):
        zcat.ZCAT1(bias=1)


def test_zcat_hybrid_regions_use_one_position_only_in_specified_intervals():
    problem = zcat.ZCAT19(ndim=12, n_obj=4)
    X = problem.pareto_set(51)
    low_dimension = ((X[:, 0] + 0.5 <= 0.2 + 1e-15)
                     | ((X[:, 0] + 0.5 >= 0.4 - 1e-15) & (X[:, 0] + 0.5 <= 0.6 + 1e-15)))
    normalized = problem.evaluate_batch(X)[:, :3] / np.array([1., 4., 9.])
    np.testing.assert_allclose(normalized[low_dimension], np.repeat(normalized[low_dimension, :1], 3, axis=1))
    assert np.any(np.ptp(normalized[~low_dimension], axis=1) > 0.1)


def test_zcat13_pareto_sampler_respects_the_inverted_front():
    problem = zcat.ZCAT13(ndim=1, n_obj=2)
    front = problem.pareto_front(200)
    candidates = problem.evaluate_batch(np.linspace(-0.5, 0.5, 4001)[:, None])
    delta = candidates[:, None] - front[None, :]
    dominates = np.all(delta <= 0, axis=2) & np.any(delta < -1e-8, axis=2)
    assert not np.any(dominates)
