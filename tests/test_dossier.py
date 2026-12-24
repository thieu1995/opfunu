import numpy as np
import pytest

from opfunu import get_multi_objective_functions
from opfunu.multi_objective import dossier


# Published phenotype scores in Table I of arXiv:2607.13377v1.
@pytest.mark.parametrize("benchmark,scores", [
    (dossier.ExploitationRate, [0, 5, 10, 4, 1]),
    (dossier.MultiPathExploration, [0, 0, 10, 4, 1]),
    (dossier.ContradictoryObjectives, [0, 0, 10, 0, 0]),
    (dossier.DiversityDiagnostic, [5, 2.5, 10, 3, 4.5]),
    (dossier.AntagonisticContradictoryObjectives, [-20, -10, 0, -12, -18]),
])
def test_dossier_matches_published_scores(benchmark, scores):
    problem = benchmark(n_obj=5)
    X = np.array([[0, 5, 10, 4, 1], [1, 3, 8, 3, 5]])
    F = problem.evaluate_batch(X)
    np.testing.assert_array_equal(F[0], -np.asarray(scores))
    np.testing.assert_array_equal(F[1], problem.evaluate(X[1]))
    assert problem.n_fe == 3


def test_exploration_matches_the_original_evaluator_for_plateaus_and_order_breaks():
    problem = dossier.MultiPathExploration(ndim=7)
    X = [[4, 1, 10, 10, 8, 9, 3], [100, 100, 100, 100, 100, 100, 100]]
    expected = [[0, 0, -10, -10, -8, 0, 0], [-100] * 7]
    np.testing.assert_array_equal(problem.evaluate_batch(X), expected)
    np.testing.assert_array_equal(problem.pareto_front(), [[-100] * 7])


@pytest.mark.parametrize("benchmark,other", [
    (dossier.ContradictoryObjectives, 0.),
    (dossier.DiversityDiagnostic, -50.),
])
def test_dossier_axis_fronts_have_one_extreme_for_each_objective(benchmark, other):
    problem = benchmark()
    F = problem.pareto_front(160)
    assert F.shape == (100, 100)
    np.testing.assert_array_equal(np.diag(F), np.full(100, -100.))
    np.testing.assert_array_equal(F[~np.eye(100, dtype=bool)], np.full(9900, other))
    assert problem.n_fe == 0


@pytest.mark.parametrize("n_obj", (2, 5, 100))
def test_antagonistic_front_contains_tradeoffs_along_every_axis(n_obj):
    problem = dossier.AntagonisticContradictoryObjectives(n_obj=n_obj)
    X = problem.pareto_set(2 * n_obj + 1)
    F = problem.pareto_front(2 * n_obj + 1)
    assert X.shape == F.shape == (2 * n_obj + 1, n_obj)
    assert np.all(np.count_nonzero(X, axis=1) <= 1)
    np.testing.assert_array_equal(X.max(axis=0), np.full(n_obj, 100.))
    delta = F[:, None] - F[None, :]
    assert not np.any(np.all(delta <= 0, axis=2) & np.any(delta < 0, axis=2))


def test_dossier_catalog_scales_objective_and_decision_count_together():
    assert dossier.ExploitationRate in get_multi_objective_functions(ndim=100, n_obj=100)
    assert dossier.ExploitationRate not in get_multi_objective_functions(ndim=90, n_obj=100)
    with pytest.raises(ValueError, match="ndim must equal n_obj"):
        dossier.ExploitationRate(ndim=90, n_obj=100)
