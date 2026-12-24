import json
from pathlib import Path

import numpy as np
import pytest

from opfunu import cec_based, get_cec_based_functions, get_functions_by_classname, get_functions_by_ndim


REFERENCE = {
    row["problem"]: row for row in json.loads(Path(__file__).with_name("cec2026_gnbg_reference.json").read_text(encoding="utf-8"))
}


class ReferenceRng:
    """Replay the scalar or matrix draws recorded from MATLAB."""

    def __init__(self, draws):
        self.draws = iter(draws)

    def standard_normal(self, size=None):
        draw = np.asarray(next(self.draws))
        assert draw.shape == (() if size is None else size)
        return draw.item() if size is None else draw


def reference_points(case):
    ndim, optimum = case["ndim"], np.asarray(case["optimum"])
    axis = np.arange(ndim)
    signs = (-1.) ** axis
    return np.vstack((
        np.zeros(ndim), np.full(ndim, case["lower"]), np.full(ndim, case["upper"]),
        np.linspace(-95, 78, ndim), 85 * signs, -96 + 3 * ((13 * axis + axis**2) % 63),
        optimum + signs / 8, optimum + signs / 2**22, np.atleast_2d(case["centers"]),
    ))


@pytest.mark.parametrize("problem_id", range(1, 25), ids=lambda pid: f"F{pid}")
def test_gnbg_iii_matches_official_matlab(problem_id):
    case = REFERENCE[problem_id]
    problem = getattr(cec_based, f"F{problem_id}2026GNBG")(ndim=case["ndim"])
    points = reference_points(case)
    centers = np.atleast_2d(case["centers"])
    if problem_id == 23:
        assert problem.noise_std == case["noise_std"]
        problem._rng = ReferenceRng(case["noise_draws"])

    values = np.array([problem.evaluate(point) for point in points])
    np.testing.assert_allclose(values, case["values"], rtol=3e-12, atol=2e-9)
    np.testing.assert_array_equal(problem.lb, np.full(problem.ndim, case["lower"]))
    np.testing.assert_array_equal(problem.ub, np.full(problem.ndim, case["upper"]))
    np.testing.assert_array_equal(problem.x_global, case["optimum"])
    assert problem.f_global == case["minimum"]
    assert problem.max_evals == case["budget"] == 500_000
    assert problem.epsilon == case["threshold"]
    assert problem.n_components == len(centers)
    assert problem.n_fe == len(points)

    global_centers = centers[np.atleast_1d(case["is_global"])]
    np.testing.assert_array_equal(problem.global_minima, global_centers)
    if problem_id == 23:
        problem._rng = ReferenceRng([0.] * len(global_centers))
    else:
        assert np.all(values >= problem.f_global)
    np.testing.assert_array_equal([problem.evaluate(point) for point in global_centers],
                                  np.full(len(global_centers), problem.f_global))


def test_gnbg_iii_noisy_target_uses_absolute_error():
    problem = cec_based.F232026GNBG(seed=10)
    problem._rng = ReferenceRng([-2., 0.])
    assert not problem.is_succeed(problem.x_global, tol=problem.epsilon)
    assert problem.is_succeed(problem.x_global, tol=problem.epsilon)
    assert problem.n_fe == 2


def test_gnbg_iii_seeded_noise_is_reproducible_and_instance_local():
    state = np.random.get_state()
    first, second = (cec_based.F232026GNBG(seed=42) for _ in range(2))
    different = cec_based.F232026GNBG(seed=43)
    points = reference_points(REFERENCE[23])[:4]
    first_values = [first.evaluate(point) for point in points]
    np.testing.assert_array_equal(first_values, [second.evaluate(point) for point in points])
    assert not np.array_equal(first_values, [different.evaluate(point) for point in points])
    np.testing.assert_equal(np.random.get_state(), state)


def test_gnbg_iii_dynamic_trajectory_matches_matlab():
    case = REFERENCE[24]
    problem, other = (cec_based.F242026GNBG(seed=24) for _ in range(2))
    point = reference_points(case)[3]
    assert problem.dynamic_period == case["dynamic_period"] == 20_000
    assert problem.dynamic_shift == case["dynamic_shift"]
    problem._rng = ReferenceRng([step["draws"] for step in case["trace"]])

    problem.n_fe = problem.dynamic_period - 2
    np.testing.assert_allclose([problem.evaluate(point), problem.evaluate(point)], case["values"][3], rtol=3e-12)
    np.testing.assert_array_equal(problem.global_minima, case["centers"])
    assert problem.n_fe == problem.dynamic_period

    for step in case["trace"]:
        problem.n_fe = step["completed"]
        values = [problem.evaluate(point), problem.evaluate(point)]
        np.testing.assert_allclose(values, step["values"], rtol=3e-12, atol=2e-9)
        np.testing.assert_allclose(problem.global_minima, step["centers"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(problem.x_global, step["optimum"], rtol=0, atol=1e-12)
        assert np.any(np.abs(problem.global_minima) == 80.)
        assert problem.f_global == case["minimum"]
        assert problem.n_fe == step["completed"] + 2
        assert problem.evaluate(problem.x_global) == problem.f_global

    np.testing.assert_array_equal(other.global_minima, case["centers"])
    np.testing.assert_array_equal(other.x_global, case["optimum"])
    assert other.n_fe == 0


def test_gnbg_iii_rejects_bad_candidates_before_dynamic_shift():
    problem = cec_based.F242026GNBG(seed=12)
    problem.n_fe = problem.dynamic_period
    original = problem.global_minima
    with pytest.raises(ValueError, match="one-dimensional candidate"):
        problem.evaluate(np.zeros((1, 30)))
    assert problem.n_fe == problem.dynamic_period
    np.testing.assert_array_equal(problem.global_minima, original)


def test_gnbg_iii_dynamic_seed_and_failed_evaluation():
    first, second = (cec_based.F242026GNBG(seed=42) for _ in range(2))
    for problem in (first, second):
        problem.n_fe = problem.dynamic_period
    point = reference_points(REFERENCE[24])[3]
    assert first.evaluate(point) == second.evaluate(point)
    np.testing.assert_array_equal(first.global_minima, second.global_minima)

    first.n_fe = 2 * first.dynamic_period
    original = first.global_minima
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        first.evaluate(np.full(first.ndim, 1e200))
    assert first.n_fe == 2 * first.dynamic_period
    np.testing.assert_array_equal(first.global_minima, original)


def test_gnbg_iii_catalog_distinguishes_the_2026_suites():
    assert get_functions_by_classname("F12026") == [cec_based.F12026]
    assert get_functions_by_classname("F12026GNBG") == [cec_based.F12026GNBG]
    assert cec_based.F12026GNBG in get_functions_by_ndim(30)
    assert cec_based.F12026GNBG not in get_functions_by_ndim(20)
    assert cec_based.F232026GNBG in get_cec_based_functions(ndim=30, randomized_term=True)
    with pytest.raises(ValueError, match="requires 30 variables"):
        cec_based.F12026GNBG(ndim=20)
