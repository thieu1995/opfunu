import numpy as np
import pytest

from opfunu import (
    get_all_cec_based_functions,
    get_all_name_based_functions,
    get_functions_based_ndim,
    get_functions_by_classname,
    get_multi_objective_functions,
)
from opfunu.cec_based import F12022
from opfunu.multi_objective import (
    BNH, DTLZ2, OSY, ZDT1, ZDT2, ZDT3, ZDT4, ZDT6, EvaluationResult, MultiObjectiveBenchmark, cec2009,
)
from opfunu.name_based import Sphere


# Objective values from pymoo 0.6.2 with matching n_var and n_obj.
# Each case evaluates zeros, ones, a linear ramp, and a repeating pattern.
@pytest.mark.parametrize("benchmark,kwargs,expected", [
    pytest.param(ZDT1, {"ndim": 3},
                 [[0., 1.], [1., 6.83772233983162], [.2, 5.679530008928038], [.125, 5.191975732675993]],
                 id="zdt1"),
    pytest.param(ZDT3, {"ndim": 30},
                 [[0., 1.], [1., 6.837722339831621], [.2, 4.535454787493289], [.125, 4.151046568913821]],
                 id="zdt3"),
    pytest.param(DTLZ2, {"ndim": 6, "n_obj": 2},
                 [[2.25, 0.], [0., 2.25], [1.1051276719349685, .3590777474636889],
                  [1.2719559105229394, .2530077613646663]], id="dtlz2-two-objectives"),
    pytest.param(DTLZ2, {},
                 [[3.5, 0., 0.], [0., 0., 3.5], [1.117132832210642, .4721042770910846, .39406051431449907],
                  [1.4016288633340763, .9365384647709382, .33531149096522045]], id="dtlz2-default"),
    pytest.param(DTLZ2, {"ndim": 7, "n_obj": 5},
                 [[1.75, 0., 0., 0., 0.], [0., 0., 0., 0., 1.75],
                  [.5526303186673496, .5526303186673495, .5678200795970854, .4922185103492637, .35227937358744005],
                  [.37303411381521684, .07420109869235757, .9182275007535471, .6640909113830289, .2377663299571563]],
                 id="dtlz2-five-objectives"),
])
def test_matches_reference_with_single_and_batch_evaluation(benchmark, kwargs, expected):
    problem = benchmark(**kwargs)
    ndim = problem.ndim
    points = np.stack((np.zeros(ndim), np.ones(ndim), np.linspace(.2, .8, ndim),
                       np.resize([.125, .375, .75], ndim)))

    values = problem.evaluate_batch(points)
    assert values.shape == (len(points), problem.n_obj)
    np.testing.assert_allclose(values, expected, rtol=2e-14, atol=2e-14)
    assert problem.n_fe == len(points)

    single = np.stack([problem.evaluate(point.tolist()) for point in points])
    np.testing.assert_allclose(single, values, rtol=2e-14, atol=2e-14)
    assert problem.n_fe == 2 * len(points)
    assert problem.evaluate_batch(np.empty((0, ndim))).shape == (0, problem.n_obj)
    assert problem.n_fe == 2 * len(points)


@pytest.mark.parametrize("benchmark,kwargs", [
    (ZDT1, {"ndim": 3}), (ZDT3, {"ndim": 3}), (DTLZ2, {"n_obj": 5}),
])
def test_pareto_decisions_map_to_front_without_counting_reference_samples(benchmark, kwargs):
    problem = benchmark(**kwargs)
    decisions = problem.pareto_set(23)
    front = problem.pareto_front(23)
    assert decisions.shape == (23, problem.ndim)
    assert front.shape == (23, problem.n_obj)
    assert np.all((problem.lb <= decisions) & (decisions <= problem.ub))
    assert problem.n_fe == 0
    np.testing.assert_allclose(problem.evaluate_batch(decisions), front, rtol=0, atol=1e-14)


def test_zdt1_pareto_front_matches_analytic_curve():
    first = np.linspace(0, 1, 21)
    expected = np.column_stack((first, 1 - np.sqrt(first)))
    np.testing.assert_allclose(ZDT1().pareto_front(21), expected, rtol=0, atol=1e-14)


def test_zdt3_front_covers_five_disconnected_segments():
    problem = ZDT3()
    front = problem.pareto_front(35)
    first = front[:, 0]
    reference_intervals = [
        [0., .0830015349], [.18222878, .2577623634], [.4093136748, .4538821041],
        [.6183967944, .6525117038], [.8233317983, .8518328654],
    ]
    np.testing.assert_allclose(first.reshape(5, 7)[:, [0, -1]], reference_intervals, rtol=0, atol=6e-8)
    np.testing.assert_allclose(front[:, 1], 1 - np.sqrt(first) - first * np.sin(10 * np.pi * first))
    assert np.all(np.diff(first) > 0)
    assert np.all(np.diff(front[:, 1]) < 0)
    assert problem.pareto_front(3).shape == (3, 2)


@pytest.mark.parametrize("n_obj", [2, 3, 5])
def test_dtlz2_front_lies_on_positive_unit_sphere(n_obj):
    problem = DTLZ2(n_obj=n_obj)
    front = problem.pareto_front(31)
    assert problem.ndim == n_obj + 9
    assert np.all(front >= 0)
    np.testing.assert_allclose(np.linalg.norm(front, axis=1), 1., rtol=0, atol=1e-14)
    np.testing.assert_allclose(front[:n_obj], np.eye(n_obj), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(problem.pareto_set(31)[:, n_obj - 1:], .5)


class _ConstrainedBenchmark(MultiObjectiveBenchmark):
    def __init__(self):
        super().__init__(ndim=2, n_obj=2, bounds=([-1., 0.], 2.), n_ieq_constr=1, n_eq_constr=1)

    def _evaluate(self, X):
        return X**2

    def _evaluate_constraints(self, X):
        return X.sum(axis=1, keepdims=True) - 1, X[:, :1] - X[:, 1:]


def test_constraint_results_keep_objectives_and_residuals_separate():
    problem = _ConstrainedBenchmark()
    batch = [[.25, .25], [1., .5]]

    result = problem.evaluate_batch_with_constraints(batch)
    assert isinstance(result, EvaluationResult)
    F, G, H = result
    np.testing.assert_array_equal(F, [[.0625, .0625], [1., .25]])
    np.testing.assert_array_equal(G, [[-.5], [.5]])
    np.testing.assert_array_equal(H, [[0.], [.5]])
    assert problem.n_fe == 2
    single = problem.evaluate_with_constraints(batch[1])
    np.testing.assert_array_equal(single.F, F[1])
    np.testing.assert_array_equal(single.G, G[1])
    np.testing.assert_array_equal(single.H, H[1])
    assert problem.n_fe == 3
    np.testing.assert_array_equal(problem.evaluate(batch[1]), F[1])
    assert problem.n_fe == 4
    empty = problem.evaluate_batch_with_constraints(np.empty((0, 2)))
    assert [array.shape for array in empty] == [(0, 2), (0, 1), (0, 1)]
    assert problem.n_fe == 4


def test_unconstrained_results_and_bound_metadata():
    problem = ZDT1(ndim=3)
    result = problem.evaluate_with_constraints([0., 0., 0.])
    np.testing.assert_array_equal(result.F, [0., 1.])
    assert result.G.shape == result.H.shape == (0,)
    batch = problem.evaluate_batch_with_constraints(np.zeros((1, 3)))
    assert batch.G.shape == batch.H.shape == (1, 0)

    constrained = _ConstrainedBenchmark()
    bounds = constrained.bounds
    np.testing.assert_array_equal(bounds, [[-1., 2.], [0., 2.]])
    bounds[:] = 0
    sample = constrained.create_solution()
    assert np.all((constrained.lb <= sample) & (sample <= constrained.ub))
    assert constrained.pareto_set() is None
    assert constrained.pareto_front() is None


def test_subclass_can_supply_only_a_known_front():
    class FrontOnly(_ConstrainedBenchmark):
        def _pareto_front(self, n_points):
            return np.zeros((n_points, self.n_obj))

    problem = FrontOnly()
    assert problem.pareto_set() is None
    np.testing.assert_array_equal(problem.pareto_front(3), np.zeros((3, 2)))
    assert problem.n_fe == 0


def test_combined_constraint_hook_validates_output_shapes():
    class SharedComputation(_ConstrainedBenchmark):
        def _evaluate_with_constraints(self, X):
            F = X**2
            return F, F.sum(axis=1, keepdims=True), F[:, :1] - F[:, 1:]

    problem = SharedComputation()
    result = problem.evaluate_with_constraints([.5, 1.])
    np.testing.assert_array_equal(result.F, [.25, 1.])
    np.testing.assert_array_equal(result.G, [1.25])
    np.testing.assert_array_equal(result.H, [-.75])
    assert problem.n_fe == 1

    class InvalidConstraints(SharedComputation):
        def _evaluate_with_constraints(self, X):
            objectives, inequalities, _ = super()._evaluate_with_constraints(X)
            return objectives, inequalities, None

    invalid = InvalidConstraints()
    with pytest.raises(ValueError, match=r"H must have shape \(1, 1\)"):
        invalid.evaluate_with_constraints([0., 0.])
    assert invalid.n_fe == 0


@pytest.mark.parametrize("method,points", [
    ("evaluate", [[0., 0.]]),
    ("evaluate", [0.]),
    ("evaluate", [np.nan, 0.]),
    ("evaluate_batch", [0., 0.]),
    ("evaluate_batch", [[0.]]),
    ("evaluate_batch_with_constraints", [[0., np.inf]]),
])
def test_invalid_candidates_do_not_count(method, points):
    problem = ZDT1(ndim=2)
    with pytest.raises(ValueError):
        getattr(problem, method)(points)
    assert problem.n_fe == 0


def test_constructor_and_reference_sampling_reject_invalid_sizes():
    with pytest.raises(ValueError, match="ndim"):
        ZDT1(ndim=1)
    with pytest.raises(ValueError, match="ndim"):
        DTLZ2(ndim=2, n_obj=3)
    with pytest.raises(ValueError, match="n_obj"):
        DTLZ2(n_obj=True)
    with pytest.raises(ValueError, match="n_points"):
        ZDT1().pareto_front(0)


def test_catalog_keeps_single_objective_callers_compatible():
    zdt_benchmarks = [ZDT1, ZDT2, ZDT3, ZDT4, ZDT6]
    cec_classes = {getattr(cec2009, name) for name in cec2009.__all__}
    assert [cls for cls in get_multi_objective_functions() if cls not in cec_classes] == zdt_benchmarks + [DTLZ2, BNH, OSY]
    assert get_multi_objective_functions(ndim=2) == zdt_benchmarks + [BNH]
    assert get_multi_objective_functions(ndim=2, n_obj=2) == zdt_benchmarks + [DTLZ2, BNH]
    six_dimensional = get_multi_objective_functions(ndim=6, n_obj=2)
    assert [cls for cls in six_dimensional if cls not in cec_classes] == zdt_benchmarks + [DTLZ2, OSY]
    assert get_multi_objective_functions(ndim=4, n_obj=5) == []
    assert get_multi_objective_functions(n_obj=5) == [
        DTLZ2, cec2009.R2_DTLZ2_M5, cec2009.R3_DTLZ3_M5, cec2009.WFG1_M5,
    ]
    assert get_functions_based_ndim() == get_all_name_based_functions() + get_all_cec_based_functions()
    assert get_functions_by_classname("ZDT1") == []

    for problem in (Sphere(ndim=3), F12022(ndim=10)):
        value = problem.evaluate(problem.x_global)
        assert np.isscalar(value)
        assert value == pytest.approx(problem.f_global)
        assert problem.is_succeed(problem.x_global)


# pymoo 0.6.2 objective values at the lower bounds, upper bounds, and a point between them.
@pytest.mark.parametrize("benchmark,ndim,expected", [
    (ZDT2, 7, [[0., 1.], [1., 9.9], [.4, 4.565217391304348]]),
    (ZDT4, 5, [[0., 101.], [1., 90.95012437887911], [.4, 3.585786437626905]]),
    (ZDT6, 9, [[1., 0.], [1., 9.9], [.8505944322432504, 8.068743146096764]]),
])
def test_additional_zdt_problems_match_objective_reference(benchmark, ndim, expected):
    problem = benchmark(ndim=ndim)
    points = np.stack((problem.lb, problem.ub, .6 * problem.lb + .4 * problem.ub))
    np.testing.assert_allclose(problem.evaluate_batch(points), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("benchmark,exponent,first_minimum", [
    (ZDT2, 2, 0), (ZDT4, .5, 0), (ZDT6, 2, .2807753191),
])
def test_additional_zdt_fronts_match_analytic_shapes(benchmark, exponent, first_minimum):
    problem = benchmark()
    front = problem.pareto_front(23)
    decisions = problem.pareto_set(23)
    assert problem.n_fe == 0
    assert np.all((problem.lb <= decisions) & (decisions <= problem.ub))
    assert front[0, 0] == pytest.approx(first_minimum, abs=4e-10)
    assert front[-1, 0] == pytest.approx(1)
    assert np.all(np.diff(front[:, 0]) > 0)
    np.testing.assert_allclose(front[:, 1], 1 - front[:, 0] ** exponent)
    np.testing.assert_allclose(problem.evaluate_batch(decisions), front)


def test_zdt4_bounds_use_rastrigin_domain_for_tail():
    problem = ZDT4(ndim=4)
    np.testing.assert_array_equal(problem.bounds, [[0, 1], [-5, 5], [-5, 5], [-5, 5]])


# Residuals from pymoo 0.6.2, scaled back to the original inequality definitions.
@pytest.mark.parametrize("benchmark,objectives,inequalities", [
    (BNH, [[0., 50.], [136., 4.], [21.76, 23.44]],
     [[0., -65.3], [-16., -37.3], [-14.56, -45.94]]),
    (OSY, [[-120., 2.], [-1700., 386.], [-111.68, 67.28]],
     [[2., -6., -2., -2., 0., 0.], [-18., 14., -2., -22., 6., -10.], [-6., 2., -2., -10., -1.44, -.16]]),
])
def test_constrained_problems_match_objective_and_inequality_reference(benchmark, objectives, inequalities):
    problem = benchmark()
    points = np.stack((problem.lb, problem.ub, .6 * problem.lb + .4 * problem.ub))
    result = problem.evaluate_batch_with_constraints(points)
    np.testing.assert_allclose(result.F, objectives, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.G, inequalities, atol=1e-13, rtol=0)
    assert result.H.shape == (len(points), 0)
    assert problem.n_fe == len(points)


def test_bnh_pareto_set_is_feasible_and_matches_reference_front():
    problem = BNH()
    front = problem.pareto_front(11)
    values = problem.evaluate_batch_with_constraints(problem.pareto_set(11))
    assert np.all(values.G <= 0)
    assert np.all(np.diff(front[:, 0]) > 0)
    assert np.all(np.diff(front[:, 1]) < 0)
    np.testing.assert_array_equal(front[[0, 6, 10]], [[0., 50.], [72., 8.], [136., 4.]])
    np.testing.assert_array_equal(values.F, front)


def test_osy_identifies_a_feasible_point():
    problem = OSY()
    feasible = problem.evaluate_with_constraints([1, 1, 3, 2, 3, 4])
    np.testing.assert_array_equal(feasible.G, [0., -4., -2., -4., -2., 0.])
