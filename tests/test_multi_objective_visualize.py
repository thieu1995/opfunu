import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection

from opfunu.multi_objective import DTLZ2, OSY, ZDT3, plot_pareto_front, plot_pareto_set
from opfunu.multi_objective.cec2018 import MaF8
from opfunu.multi_objective.cec2024 import MaOP7


@pytest.fixture(autouse=True)
def close_figures():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


def test_disconnected_front_uses_unconnected_points_and_saves(tmp_path):
    problem = ZDT3()
    filename = tmp_path / "front.png"
    figure = problem.plot_pareto_front(31, filename=filename)
    ax = figure.axes[0]

    assert filename.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(ax.lines) == 0
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), problem.pareto_front(31))
    assert problem.n_fe == 0


def test_three_dimensional_front_and_two_objective_projection():
    problem = DTLZ2()
    figure = problem.plot_pareto_front(12)
    assert figure.axes[0].name == "3d"
    assert figure.axes[0].get_zlabel() == "f3"

    figure, ax = plt.subplots()
    front = problem.pareto_front(12)
    candidates = [[0.1, 0.2, 0.3]]
    assert plot_pareto_front(problem, 12, objectives=(2, 0), values=candidates, ax=ax) is figure
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("f3", "f1")
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), front[:, [2, 0]])
    np.testing.assert_array_equal(ax.collections[1].get_offsets(), [[0.3, 0.1]])


def test_many_objective_plot_normalizes_reference_and_results_together():
    problem = MaOP7(n_obj=8)
    candidates = np.full((1, problem.n_obj), 3.)
    figure = problem.plot_pareto_front(11, values=candidates)
    ax = figure.axes[0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [f"f{i}" for i in range(1, 9)]
    assert all(isinstance(collection, LineCollection) for collection in ax.collections)
    reference, results = [np.asarray(c.get_segments()) for c in ax.collections]
    assert reference.shape == (11, 8, 2)
    assert results.shape == (1, 8, 2)
    np.testing.assert_array_equal(results[0, :, 1], np.ones(8))
    assert np.all(reference[0, :, 1] < 1)


def test_scatter_matrix_and_decision_space_plot():
    matrix = MaOP7(n_obj=8).plot_pareto_front(12, kind="pairs", objectives=(0, 4, 7))
    assert len(matrix.axes) == 9
    assert sum(ax.get_visible() for ax in matrix.axes) == 6

    problem = MaF8()
    figure = plot_pareto_set(problem, 20, dimensions=(1, 0))
    assert (figure.axes[0].get_xlabel(), figure.axes[0].get_ylabel()) == ("x2", "x1")
    np.testing.assert_array_equal(figure.axes[0].collections[0].get_offsets(), problem.pareto_set(20)[:, [1, 0]])
    assert problem.n_fe == 0


def test_missing_reference_can_still_plot_optimizer_values():
    problem = OSY()
    with pytest.raises(ValueError, match="No reference points"):
        problem.plot_pareto_front()
    provided = [[-53., 38.], [-60., 55.]]
    figure = problem.plot_pareto_front(values=provided)
    np.testing.assert_array_equal(figure.axes[0].collections[0].get_offsets(), provided)


@pytest.mark.parametrize("kwargs,message", [
    ({"values": [[1., 2.]]}, "shape"),
    ({"values": [[np.nan, 2., 3.]]}, "finite"),
    ({"objectives": (1, 1)}, "distinct"),
    ({"objectives": (0, 3)}, "distinct"),
    ({"kind": "parallel", "objectives": (0,)}, "at least two"),
    ({"kind": "unknown"}, "kind"),
])
def test_plotting_rejects_bad_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DTLZ2().plot_pareto_front(12, **kwargs)
