"""Multi-objective benchmarks and catalog queries."""

from .benchmark import EvaluationResult, MultiObjectiveBenchmark, _integer
from . import cec2009, cec2018, cec2024, dossier, hyl, lsmop, zcat
from .constrained import BNH, OSY
from .dtlz import DTLZ2
from .visualize import plot_pareto_front, plot_pareto_set
from .zdt import ZDT1, ZDT2, ZDT3, ZDT4, ZDT6

__all__ = [
    "MultiObjectiveBenchmark", "EvaluationResult", "ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6",
    "DTLZ2", "BNH", "OSY", "cec2009", "cec2018", "cec2024", "get_multi_objective_functions",
    "dossier", "hyl", "lsmop", "zcat", "plot_pareto_front", "plot_pareto_set",
]

_BENCHMARKS = (
    (ZDT1, ZDT2, ZDT3, ZDT4, ZDT6, DTLZ2, BNH, OSY)
    + cec2009._BENCHMARKS + cec2018._BENCHMARKS + cec2024._BENCHMARKS
    + hyl._BENCHMARKS + zcat._BENCHMARKS + dossier._BENCHMARKS + lsmop._BENCHMARKS
)


def get_multi_objective_functions(ndim=None, n_obj=None):
    """Return benchmark classes supporting the requested configuration.

    Either filter may be omitted. For a dimension-only query, each
    benchmark's default number of objectives is used.
    """
    if ndim is not None:
        ndim = _integer("ndim", ndim, 1)
    if n_obj is not None:
        n_obj = _integer("n_obj", n_obj, 2)
    return [benchmark for benchmark in _BENCHMARKS if benchmark._supports_configuration(ndim, n_obj)]
