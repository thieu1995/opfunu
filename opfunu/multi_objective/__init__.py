"""Multi-objective benchmarks and catalog queries."""

from .benchmark import EvaluationResult, MultiObjectiveBenchmark, _integer
from .dtlz import DTLZ2
from .zdt import ZDT1, ZDT3

__all__ = ["MultiObjectiveBenchmark", "EvaluationResult", "ZDT1", "ZDT3", "DTLZ2", "get_multi_objective_functions"]


def get_multi_objective_functions(ndim=None, n_obj=None):
    """Return benchmark classes supporting the requested configuration.

    Either filter may be omitted. For a dimension-only query, each
    benchmark's default number of objectives is used.
    """
    if ndim is not None:
        ndim = _integer("ndim", ndim, 1)
    if n_obj is not None:
        n_obj = _integer("n_obj", n_obj, 2)
    return [benchmark for benchmark in (ZDT1, ZDT3, DTLZ2) if benchmark._supports_configuration(ndim, n_obj)]
