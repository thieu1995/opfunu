"""Multi-objective test problems from the CEC 2009 competition."""

from .constrained import CF1, CF2, CF3, CF4, CF5, CF6, CF7, CF8, CF9, CF10
from .many_objective import R2_DTLZ2_M5, R3_DTLZ3_M5, WFG1_M5
from .unconstrained import UF1, UF2, UF3, UF4, UF5, UF6, UF7, UF8, UF9, UF10

_BENCHMARKS = (
    UF1, UF2, UF3, UF4, UF5, UF6, UF7, UF8, UF9, UF10,
    CF1, CF2, CF3, CF4, CF5, CF6, CF7, CF8, CF9, CF10,
    R2_DTLZ2_M5, R3_DTLZ3_M5, WFG1_M5,
)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
