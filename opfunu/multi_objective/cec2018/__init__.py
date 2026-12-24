"""The MaF many-objective benchmarks from CEC 2018."""

from .dtlz_based import MaF1, MaF2, MaF3, MaF4, MaF5, MaF6, MaF7
from .geometric import MaF8, MaF9, MaF13
from .large_scale import MaF14, MaF15
from .wfg_based import MaF10, MaF11, MaF12

_BENCHMARKS = (
    MaF1, MaF2, MaF3, MaF4, MaF5, MaF6, MaF7, MaF8, MaF9, MaF10, MaF11, MaF12, MaF13, MaF14, MaF15,
)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
