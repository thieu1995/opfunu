"""The boundary-constrained MaOP benchmarks from CEC 2024."""

from .linked import MaOP1, MaOP2, MaOP3, MaOP4, MaOP5, MaOP6
from .paired import MaOP7, MaOP8, MaOP9, MaOP10

_BENCHMARKS = (MaOP1, MaOP2, MaOP3, MaOP4, MaOP5, MaOP6, MaOP7, MaOP8, MaOP9, MaOP10)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
