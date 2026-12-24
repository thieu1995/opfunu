"""ZCAT benchmarks from Zapotecas-Martínez, Coello Coello, Aguirre, and Tanaka (2023).

Reference: Challenging test problems for multi- and many-objective optimization.
Swarm and Evolutionary Computation, 81, 101350.
https://doi.org/10.1016/j.swevo.2023.101350
"""

from ._benchmark import _ZCAT


class ZCAT1(_ZCAT):
    """Trigonometric product front with a complementary last objective."""

    name = "ZCAT1"
    _number = 1


class ZCAT2(_ZCAT):
    """Convex product front built from cosine complements."""

    name = "ZCAT2"
    _number = 2


class ZCAT3(_ZCAT):
    """Linear front defined by prefix means."""

    name = "ZCAT3"
    _number = 3


class ZCAT4(_ZCAT):
    """Linear mean-complement front."""

    name = "ZCAT4"
    _number = 4


class ZCAT5(_ZCAT):
    """Exponential front."""

    name = "ZCAT5"
    _number = 5


class ZCAT6(_ZCAT):
    """Logistic front with a steep central transition."""

    name = "ZCAT6"
    _number = 6


class ZCAT7(_ZCAT):
    """Fifth-power front."""

    name = "ZCAT7"
    _number = 7


class ZCAT8(_ZCAT):
    """Inverted trigonometric product front."""

    name = "ZCAT8"
    _number = 8


class ZCAT9(_ZCAT):
    """Trigonometric front formed by prefix means."""

    name = "ZCAT9"
    _number = 9


class ZCAT10(_ZCAT):
    """Rational front."""

    name = "ZCAT10"
    _number = 10


class ZCAT11(_ZCAT):
    """Disconnected mean-based front."""

    name = "ZCAT11"
    _number = 11


class ZCAT12(_ZCAT):
    """Disconnected inverted product front."""

    name = "ZCAT12"
    _number = 12


class ZCAT13(_ZCAT):
    """Disconnected inverted trigonometric front."""

    name = "ZCAT13"
    _number = 13


class ZCAT14(_ZCAT):
    """Degenerate one-dimensional trigonometric front."""

    name = "ZCAT14"
    _number = 14


class ZCAT15(_ZCAT):
    """Degenerate, disconnected power front."""

    name = "ZCAT15"
    _number = 15


class ZCAT16(_ZCAT):
    """Degenerate, disconnected trigonometric front."""

    name = "ZCAT16"
    _number = 16


class ZCAT17(_ZCAT):
    """Exponential front with a degenerate wedge."""

    name = "ZCAT17"
    _number = 17


class ZCAT18(_ZCAT):
    """Fifth-power front with two degenerate wedges."""

    name = "ZCAT18"
    _number = 18


class ZCAT19(_ZCAT):
    """Oscillatory front with one- and high-dimensional regions."""

    name = "ZCAT19"
    _number = 19


class ZCAT20(_ZCAT):
    """Fifth-power front with one- and high-dimensional regions."""

    name = "ZCAT20"
    _number = 20


_BENCHMARKS = (
    ZCAT1, ZCAT2, ZCAT3, ZCAT4, ZCAT5, ZCAT6, ZCAT7, ZCAT8, ZCAT9, ZCAT10,
    ZCAT11, ZCAT12, ZCAT13, ZCAT14, ZCAT15, ZCAT16, ZCAT17, ZCAT18, ZCAT19, ZCAT20,
)
__all__ = [benchmark.__name__ for benchmark in _BENCHMARKS]
