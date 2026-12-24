"""Shared configuration and evaluation for the ZCAT test problems."""

import numpy as np

from ..benchmark import MultiObjectiveBenchmark, _integer
from . import _geometry as geo


def _mean_square(w):
    return 10 * np.mean(w**2, axis=1)


def _maximum(w):
    return 10 * np.max(np.abs(w), axis=1)


def _multimodal(w):
    return (10 / 3) * np.mean(w**2 + (1 - np.cos(9 * np.pi * w)), axis=1)


def _oscillatory_maximum(w):
    peak = np.sqrt(np.max(np.abs(w), axis=1))
    mean = np.mean(0.5 * (1 + np.cos(9 * np.pi * w)), axis=1)
    return (5 / (np.e - 1)) * (np.expm1(peak) + np.e - np.exp(mean))


def _deceptive_mean(w):
    return 10 * np.mean(np.abs(w)**0.002, axis=1) - 0.7 * _multimodal(w)


def _deceptive_maximum(w):
    return 10 * np.mean(np.abs(w), axis=1)**0.002 - 0.7 * _oscillatory_maximum(w)


_DISTANCES = (_mean_square, _maximum, _multimodal, _oscillatory_maximum, _deceptive_mean, _deceptive_maximum)
_SHAPES = (
    geo.sine_product, geo.cosine_complement, geo.linear_mean, geo.linear, geo.exponential,
    geo.logistic, geo.fifth_power, geo.inverted_sine_product, geo.sine_mean, geo.rational,
    geo.disconnected_linear, geo.disconnected_inverted, geo.disconnected_sine, geo.degenerate_sine,
    geo.degenerate_power, geo.degenerate_disconnected, geo.exponential_wedge, geo.fifth_power_wedges,
    geo.hybrid_wave, geo.hybrid_fifth,
)
_LINKS = (4, 5, 2, 7, 9, 4, 5, 2, 7, 9, 3, 10, 1, 6, 8, 10, 1, 8, 6, 3)
_DISCONNECTED = {
    11: geo.SEGMENTS[4],
    12: geo.SEGMENTS[3],
    13: tuple((1 - upper, 1 - lower) for lower, upper in reversed(geo.SEGMENTS[3])),
    15: geo.SEGMENTS[3],
    16: geo.SEGMENTS[5],
}


class _ZCAT(MultiObjectiveBenchmark):
    """ZCAT configuration from the paper and the authors' C evaluator.

    The default is three objectives and ten variables per objective.
    ``complicated_ps`` enables the published decision-variable linkage.
    ``level`` selects one of six distance functions and ``bias`` transforms
    distance residuals. ``imbalance`` alternates distance functions by objective.
    """

    def __init__(self, ndim=None, n_obj=3, *, level=1, complicated_ps=True, bias=False, imbalance=False):
        n_obj = _integer("n_obj", n_obj, 2)
        ndim = 10 * n_obj if ndim is None else _integer("ndim", ndim, n_obj - 1)
        level = _integer("level", level, 1)
        if level > 6:
            raise ValueError("level must be an integer from 1 to 6")
        for label, value in (("complicated_ps", complicated_ps), ("bias", bias), ("imbalance", imbalance)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{label} must be a boolean")
        self.level = level
        self.complicated_ps = bool(complicated_ps)
        self.bias = bool(bias)
        self.imbalance = bool(imbalance)
        self._widths = np.arange(1, ndim + 1, dtype=float)
        self._scales = np.arange(1, n_obj + 1, dtype=float)**2
        super().__init__(ndim, n_obj, (-0.5 * self._widths, 0.5 * self._widths))

    @classmethod
    def _supports_configuration(cls, ndim, n_obj):
        n_obj = 3 if n_obj is None else n_obj
        return n_obj >= 2 and (ndim is None or ndim >= n_obj - 1)

    def _split_regions(self, y):
        if self._number in (14, 15, 16):
            return ((slice(None), 1),)
        head_size = self.n_obj - 1
        if self._number in (19, 20) and head_size > 1:
            intervals = geo.HYBRID_19 if self._number == 19 else geo.HYBRID_20
            low_dimension = geo.hybrid_rows(y[:, 0], intervals)
            return ((low_dimension, 1), (~low_dimension, head_size))
        return ((slice(None), head_size),)

    def _tail_target(self, positions):
        count = self.ndim - positions.shape[1]
        if not self.complicated_ps or count == 0:
            return np.full((len(positions), count), 0.221)
        phase = (2 * np.pi / count) * np.arange(count)
        return geo.linkage(positions, phase, _LINKS[self._number - 1])

    def _penalties(self, residual):
        distance = np.empty((len(residual), self.n_obj))
        if self.bias:
            residual = np.abs(residual)**0.05
        for i in range(self.n_obj):
            group = residual[:, i::self.n_obj] if i < residual.shape[1] else residual[:, :1]
            reduce = (_oscillatory_maximum if i % 2 else _mean_square) if self.imbalance else _DISTANCES[self.level - 1]
            distance[:, i] = reduce(group)
        return distance

    def _evaluate(self, X):
        y = (X + 0.5 * self._widths) / self._widths
        objectives = _SHAPES[self._number - 1](y[:, :self.n_obj - 1], self.n_obj)
        for rows, size in self._split_regions(y):
            if size < self.ndim:
                region = y[rows]
                residual = region[:, size:] - self._tail_target(region[:, :size])
                residual[np.abs(residual) < geo.EPSILON] = 0.
                objectives[rows] += self._penalties(residual)
        return objectives * self._scales

    def _pareto_set(self, n_points):
        rng = np.random.default_rng(42)
        y = np.empty((n_points, self.ndim))
        y[:, :self.n_obj - 1] = rng.uniform(size=(n_points, self.n_obj - 1))
        if self._number in _DISCONNECTED:
            segments = np.asarray(_DISCONNECTED[self._number])
            bands = np.arange(n_points) % len(segments)
            lower, upper = segments[bands].T
            y[:, 0] = rng.uniform(lower, upper)
        else:
            y[:, 0] = np.linspace(0, 1, n_points)

        x = np.empty_like(y)
        head = self.n_obj - 1
        x[:, :head] = y[:, :head] * self._widths[:head] - 0.5 * self._widths[:head]
        y[:, :head] = (x[:, :head] + 0.5 * self._widths[:head]) / self._widths[:head]
        for rows, size in self._split_regions(y):
            target = self._tail_target(y[rows, :size])
            x[rows, size:] = target * self._widths[size:] - 0.5 * self._widths[size:]
        return x
