"""CEC 2018 MaF problems derived from the WFG toolkit."""

from functools import lru_cache

import numpy as np

from ..dtlz import _spherical_objectives
from ._base import _MaF


def _convex_shape(positions):
    angles = np.pi / 2 * positions
    products = np.cumprod(1 - np.cos(angles), axis=1)
    return products[:, ::-1] * np.column_stack((np.ones(len(angles)), 1 - np.sin(angles[:, :0:-1])))


def _distance_shift(values, scales):
    target = 0.35 * scales
    return np.abs(values - target) / (np.where(values <= target, 0.35, 0.65) * scales)


def _bias_power(averages):
    ratio = 0.98 / 49.98
    return 0.02 + 49.98 * (ratio - (1 - 2 * averages) * np.abs(np.floor(0.5 - averages) + ratio))


def _nonseparable_mean(values):
    width = values.shape[1]
    steps = np.diff(np.sort(values, axis=1), axis=1)
    ranks = np.arange(1, width)
    differences = steps @ (ranks * (width - ranks))
    groups = (width + 1) // 2
    return (np.sum(values, axis=1) + 2 * differences) / (groups * (1 + 2 * width - 2 * groups))


def _zero_crossings(function, lower, upper):
    for _ in range(52):
        middle = (lower + upper) / 2
        negative = function(middle) < 0
        lower = np.where(negative, middle, lower)
        upper = np.where(negative, upper, middle)
    return upper


@lru_cache(maxsize=1)
def _wfg2_pareto_intervals():
    centers = np.arange(5) / 5
    maxima = _zero_crossings(
        lambda x: 10 * np.pi * x * np.sin(5 * np.pi * (x - centers)) - np.cos(5 * np.pi * (x - centers)),
        centers, centers + 0.1,
    )
    targets = maxima * np.cos(5 * np.pi * maxima)**2
    entries = _zero_crossings(lambda x: x * np.cos(5 * np.pi * x)**2 - targets, centers + 0.1, centers + 0.2)
    return np.r_[0., np.nextafter(entries, 1.)], np.r_[maxima, 1.]


class _WFGMaF(_MaF):
    def _search_bounds(self, ndim, n_obj):
        self._scales = 2 * np.arange(1, ndim + 1)
        return 0, self._scales

    def _shifted_distance(self, tail):
        return _distance_shift(tail, self._scales[self.n_obj - 1:])


class MaF10(_WFGMaF):
    """WFG1 with one position variable per angular coordinate."""

    name = "MaF10"

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        positions = (positions / self._scales[:self.n_obj - 1])**0.02
        shift = self._shifted_distance(tail)
        flat = 0.8 * np.minimum(shift / 0.75, 1) + (0.2 / 0.15) * np.maximum(shift - 0.85, 0)
        flat = np.floor(flat * 1e6 + 0.5) / 1e6
        distance = np.average(flat**0.02, axis=1, weights=self._scales[self.n_obj - 1:])
        first = positions[:, 0]
        mixed = 1 - first + np.sin(10 * np.pi * first) / (10 * np.pi)
        return distance[:, None] + np.column_stack((_convex_shape(positions), mixed)) * self._scales[:self.n_obj]

    def _pareto_set(self, n_points):
        return self._decisions(self._positions(n_points)**50, tail=0.35) * self._scales


class MaF11(_WFGMaF):
    """WFG2 with paired distance variables and a disconnected Pareto front."""

    name = "MaF11"

    @classmethod
    def _valid_dimension(cls, ndim, n_obj):
        return ndim >= n_obj + 1 and (ndim - n_obj + 1) % 2 == 0

    def _evaluate(self, X):
        positions, tail = self._partition(X)
        positions = positions / self._scales[:self.n_obj - 1]
        left, right = self._shifted_distance(tail).reshape(len(X), -1, 2).transpose(2, 0, 1)
        distance = np.mean((left + right + 2 * np.abs(left - right)) / 3, axis=1)
        first = positions[:, 0]
        disconnected = 1 - first * np.cos(5 * np.pi * first)**2
        return distance[:, None] + np.column_stack((_convex_shape(positions), disconnected)) * self._scales[:self.n_obj]

    def _pareto_set(self, n_points):
        positions = self._positions(n_points)
        lower, upper = _wfg2_pareto_intervals()
        offsets = np.r_[0., np.cumsum(upper - lower)]
        coordinate = np.linspace(0, offsets[-1], n_points)
        interval = np.minimum(np.searchsorted(offsets[1:], coordinate, side="right"), len(lower) - 1)
        positions[:, 0] = np.clip(lower[interval] + coordinate - offsets[interval], lower[interval], upper[interval])
        return self._decisions(positions, tail=0.35) * self._scales


class MaF12(_WFGMaF):
    """WFG9 with nonseparable reductions and a concave Pareto front."""

    name = "MaF12"

    def _evaluate(self, X):
        normalized = X / self._scales
        suffix = np.cumsum(normalized[:, :0:-1], axis=1)[:, ::-1]
        averages = suffix / np.arange(self.ndim - 1, 0, -1)
        biased = np.column_stack((normalized[:, :-1]**_bias_power(averages), normalized[:, -1]))
        positions, tail = self._partition(biased)

        offset = np.abs(positions - 0.35)
        outer = 1 - 0.95 * (offset - 0.001) / np.where(positions < 0.35, 0.349, 0.649)
        deceptive = np.where(offset <= 0.001, offset / 0.001, outer)

        shift = np.abs(tail - 0.35) / np.where(tail <= 0.35, 0.35, 0.65)
        multimodal = ((1 - np.cos(61 * np.pi * shift)) + 95 * shift**2) / 97
        distance = _nonseparable_mean(multimodal)
        return distance[:, None] + _spherical_objectives(1 - deceptive) * self._scales[:self.n_obj]

    def _pareto_set(self, n_points):
        positions = self._positions(n_points)
        biased = self._decisions(0.35 + 0.001 * positions, tail=0.35)
        decisions = biased.copy()
        tail_sum = decisions[:, -1].copy()
        for i in range(self.ndim - 2, -1, -1):
            decisions[:, i] = biased[:, i]**(1 / _bias_power(tail_sum / (self.ndim - i - 1)))
            tail_sum += decisions[:, i]
        return decisions * self._scales
