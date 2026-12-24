"""Pareto-front shapes and linked decision variables for ZCAT."""

import numpy as np


EPSILON = np.finfo(float).eps
HYBRID_19 = ((0., 0.2), (0.4, 0.6))
HYBRID_20 = ((0.1, 0.4), (0.6, 0.9))

# Segment endpoints from the authors' K3.seg, K4.seg, and K5.seg.
SEGMENTS = {
    3: ((0., 0.243933581942011), (0.417357435020449, 0.643933581942011), (0.817357435020257, 1.)),
    4: ((0., 0.174238272815722), (0.298112453586178, 0.459952558530008),
        (0.583826743124699, 0.745666844244294), (0.869541025014755, 1.)),
    5: ((0., 0.135518656634451), (0.231865241678485, 0.357740878856673),
        (0.454087466874766, 0.579963101078895), (0.676309689096988, 0.802185323301117),
        (0.898531908344865, 1.)),
}


def in_interval(values, lower, upper):
    return ((lower - values) < EPSILON) & ((values - upper) < EPSILON)


def hybrid_rows(first, intervals):
    return in_interval(first, *intervals[0]) | in_interval(first, *intervals[1])


def _product_shape(components, complements):
    prefix = np.cumprod(np.column_stack((np.ones(len(components)), components)), axis=1)
    return prefix[:, ::-1] * np.column_stack((np.ones(len(components)), complements[:, ::-1]))


def _mean_shape(components, complements):
    width = components.shape[1]
    prefix = np.cumsum(np.column_stack((np.zeros(len(components)), components)), axis=1)
    others = (prefix[:, -2::-1] + complements[:, ::-1]) / np.arange(width, 0, -1)
    return np.column_stack((prefix[:, -1] / width, others))


def _with_last(values, last):
    return np.column_stack((values[:, :-1], last))


def sine_product(y, _):
    angles = np.pi / 2 * y
    sine = np.sin(angles)
    return _with_last(_product_shape(sine, np.cos(angles)), 1 - sine[:, 0])


def cosine_complement(y, _):
    angles = np.pi / 2 * y
    sine = np.sin(angles)
    return _product_shape(1 - np.cos(angles), 1 - sine)


def linear_mean(y, _):
    return _mean_shape(y, 1 - y)


def linear(y, _):
    return np.column_stack((y, 1 - y.mean(axis=1)))


def exponential(y, _):
    return np.column_stack((y, np.expm1(8 * (1 - y.mean(axis=1))) / np.expm1(8)))


def logistic(y, _):
    mean = y.mean(axis=1)
    upper = 1 / (1 + np.exp(-40))
    lower = 1 / (1 + np.exp(40))
    last = (1 / (1 + np.exp(80 * mean - 40)) - lower + 0.05 * (1 - mean)) / (upper - lower + 0.05)
    return np.column_stack((y, last))


def fifth_power(y, _):
    return np.column_stack((y, 0.5 * (1 + np.mean((1 - 2 * y)**5, axis=1))))


def inverted_sine_product(y, _):
    angles = np.pi / 2 * y
    cosine = np.cos(angles)
    return 1 - _product_shape(1 - np.sin(angles), 1 - cosine)


def sine_mean(y, _):
    angles = np.pi / 2 * y
    return _mean_shape(np.sin(angles), np.cos(angles))


def rational(y, _):
    gap = 1 - y.mean(axis=1)
    return np.column_stack((y, 1.02 * gap / (gap + 0.02)))


def _oscillatory(first, segments):
    phase = (2 * segments - 1) * np.pi * first
    return (np.cos(phase) - 1 + 2 * first + 4 * segments * (1 - first)) / (4 * segments)


def disconnected_linear(y, _):
    return _with_last(linear_mean(y, None), _oscillatory(y[:, 0], 4))


def disconnected_inverted(y, _):
    shape = 1 - _product_shape(1 - y, y)
    return _with_last(shape, _oscillatory(y[:, 0], 3))


def disconnected_sine(y, _):
    shape = _with_last(sine_mean(y, None), _oscillatory(y[:, 0], 3))
    return 1 - shape


def _degenerate_sine(y, n_obj, exponent, ripple, last):
    first = y[:, :1]
    sine = np.sin(np.pi / 2 * first)
    if n_obj == 2:
        return np.column_stack((sine**exponent, last))
    powers = exponent + np.arange(n_obj - 2) / (n_obj - 2)
    wave = 0.5 * (1 - np.cos(ripple * np.pi * first))
    return np.column_stack((sine**powers, wave, last))


def degenerate_sine(y, n_obj):
    return _degenerate_sine(y, n_obj, 2, 3, np.cos(np.pi / 2 * y[:, 0]))


def degenerate_power(y, n_obj):
    powers = 1 + np.arange(n_obj - 1) / (4 * n_obj)
    return np.column_stack((y[:, :1]**powers, _oscillatory(y[:, 0], 3)))


def degenerate_disconnected(y, n_obj):
    return _degenerate_sine(y, n_obj, 1, 5, _oscillatory(y[:, 0], 5))


def exponential_wedge(y, n_obj):
    wedge = np.all(in_interval(y, 0., 0.5), axis=1, keepdims=True)
    return exponential(np.where(wedge, y[:, :1], y), n_obj)


def fifth_power_wedges(y, n_obj):
    wedge = np.all(in_interval(y, 0., 0.4), axis=1) | np.all(in_interval(y, 0.6, 1.), axis=1)
    return fifth_power(np.where(wedge[:, None], y[:, :1], y), n_obj)


def hybrid_wave(y, _):
    positions = np.where(hybrid_rows(y[:, :1], HYBRID_19), y[:, :1], y)
    mean = positions.mean(axis=1)
    return np.column_stack((positions, 1 - mean + np.sin(10 * np.pi * mean) / (10 * np.pi)))


def hybrid_fifth(y, n_obj):
    positions = np.where(hybrid_rows(y[:, :1], HYBRID_20), y[:, :1], y)
    return fifth_power(positions, n_obj)


def _mean_harmonic(angles, phase, weight=1., *, cosine=False):
    sine_term = np.mean(weight * np.sin(angles), axis=1, keepdims=True)
    cosine_term = np.mean(weight * np.cos(angles), axis=1, keepdims=True)
    if cosine:
        return cosine_term * np.cos(phase) - sine_term * np.sin(phase)
    return sine_term * np.cos(phase) + cosine_term * np.sin(phase)


def _mean_abs_sine(angles, phase):
    return sum(np.abs(np.sin(column[:, None] + phase)) for column in angles.T) / angles.shape[1]


def linkage(y, phase, number):
    """Evaluate the selected g function with batch-sized temporary arrays."""
    if number == 1:
        target = 0.5 + 0.5 * _mean_harmonic(1.5 * np.pi * y, phase)
    elif number == 2:
        target = 0.5 + 0.5 * _mean_harmonic(4.5 * np.pi * y, phase, y**2)
    elif number == 3:
        target = 0.5 + 0.5 * _mean_harmonic(2 * np.pi * y, 2 * phase, cosine=True)
    elif number == 4:
        mean = y.mean(axis=1, keepdims=True)
        target = 0.5 + 0.5 * mean * np.cos(4 * np.pi * mean + phase)
    elif number == 5:
        angles = 2 * np.pi * y - 1
        target = 0.5 + (3 * _mean_harmonic(angles, phase) - _mean_harmonic(3 * angles, 3 * phase)) / 8
    elif number == 6:
        angles = 11 * np.pi * y
        rms = np.sqrt(np.mean(y**2, axis=1, keepdims=True))
        harmonics = (3 * _mean_harmonic(angles, phase, cosine=True)
                     + _mean_harmonic(3 * angles, 3 * phase, cosine=True)) / 4
        target = (-10 * np.expm1(-0.4 * rms) + np.e - np.exp(harmonics)) / (-10 * np.expm1(-0.4) + np.e - np.exp(-1))
    elif number == 7:
        mean = y.mean(axis=1, keepdims=True)
        target = (mean + np.exp(np.sin(7 * np.pi * mean - np.pi / 2 + phase)) - np.exp(-1)) / (1 + np.e - np.exp(-1))
    elif number == 8:
        target = _mean_abs_sine(2.5 * np.pi * (y - 0.5), phase)
    elif number == 9:
        mean = y.mean(axis=1, keepdims=True)
        target = 0.5 + 0.5 * (mean - _mean_abs_sine(2.5 * np.pi * y - np.pi / 2, phase))
    else:
        target = 0.5 + 0.5 * _mean_harmonic((4 * y - 2) * np.pi, phase)**3
    return np.clip(target, 0., 1.)
