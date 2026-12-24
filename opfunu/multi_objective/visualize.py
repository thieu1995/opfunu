"""Plots for reference fronts, Pareto decisions, and optimizer results."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .benchmark import _integer


def plot_pareto_front(problem, n_points=200, *, objectives=None, values=None, kind="auto",
                      ax=None, title=None, filename=None):
    """Plot a benchmark's reference front and return its Matplotlib figure.

    Select zero-based objective columns with ``objectives`` and optionally
    overlay objective values of shape ``(N, problem.n_obj)``. Use ``kind="scatter"``
    for projections in up to three dimensions, ``"parallel"`` for normalized
    parallel coordinates, or ``"pairs"`` for a scatter matrix. The default uses
    scatter for up to three selected objectives, then parallel coordinates.

    Pass ``ax`` to draw a scatter or parallel plot on existing axes and
    ``filename`` to save the figure. If the benchmark has no reference front,
    supplied values can still be plotted. The caller handles feasibility and
    Pareto dominance when selecting values to overlay.
    """
    return _plot(problem.pareto_front(n_points), values, problem.n_obj, objectives, kind, ax,
                 f"{problem.name} Pareto front" if title is None else title, filename, "f", "Reference front")


def plot_pareto_set(problem, n_points=200, *, dimensions=None, decisions=None, kind="auto",
                    ax=None, title=None, filename=None):
    """Plot Pareto-optimal decisions and return their Matplotlib figure.

    Select zero-based decision columns with ``dimensions`` and optionally
    overlay decisions of shape ``(N, problem.ndim)``. Plot kinds, axes,
    and saving work as in :func:`plot_pareto_front`.
    """
    return _plot(problem.pareto_set(n_points), decisions, problem.ndim, dimensions, kind, ax,
                 f"{problem.name} Pareto set" if title is None else title, filename, "x", "Reference set")


def _project(matrix, width, columns, name):
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != width or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite array of shape (N, {width})")
    return matrix[:, columns] if len(matrix) else None


def _plot(reference, candidates, width, columns, kind, ax, title, filename, prefix, reference_label):
    indices = tuple(range(width)) if columns is None else tuple(_integer("column", col, 0) for col in columns)
    if not indices or len(set(indices)) != len(indices) or max(indices) >= width:
        raise ValueError(f"columns must be distinct indices in [0, {width - 1}]")

    reference = _project(reference, width, indices, "reference")
    candidates = _project(candidates, width, indices, "candidates")
    series = []
    if reference is not None:
        series.append((reference, reference_label, "#147d83"))
    if candidates is not None:
        series.append((candidates, "Candidates", "#d7562b"))
    if not series:
        raise ValueError("No reference points are available. Supply objective values or decision vectors to plot.")

    labels = [f"{prefix}{col + 1}" for col in indices]
    if kind == "auto":
        kind = "scatter" if len(labels) <= 3 else "parallel"

    if kind == "scatter":
        figure = _scatter(series, labels, ax, title)
    elif kind == "parallel":
        figure = _parallel(series, labels, ax, title)
    elif kind == "pairs":
        if ax is not None:
            raise ValueError("A scatter matrix creates its own axes")
        figure = _pairs(series, labels, title)
    else:
        raise ValueError("kind must be 'auto', 'scatter', 'parallel', or 'pairs'")

    if filename is not None:
        figure.savefig(filename, bbox_inches="tight")
    return figure


def _scatter(series, labels, ax, title):
    ndim = len(labels)
    if ndim > 3:
        raise ValueError("A scatter plot needs one to three selected columns")
    if ax is None:
        figure = plt.figure(figsize=(7, 5), constrained_layout=True)
        ax = figure.add_subplot(projection="3d" if ndim == 3 else None)
    if (getattr(ax, "name", None) == "3d") != (ndim == 3):
        raise ValueError("Supply 3D axes for three columns and 2D axes otherwise")
    for data, label, color in series:
        coordinates = data.T if ndim > 1 else (data[:, 0], np.zeros(len(data)))
        ax.scatter(*coordinates, s=19, alpha=0.78, color=color, label=label, linewidths=0)
    ax.set_xlabel(labels[0])
    if ndim > 1:
        ax.set_ylabel(labels[1])
    else:
        ax.set_yticks([])
    if ndim == 3:
        ax.set_zlabel(labels[2])
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    if len(series) > 1:
        ax.legend()
    return ax.figure


def _parallel(series, labels, ax, title):
    if len(labels) < 2:
        raise ValueError("Parallel coordinates need at least two selected columns")
    if ax is None:
        _, ax = plt.subplots(figsize=(max(7, 0.62 * len(labels)), 4.8), constrained_layout=True)
    if getattr(ax, "name", None) == "3d":
        raise ValueError("Parallel coordinates need 2D axes")

    combined = np.concatenate([data for data, _, _ in series])
    lower = combined.min(axis=0)
    span = combined.max(axis=0) - lower
    columns = np.arange(len(labels))
    for data, label, color in series:
        normalized = np.divide(data - lower, span, out=np.full(data.shape, 0.5), where=span != 0)
        coordinates = np.stack((np.broadcast_to(columns, data.shape), normalized), axis=-1)
        ax.add_collection(LineCollection(coordinates, colors=color, alpha=0.24, linewidths=1., label=label))
    ax.set(xlim=(columns[0], columns[-1]), ylim=(-0.035, 1.035),
           xticks=columns, xticklabels=labels, ylabel="Normalized value", title=title)
    ax.grid(True, alpha=0.25)
    if len(series) > 1:
        ax.legend()
    return ax.figure


def _pairs(series, labels, title):
    count = len(labels)
    size = max(4.5, 1.85 * count)
    figure, grid = plt.subplots(count, count, squeeze=False, figsize=(size, size), constrained_layout=True)
    for row, axes in enumerate(grid):
        for col, ax in enumerate(axes):
            if col > row:
                ax.set_visible(False)
                continue
            for data, label, color in series:
                if row == col:
                    ax.hist(data[:, col], bins="auto", color=color, alpha=0.55, label=label)
                else:
                    ax.scatter(data[:, col], data[:, row], s=9, color=color, alpha=0.6, linewidths=0, label=label)
            if row == count - 1:
                ax.set_xlabel(labels[col])
            if col == 0 and row > 0:
                ax.set_ylabel(labels[row])
            ax.grid(True, alpha=0.15)
    figure.suptitle(title)
    if len(series) > 1:
        grid[0, 0].legend(loc="best", fontsize="small")
    return figure
