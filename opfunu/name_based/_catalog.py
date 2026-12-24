import numpy as np

from opfunu.benchmark import Benchmark


class _CatalogBenchmark(Benchmark):
    """Dimension, bounds, and evaluation handling for name-based benchmarks."""

    dim_default = 2
    continuous = True
    linear = False
    convex = False
    unimodal = False
    separable = False
    differentiable = True
    scalable = False
    randomized_term = False
    parametric = False
    latex_formula_dimension = r'd = 2'
    _optimal_point = 0.0
    _minimum = 0.0

    def __init__(self, ndim=None, bounds=None):
        super().__init__()
        self.dim_default = type(self).dim_default
        self.dim_changeable = self.scalable

        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.ndim != 2 or bounds.shape[0] != 2:
                raise ValueError("bounds must contain a vector of lower and a vector of upper bounds")
            if ndim is None:
                ndim = bounds.shape[1]
            elif ndim != bounds.shape[1]:
                raise ValueError("bounds must match ndim")
        if ndim is None:
            ndim = self.dim_default
        if type(ndim) is not int or ndim < 2:
            raise ValueError("ndim must be an integer greater than 1")
        if not self.dim_changeable and ndim != self.dim_default:
            raise ValueError(f"{type(self).__name__} requires ndim={self.dim_default}")

        self.check_ndim_and_bounds(bounds=bounds, default_bounds=self._get_default_bounds(ndim))
        self.x_global, self.f_global = self._global_minimum()

    def _get_default_bounds(self, ndim):
        return np.broadcast_to(self._default_bounds, (ndim, 2)).copy()

    def _global_minimum(self):
        return np.broadcast_to(self._optimal_point, (self.ndim,)).copy(), self._minimum

    @property
    def latex_formula_bounds(self):
        lower, upper = self.bounds[0]
        if np.all(self.bounds == self.bounds[0]):
            return rf'x_i \in [{lower:g}, {upper:g}],\quad i=1,\ldots,{self.ndim}'
        return r',\quad '.join(
            rf'x_{{{i}}} \in [{lower:g}, {upper:g}]'
            for i, (lower, upper) in enumerate(self.bounds, 1)
        )

    @property
    def latex_formula_global_optimum(self):
        return rf'f(\mathbf{{x}}^*) = {self.f_global:g}'

    def evaluate(self, x, *args):
        candidate = np.asarray(x, dtype=float)
        if candidate.shape != (self.ndim,):
            raise ValueError(f"Expected a vector of length {self.ndim}")
        self.n_fe += 1
        return np.float64(self._evaluate(candidate))
