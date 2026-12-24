#!/usr/bin/env python
# Created by "Thieu" at 06:43, 30/06/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from abc import ABC
from functools import lru_cache
from pathlib import Path

import numpy as np
from opfunu.benchmark import Benchmark


_DATA_DIRECTORY = Path(__file__).resolve().parent


@lru_cache(maxsize=32)
def _read_numeric_data(path, modified_ns, size):
    data = np.loadtxt(path, dtype=float)
    data.setflags(write=False)
    return data


def _supports_dimension(benchmark, ndim):
    if ndim is None:
        return True
    if type(ndim) is not int:
        return False
    if not benchmark.dim_changeable:
        return ndim == benchmark.dim_default
    return (ndim >= benchmark.dim_min
            and (benchmark.dim_max is None or ndim <= benchmark.dim_max)
            and (benchmark.dim_supported is None or ndim in benchmark.dim_supported))


class CecBenchmark(Benchmark, ABC):
    """
    Defines an abstract class for optimization benchmark problem.

    All subclasses should implement the ``evaluate`` method for a particular optimization problem.

    Attributes
    ----------
    bounds : list
        The lower/upper bounds of the problem. This a 2D-matrix of [lower, upper] array that contain the lower and upper bounds.
        By default, each problem has its own bounds. But user can try to put different bounds to test the problem.
    ndim : int
        The dimensionality of the problem. It is calculated from bounds
    lb : np.ndarray
        The lower bounds for the problem
    ub : np.ndarray
        The upper bounds for the problem
    f_global : float or None
        The global minimum value, or None when unknown.
    x_global : np.ndarray or None
        A point that attains the global minimum, or None when unknown.
    n_fe : int
        The number of function evaluations that the object has been asked to calculate.
    dim_changeable : bool
        Whether we can change the benchmark function `x` variable length (i.e., the dimensionality of the problem)
    """

    name = "Benchmark name"
    latex_formula = r'f(\mathbf{x})'
    latex_formula_dimension = r'd \in \mathbb{N}_{+}^{*}'
    latex_formula_bounds = r'x_i \in [-2\pi, 2\pi], \forall i \in \llbracket 1, d\rrbracket'
    latex_formula_global_optimum = r'f(0, ..., 0)=-1, \text{ for}, m=5, \beta=15'
    continuous = True
    linear = False
    convex = True
    unimodal = False
    separable = False

    differentiable = True
    scalable = True
    randomized_term = False
    parametric = True
    shifted = True
    rotated = False

    modality = True  # Number of ambiguous peaks, unknown # peaks
    dim_changeable = True
    dim_default = 30
    dim_min = 2
    dim_max = 100
    dim_supported = None

    def __init__(self):
        super().__init__()
        cls = type(self)
        self.dim_changeable = cls.dim_changeable
        self.dim_default = cls.dim_default
        self.dim_max = cls.dim_max
        self.dim_supported = None if cls.dim_supported is None else list(cls.dim_supported)
        self.f_shift = None
        self.f_bias = None
        self.support_path = None
        self.verbose = False

    def make_support_data_path(self, data_name):
        self.support_path = str(_DATA_DIRECTORY / data_name)

    def _load_numeric_data(self, filename):
        path = (Path(self.support_path) / f"{filename}.txt").resolve()
        info = path.stat()
        return _read_numeric_data(path, info.st_mtime_ns, info.st_size).copy()

    def check_shift_data(self, f_shift):
        if type(f_shift) is str:
            return self.load_shift_data(f_shift)
        else:
            if type(f_shift) in [list, tuple, np.ndarray]:
                return np.squeeze(f_shift)
            else:
                raise ValueError(f"The shift data should be a list/tuple or np.array!")

    def check_shift_matrix(self, f_shift, selected_idx=None):
        if type(f_shift) is str:
            if selected_idx is None:
                return self.load_matrix_data(f_shift)
            else:
                return self.load_matrix_data(f_shift)[selected_idx, :self.ndim]
        else:
            if type(f_shift) in [list, tuple, np.ndarray]:
                return np.squeeze(f_shift)
            else:
                raise ValueError(f"The shift data should be a list/tuple or np.array!")

    def check_matrix_data(self, f_matrix, needed_dim=True):
        if type(f_matrix) is str:
            if needed_dim:
                return self.load_matrix_data(f"{f_matrix}{self.ndim}")
            else:
                return self.load_matrix_data(f_matrix)
        else:
            if type(f_matrix) is np.ndarray:
                return np.squeeze(f_matrix)
            else:
                raise ValueError(f"The matrix data should be an orthogonal matrix (2D np.array)!")

    def check_shuffle_data(self, f_shuffle, needed_dim=True):
        if type(f_shuffle) is str:
            if needed_dim:
                return self.load_shift_data(f"{f_shuffle}{self.ndim}")
            else:
                return self.load_shift_data(f_shuffle)
        else:
            if type(f_shuffle) in [list, tuple, np.ndarray]:
                return np.squeeze(f_shuffle)
            else:
                raise ValueError(f"The shuffle data should be a list/tuple or np.array!")

    def check_m_group(self, m_group=None):
        if type(m_group) is not int or m_group <= 0:
            raise ValueError("m_group must be a positive integer")
        if self.ndim < 2 * m_group:
            raise ValueError("ndim must be at least twice m_group")
        return m_group

    def load_shift_data(self, filename=None):
        return self._load_numeric_data(filename).reshape(-1)

    def load_matrix_data(self, filename=None):
        return self._load_numeric_data(filename)

    def load_shift_and_matrix_data(self, filename=None):
        data = self._load_numeric_data(filename)
        shift_data = data[:1, :].ravel()
        matrix_data = data[1:, :]
        return shift_data, matrix_data

    def load_two_matrix_and_shift_data(self, filename=None):
        data = self._load_numeric_data(filename)
        a_matrix = data[:100, :]
        b_matrix = data[100:200, :]
        shift_data = data[200:, :].ravel()
        return shift_data, a_matrix, b_matrix

    @classmethod
    def supports_dimension(cls, ndim):
        """Check dimension support with the default constructor parameters."""
        return _supports_dimension(cls, ndim)

    def is_ndim_compatible(self, ndim):
        return _supports_dimension(self, ndim)

    def check_solution(self, x, dim_max=None, dim_support=None):
        """
        Raise the error if the problem size is not equal to the solution length

        Parameters
        ----------
        x : np.ndarray
            The solution
        dim_max : The maximum number of variables that the function is supported
        dim_support : List of the supported dimensions
        """
        if len(x) != self._ndim:
            raise ValueError(f"{self.__class__.__name__} problem, the length of solution should have {self._ndim} variables!")
        if (dim_max is not None) and (len(x) > dim_max):
            raise ValueError(f"{self.__class__.__name__} problem is not supported ndim > {dim_max}!")
        if (dim_support is not None) and (len(x) not in dim_support):
            raise ValueError(f"{self.__class__.__name__} problem is only supported ndim in {dim_support}!")

    def check_ndim_and_bounds(self, ndim=None, dim_max=None, bounds=None, default_bounds=None):
        """
        Check the bounds when initializing the object.

        Parameters
        ----------
        ndim : int
            The number of dimensions (variables)
        dim_max : int
            The maximum number of dimensions (variables) that the problem is supported
        bounds : list, tuple, np.ndarray
            List of lower bound and upper bound, should use default None value
        default_bounds : np.ndarray
            List of initial lower bound and upper bound values
        """
        name = type(self).__name__
        if bounds is not None:
            selected_bounds = np.array(bounds).T
            selected_ndim = selected_bounds.shape[0]
            if not self.dim_changeable and selected_ndim != self.dim_default:
                raise ValueError(f"{name} requires bounds for {self.dim_default} variables")
        elif ndim is None or not self.dim_changeable:
            selected_bounds = default_bounds
            selected_ndim = default_bounds.shape[0]
            if self.verbose and ndim is not None and ndim != selected_ndim:
                print(f"{name} is fixed at {selected_ndim} variables")
        else:
            if type(ndim) is not int or ndim < 2:
                raise ValueError("ndim must be an integer greater than 1")
            selected_bounds = None
            selected_ndim = ndim

        if dim_max is not None and selected_ndim > dim_max:
            raise ValueError(f"{name} supports at most {dim_max} variables")
        if self.dim_supported is not None and selected_ndim not in self.dim_supported:
            raise ValueError(f"{name} supports only ndim in {self.dim_supported}")
        if selected_bounds is None:
            selected_bounds = np.repeat(default_bounds[:1], selected_ndim, axis=0)

        self._ndim = selected_ndim
        self._bounds = selected_bounds
