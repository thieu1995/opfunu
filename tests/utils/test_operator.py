#!/usr/bin/env python
# Created by "Travis" at 10:00, 13/09/2023 ---------%
#       Github: https://github.com/firestrand       %
# --------------------------------------------------%

import numpy as np
import pytest
from opfunu.utils import operator


def test_lennard_jones_func_zero_result():
    """
    The CEC2019 version when zero results in penalization of 1.0e20
    """
    x = np.zeros(18)
    assert abs(operator.lennard_jones_func(x) - 1.5e21) <= 1e-8


@pytest.mark.parametrize("x", [[-2.0], np.array([-2.0]), np.array([[-2.0]])])
def test_elliptic_func_single_element(x):
    result = operator.elliptic_func(x)
    assert np.isscalar(result)
    assert result == 4.0


@pytest.mark.parametrize("x", [[2.0, 3.0], (2.0, 3.0), np.array([[2.0], [3.0]])])
def test_elliptic_func_flattens_input(x):
    assert operator.elliptic_func(x) == 9_000_004.0


@pytest.mark.parametrize("x", [[1., -2., 3.], np.array([[1., -2., 3.]]), np.array([[1.], [-2.], [3.]])])
def test_zakharov_func_matches_cec_with_array_like_input(x):
    assert operator.zakharov_func(x) == 104.0


def test_schaffer_f7_func_matches_cec():
    assert operator.schaffer_f7_func([1., -2., 3.]) == pytest.approx(9.633399807616533, rel=2e-12)


def test_modified_schwefel_func_above_the_folding_boundary():
    # The reported point has an internal Schwefel coordinate near 997.55.
    assert operator.modified_schwefel_func([576.585766]) == pytest.approx(441.29350852, abs=1e-8)
