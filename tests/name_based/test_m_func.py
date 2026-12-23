#!/usr/bin/env python
# Created by "Thieu" at 17:37, 30/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np

from opfunu.name_based import Meyer, Mishra07


def test_meyer_certified_optimum_is_in_default_bounds():
    problem = Meyer()
    # NIST MGH10 certified parameter estimates and residual sum of squares.
    optimum = np.array([5.6096364710e-3, 6.1813463463e3, 3.4522363462e2])
    np.testing.assert_array_equal(problem.x_global, optimum)
    assert np.all(problem.lb <= optimum)
    assert np.all(optimum <= problem.ub)
    np.testing.assert_allclose(problem.evaluate(optimum), 8.7945855171e1, rtol=1e-10)
    assert problem.is_succeed(optimum)


def test_mishra07_evaluates_with_numpy_2():
    problem = Mishra07(ndim=3)
    assert problem.evaluate(np.array([1.0, 2.0, 3.0])) == 0.0
    assert problem.evaluate(np.ones(3)) == 25.0
