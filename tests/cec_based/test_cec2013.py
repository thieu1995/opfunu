#!/usr/bin/env python
# Created by "Thieu" at 19:57, 02/07/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pytest
import opfunu


@pytest.mark.parametrize("number, expected_10d, expected_30d", [
    (1, 16544.06391272718, 78099.1965265902),
    (2, 2286843376.423414, 11979557069.14187),
    (3, 5.003025531525136e20, 1.254695064450464e26),
    (4, 2725732.295655436, 976412330.0254836),
    (5, 36379.8556336835, 400777.2550109305),
    (6, 672.1026426356973, 34923.73612900121),
    (7, 86994949.17769913, 13614664295.08923),
    (8, -693.6161732611827, -694.1686915108253),
    (9, -581.6279900736391, -542.3917052934951),
    (10, 2838.495904257934, 19630.34062785625),
    (11, -84.52536027712279, 1925.292619227464),
    (12, -23.70855627386186, 1264.967570786312),
    (13, 131.4473282158527, 1323.282867771833),
    (14, 5178.551158422325, 14270.60960676783),
    (15, 3867.20224509711, 12357.97281373694),
    (16, 227.4663489182954, 217.2899389110185),
    (17, 537.9726007485293, 1640.606107813125),
    (18, 668.9437472322612, 1804.314726077837),
    (19, 176221.9457345725, 8912778.203886025),
    (20, 605, 615),
    (21, 1637.700421091463, 3730.364572164487),
    (22, 5654.976628673463, 14154.29007398634),
    (23, 4824.415386977285, 12728.31269937994),
    (24, 1722.16972706367, 2221.034280835258),
    (25, 1422.885396480636, 1695.993628204726),
    (26, 10421.27732892327, 79330.51297432101),
    (27, 2266.611956985948, 5578.143052849905),
    (28, 2910.465285672136, 39303.91405229479),
])
def test_cec2013_matches_competition_reference(number, expected_10d, expected_30d):
    # https://github.com/P-N-Suganthan/CEC2013/blob/master/cec13-c-code.zip
    benchmark = getattr(opfunu.cec_based, f"F{number}2013")
    for ndim, expected in ((10, expected_10d), (30, expected_30d)):
        problem = benchmark(ndim=ndim)
        if number == 8:
            # Near the optimum, cosine arguments stay stable across floating-point implementations.
            candidate = problem.x_global + np.linspace(-1., 1., ndim)
        else:
            candidate = np.arange(1., ndim + 1)
        np.testing.assert_allclose(problem.evaluate(candidate), expected, rtol=2e-10, atol=1e-8)


@pytest.mark.parametrize("number, expected", [
    (14, 1965.582778680932), (15, 3332.579363631814), (22, 2906.145686216148),
    (23, 4159.466488675002), (24, 1799.964432669172), (26, 2193.023329610633), (28, 12578.52201463372),
])
def test_cec2013_reported_schwefel_candidate_matches_reference(number, expected):
    benchmark = getattr(opfunu.cec_based, f"F{number}2013")(ndim=10)
    candidate = [-82.1329371, 6.52854211, 47.31195851, 70.16835564, -14.57431125,
                 -40.47929051, 61.4423116, 14.46334738, 93.69871427, -33.37875619]
    result = benchmark.evaluate(candidate)
    assert result >= benchmark.f_global
    np.testing.assert_allclose(result, expected, rtol=2e-10, atol=1e-8)
