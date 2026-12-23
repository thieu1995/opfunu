import numpy as np
import pytest

from opfunu.cec_based import F22017, F52017, F92017, F32021, F12022, F32022, F72022


# CEC 2017, 2021, and 2022 values come from the full C evaluators with official data and biases.
# https://github.com/P-N-Suganthan/CEC2017-BoundContrained/blob/master/CEC17_fast_pow-C%2B%2B.zip
# https://github.com/P-N-Suganthan/2021-SO-BCO/blob/main/C-Code.zip
# https://github.com/P-N-Suganthan/2022-SO-BO/blob/main/CEC2022.zip
@pytest.mark.parametrize("benchmark, ndim, expected", [
    (F22017, 10, [1071264.532739424, 2168807163.555311]),
    (F22017, 30, [68824117024813.23, 14639892625772.46]),
    (F52017, 10, [755.2151096559697, 744.9041564103981]),
    (F52017, 30, [767.4705505442369, 760.8248830297597]),
    (F92017, 10, [4777.955235521397, 3881.830612905536]),
    (F92017, 30, [13706.00748525727, 14185.80843567345]),
    (F32021, 10, [903.0224903461765, 1306.296092019981]),
    (F32021, 20, [1244.239037035313, 2625.443049714625]),
    (F12022, 10, [43618621094.08378, 439078638.0164473]),
    (F12022, 20, [12816787412424.91, 904875844853.6808]),
    (F32022, 10, [755.2151096559697, 744.9041564103981]),
    (F32022, 20, [766.991668763317, 753.9894602685283]),
    (F72022, 10, [2558.013877073915, 3064.125611027329]),
    (F72022, 20, [3152.378089385723, 3521.969743154137]),
])
def test_cec_evaluation_matches_reference(benchmark, ndim, expected):
    problem = benchmark(ndim=ndim)
    candidates = (np.arange(1., ndim + 1), np.linspace(-75., 80., ndim))
    results = [problem.evaluate(x) for x in candidates]
    np.testing.assert_allclose(results, expected, rtol=2e-12, atol=1e-8)
