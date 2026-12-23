#!/usr/bin/env python
# Created by "Travis" at 10:00, 13/09/2023 ---------%
#       Github: https://github.com/firestrand       %
# --------------------------------------------------%

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from opfunu import get_all_cec_based_functions
from opfunu.cec_based import F72008


def test_cec_data_loads_without_pkg_resources(tmp_path):
    source_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=source_root)
    subprocess.run(
        [sys.executable, "-c", "import sys\n"
         "sys.modules['pkg_resources'] = None\n"
         "from opfunu.cec_based import F12022\n"
         "benchmark = F12022(ndim=10)\n"
         "assert benchmark.evaluate(benchmark.x_global) == 300.0\n"],
        cwd=tmp_path, env=env, check=True,
    )


def test_whenNdimNone_thenDefaultNdimUsed():
    allFunctions = get_all_cec_based_functions()
    for f in allFunctions:
        f_default = f()
        assert f_default.ndim == f_default.dim_default, f'{f.__name__} failed to have ndim == dim_default'


@pytest.mark.parametrize("benchmark", get_all_cec_based_functions(), ids=lambda cls: cls.__name__)
def test_cec_optimum_and_bounded_samples(benchmark):
    problem = benchmark()
    rng = np.random.default_rng(20261223)
    samples = rng.uniform(problem.lb, problem.ub, size=(8, problem.ndim))
    values = np.array([problem.evaluate(x) for x in samples])
    assert np.isfinite(values).all()

    if benchmark is F72008:
        assert problem.x_global is None and problem.f_global is None
        return

    assert np.isfinite(problem.f_global)
    assert np.isfinite(problem.x_global).all()
    if problem.bounds_are_constraints:
        assert np.all(problem.x_global >= problem.lb)
        assert np.all(problem.x_global <= problem.ub)

    value = problem.evaluate(problem.x_global)
    assert value == pytest.approx(problem.f_global, abs=problem.epsilon, rel=0)
    assert problem.is_succeed(problem.x_global)
    assert np.all(values >= problem.f_global - problem.epsilon)
