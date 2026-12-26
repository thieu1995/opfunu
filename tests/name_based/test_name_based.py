#!/usr/bin/env python
# Created by "Thieu" at 20:37, 18/07/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
import pytest
from opfunu import name_based
from opfunu.benchmark import Benchmark


@pytest.mark.parametrize("benchmark, ndim", [
    pytest.param(benchmark, ndim, id=benchmark.__name__)
    for benchmark, ndim in [
        (name_based.Ackley01, 10),
        (name_based.Ackley02, 2),
        (name_based.Ackley03, 2),
        (name_based.Adjiman, 2),
        (name_based.Alpine01, 18),
        (name_based.Alpine02, 18),
        (name_based.AMGM, 11),
        (name_based.BartelsConn, 2),
        (name_based.Beale, 2),
        (name_based.BiggsExp02, 2),
        (name_based.BiggsExp03, 3),
        (name_based.BiggsExp04, 4),
        (name_based.BiggsExp05, 5),
        (name_based.Bird, 2),
        (name_based.Bohachevsky1, 2),
        (name_based.Bohachevsky2, 2),
        (name_based.Bohachevsky3, 2),
        (name_based.Booth, 2),
        (name_based.BoxBetts, 3),
        (name_based.Branin01, 2),
        (name_based.Branin02, 2),
        (name_based.Brent, 2),
        (name_based.Brown, 7),
        (name_based.Bukin02, 2),
        (name_based.Bukin04, 2),
        (name_based.Bukin06, 2),
        (name_based.CamelSixHump, 2),
        (name_based.CamelThreeHump, 2),
        (name_based.ChenBird, 2),
        (name_based.ChenV, 2),
        (name_based.Chichinadze, 2),
        (name_based.ChungReynolds, 9),
        (name_based.Cigar, 9),
        (name_based.Cola, 17),
        (name_based.Colville, 4),
        (name_based.Corana, 4),
        (name_based.CosineMixture, 11),
        (name_based.CrossInTray, 2),
        (name_based.CrossLegTable, 2),
        (name_based.CrownedCross, 2),
        (name_based.Cube, 2),
        (name_based.Damavandi, 2),
        (name_based.Deb01, 11),
        (name_based.Deb03, 11),
        (name_based.Decanomial, 2),
        (name_based.Deceptive, 17),
        (name_based.DeckkersAarts, 2),
        (name_based.DeflectedCorrugatedSpring, 13),
        (name_based.DeVilliersGlasser01, 4),
        (name_based.DeVilliersGlasser02, 5),
        (name_based.DixonPrice, 11),
        (name_based.Dolan, 5),
        (name_based.DropWave, 2),
        (name_based.Easom, 2),
        (name_based.Eckerle4, 3),
        (name_based.EggCrate, 2),
        (name_based.EggHolder, 7),
        (name_based.ElAttarVidyasagarDutta, 2),
        (name_based.Exp2, 2),
        (name_based.Exponential, 7),
        (name_based.FreudensteinRoth, 2),
        (name_based.Gear, 4),
        (name_based.Giunta, 2),
        (name_based.GoldsteinPrice, 2),
        (name_based.Griewank, 17),
        (name_based.Gulf, 3),
        (name_based.Hansen, 2),
        (name_based.Hartmann3, 3),
        (name_based.Hartmann6, 6),
        (name_based.HelicalValley, 3),
        (name_based.Himmelblau, 2),
        (name_based.HolderTable, 2),
        (name_based.Hosaki, 2),
        (name_based.Infinity, 7),
    ]
])
def test_name_based_evaluation_and_metadata(benchmark, ndim):
    problem = benchmark(ndim=ndim)
    result = problem.evaluate(np.ones(ndim))

    assert type(result) is np.float64
    assert isinstance(problem, Benchmark)
    assert isinstance(problem.lb, np.ndarray)
    assert len(problem.lb) == ndim
    assert problem.bounds.shape[0] == ndim
    assert len(problem.x_global) == ndim


@pytest.mark.parametrize("benchmark, ndim", [
    (name_based.Alpine02, 2),
    (name_based.Alpine02, 3),
    (name_based.Alpine02, 6),
    (name_based.Damavandi, 2),
    (name_based.Deb01, 2),
    (name_based.Deb01, 5),
    (name_based.Deb03, 2),
    (name_based.Deb03, 5),
    (name_based.EggHolder, 2),
    (name_based.LennardJones, 6),
    (name_based.Michalewicz, 2),
    (name_based.Mishra07, 2),
    (name_based.Mishra07, 5),
    (name_based.OddSquare, 2),
    (name_based.OddSquare, 10),
    (name_based.Parsopoulos, 2),
])
def test_name_based_optimum(benchmark, ndim):
    problem = benchmark(ndim=ndim)
    assert problem.x_global.shape == (ndim,)
    assert np.all(problem.lb < problem.ub)
    assert problem.evaluate(problem.x_global) == pytest.approx(problem.f_global, rel=1e-6, abs=1e-5)
    assert problem.is_succeed(problem.x_global, tol=1e-4)


def test_deb03_is_real_in_default_bounds():
    problem = name_based.Deb03()
    assert np.all(np.isfinite([problem.evaluate(x) for x in np.linspace(problem.lb, problem.ub, 11)]))
