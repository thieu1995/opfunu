import numpy as np
import pytest

from opfunu import get_all_name_based_functions, name_based


# Numerical reference outputs checked against SciPy 1.18.1. Schwefel26 uses Opfunu's normalization.
REFERENCE_CASES = [
    ("CarromTable", (-0.02526933503381815, -0.9800813756304676)),
    ("Pathological", (0.26838138237089104, 0.5000006139525031)),
    ("Paviani", (-11.621319804617556, 6.37351624253969)),
    ("PenHolder", (-0.4435482446089487, -0.4581265178211462)),
    ("Penalty01", (16216.441001553787, 58510615.31526419)),
    ("Penalty02", (819228.8, 126697819.6)),
    ("PermFunction01", (7.094402441406254, 12.120902441406253)),
    ("PermFunction02", (358.8368062499998, 2912.6588062500036)),
    ("Pinter", (82.44492790445098, 149.61856380109546)),
    ("Plateau", (32.0, 36.0)),
    ("Powell", (345.2348632099999, 12673.50993041001)),
    ("PowerSum", (2697.857946388636, 1077.6943138335891)),
    ("Price01", (31250.0, 212050.0)),
    ("Price02", (1.531483194318396, 1.4385352397566509)),
    ("Price03", (20.03241599999997, 10503.364896000001)),
    ("Price04", (3016761709.0, 7225565717281.0)),
    ("Rastrigin", (33.311129173687206, 46.98764272053934)),
    ("Ratkowsky01", (71878.73111977296, 2159562.3980511813)),
    ("Ratkowsky02", (58455.44671197084, 4045.543800926691)),
    ("Ripple01", (-0.11836772556897032, -0.25734683121007185)),
    ("Ripple25", (-0.009529337129400031, -0.12432984582004807)),
    ("Rosenbrock", (281370.3999999995, 17842659.999999996)),
    ("RosenbrockModified", (80.46041600000001, 131.59999999999994)),
    ("RotatedEllipse01", (162370.04811251583, 3234365.075727339)),
    ("RotatedEllipse02", (16900.0, 327100.0)),
    ("Sargan", (3785.6000000000004, 10544.0)),
    ("Schaffer01", (0.5553822733064271, 0.5016790101484178)),
    ("Schaffer02", (0.40961520662686846, 0.49652337067592694)),
    ("Schaffer03", (0.5376133458341958, 0.5013099624309676)),
    ("Schaffer04", (0.5903847933731315, 0.5035757146089113)),
    ("Schwefel01", (354414.67338197934, 9693917.79691249)),
    ("Schwefel02", (3380.0, 4964.0)),
    ("Schwefel04", (2285.9642, 4161.314600000003)),
    ("Schwefel06", (73.0, 83.0)),
    ("Schwefel20", (52.0, 132.0)),
    ("Schwefel21", (26.0, 70.0)),
    ("Schwefel22", (728.0, 4472.0)),
    ("Schwefel26", (1076.811350268813, 1082.1536506591665)),
    ("Schwefel36", (117879300.0, 26973000.0)),
    ("Shekel05", (-1.4999222195007957, -0.1408173017731888)),
    ("Shekel07", (-1.5583712963638168, -0.18361005503388508)),
    ("Shekel10", (-1.663150313854611, -0.22870933000907287)),
    ("Shubert01", (0.7086265225440173, -93.65667855804685)),
    ("Shubert03", (-4.958047028221695, -1.9880868006554877)),
    ("Shubert04", (1.6835991477118506, -6.32613331956956)),
    ("SineEnvelope", (0.5257003737983807, 0.49950595575476364)),
    ("Sodp", (0.085176, 0.7283280000000001)),
    ("Sphere", (3.54418688, 22.92187136000001)),
    ("Step", (52.0, 132.0)),
    ("Step2", (1404.5, 8736.5)),
    ("Stochastic", None),
    ("StretchedV", (0.019071310773358642, 1.1151044028890167)),
    ("StyblinskiTang", (-17.683899999999994, -54.67269999999998)),
    ("Thurber", (28808829112.019283, 8296072.850318939)),
    ("Treccani", (20.09409999999999, 37.17250000000001)),
    ("Trefethen", (1.9395380657135228, 24.74962388771433)),
    ("Trid", (-29.360000000000014, 260.1760000000001)),
    ("Trigonometric01", (4.137736942192766, 1.041636281535283)),
    ("Trigonometric02", (33350.85123238368, 218693.47858620505)),
    ("Tripod", (50.0, 33.0)),
    ("Ursem03", (1.7730085365025836, -0.3154930776023811)),
    ("Ursem04", (-0.6492632963908679, 0.057226556265372236)),
    ("UrsemWaves", (-0.6384447867409928, -3.308146662174635)),
    ("Vincent", (0.5877945513565043, -0.06338633836433161)),
    ("Wavy", (1.221362946127978, 0.9838601349457119)),
    ("WayburnSeader01", (86.8181847022811, 3661995.207434176)),
    ("WayburnSeader02", (17740748882.334183, 759084220667.6492)),
    ("Weierstrass", (3.579807683048217, 3.9696050272841608)),
    ("Whitley", (199.40658552020295, 22630.006538758553)),
    ("Wolfe", (3.1457953229340667, 2.6660745957578955)),
    ("XinSheYang02", (1.3140275464649473, 3.1047673109410225)),
    ("XinSheYang03", (0.999949865122909, 0.5217053509309034)),
    ("XinSheYang04", (0.07217816748927543, 0.24208189770088925)),
    ("Xor", (1.0806057214816458, 1.1899663948749584)),
    ("YaoLiu09", (33.311129173687206, 46.98764272053934)),
]
CATALOG = [getattr(name_based, name) for name, _ in REFERENCE_CASES]
SCALABLE_CATALOG = [benchmark for benchmark in CATALOG if benchmark.scalable]


@pytest.mark.parametrize("name, expected", [
    pytest.param(name, expected, id=name)
    for name, expected in REFERENCE_CASES if expected is not None
])
def test_name_based_reference_values(name, expected):
    problem = getattr(name_based, name)()
    span = problem.ub - problem.lb
    candidates = (
        problem.lb + span * 0.63,
        problem.lb + span * np.linspace(0.15, 0.81, problem.ndim),
    )
    results = [problem.evaluate(x) for x in candidates]
    np.testing.assert_allclose(results, expected, rtol=2e-10, atol=1e-8)
    assert problem.n_fe == 2


@pytest.mark.parametrize("benchmark", CATALOG, ids=lambda cls: cls.__name__)
def test_name_based_exposes_feasible_global_solution(benchmark):
    assert benchmark in get_all_name_based_functions()
    problem = benchmark()
    assert problem.bounds.shape == (problem.dim_default, 2)
    assert problem.x_global.shape == (problem.ndim,)
    assert np.all(problem.x_global >= problem.lb)
    assert np.all(problem.x_global <= problem.ub)
    assert problem.evaluate(problem.x_global.tolist()) == pytest.approx(problem.f_global, abs=1e-8, rel=0)
    assert problem.is_succeed(problem.x_global)


@pytest.mark.parametrize("benchmark", SCALABLE_CATALOG, ids=lambda cls: cls.__name__)
def test_name_based_resizes_bounds_and_optimum(benchmark):
    problem = benchmark(ndim=10)
    assert problem.x_global.shape == (10,)
    assert np.all(problem.x_global >= problem.lb)
    assert np.all(problem.x_global <= problem.ub)
    assert problem.evaluate(problem.x_global) == pytest.approx(problem.f_global, abs=1e-8, rel=0)


def test_name_based_supports_custom_bounds():
    problem = name_based.Rastrigin(bounds=([-1., -2., -3.], [1., 2., 3.]))
    assert problem.ndim == 3
    np.testing.assert_array_equal(problem.lb, [-1., -2., -3.])
    np.testing.assert_array_equal(problem.ub, [1., 2., 3.])
    assert problem.evaluate([0., 0., 0.]) == 0
    with pytest.raises(ValueError, match="Expected a vector of length 3"):
        problem.evaluate([0., 0.])
    assert problem.n_fe == 1
    with pytest.raises(ValueError, match="bounds must match ndim"):
        name_based.Rastrigin(ndim=2, bounds=([-1.] * 3, [1.] * 3))
    with pytest.raises(ValueError, match="requires ndim=4"):
        name_based.PowerSum(ndim=3)


def test_stochastic_benchmark_uses_one_weight_per_coordinate(monkeypatch):
    weights = np.array([0.25, 0.5, 0.75])

    def uniform(low, high, size):
        assert (low, high, size) == (0., 1., (3,))
        return weights

    monkeypatch.setattr(np.random, "uniform", uniform)
    problem = name_based.Stochastic(ndim=3)
    assert problem.evaluate([2., 0., 1.]) == pytest.approx(1.0)


def test_sargan_keeps_its_minimum_for_alternating_coordinates():
    problem = name_based.Sargan(ndim=4)
    assert problem.evaluate([1., -1., 1., -1.]) == pytest.approx(9.6)
