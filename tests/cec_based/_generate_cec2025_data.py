"""Package the fixed GNBG-II parameters from the official MATLAB archive."""

import argparse
from pathlib import Path

import numpy as np


def pack_case(problem, extra=()):
    ndim, count = problem["Dimension"], problem["o"]
    case = np.empty((), dtype=[
        ("centers", "<f8", (count, ndim)), ("rotations", "<f8", (count, ndim, ndim)),
        ("weights", "<f8", (count, ndim)), ("amplitudes", "<f8", (count, 2)),
        ("frequencies", "<f8", (count, 4)), ("powers", "<f8", (count,)),
        ("biases", "<f8", (count,)), ("optimum", "<f8", (ndim,)), ("minimum", "<f8"),
        ("lower", "<f8"), ("upper", "<f8"), ("max_evals", "<i8"), ("threshold", "<f8"),
        *((name, dtype) for name, dtype, _ in extra),
    ])
    rotations = np.asarray(problem["RotationMatrix"]).reshape(ndim, ndim, count)
    case[()] = (problem["Component_MinimumPosition"], np.moveaxis(rotations, -1, 0), problem["Component_H"],
                problem["Mu"], problem["Omega"], problem["lambda"], problem["ComponentSigma"],
                problem["OptimumPosition"], problem["OptimumValue"], problem["MinCoordinate"], problem["MaxCoordinate"],
                problem["MaxEvals"], problem["AcceptanceThreshold"], *(value for _, _, value in extra))
    return case


def load_case(path):
    from scipy.io import loadmat

    return pack_case(loadmat(path, simplify_cells=True)["GNBG"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory containing the official f1.mat through f24.mat")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root / "opfunu" / "cec_based" / "data_2025"
    output.mkdir(exist_ok=True)
    cases = {f"f{pid}": load_case(args.reference / f"f{pid}.mat") for pid in range(1, 25)}
    np.savez_compressed(output / "gnbg_ii.npz", **cases)


if __name__ == "__main__":
    main()
