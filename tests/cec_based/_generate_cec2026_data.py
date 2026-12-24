"""Export CEC 2026 Niching cases and reference values using the official Python evaluator."""

import argparse
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def reference_points(ndim, first_minimum):
    return np.array([
        np.zeros(ndim),
        np.linspace(-4.75, 4.25, ndim),
        4.875 * (-1.) ** np.arange(ndim),
        first_minimum + np.linspace(-0.11, 0.07, ndim),
    ])


def export_case(problem):
    case = np.empty((), dtype=[
        ("minima", "<f8", (problem.n_minima, problem.dim)),
        ("rotations", "<f8", (problem.n_minima, problem.dim, problem.dim)),
        ("hardness", "<f8", (problem.n_minima,)),
        ("radii", "<f8", (problem.n_minima,)),
        ("scale", "<f8"),
        ("minimum", "<f8"),
        ("rotated", "?"),
    ])
    case[()] = (problem.minima.X, np.asarray(problem.rotation.mat), problem.minima.hard_GO,
                problem.minima.niche_rad, problem.lambda0, problem.minima.f, problem.depend.n_blocks < problem.dim)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory containing the official CMMOP package")
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))

    import pandas as pd
    from CMMOP.ProblemMM import ProblemMM

    root = Path(__file__).resolve().parents[2]
    data = root / "opfunu" / "cec_based" / "data_2026"
    data.mkdir(exist_ok=True)
    fixtures = []
    with patch.object(np, "loadtxt", lru_cache(maxsize=None)(np.loadtxt)), \
            patch.object(pd, "read_excel", lru_cache(maxsize=None)(pd.read_excel)):
        for ndim in (2, 5, 10, 20):
            cases = {}
            for pid, instance in product(range(1, 17), range(1, 16)):
                problem = ProblemMM(pid, instance, ndim)
                problem.form()
                cases[f"f{pid}_i{instance}"] = export_case(problem)
                values = problem.func_eval(reference_points(ndim, problem.minima.X[0])).tolist()
                fixtures.append((pid, ndim, instance, *values))
            np.savez_compressed(data / f"niching_{ndim}.npz", **cases)

    with Path(__file__).with_name("cec2026_reference.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("problem", "ndim", "instance", "zero", "linspace", "alternating", "near_minimum"))
        writer.writerows(fixtures)


if __name__ == "__main__":
    main()
