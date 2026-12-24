"""Package the CEC 2013 LSGO data and evaluate test points with the competition C++."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


LIMITS = (100., 5., 32., 100., 5., 32., 100., 100., 5., 32., 100., 100., 100., 100., 100.)
PROBLEM_IDS = range(1, 16)
POINT_NAMES = ("zero", "ramp", "alternating", "sample", "near_minimum", "minimum")


def reference_points(problem_id, minimum):
    ndim = 905 if problem_id in (13, 14) else 1000
    limit = LIMITS[problem_id - 1]
    rng = np.random.default_rng(202013)
    points = [np.zeros(ndim), np.linspace(-0.9 * limit, 0.8 * limit, ndim),
              0.875 * limit * (-1.) ** np.arange(ndim), rng.uniform(-limit, limit, ndim)]
    if minimum is not None:
        perturbation = limit * np.linspace(-0.0007, 0.0009, ndim)
        points.extend((np.clip(minimum + perturbation, -limit, limit), minimum))
    return np.array(points)


def load_data(reference):
    path = reference / "cdatafiles"
    data = {}
    for pid in PROBLEM_IDS:
        prefix = f"F{pid}-"
        data[f"f{pid}_shift"] = np.loadtxt(path / f"{prefix}xopt.txt", dtype="<f8")
        if (path / f"{prefix}s.txt").is_file():
            data[f"f{pid}_sizes"] = np.loadtxt(path / f"{prefix}s.txt", dtype="<i8")
            data[f"f{pid}_weights"] = np.loadtxt(path / f"{prefix}w.txt", dtype="<f8")
            data[f"f{pid}_permutation"] = np.loadtxt(path / f"{prefix}p.txt", delimiter=",", dtype="<i8") - 1
            for size in (25, 50, 100):
                data[f"f{pid}_rotation_{size}"] = np.loadtxt(path / f"{prefix}R{size}.txt", delimiter=",", dtype="<f8")
    return data


def compile_runner(reference, compiler, directory):
    source = directory / "evaluate.cpp"
    runner = directory / "evaluate"
    cases = "\n".join(f"case {pid}: return std::make_unique<F{pid}>();" for pid in PROBLEM_IDS)
    source.write_text(r'''
#include "Header.h"
#include <iomanip>
#include <memory>
#include <stdexcept>

std::unique_ptr<Benchmarks> make_problem(int id) {
    switch (id) {
        CASES
        default: throw std::invalid_argument("invalid problem ID");
    }
}

int main() {
    int id, ndim, count;
    if (!(std::cin >> id >> ndim >> count)) return 1;
    auto problem = make_problem(id);
    problem->nextRun();
    std::vector<double> x(ndim);
    std::cout << std::setprecision(17);
    for (int i = 0; i < count; ++i) {
        for (auto& value : x) {
            if (!(std::cin >> value)) return 2;
        }
        std::cout << problem->compute(x.data()) << '\n';
    }
}
'''.replace("CASES", cases), encoding="utf-8")
    sources = [reference / "Benchmarks.cpp"] + [reference / f"F{pid}.cpp" for pid in PROBLEM_IDS]
    subprocess.run([compiler, "-std=c++14", "-O2", "-ffp-contract=off", "-I", reference, source,
                    *sources, "-o", runner], check=True)
    return runner


def reference_rows(reference, runner, data):
    for pid in PROBLEM_IDS:
        minimum = None if pid == 14 else data[f"f{pid}_shift"]
        if pid == 12:
            minimum = minimum + 1.
        points = reference_points(pid, minimum)
        count, ndim = points.shape
        lines = [f"{pid} {ndim} {count}", *(" ".join(map(str, point)) for point in points)]
        output = subprocess.run([runner], input="\n".join(lines) + "\n", text=True, capture_output=True,
                                cwd=reference, check=True)
        values = [float(value) for value in output.stdout.splitlines()]
        if len(values) != count or not np.isfinite(values).all():
            raise ValueError(f"Invalid C++ results for F{pid}")
        yield (pid, ndim, *values, *([None] * (len(POINT_NAMES) - count)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory containing Benchmarks.cpp and cdatafiles")
    parser.add_argument("--compiler", default="c++")
    args = parser.parse_args()
    reference = args.reference.resolve()

    data = load_data(reference)
    with TemporaryDirectory() as directory:
        runner = compile_runner(reference, args.compiler, Path(directory))
        rows = list(reference_rows(reference, runner, data))

    root = Path(__file__).resolve().parents[2]
    destination = root / "opfunu" / "cec_based" / "data_2013_lsgo"
    destination.mkdir(exist_ok=True)
    np.savez_compressed(destination / "suite.npz", **data)
    with Path(__file__).with_name("cec2013_lsgo_reference.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("problem", "ndim", *POINT_NAMES))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
