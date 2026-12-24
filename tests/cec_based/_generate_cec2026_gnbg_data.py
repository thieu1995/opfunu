"""Package the fixed GNBG-III parameters from the official MATLAB archive."""

import argparse
from pathlib import Path

import numpy as np

from ._generate_cec2025_data import pack_case


def main():
    from scipy.io import loadmat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="GNBG_III_Benchmarks directory from the official archive")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    cases = {}
    for pid in range(1, 25):
        path, = args.reference.glob(f"F{pid}_*.mat")
        problem = loadmat(path, simplify_cells=True)["GNBG"]
        metadata = (
            ("noise_std", "<f8", problem["NoiseLevel"]),
            ("shift_std", "<f8", problem["DynamicShift"]),
            ("shift_period", "<i8", problem["DynamicPeriod"]),
            ("shift_lower", "<f8", problem["MinRandOptimaPos"]),
            ("shift_upper", "<f8", problem["MaxRandOptimaPos"]),
        )
        cases[f"f{pid}"] = pack_case(problem, metadata)
    np.savez_compressed(root / "opfunu" / "cec_based" / "data_2026" / "gnbg_iii.npz", **cases)


if __name__ == "__main__":
    main()
