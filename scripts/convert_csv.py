"""Convert locally downloaded vibration CSVs into the project's MAT schema."""
import argparse
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat, savemat


def number(path):
    match = re.search(r"(\d+)$", path.stem)
    if match is None:
        raise ValueError(f"Cannot read the chronological index of {path.name}.")
    return int(match[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("format", choices=["xjtu", "phm"])
    p.add_argument("input_dir", type=Path)
    p.add_argument("output_mat", type=Path)
    p.add_argument("--column", type=int, required=True, help="Zero-based CSV column index.")
    p.add_argument("--windows-per-file", type=int, required=True,
                   help="Number of consecutive, nonoverlapping 2560-point rows per CSV.")
    p.add_argument("--compare-mat", type=Path, help="Verify row-for-row values against a local MAT.")
    args = p.parse_args()
    try:
        if args.column < 0 or args.windows_per_file < 1:
            raise ValueError("Column must be nonnegative and window count must be positive.")
        is_xjtu = args.format == "xjtu"
        key, width = ("sample", 32768) if is_xjtu else ("H_data", 2560)
        if 2560 * args.windows_per_file > width:
            raise ValueError("Requested windows exceed the expected CSV waveform width.")
        pattern = "*.csv" if is_xjtu else "acc_*.csv"
        files = sorted(args.input_dir.glob(pattern), key=number)
        indices = [number(path) for path in files]
        if not indices or any(b != a + 1 for a, b in zip(indices, indices[1:])):
            raise ValueError("Expected consecutive, unique numbered vibration CSV files.")
        rows = []
        for path in files:
            wave = np.loadtxt(path, delimiter=",", skiprows=int(is_xjtu),
                              usecols=(args.column,), encoding="utf-8-sig")
            if wave.shape != (width,) or not np.isfinite(wave).all():
                raise ValueError(f"{path.name} needs {width} finite values in the selected column.")
            rows.append(wave[:2560 * args.windows_per_file].reshape(-1, 2560))
        matrix = np.concatenate(rows)
        if args.compare_mat:
            reference = loadmat(args.compare_mat, variable_names=[key])[key]
            np.testing.assert_allclose(matrix, reference, rtol=0, atol=0)
        args.output_mat.parent.mkdir(parents=True, exist_ok=True)
        with args.output_mat.open("xb") as stream:
            savemat(stream, {key: matrix}, do_compression=True)
        print(f"{args.output_mat.name}:{key} {matrix.shape}")
    except (AssertionError, KeyError, OSError, ValueError) as exc:
        p.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
