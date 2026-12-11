"""Local-only MAT loading and source-domain normalization."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def window(x, length):
    if x.ndim != 2 or not len(x) or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty matrix of waveform rows.")
    if x.shape[1] < length:
        return np.pad(x, ((0, 0), (0, length - x.shape[1])), mode="reflect")
    start = (x.shape[1] - length) // 2
    return x[:, start:start + length]


def load_spec(root, spec, length):
    name, key, *counts = spec
    if Path(name).name != name or Path(name).suffix.lower() != ".mat":
        raise ValueError("Specify a local MAT basename in the config.")
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}. See the data section in README.md.")
    try:
        matrix = loadmat(path, variable_names=[key])[key]
    except KeyError as exc:
        raise ValueError(f"{name} has no variable {key}.") from exc
    if counts:
        count = counts[0]
        if not 1 <= count <= len(matrix):
            raise ValueError(f"{name} needs {count} rows, found {len(matrix)}.")
        matrix = matrix[:count]
    return window(matrix, length)


def inventory(root, specs, length):
    for name, key, *counts in specs:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. See the data section in README.md.")
        variables = {key: shape for key, shape, _ in whosmat(path)}
        shape = variables.get(key)
        if shape is None or len(shape) != 2 or shape[1] < 2 or not shape[0]:
            raise ValueError(f"{name}:{key} must be a waveform matrix.")
        if counts and shape[0] < counts[0]:
            raise ValueError(f"{name}:{key} has too few rows for the configured prefix.")
        print(f"{name}:{key} {shape} -> waveform width {length}")


def offline_data(root, config):
    length = config["length"]
    source = np.concatenate([load_spec(root, s, length) for s in config["source"]])
    target = np.concatenate([load_spec(root, s, length) for s in config["target"]])
    mean, std = source.mean(axis=0), source.std(axis=0, ddof=0)
    std[std == 0] = 1
    return normalize(source, mean, std), normalize(target, mean, std), mean, std


def normalize(matrix, mean, std):
    return ((matrix - mean) / std).astype(np.float32)


def input_hashes(root, specs):
    return {name: sha256(root / name) for name in sorted({s[0] for s in specs})}
