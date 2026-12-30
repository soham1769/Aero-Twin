
"""Geometry loading utilities for Aero-Twin."""

import json
from pathlib import Path

import numpy as np


def validate_geometry(vertices):
    """Validate and return an Nx3 blade surface point array."""
    vertices = np.asarray(vertices, dtype=np.float32)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Geometry must have shape (N, 3).")

    if len(vertices) == 0:
        raise ValueError("Geometry contains no vertices.")

    if not np.isfinite(vertices).all():
        raise ValueError("Geometry contains NaN or infinite values.")

    return vertices


def load_blade_geometry(file_path):
    """
    Load blade vertices from:
    - DeepXDE prediction JSON containing a 'vertices' field
    - NumPy .npy file
    - CSV file containing x, y, z columns
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Geometry file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if "vertices" not in payload:
            raise ValueError("JSON does not contain a 'vertices' field.")

        vertices = payload["vertices"]

    elif suffix == ".npy":
        vertices = np.load(path)

    elif suffix == ".csv":
        vertices = np.loadtxt(
            path,
            delimiter=",",
            skiprows=1,
            usecols=(0, 1, 2),
        )

    else:
        raise ValueError("Supported formats: .json, .npy, .csv")

    return validate_geometry(vertices)


if __name__ == "__main__":
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    prediction_file = root / "data" / "deepxde_blade_predictions.json"

    vertices = load_blade_geometry(prediction_file)

    print("Geometry loaded successfully.")
    print("Vertices:", vertices.shape)
    print("Finite values:", np.isfinite(vertices).all())
