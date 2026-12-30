
"""Coordinate and temperature preprocessing for Aero-Twin."""

import numpy as np


AMBIENT_K = 300.0
HOT_K = 1200.0


def normalize_coordinates(points, spatial_bounds):
    """Normalize x, y, z coordinates to [-1, 1]."""
    points = np.asarray(points, dtype=np.float32)
    bounds = np.asarray(spatial_bounds, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Coordinates must have shape (N, 3).")

    if bounds.shape != (3, 2):
        raise ValueError("Bounds must have shape (3, 2).")

    ranges = bounds[:, 1] - bounds[:, 0]

    if np.any(ranges <= 0):
        raise ValueError("Invalid spatial bounds.")

    return 2.0 * (points - bounds[:, 0]) / ranges - 1.0


def normalize_temperature(temperature_kelvin):
    """Convert Kelvin temperatures to normalized [0, 1] values."""
    temperature = np.asarray(temperature_kelvin, dtype=np.float32)

    if not np.isfinite(temperature).all():
        raise ValueError("Temperature contains non-finite values.")

    return (temperature - AMBIENT_K) / (HOT_K - AMBIENT_K)


def denormalize_temperature(normalized_temperature):
    """Convert normalized model output back to Kelvin."""
    normalized = np.asarray(normalized_temperature, dtype=np.float32)

    if not np.isfinite(normalized).all():
        raise ValueError("Normalized temperature contains non-finite values.")

    return AMBIENT_K + normalized * (HOT_K - AMBIENT_K)


if __name__ == "__main__":
    sample = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

    normalized = normalize_coordinates(
        sample,
        ((-1, 1), (-0.30, 0.30), (-1, 1)),
    )

    temperature = normalize_temperature([300, 750, 1200])
    restored = denormalize_temperature(temperature)

    print("Coordinate normalization:", normalized)
    print("Normalized temperatures:", temperature)
    print("Restored Kelvin values:", restored)
