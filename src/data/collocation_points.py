
"""Space-time collocation point generation for Aero-Twin."""

import numpy as np


def generate_collocation_points(
    num_points=4096,
    spatial_bounds=((-1.0, 1.0), (-0.30, 0.30), (-1.0, 1.0)),
    time_bounds=(0.0, 1.0),
    seed=42,
):
    """
    Generate random PDE collocation points.

    Returns an array with columns: x, y, z, t.
    Bounds match the current DeepXDE bounding-box surrogate.
    """
    if num_points <= 0:
        raise ValueError("num_points must be positive.")

    bounds = np.asarray(spatial_bounds, dtype=np.float32)

    if bounds.shape != (3, 2):
        raise ValueError("spatial_bounds must contain three (min, max) pairs.")

    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Every spatial minimum must be below its maximum.")

    t_min, t_max = time_bounds

    if t_min >= t_max:
        raise ValueError("Invalid time bounds.")

    rng = np.random.default_rng(seed)

    spatial = rng.uniform(
        bounds[:, 0],
        bounds[:, 1],
        size=(num_points, 3),
    )

    time = rng.uniform(
        t_min,
        t_max,
        size=(num_points, 1),
    )

    return np.hstack((spatial, time)).astype(np.float32)


if __name__ == "__main__":
    points = generate_collocation_points()

    print("Collocation points generated.")
    print("Shape:", points.shape)
    print("Finite values:", np.isfinite(points).all())
