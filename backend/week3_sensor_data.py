"""
AeroTwin - Week 3, Day 1: Mock Thermocouple Sensor Data Generator
Selects virtual sensor coordinates across the 3D NACA-0018 blade mesh,
extracts transient ground-truth temperatures from Week 2 predictions,
and injects realistic Gaussian measurement noise for Inverse PINN discovery.
"""

import json
import os
import numpy as np

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSON = os.path.join(BASE_DIR, "..", "data", "blade_week2_predictions.json")
OUTPUT_DATA_JSON = os.path.join(BASE_DIR, "..", "data", "mock_sensors_week3.json")
OUTPUT_PUBLIC_JSON = os.path.join(BASE_DIR, "..", "frontend", "public", "mock_sensors_week3.json")

NUM_SENSORS = 25
NOISE_STD_K = 2.5          # Realistic K-type thermocouple measurement noise (K)
RANDOM_SEED = 42


def select_sensor_indices(n_span: int, n_chord: int, num_sensors: int = 25) -> list[int]:
    """
    Distributes virtual sensors uniformly across span (5 stations)
    and chord (5 stations) so the inverse solver sees both leading-edge
    heating and root-to-tip conduction gradients.
    """
    grid_side = int(np.sqrt(num_sensors))
    span_idx = np.linspace(2, n_span - 3, grid_side, dtype=int)
    chord_idx = np.linspace(1, n_chord - 2, grid_side, dtype=int)

    indices = []
    for s in span_idx:
        for c in chord_idx:
            flat_idx = int(s * n_chord + c)
            indices.append(flat_idx)
    return indices


def build_sensor_dataset():
    rng = np.random.default_rng(RANDOM_SEED)

    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(f"Could not find Week 2 predictions at {INPUT_JSON}")

    with open(INPUT_JSON, "r") as f:
        week2 = json.load(f)

    meta = week2["metadata"]
    n_span = int(meta["n_span"])
    n_chord = int(meta["n_chord"])
    vertices = np.array(week2["vertices"], dtype=np.float32)
    temp_frames = week2["temperature_frames_K"]
    timesteps = sorted(float(k) for k in temp_frames.keys())

    sensor_indices = select_sensor_indices(n_span, n_chord, NUM_SENSORS)

    sensors = []
    observations = []  # Flat [x, y, z, t, T_noisy] records for Day 2 Inverse PINN

    for s_id, v_idx in enumerate(sensor_indices):
        x, y, z = vertices[v_idx].tolist()
        readings = []

        for t_sec in timesteps:
            key = f"{t_sec:.1f}"
            if key not in temp_frames:
                key = str(t_sec)
            t_true = float(temp_frames[key][v_idx])
            noise = float(rng.normal(0.0, NOISE_STD_K))
            t_noisy = round(max(250.0, t_true + noise), 3)

            readings.append({
                "t": t_sec,
                "T_true_K": round(t_true, 3),
                "T_noisy_K": t_noisy,
                "noise_K": round(noise, 3),
            })
            observations.append([x, y, z, t_sec, t_noisy])

        sensors.append({
            "sensor_id": f"TC-{s_id + 1:02d}",
            "vertex_index": v_idx,
            "coords": [round(x, 5), round(y, 5), round(z, 5)],
            "readings": readings,
        })

    payload = {
        "metadata": {
            "source_model": meta.get("model", "AeroTwin_Week2_Coupled_ThermoFluid_PINN"),
            "num_sensors": len(sensors),
            "num_timesteps": len(timesteps),
            "total_observations": len(observations),
            "noise_std_K": NOISE_STD_K,
            "random_seed": RANDOM_SEED,
        },
        "sensors": sensors,
        "observations_xyz_t_T": observations,
    }

    for out_path in (OUTPUT_DATA_JSON, OUTPUT_PUBLIC_JSON):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[Week 3 Day 1] Wrote {len(observations)} sensor observations -> {out_path}")

    # Quick summary print for verification
    all_noise = [r["noise_K"] for s in sensors for r in s["readings"]]
    print(f"[Stats] Sensors: {len(sensors)} | Timesteps: {len(timesteps)}")
    print(f"[Stats] Noise mean: {np.mean(all_noise):.3f} K | Noise std: {np.std(all_noise):.3f} K")


if __name__ == "__main__":
    build_sensor_dataset()