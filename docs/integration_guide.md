
# Aero-Twin DeepXDE Integration Guide

## What Was Integrated

`backend/deepxde_thermal_pinn.py` adds a DeepXDE-based implementation of the project's 3D transient heat-equation PINN using the PyTorch backend.

It uses DeepXDE automatic differentiation for PDE derivatives, a time-dependent PDE dataset, initial conditions, and blade-surface point constraints.

The dimensionless residual is:

```text
u_t - alpha * (u_xx + u_yy + u_zz) = 0
```

where `alpha = 0.08`.

The model inputs are `(x, y, z, t_normalized)` and its output is normalized temperature `u`.

The exported dashboard temperatures are converted using:

```text
T_K = 300 + 900 * clip(u, 0, 1)
```

## Important Geometry Limitation

The repository's existing Week 1 geometry function generates a NACA-0012-like blade **surface point cloud**, not a watertight 3D solid or CAD-conformal volume mesh.

DeepXDE PDE collocation therefore currently uses the enclosing cuboid:

```text
[-1, 1] x [-0.30, 0.30] x [-1, 1]
```

Generated blade-surface points are used to apply hot-leading-edge and cooled-root point constraints.

This is a transparent baseline integration, not a full PDE solution inside the exact blade volume.

A CAD-conformal domain/mesh integration remains a future improvement when a watertight blade volume or suitable mesh is available.

The initial condition is 300 K (normalized output 0) at `t=0`.

Hot leading-edge surface points are constrained to normalized temperature 1 (1200 K), and root surface points to 0 (300 K), at normalized times from 0.1 to 1.0.

Time is normalized to the interval `[0, 1]`; dashboard frame labels map this to 0–10 seconds.

These are the existing project's illustrative assumptions, not calibrated engine operating conditions.

## Installation

Run from the repository root in the project's activated Python environment:

```powershell
python -m pip install -r requirements.txt
```

The DeepXDE PyTorch backend requires PyTorch 2.0 or newer.

The script selects `DDE_BACKEND=pytorch` before importing DeepXDE.

## Smoke Test

Run:

```powershell
python backend/deepxde_thermal_pinn.py --quick
```

The quick run uses only 50 iterations and reduced collocation counts.

It checks that the DeepXDE model builds, trains, evaluates, and exports files. It is not a final-quality model.

## Full Training

Run:

```powershell
python backend/deepxde_thermal_pinn.py
```

Optional training controls:

```powershell
python backend/deepxde_thermal_pinn.py --iterations 2500 --num-domain 4096 --num-boundary 1024 --num-initial 1024
```

## Generated Outputs

The DeepXDE integration generates the following outputs:

- `reports/deepxde/model/`: Saved DeepXDE/PyTorch model checkpoint.
- `reports/deepxde/training_loss.csv`: Training loss history.
- `reports/deepxde/training_metrics.json`: Training configuration and sampled mean absolute PDE residual.
- `data/deepxde_blade_predictions.json`: Exported 21-frame prediction payload.
- `frontend/public/deepxde_blade_predictions.json`: Same prediction payload for Vite's static public assets.

## Frontend Integration

The JSON retains the following structure:

- `metadata`
- `vertices`
- `temperature_frames_K`

The frontend prediction service is configured to load:

```text
/deepxde_blade_predictions.json
```

from the Vite public assets directory.

The frontend prediction service is located at:

```text
frontend/src/services/predictionService.js
```

The dashboard has been launched successfully, and the 3D blade visualization is visible using the DeepXDE prediction payload.

The prediction payload is expected to contain:

- 4,000 blade vertices.
- 21 temperature frames.
- 4,000 temperature values per frame.
- Finite temperature values in every frame.

This confirms frontend visualization availability. It does not independently establish the physical accuracy of the PINN model.

## Validation Checklist

### DeepXDE Model Validation

1. Run the quick smoke test and confirm it exits without an exception.
2. Confirm the model checkpoint and both JSON prediction files are created.
3. Confirm the JSON contains 4,000 vertices and 21 temperature frames, each containing 4,000 temperatures.
4. Inspect `training_metrics.json`. A finite residual confirms evaluation ran, but does not by itself establish model accuracy.

### Frontend Integration Validation

5. Confirm that `frontend/src/services/predictionService.js` loads `/deepxde_blade_predictions.json`.
6. Run the frontend production build:

   ```powershell
   cd frontend
   npm run build
   ```

   Confirm that the build completes successfully.

7. Launch the frontend:

   ```powershell
   npm run dev
   ```

   Confirm that the 3D blade visualization renders.

8. Verify that temperature frames and time controls work correctly, if available in the dashboard.

9. Check the browser developer console for frontend loading or rendering errors.

### Physics Comparison Limitation

10. Compare DeepXDE predictions with the finite-difference baseline only after matching geometry, boundary conditions, time scaling, and initial conditions.

The current DeepXDE model and finite-difference solver use different physical assumptions. Therefore, a direct numerical accuracy comparison is not currently considered scientifically valid.

## Current Integration Status

| Component | Status |
|---|---|
| DeepXDE model implementation | Integrated |
| PyTorch backend | Configured |
| Training checkpoint | Generated |
| Prediction JSON | Generated |
| Blade vertices | 4,000 |
| Temperature frames | 21 |
| Frontend prediction service | Configured for DeepXDE |
| Dashboard 3D visualization | Visually confirmed |
| Numerical physics validation | 6/6 checks passed |
| PINN physical accuracy | Not yet established |
| CAD-conformal geometry | Future improvement |

## References

DeepXDE documentation:

https://deepxde.readthedocs.io/en/stable/user/installation.html
