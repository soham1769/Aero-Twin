\# Aero-Twin DeepXDE Integration Guide



\## What was integrated



`backend/deepxde\_thermal\_pinn.py` adds a DeepXDE-based implementation of the

project's 3D transient heat-equation PINN using the PyTorch backend. It uses

DeepXDE automatic differentiation for the PDE derivatives, a time-dependent

PDE dataset, initial conditions, and blade-surface point constraints.



The dimensionless residual is:



`u\_t - alpha \* (u\_xx + u\_yy + u\_zz) = 0`, with `alpha = 0.08`.



The model inputs are `(x, y, z, t\_normalized)` and its output is normalized

temperature `u`. The exported dashboard temperatures are converted using

`T\_K = 300 + 900 \* clip(u, 0, 1)`.



\## Important geometry limitation



The repository's existing Week 1 geometry function generates a NACA-0012-like

blade \*\*surface point cloud\*\*, not a watertight 3D solid or CAD-conformal volume

mesh. DeepXDE PDE collocation therefore currently uses the enclosing cuboid

`\[-1, 1] x \[-0.30, 0.30] x \[-1, 1]`. Generated blade-surface points are used to

apply hot-leading-edge and cooled-root point constraints. This is a transparent

baseline integration, not a full PDE solution inside the exact blade volume.

A CAD-conformal domain/mesh integration remains a future improvement when a

watertight blade volume or suitable mesh is available.



The initial condition is 300 K (normalized output 0) at `t=0`. Hot leading-edge

surface points are constrained to normalized temperature 1 (1200 K), and root

surface points to 0 (300 K), at normalized times from 0.1 to 1.0. Time is

normalized to the interval `\[0, 1]`; dashboard frame labels map this to 0–10 s.

These are the existing project's illustrative assumptions, not calibrated

engine operating conditions.



\## Install



Run from the repository root in the project's activated Python environment:



```powershell

python -m pip install -r requirements.txt

```



The DeepXDE PyTorch backend requires PyTorch 2.0 or newer. The script selects

`DDE\_BACKEND=pytorch` before importing DeepXDE.



\## Smoke test



```powershell

python backend/deepxde\_thermal\_pinn.py --quick

```



The quick run uses only 50 iterations and reduced collocation counts. It checks

that the DeepXDE model builds, trains, evaluates, and exports files; it is not a

final-quality model.



\## Full training



```powershell

python backend/deepxde\_thermal\_pinn.py

```



Optional training controls:



```powershell

python backend/deepxde\_thermal\_pinn.py --iterations 2500 --num-domain 4096 --num-boundary 1024 --num-initial 1024

```



\## Outputs



\- `reports/deepxde/model/`: saved DeepXDE/PyTorch model checkpoint.

\- `reports/deepxde/training\_loss.csv`: training loss history.

\- `reports/deepxde/training\_metrics.json`: training configuration and sampled

&#x20; mean absolute PDE residual.

\- `data/deepxde\_blade\_predictions.json`: exported 21-frame prediction payload.

\- `frontend/public/deepxde\_blade\_predictions.json`: same payload for Vite's

&#x20; static public assets.



The JSON retains the `metadata`, `vertices`, and `temperature\_frames\_K` shape

used by the existing Week 1 prediction export. The frontend should be updated

to read `deepxde\_blade\_predictions.json` when the team is ready to switch from

the previous PyTorch-only Week 1 output.



\## Validation checklist



1\. Run the quick smoke test and confirm it exits without an exception.

2\. Confirm the model checkpoint and both JSON prediction files are created.

3\. Confirm the JSON contains 4,000 vertices and 21 temperature frames, each

&#x20;  containing 4,000 temperatures.

4\. Inspect `training\_metrics.json`; a finite residual confirms evaluation ran,

&#x20;  but does not by itself establish model accuracy.

5\. Compare DeepXDE predictions with the finite-difference baseline only after

&#x20;  matching geometry, boundary conditions, time scaling, and initial conditions.



DeepXDE documentation: https://deepxde.readthedocs.io/en/stable/user/installation.html



