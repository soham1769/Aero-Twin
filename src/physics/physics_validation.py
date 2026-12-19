
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULT_FILE = ROOT / "reports" / "heat_simulation_results.npz"
REPORT_FILE = ROOT / "docs" / "physics_validation_report.md"

if not RESULT_FILE.exists():
    raise FileNotFoundError(
        "Run heat_equation_3d.py before validation."
    )

data = np.load(RESULT_FILE)

initial = data["initial"]
middle = data["middle"]
final = data["final"]

alpha = float(data["alpha"])
dt = float(data["dt"])
N = int(data["grid_size"])
L = float(data["length"])

dx = L / (N - 1)

stability = alpha * dt * 3 / dx**2
ambient = 300.0

results = []

def check(name, condition, details):
    status = "PASS" if condition else "FAIL"
    results.append((name, status, details))
    print(f"[{status}] {name}: {details}")

check(
    "Numerical Stability",
    stability <= 1/6,
    f"Factor={stability:.5f}, limit={1/6:.5f}"
)

check(
    "Finite Temperature Values",
    all(np.isfinite(a).all() for a in [initial, middle, final]),
    "All saved temperature values are finite"
)

check(
    "Temperature Lower Bound",
    final.min() >= ambient - 1e-8,
    f"Final minimum={final.min():.2f} K"
)

check(
    "Temperature Diffusion",
    initial.max() > middle.max() > final.max(),
    "Maximum temperature decreases over time"
)

boundary = np.concatenate([
    final[0].ravel(),
    final[-1].ravel(),
    final[:, 0].ravel(),
    final[:, -1].ravel(),
    final[:, :, 0].ravel(),
    final[:, :, -1].ravel()
])

check(
    "Boundary Condition",
    np.allclose(boundary, ambient),
    "Fixed ambient-temperature boundaries"
)

check(
    "3D Grid Dimensions",
    initial.shape == middle.shape == final.shape == (N, N, N),
    f"Grid shape={final.shape}"
)

passed = sum(s == "PASS" for _, s, _ in results)
failed = len(results) - passed

lines = [
    "# Aero-Twin Physics Validation Report",
    "",
    "## Simulation Parameters",
    f"- Grid: {N} x {N} x {N}",
    f"- Thermal diffusivity: {alpha}",
    f"- Time step: {dt}",
    f"- Stability factor: {stability:.5f}",
    "",
    "## Validation Results",
    "",
    "| Test | Status | Details |",
    "|---|---|---|"
]

for name, status, details in results:
    lines.append(f"| {name} | {status} | {details} |")

lines += [
    "",
    "## Temperature Results",
    f"- Initial maximum: {initial.max():.2f} K",
    f"- Middle maximum: {middle.max():.2f} K",
    f"- Final maximum: {final.max():.2f} K",
    f"- Final minimum: {final.min():.2f} K",
    "",
    "## Overall Result",
    f"- Passed: {passed}/{len(results)}",
    f"- Failed: {failed}/{len(results)}",
    "",
    "**PASS**" if failed == 0 else "**FAIL**"
]

REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

print(f"\nValidation: {passed}/{len(results)}")
print(f"Report saved: {REPORT_FILE}")

if failed:
    raise SystemExit("Validation failed.")
