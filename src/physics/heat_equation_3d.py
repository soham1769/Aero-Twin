from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Aero-Twin: 3D Transient Heat Diffusion
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Physical and numerical parameters
L = 1.0
N = 31
ALPHA = 0.08
DX = L / (N - 1)
DY = DX
DZ = DX
DT = 0.0005
STEPS = 1000
AMBIENT_K = 300.0
HOT_K = 1200.0
stability = ALPHA * DT * (
    1 / DX**2 + 1 / DY**2 + 1 / DZ**2
)

if stability > (1.0 / 6.0):
    raise ValueError(
        f"Unstable time step: stability factor={stability:.4f}"
    )
# Create 3D grid
x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
z = np.linspace(0, L, N)

X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

# Initial temperature field
T = np.full((N, N, N), AMBIENT_K, dtype=np.float64)

# Localized hot region at the center
hot_region = (
    (X - 0.5)**2
    + (Y - 0.5)**2
    + (Z - 0.5)**2
) <= 0.10**2

T[hot_region] = HOT_K

initial = T.copy()
middle = None

# Explicit finite-difference solver
for step in range(STEPS):
    T_new = T.copy()

    laplacian = (
        (T[2:, 1:-1, 1:-1] - 2*T[1:-1, 1:-1, 1:-1]
         + T[:-2, 1:-1, 1:-1]) / DX**2
        +
        (T[1:-1, 2:, 1:-1] - 2*T[1:-1, 1:-1, 1:-1]
         + T[1:-1, :-2, 1:-1]) / DY**2
        +
        (T[1:-1, 1:-1, 2:] - 2*T[1:-1, 1:-1, 1:-1]
         + T[1:-1, 1:-1, :-2]) / DZ**2
    )

    T_new[1:-1, 1:-1, 1:-1] = (
        T[1:-1, 1:-1, 1:-1]
        + ALPHA * DT * laplacian
    )

    # Fixed ambient-temperature boundaries
    T = T_new

    if step == STEPS // 2 - 1:
        middle = T.copy()

final = T.copy()
np.savez(
    ROOT / "reports" / "heat_simulation_results.npz",
    initial=initial,
    middle=middle,
    final=final,
    alpha=ALPHA,
    dt=DT,
    steps=STEPS,
    grid_size=N,
    length=L
)

# Save middle-plane temperature visualizations
snapshots = [
    ("initial_temperature.png", initial, "Initial Temperature"),
    ("middle_temperature.png", middle, "Middle Temperature"),
    ("final_temperature.png", final, "Final Temperature"),
]

mid = N // 2

for filename, field, title in snapshots:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        field[:, :, mid],
        origin="lower",
        extent=[0, L, 0, L],
        cmap="inferno",
        vmin=AMBIENT_K,
        vmax=HOT_K,
        aspect="equal"
    )
    ax.set_title(f"3D Heat Diffusion - {title} (Middle Z Slice)")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    fig.colorbar(im, ax=ax, label="Temperature (K)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=160)
    plt.close(fig)

# Save final 3D temperature distribution
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

step = 2
scatter = ax.scatter(
    X[::step, ::step, ::step].ravel(),
    Y[::step, ::step, ::step].ravel(),
    Z[::step, ::step, ::step].ravel(),
    c=final[::step, ::step, ::step].ravel(),
    cmap="inferno",
    vmin=AMBIENT_K,
    vmax=HOT_K,
    s=8
)
ax.set_title("Aero-Twin - Final 3D Temperature Distribution")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
fig.colorbar(scatter, ax=ax, label="Temperature (K)", shrink=0.65)
fig.tight_layout()
fig.savefig(FIG_DIR / "temperature_distribution_3d.png", dpi=160)
plt.close(fig)

# Numerical results
print("\nAERO-TWIN 3D HEAT SIMULATION COMPLETED")
print("--------------------------------------")
print(f"Grid dimensions: {N} x {N} x {N}")
print(f"Thermal diffusivity: {ALPHA}")
print(f"Time step: {DT}")
print(f"Total simulated time: {STEPS * DT:.3f} seconds")
print(f"Stability factor: {stability:.5f}")
print(f"Initial maximum: {initial.max():.2f} K")
print(f"Middle maximum: {middle.max():.2f} K")
print(f"Final maximum: {final.max():.2f} K")
print(f"Final minimum: {final.min():.2f} K")
print(f"Final mean: {final.mean():.2f} K")
print(f"Figures saved in: {FIG_DIR}")
