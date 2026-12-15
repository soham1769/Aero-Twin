
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Heat Diffusion Simulation

alpha = 0.01

nx, ny = 50, 50
dx = 1.0 / (nx - 1)
dy = 1.0 / (ny - 1)

dt = 0.0001
steps = 500

# Initial temperature
T = np.zeros((ny, nx))
T[25, 25] = 100

initial = T.copy()
middle = None

# Heat simulation
for step in range(steps):

    T_new = T.copy()

    T_new[1:-1, 1:-1] = T[1:-1, 1:-1] + alpha * dt * (
        (T[1:-1, 2:] - 2*T[1:-1, 1:-1] + T[1:-1, :-2]) / dx**2
        +
        (T[2:, 1:-1] - 2*T[1:-1, 1:-1] + T[:-2, 1:-1]) / dy**2
    )

    T = T_new

    if step == 249:
        middle = T.copy()

final = T.copy()

# Visualization
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5),
    constrained_layout=True
)

datasets = [initial, middle, final]

titles = [
    "Initial Temperature",
    "After 250 Steps",
    "After 500 Steps"
]

for ax, data, title in zip(axes, datasets, titles):

    im = ax.imshow(
        data,
        cmap="hot",
        origin="lower",
        vmin=0,
        vmax=100,
        interpolation="nearest"
    )

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

# Separate colorbar
fig.colorbar(
    im,
    ax=axes,
    label="Temperature",
    shrink=0.85,
    pad=0.04
)

fig.suptitle(
    "AeroTwin - Heat Diffusion Simulation",
    fontsize=17
)

plt.show()

print("AeroTwin Simulation Completed!")
print("Thermal Diffusivity:", alpha)
print("Total Steps:", steps)
print("Initial Maximum Temperature:", np.max(initial))
print("Final Maximum Temperature:", np.max(final))
