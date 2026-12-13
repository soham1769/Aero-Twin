
import numpy as np
import matplotlib.pyplot as plt

# Thermal diffusivity
alpha = 0.01

# Grid size
nx, ny = 50, 50
dx = 1.0 / (nx - 1)
dy = 1.0 / (ny - 1)

# Time settings
dt = 0.0001
steps = 500

# Initial temperature
T = np.zeros((ny, nx))

# Heat source at the center
T[25, 25] = 100

# Heat simulation
for step in range(steps):
    T_new = T.copy()

    T_new[1:-1, 1:-1] = T[1:-1, 1:-1] + alpha * dt * (
        (T[1:-1, 2:] - 2*T[1:-1, 1:-1] + T[1:-1, :-2]) / dx**2
        +
        (T[2:, 1:-1] - 2*T[1:-1, 1:-1] + T[:-2, 1:-1]) / dy**2
    )

    T = T_new

# Display result
plt.imshow(T, cmap="hot", origin="lower")
plt.colorbar(label="Temperature")
plt.title("AeroTwin - Heat Distribution")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

print("Heat simulation completed!")
