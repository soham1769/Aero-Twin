import numpy as np
import torch


class TurbineBladeDomain3D:
    """
    Parametric 3D twisted NACA turbine blade geometry and collocation sampler
    for Week 2 Coupled Navier-Stokes + Heat Transfer DeepXDE modeling.
    """

    def __init__(self, n_span: int = 40, n_chord: int = 50, seed: int = 42):
        self.n_span = n_span
        self.n_chord = n_chord
        self.rng = np.random.default_rng(seed)

    def airfoil_half_thickness(self, xc: np.ndarray, chord: float) -> np.ndarray:
        """Computes NACA-0018 thickness distribution along normalized chord xc in [0, 1]."""
        xc_safe = np.clip(xc, 1e-6, 1.0)
        return (
            0.18
            * chord
            * (
                0.2969 * np.sqrt(xc_safe)
                - 0.1260 * xc_safe
                - 0.3516 * (xc_safe ** 2)
                + 0.2843 * (xc_safe ** 3)
                - 0.1015 * (xc_safe ** 4)
            )
            * 4.0
        )

    def generate_surface_mesh(self) -> np.ndarray:
        """Generates structured 3D surface vertices (x, y, z) for Three.js rendering."""
        z_vals = np.linspace(-1.0, 1.0, self.n_span)
        beta = np.linspace(0.0, np.pi, self.n_chord)
        xc = 0.5 * (1.0 - np.cos(beta))

        points = []
        for zi in z_vals:
            span_ratio = (zi + 1.0) / 2.0
            chord = 1.0 - 0.25 * span_ratio
            twist = 0.35 * span_ratio
            half_t = self.airfoil_half_thickness(xc, chord)
            x_local = (xc - 0.5) * 2.0 * chord

            for side in (-1.0, 1.0):
                y_local = side * half_t
                xr = x_local * np.cos(twist) - y_local * np.sin(twist)
                yr = x_local * np.sin(twist) + y_local * np.cos(twist)
                for k in range(len(xr)):
                    points.append([xr[k], yr[k], zi])

        return np.array(points, dtype=np.float32)

    def sample_fluid_thermal_domain(self, n_points: int = 8192) -> np.ndarray:
        """
        Samples dense 4D (x, y, z, t) collocation points across the 3D boundary layer
        and blade volume over normalized time t in [0, 1] (representing 0s to 10s).
        """
        x = self.rng.uniform(-1.2, 1.2, size=(n_points, 1))
        y = self.rng.uniform(-0.45, 0.45, size=(n_points, 1))
        z = self.rng.uniform(-1.0, 1.0, size=(n_points, 1))
        t = self.rng.uniform(0.0, 1.0, size=(n_points, 1))
        return np.hstack([x, y, z, t]).astype(np.float32)

    def sample_boundary_conditions(self, n_bc: int = 2048) -> dict:
        """
        Generates separate boundary point sets with smoothed root-to-leading-edge
        thermal blending to eliminate Week 1 corner gradient conflicts.
        """
        surface = self.generate_surface_mesh()
        idx = self.rng.choice(len(surface), size=n_bc, replace=True)
        pts = surface[idx]
        t_bc = self.rng.uniform(0.0, 1.0, size=(n_bc, 1)).astype(np.float32)

        x = pts[:, 0:1]
        y = pts[:, 1:2]
        z = pts[:, 2:3]

        # Smooth root cooling factor: 1.0 near root (z = -1.0), 0.0 above z = -0.65
        root_cool_weight = 0.5 * (1.0 - np.tanh((z + 0.82) / 0.08))

        # Leading edge hot gas impingement factor: 1.0 near x <= -0.55, decaying toward trailing edge
        le_heat_weight = 0.5 * (1.0 - np.tanh((x + 0.35) / 0.25))

        # Target normalized temperature in [0, 1] (0 -> 300K, 1 -> 1200K)
        T_target = le_heat_weight * (1.0 - root_cool_weight)

        # Free-stream inlet velocity profile (u_inf = 1.0 normalized, no-slip on blade wall)
        inlet_x = np.full((n_bc, 1), -1.2, dtype=np.float32)
        inlet_y = self.rng.uniform(-0.45, 0.45, size=(n_bc, 1)).astype(np.float32)
        inlet_z = self.rng.uniform(-1.0, 1.0, size=(n_bc, 1)).astype(np.float32)
        inlet_pts = np.hstack([inlet_x, inlet_y, inlet_z, t_bc])

        wall_pts = np.hstack([x, y, z, t_bc])

        return {
            "wall_xt": wall_pts,
            "wall_T_target": T_target.astype(np.float32),
            "inlet_xt": inlet_pts,
        }


if __name__ == "__main__":
    domain = TurbineBladeDomain3D()
    mesh = domain.generate_surface_mesh()
    col = domain.sample_fluid_thermal_domain(4096)
    bcs = domain.sample_boundary_conditions(1024)
    print(f"Surface vertices: {mesh.shape} | Collocation points: {col.shape}")
    print(f"Smoothed T_target range: [{bcs['wall_T_target'].min():.3f}, {bcs['wall_T_target'].max():.3f}]")
