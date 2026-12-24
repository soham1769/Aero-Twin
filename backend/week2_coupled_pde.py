import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch
from week2_blade_domain import TurbineBladeDomain3D


class CoupledThermoFluidSystem:
    """
    Defines the 3D Incompressible Navier-Stokes + Convective Heat Transfer PDE system
    in DeepXDE (PyTorch backend) for the AeroTwin turbine blade digital twin.

    Inputs:  X = [x, y, z, t]
    Outputs: Y = [u, v, w, p, T]
    """

    def __init__(self, reynolds: float = 150.0, peclet: float = 40.0):
        self.nu = 1.0 / reynolds      # Kinematic viscosity (1 / Re)
        self.alpha = 1.0 / peclet     # Thermal diffusivity (1 / Pe)
        self.domain_helper = TurbineBladeDomain3D(n_span=40, n_chord=50)

    def pde_residuals(self, x: torch.Tensor, y: torch.Tensor) -> list:
        """
        Computes the 5 coupled 3D PDE residuals using DeepXDE automatic differentiation:
          1. Continuity (mass conservation): u_x + v_y + w_z = 0
          2. X-Momentum (Navier-Stokes)
          3. Y-Momentum (Navier-Stokes)
          4. Z-Momentum (Navier-Stokes)
          5. Advection-Diffusion Heat Equation: T_t + u*T_x + v*T_y + w*T_z - alpha*Laplacian(T) = 0
        """
        u = y[:, 0:1]
        v = y[:, 1:2]
        w = y[:, 2:3]

        # First-order temporal and spatial derivatives
        u_x = dde.grad.jacobian(y, x, i=0, j=0)
        u_y = dde.grad.jacobian(y, x, i=0, j=1)
        u_z = dde.grad.jacobian(y, x, i=0, j=2)
        u_t = dde.grad.jacobian(y, x, i=0, j=3)

        v_x = dde.grad.jacobian(y, x, i=1, j=0)
        v_y = dde.grad.jacobian(y, x, i=1, j=1)
        v_z = dde.grad.jacobian(y, x, i=1, j=2)
        v_t = dde.grad.jacobian(y, x, i=1, j=3)

        w_x = dde.grad.jacobian(y, x, i=2, j=0)
        w_y = dde.grad.jacobian(y, x, i=2, j=1)
        w_z = dde.grad.jacobian(y, x, i=2, j=2)
        w_t = dde.grad.jacobian(y, x, i=2, j=3)

        p_x = dde.grad.jacobian(y, x, i=3, j=0)
        p_y = dde.grad.jacobian(y, x, i=3, j=1)
        p_z = dde.grad.jacobian(y, x, i=3, j=2)

        T_x = dde.grad.jacobian(y, x, i=4, j=0)
        T_y = dde.grad.jacobian(y, x, i=4, j=1)
        T_z = dde.grad.jacobian(y, x, i=4, j=2)
        T_t = dde.grad.jacobian(y, x, i=4, j=3)

        # Second-order Laplacian terms (Viscous diffusion & Thermal conduction)
        u_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
        u_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
        u_zz = dde.grad.hessian(y, x, component=0, i=2, j=2)

        v_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)
        v_yy = dde.grad.hessian(y, x, component=1, i=1, j=1)
        v_zz = dde.grad.hessian(y, x, component=1, i=2, j=2)

        w_xx = dde.grad.hessian(y, x, component=2, i=0, j=0)
        w_yy = dde.grad.hessian(y, x, component=2, i=1, j=1)
        w_zz = dde.grad.hessian(y, x, component=2, i=2, j=2)

        T_xx = dde.grad.hessian(y, x, component=4, i=0, j=0)
        T_yy = dde.grad.hessian(y, x, component=4, i=1, j=1)
        T_zz = dde.grad.hessian(y, x, component=4, i=2, j=2)

        # Coupled PDE Equations
        res_continuity = u_x + v_y + w_z
        res_mom_x = u_t + (u * u_x + v * u_y + w * u_z) + p_x - self.nu * (u_xx + u_yy + u_zz)
        res_mom_y = v_t + (u * v_x + v * v_y + w * v_z) + p_y - self.nu * (v_xx + v_yy + v_zz)
        res_mom_z = w_t + (u * w_x + v * w_y + w * w_z) + p_z - self.nu * (w_xx + w_yy + w_zz)
        res_energy = T_t + (u * T_x + v * T_y + w * T_z) - self.alpha * (T_xx + T_yy + T_zz)

        return [res_continuity, res_mom_x, res_mom_y, res_mom_z, res_energy]

    def build_deepxde_problem(self, num_domain: int = 6000, num_boundary: int = 1500):
        """Constructs the DeepXDE TimePDE data object and 5-output FNN architecture."""
        spatial_domain = dde.geometry.Cuboid([-1.2, -0.45, -1.0], [1.2, 0.45, 1.0])
        time_domain = dde.geometry.TimeDomain(0.0, 1.0)
        geomtime = dde.geometry.GeometryXTime(spatial_domain, time_domain)

        bcs_data = self.domain_helper.sample_boundary_conditions(n_bc=num_boundary)
        wall_xt = bcs_data["wall_xt"]
        wall_T = bcs_data["wall_T_target"]
        inlet_xt = bcs_data["inlet_xt"]

        # PointSetBCs enforce no-slip airflow on the blade surface & smoothed thermal profile
        bc_wall_u = dde.icbc.PointSetBC(wall_xt, np.zeros((len(wall_xt), 1), dtype=np.float32), component=0)
        bc_wall_v = dde.icbc.PointSetBC(wall_xt, np.zeros((len(wall_xt), 1), dtype=np.float32), component=1)
        bc_wall_w = dde.icbc.PointSetBC(wall_xt, np.zeros((len(wall_xt), 1), dtype=np.float32), component=2)
        bc_wall_T = dde.icbc.PointSetBC(wall_xt, wall_T, component=4)

        # Hot gas inlet boundary conditions (x = -1.2: u = 1.0, T = 1.0)
        bc_inlet_u = dde.icbc.PointSetBC(inlet_xt, np.ones((len(inlet_xt), 1), dtype=np.float32), component=0)
        bc_inlet_T = dde.icbc.PointSetBC(inlet_xt, np.ones((len(inlet_xt), 1), dtype=np.float32), component=4)

        # Initial condition at t = 0: ambient blade temperature T = 0.0 (300K)
        ic_T = dde.icbc.IC(geomtime, lambda x: 0.0, lambda _, on_initial: on_initial, component=4)

        data = dde.data.TimePDE(
            geomtime,
            self.pde_residuals,
            [bc_wall_u, bc_wall_v, bc_wall_w, bc_wall_T, bc_inlet_u, bc_inlet_T, ic_T],
            num_domain=num_domain,
            num_boundary=num_boundary,
            num_initial=1000,
        )

        # 4 inputs [x, y, z, t] -> 5 hidden layers (128 neurons, tanh) -> 5 outputs [u, v, w, p, T]
        layer_sizes = [4, 128, 128, 128, 128, 128, 5]
        net = dde.nn.FNN(layer_sizes, "tanh", "Glorot normal")
        model = dde.Model(data, net)
        return model


if __name__ == "__main__":
    system = CoupledThermoFluidSystem(reynolds=150.0, peclet=40.0)
    model = system.build_deepxde_problem(num_domain=1024, num_boundary=256)
    model.compile("adam", lr=1e-3)
    print("DeepXDE Coupled 3D Navier-Stokes + Heat System compiled successfully!")
