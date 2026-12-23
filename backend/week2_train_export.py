import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from week2_blade_domain import TurbineBladeDomain3D

class CoupledThermoFluidNet(nn.Module):
    """
    4D-to-5D Physics-Informed Neural Network predicting [u, v, w, p, T]
    from spatial-temporal coordinates [x, y, z, t] on AMD ROCm / CUDA.
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 5):
        super().__init__()
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 5))
        self.net = nn.Sequential(*layers)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)

def compute_thermo_fluid_loss(model: nn.Module, xt: torch.Tensor, nu: float = 0.01, alpha: float = 0.03) -> torch.Tensor:
    """Computes coupled 3D continuity, momentum, and advection-diffusion energy residuals."""
    xt = xt.clone().detach().requires_grad_(True)
    out = model(xt)
    u, v, w, p, T = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5]
    ones = torch.ones_like(u)

    du = torch.autograd.grad(u, xt, grad_outputs=ones, create_graph=True)[0]
    dv = torch.autograd.grad(v, xt, grad_outputs=ones, create_graph=True)[0]
    dw = torch.autograd.grad(w, xt, grad_outputs=ones, create_graph=True)[0]
    dp = torch.autograd.grad(p, xt, grad_outputs=ones, create_graph=True)[0]
    dT = torch.autograd.grad(T, xt, grad_outputs=ones, create_graph=True)[0]

    u_xx = torch.autograd.grad(du[:, 0:1], xt, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(du[:, 1:2], xt, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    u_zz = torch.autograd.grad(du[:, 2:3], xt, grad_outputs=ones, create_graph=True)[0][:, 2:3]

    T_xx = torch.autograd.grad(dT[:, 0:1], xt, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    T_yy = torch.autograd.grad(dT[:, 1:2], xt, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    T_zz = torch.autograd.grad(dT[:, 2:3], xt, grad_outputs=ones, create_graph=True)[0][:, 2:3]

    res_cont = du[:, 0:1] + dv[:, 1:2] + dw[:, 2:3]
    res_mom_x = du[:, 3:4] + (u * du[:, 0:1] + v * du[:, 1:2] + w * du[:, 2:3]) + dp[:, 0:1] - nu * (u_xx + u_yy + u_zz)
    res_energy = dT[:, 3:4] + (u * dT[:, 0:1] + v * dT[:, 1:2] + w * dT[:, 2:3]) - alpha * (T_xx + T_yy + T_zz)

    return torch.mean(res_cont ** 2 + res_mom_x ** 2 + res_energy ** 2)

def train_and_export(epochs: int = 1500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training AeroTwin Week 2 Coupled Thermo-Fluid PINN on: {device}")

    domain = TurbineBladeDomain3D(n_span=40, n_chord=50)
    surface_verts = domain.generate_surface_mesh()
    bcs = domain.sample_boundary_conditions(n_bc=2048)

    wall_xt = torch.tensor(bcs["wall_xt"], device=device)
    wall_T = torch.tensor(bcs["wall_T_target"], device=device)
    inlet_xt = torch.tensor(bcs["inlet_xt"], device=device)

    model = CoupledThermoFluidNet(hidden_dim=128, num_layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=600, gamma=0.5)

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        col_np = domain.sample_fluid_thermal_domain(n_points=3072)
        col_xt = torch.tensor(col_np, device=device)
        loss_pde = compute_thermo_fluid_loss(model, col_xt)

        # Boundary losses: smoothed wall temperature + no-slip velocity & hot gas inlet
        pred_wall = model(wall_xt)
        loss_wall_T = torch.mean((pred_wall[:, 4:5] - wall_T) ** 2)
        loss_wall_vel = torch.mean(pred_wall[:, 0:3] ** 2)

        pred_inlet = model(inlet_xt)
        loss_inlet = torch.mean((pred_inlet[:, 0:1] - 1.0) ** 2 + (pred_inlet[:, 4:5] - 1.0) ** 2)

        # Initial condition at t = 0 -> ambient 300K (T_norm = 0)
        ic_xt = wall_xt.clone()
        ic_xt[:, 3] = 0.0
        loss_ic = torch.mean(model(ic_xt)[:, 4:5] ** 2)

        loss = loss_pde + 5.0 * (loss_wall_T + loss_wall_vel + loss_inlet + loss_ic)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 300 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs} | Total Loss: {loss.item():.6f} | PDE: {loss_pde.item():.6f}")

    print(f"Completed Week 2 training in {time.time() - start_time:.2f}s on {device}")

    # Export 21-frame thermo-fluid predictions (Temperature in K + Velocity magnitude in m/s)
    model.eval()
    timesteps_sec = [round(t * 0.5, 1) for t in range(21)]
    export_payload = {
        "metadata": {
            "model": "AeroTwin_Week2_Coupled_ThermoFluid_PINN",
            "temp_min_K": 300.0,
            "temp_max_K": 1200.0,
            "vel_min_ms": 0.0,
            "vel_max_ms": 120.0,
            "timesteps_sec": timesteps_sec,
            "num_vertices": len(surface_verts),
            "n_span": 40,
            "n_chord": 50,
        },
        "vertices": surface_verts.tolist(),
        "temperature_frames_K": {},
        "velocity_frames_ms": {},
    }

    xyz_tensor = torch.tensor(surface_verts, device=device)
    with torch.no_grad():
        for t_sec in timesteps_sec:
            t_col = torch.full((len(surface_verts), 1), t_sec / 10.0, device=device)
            xt_eval = torch.cat([xyz_tensor, t_col], dim=1)
            preds = model(xt_eval)

            vel_mag = torch.linalg.norm(preds[:, 0:3], dim=1) * 120.0
            T_kelvin = 300.0 + torch.clamp(preds[:, 4], 0.0, 1.0) * 900.0

            export_payload["temperature_frames_K"][f"{t_sec:.1f}"] = T_kelvin.cpu().numpy().round(2).tolist()
            export_payload["velocity_frames_ms"][f"{t_sec:.1f}"] = vel_mag.cpu().numpy().round(2).tolist()

    for out_path in ("../data/blade_week2_predictions.json", "../frontend/public/blade_week2_predictions.json"):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(export_payload, f)
        print(f"Exported Week 2 thermo-fluid predictions -> {out_path}")

if __name__ == "__main__":
    train_and_export(epochs=1500)
