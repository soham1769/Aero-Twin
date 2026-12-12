import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training AeroTwin Week 1 PINN on: {device}")
N_SPAN = 40
N_CHORD = 50
def generate_turbine_blade_points(n_span=N_SPAN, n_chord=N_CHORD):
    """Generates a structured 3D twisted NACA-0012-like turbine blade surface mesh."""
    z = np.linspace(-1.0, 1.0, n_span)         
    beta = np.linspace(0, np.pi, n_chord)
    xc = 0.5 * (1 - np.cos(beta))               
    points = []
    for zi in z:
        chord = 1.0 - 0.25 * (zi + 1.0) / 2.0
        twist = 0.35 * (zi + 1.0) / 2.0
        thickness = 0.18 * chord * (
            0.2969 * np.sqrt(xc + 1e-6)
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1015 * xc**4
        )
        x_local = (xc - 0.5) * 2.0 * chord
        for side in [-1.0, 1.0]:
            y_local = side * thickness * 4.0
            xr = x_local * np.cos(twist) - y_local * np.sin(twist)
            yr = x_local * np.sin(twist) + y_local * np.cos(twist)
            for k in range(len(xr)):
                points.append([xr[k], yr[k], zi])
    return np.array(points, dtype=np.float32)
# 3. Physics-Informed Neural Network Architecture
class ThermalPINN(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=5):
        super().__init__()
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    def forward(self, x, y, z, t):
        return self.net(torch.cat([x, y, z, t], dim=1))
# 4. PDE Residual (3D Transient Heat Equation)
alpha = 0.08
def compute_pde_loss(model, x, y, z, t):
    x.requires_grad_(True)
    y.requires_grad_(True)
    z.requires_grad_(True)
    t.requires_grad_(True)
    T = model(x, y, z, t)
    ones = torch.ones_like(T)
    T_t = torch.autograd.grad(T, t, grad_outputs=ones, create_graph=True)[0]
    T_x = torch.autograd.grad(T, x, grad_outputs=ones, create_graph=True)[0]
    T_y = torch.autograd.grad(T, y, grad_outputs=ones, create_graph=True)[0]
    T_z = torch.autograd.grad(T, z, grad_outputs=ones, create_graph=True)[0]
    T_xx = torch.autograd.grad(T_x, x, grad_outputs=ones, create_graph=True)[0]
    T_yy = torch.autograd.grad(T_y, y, grad_outputs=ones, create_graph=True)[0]
    T_zz = torch.autograd.grad(T_z, z, grad_outputs=ones, create_graph=True)[0]
    residual = T_t - alpha * (T_xx + T_yy + T_zz)
    return torch.mean(residual ** 2)
# 5. Training Loop
model = ThermalPINN(hidden_dim=128, num_layers=5).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
blade_surface = generate_turbine_blade_points(n_span=N_SPAN, n_chord=N_CHORD)
blade_tensor = torch.tensor(blade_surface, device=device)
epochs = 2500
start_time = time.time()
for epoch in range(1, epochs + 1):
    optimizer.zero_grad()
    n_col = 4096
    x_col = (torch.rand(n_col, 1, device=device) * 2 - 1)
    y_col = (torch.rand(n_col, 1, device=device) * 0.6 - 0.3)
    z_col = (torch.rand(n_col, 1, device=device) * 2 - 1)
    t_col = torch.rand(n_col, 1, device=device)
    loss_pde = compute_pde_loss(model, x_col, y_col, z_col, t_col)
    # Initial Condition (t = 0 -> 300K)
    idx_ic = torch.randint(0, len(blade_tensor), (1024,))
    pts_ic = blade_tensor[idx_ic]
    t_ic = torch.zeros((1024, 1), device=device)
    loss_ic = torch.mean(model(pts_ic[:, 0:1], pts_ic[:, 1:2], pts_ic[:, 2:3], t_ic) ** 2)
    # Boundary Condition 1: Hot Leading Edge (x <= -0.65 -> 1200K)
    le_mask = blade_tensor[:, 0] <= -0.65
    pts_le = blade_tensor[le_mask]
    t_le = torch.rand((len(pts_le), 1), device=device)
    loss_bc_hot = torch.mean((model(pts_le[:, 0:1], pts_le[:, 1:2], pts_le[:, 2:3], t_le) - 1.0) ** 2)
    # Boundary Condition 2: Cooled Root (z <= -0.95 -> 300K)
    root_mask = blade_tensor[:, 2] <= -0.95
    pts_root = blade_tensor[root_mask]
    t_root = torch.rand((len(pts_root), 1), device=device)
    loss_bc_cold = torch.mean(model(pts_root[:, 0:1], pts_root[:, 1:2], pts_root[:, 2:3], t_root) ** 2)
    loss = loss_pde + 5.0 * loss_ic + 5.0 * loss_bc_hot + 5.0 * loss_bc_cold
    loss.backward()
    optimizer.step()
    scheduler.step()
    if epoch % 500 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d}/{epochs} | Total Loss: {loss.item():.6f} | PDE: {loss_pde.item():.6f}")
print(f"Training completed in {time.time() - start_time:.2f}s on {device}")
#Export 21 Smooth Frames Directly to Data & Frontend Public Folders
model.eval()
timesteps_sec = [round(t * 0.5, 1) for t in range(21)]
export_data = {
    "metadata": {
        "model": "AeroTwin_Week1_3D_Thermal_PINN",
        "temp_min_K": 300.0,
        "temp_max_K": 1200.0,
        "timesteps_sec": timesteps_sec,
        "num_vertices": len(blade_surface),
        "n_span": N_SPAN,
        "n_chord": N_CHORD
    },
    "vertices": blade_surface.tolist(),
    "temperature_frames_K": {}
}
with torch.no_grad():
    x_eval = blade_tensor[:, 0:1]
    y_eval = blade_tensor[:, 1:2]
    z_eval = blade_tensor[:, 2:3]
    for t_sec in timesteps_sec:
        t_norm = torch.full_like(x_eval, t_sec / 10.0)
        T_norm = torch.clamp(model(x_eval, y_eval, z_eval, t_norm), 0.0, 1.0)
        T_kelvin = 300.0 + T_norm * (1200.0 - 300.0)
        export_data["temperature_frames_K"][f"{t_sec:.1f}"] = T_kelvin.squeeze(1).cpu().numpy().round(2).tolist()
paths = [
    "../data/blade_week1_predictions.json",
    "../frontend/public/blade_week1_predictions.json"
]
for out_path in paths:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(export_data, f)
    print(f"Synced predictions -> {out_path}")
