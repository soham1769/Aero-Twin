"""
AeroTwin - Week 3, Day 2: Inverse PINN for Thermal Diffusivity Discovery
Discovers the unknown physical parameter alpha (thermal diffusivity) directly
from the 25 noisy virtual thermocouple sensors generated on Day 1.
Runs in FP32 on AMD Radeon RX 7600 XT (ROCm 7.2.1) for stable 2nd-order autograd.
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# Configuration & Paths
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENSOR_JSON = os.path.join(BASE_DIR, "..", "data", "mock_sensors_week3.json")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "aerotwin_week3_inverse.pt")
HISTORY_JSON = os.path.join(BASE_DIR, "..", "data", "week3_inverse_history.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# Training hyperparameters
EPOCHS = 1500
LR_NET = 1e-3
LR_ALPHA = 5e-3
LAMBDA_PDE = 1.0
LAMBDA_DATA = 10.0
NUM_COLLOCATION = 2048

# Initial guess (intentionally wrong so we can watch it converge!)
ALPHA_INIT = 0.005      # m^2/s (deliberately offset from true baseline ~0.025)
ALPHA_TRUE_REF = 0.025  # Reference diffusivity for relative error tracking


# ------------------------------------------------------------------
# Inverse PINN Model ([x, y, z, t] -> T, plus learnable log_alpha)
# ------------------------------------------------------------------
class InverseHeatPINN(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=128, num_layers=5, alpha_init=0.005):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        # Xavier initialization for Tanh stability
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        # Parameterize alpha in log-space so it stays strictly positive
        self.log_alpha = nn.Parameter(
            torch.tensor([np.log(alpha_init)], dtype=torch.float32)
        )

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.net(xyzt)


def compute_pde_residual(model: InverseHeatPINN, xyzt_col: torch.Tensor) -> torch.Tensor:
    """
    Computes residual of 3D transient heat equation:
        R = dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)
    """
    xyzt_col.requires_grad_(True)
    T = model(xyzt_col)

    grads = torch.autograd.grad(
        T, xyzt_col,
        grad_outputs=torch.ones_like(T),
        create_graph=True,
        retain_graph=True,
    )[0]

    dT_dx = grads[:, 0:1]
    dT_dy = grads[:, 1:2]
    dT_dz = grads[:, 2:3]
    dT_dt = grads[:, 3:4]

    d2T_dx2 = torch.autograd.grad(dT_dx, xyzt_col, torch.ones_like(dT_dx), create_graph=True)[0][:, 0:1]
    d2T_dy2 = torch.autograd.grad(dT_dy, xyzt_col, torch.ones_like(dT_dy), create_graph=True)[0][:, 1:2]
    d2T_dz2 = torch.autograd.grad(dT_dz, xyzt_col, torch.ones_like(dT_dz), create_graph=True)[0][:, 2:3]

    laplacian = d2T_dx2 + d2T_dy2 + d2T_dz2
    residual = dT_dt - model.alpha * laplacian
    return residual


def train_inverse_pinn():
    if not os.path.exists(SENSOR_JSON):
        raise FileNotFoundError(f"Missing Day 1 sensor file: {SENSOR_JSON}")

    with open(SENSOR_JSON, "r") as f:
        sensor_payload = json.load(f)

    obs = np.array(sensor_payload["observations_xyz_t_T"], dtype=np.float32)
    xyzt_data = torch.tensor(obs[:, :4], dtype=torch.float32, device=DEVICE)
    # Normalize T to [0, 1] range (300 K -> 0, 1200 K -> 1) for stable training
    T_min, T_max = 300.0, 1200.0
    T_data_norm = torch.tensor((obs[:, 4:5] - T_min) / (T_max - T_min), dtype=torch.float32, device=DEVICE)

    # Spatial/temporal bounds from sensor observations for collocation sampling
    xyz_min = obs[:, :3].min(axis=0)
    xyz_max = obs[:, :3].max(axis=0)
    t_min, t_max = float(obs[:, 3].min()), float(obs[:, 3].max())

    print(f"[Week 3 Day 2] Device: {DEVICE} (FP32)")
    print(f"[Week 3 Day 2] Loaded {obs.shape[0]} noisy sensor observations")
    print(f"[Week 3 Day 2] Initial alpha guess: {ALPHA_INIT:.6f} m^2/s")

    model = InverseHeatPINN(alpha_init=ALPHA_INIT).to(DEVICE)

    # Separate learning rates for network weights vs. physical parameter alpha
    optimizer = torch.optim.Adam([
        {"params": model.net.parameters(), "lr": LR_NET},
        {"params": [model.log_alpha], "lr": LR_ALPHA},
    ])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    history = []
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()

        # 1. Data loss on the 25 virtual thermocouples
        T_pred_norm = model(xyzt_data)
        loss_data = torch.mean((T_pred_norm - T_data_norm) ** 2)

        # 2. PDE residual loss on fresh random 4D collocation points
        rand_xyz = np.random.uniform(xyz_min, xyz_max, size=(NUM_COLLOCATION, 3)).astype(np.float32)
        rand_t = np.random.uniform(t_min, t_max, size=(NUM_COLLOCATION, 1)).astype(np.float32)
        xyzt_col = torch.tensor(np.hstack([rand_xyz, rand_t]), dtype=torch.float32, device=DEVICE)

        pde_res = compute_pde_residual(model, xyzt_col)
        loss_pde = torch.mean(pde_res ** 2)

        loss = LAMBDA_DATA * loss_data + LAMBDA_PDE * loss_pde
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
            alpha_val = float(model.alpha.item())
            rel_err_pct = abs(alpha_val - ALPHA_TRUE_REF) / ALPHA_TRUE_REF * 100.0
            history.append({
                "epoch": epoch,
                "loss_total": round(float(loss.item()), 6),
                "loss_data": round(float(loss_data.item()), 6),
                "loss_pde": round(float(loss_pde.item()), 6),
                "alpha_est": round(alpha_val, 6),
                "rel_error_pct": round(rel_err_pct, 2),
            })
            if epoch == 1 or epoch % 150 == 0 or epoch == EPOCHS:
                print(
                    f"Epoch {epoch:4d}/{EPOCHS} | "
                    f"Loss: {loss.item():.5f} (Data: {loss_data.item():.5f}, PDE: {loss_pde.item():.5f}) | "
                    f"alpha: {alpha_val:.6f} (err: {rel_err_pct:.2f}%)"
                )

    elapsed = time.time() - start_time
    final_alpha = float(model.alpha.item())

    # Save PyTorch weights + learned alpha
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "discovered_alpha": final_alpha,
        "alpha_init": ALPHA_INIT,
        "T_min": T_min,
        "T_max": T_max,
    }, WEIGHTS_PATH)

    # Save convergence history for Day 3 API & Day 4 UI chart
    out_payload = {
        "metadata": {
            "model": "AeroTwin_Week3_Inverse_Heat_PINN",
            "device": str(DEVICE),
            "epochs": EPOCHS,
            "training_time_sec": round(elapsed, 2),
            "alpha_init": ALPHA_INIT,
            "alpha_discovered": round(final_alpha, 6),
            "alpha_reference": ALPHA_TRUE_REF,
            "final_rel_error_pct": round(abs(final_alpha - ALPHA_TRUE_REF) / ALPHA_TRUE_REF * 100.0, 2),
        },
        "history": history,
    }
    os.makedirs(os.path.dirname(HISTORY_JSON), exist_ok=True)
    with open(HISTORY_JSON, "w") as f:
        json.dump(out_payload, f, indent=2)

    print(f"[Week 3 Day 2] Training complete in {elapsed:.1f}s")
    print(f"[Week 3 Day 2] Saved weights -> {WEIGHTS_PATH}")
    print(f"[Week 3 Day 2] Saved convergence log -> {HISTORY_JSON}")


if __name__ == "__main__":
    train_inverse_pinn()