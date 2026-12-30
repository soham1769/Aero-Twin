"""
AeroTwin - Week 3, Day 3: FastAPI Live Inference & Inverse Discovery API
Serves the trained InverseHeatPINN weights (.pt) on ROCm FP32, along with
mock thermocouple sensor locations and alpha convergence telemetry.
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# App & CORS Setup (allows Vite dev server on localhost:5173)
# ------------------------------------------------------------------
app = FastAPI(title="AeroTwin Week 3 Inverse PINN API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Paths & Device
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
WEEK2_JSON = os.path.join(DATA_DIR, "blade_week2_predictions.json")
SENSOR_JSON = os.path.join(DATA_DIR, "mock_sensors_week3.json")
HISTORY_JSON = os.path.join(DATA_DIR, "week3_inverse_history.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights", "aerotwin_week3_inverse.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------
# Match Day 2 InverseHeatPINN Architecture Exactly
# ------------------------------------------------------------------
class InverseHeatPINN(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=128, num_layers=5, alpha_init=0.005):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self.log_alpha = nn.Parameter(
            torch.tensor([np.log(alpha_init)], dtype=torch.float32)
        )

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.net(xyzt)


# ------------------------------------------------------------------
# Startup Loading
# ------------------------------------------------------------------
with open(WEEK2_JSON, "r") as f:
    WEEK2_DATA = json.load(f)

VERTICES_NP = np.array(WEEK2_DATA["vertices"], dtype=np.float32)  # (4000, 3)
VERTICES_TENSOR = torch.tensor(VERTICES_NP, dtype=torch.float32, device=DEVICE)

SENSORS_PAYLOAD = {}
if os.path.exists(SENSOR_JSON):
    with open(SENSOR_JSON, "r") as f:
        SENSORS_PAYLOAD = json.load(f)

HISTORY_PAYLOAD = {}
if os.path.exists(HISTORY_JSON):
    with open(HISTORY_JSON, "r") as f:
        HISTORY_PAYLOAD = json.load(f)

model = InverseHeatPINN().to(DEVICE)
WEIGHTS_LOADED = False
DISCOVERED_ALPHA = None
T_MIN, T_MAX = 300.0, 1200.0

if os.path.exists(WEIGHTS_PATH):
    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    DISCOVERED_ALPHA = float(checkpoint.get("discovered_alpha", model.alpha.item()))
    T_MIN = float(checkpoint.get("T_min", 300.0))
    T_MAX = float(checkpoint.get("T_max", 1200.0))
    WEIGHTS_LOADED = True
    print(f"[Week 3 API] Loaded {WEIGHTS_PATH} on {DEVICE} | alpha={DISCOVERED_ALPHA:.6f}")
else:
    print(f"[Week 3 API] Warning: {WEIGHTS_PATH} not found. Run week3_inverse_pinn.py first.")


# ------------------------------------------------------------------
# Request Schema
# ------------------------------------------------------------------
class PredictRequest(BaseModel):
    timestep_sec: float = Field(default=5.0, ge=0.0, le=10.0)
    inlet_temp_K: float = Field(default=1200.0, ge=400.0, le=1800.0)
    root_temp_K: float = Field(default=300.0, ge=250.0, le=600.0)


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "weights_loaded": WEIGHTS_LOADED,
        "discovered_alpha": round(DISCOVERED_ALPHA, 6) if DISCOVERED_ALPHA else None,
        "num_vertices": int(VERTICES_NP.shape[0]),
        "num_sensors": len(SENSORS_PAYLOAD.get("sensors", [])),
    }


@app.get("/api/week3/sensors")
def get_sensors():
    if not SENSORS_PAYLOAD:
        raise HTTPException(status_code=404, detail="mock_sensors_week3.json not found.")
    return SENSORS_PAYLOAD


@app.get("/api/week3/inverse-history")
def get_inverse_history():
    if not HISTORY_PAYLOAD:
        raise HTTPException(status_code=404, detail="week3_inverse_history.json not found.")
    return HISTORY_PAYLOAD


@app.post("/api/week3/predict")
def predict_temperature(req: PredictRequest):
    if not WEIGHTS_LOADED:
        raise HTTPException(status_code=503, detail="Model weights not loaded. Run Day 2 training first.")

    try:
        with torch.no_grad():
            t_col = torch.full(
                (VERTICES_TENSOR.shape[0], 1),
                req.timestep_sec,
                dtype=torch.float32,
                device=DEVICE,
            )
            inp = torch.cat([VERTICES_TENSOR, t_col], dim=1)
            T_norm = model(inp).squeeze(1).cpu().numpy()

        # Scale from normalized [0, 1] to user-requested boundary temperatures
        T_pred = req.root_temp_K + T_norm * (req.inlet_temp_K - req.root_temp_K)
        T_pred = np.clip(T_pred, 250.0, 2200.0)

        return {
            "timestep_sec": req.timestep_sec,
            "discovered_alpha": round(DISCOVERED_ALPHA, 6),
            "temperature_K": np.round(T_pred, 2).tolist(),
            "telemetry": {
                "temp_min_K": round(float(T_pred.min()), 2),
                "temp_max_K": round(float(T_pred.max()), 2),
                "temp_mean_K": round(float(T_pred.mean()), 2),
                "delta_T_K": round(float(T_pred.max() - T_pred.min()), 2),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
