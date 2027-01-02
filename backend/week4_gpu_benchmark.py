"""
AeroTwin - Week 4, Day 1: ROCm GPU Hardware Acceleration Benchmark
Evaluates forward/backward PINN throughput and VRAM scaling across
large 3D collocation batches (10K to 1M points) on AMD Radeon RX 7600 XT.
Uses chunked micro-batching so million-point sweeps stay safely inside 16 GB VRAM.
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_JSON = os.path.join(BASE_DIR, "..", "data", "week4_gpu_scaling.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# Benchmark sweep sizes (collocation points)
COLLOCATION_SIZES = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
MICRO_BATCH_SIZE = 50_000  # Keeps FP32 autograd graph comfortably under 16 GB VRAM


class AcceleratedHeatPINN(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=128, num_layers=5):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.net(xyzt)


def sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_inference_sweep(model: nn.Module, total_points: int) -> dict:
    """Measures pure forward-pass inference latency and throughput."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sync_device()
    t0 = time.perf_counter()

    processed = 0
    with torch.no_grad():
        while processed < total_points:
            chunk = min(MICRO_BATCH_SIZE, total_points - processed)
            xyzt = torch.empty((chunk, 4), dtype=torch.float32, device=DEVICE).uniform_(-1.0, 1.0)
            _ = model(xyzt)
            processed += chunk

    sync_device()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )

    return {
        "total_points": total_points,
        "inference_ms": round(elapsed_ms, 2),
        "points_per_sec": round(total_points / (elapsed_ms / 1000.0), 0),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def measure_pde_autograd_step(model: nn.Module, batch_points: int = 25_000) -> dict:
    """Measures one chunked 1st-order autograd PDE step on GPU."""
    sync_device()
    t0 = time.perf_counter()

    xyzt = torch.empty((batch_points, 4), dtype=torch.float32, device=DEVICE).uniform_(-1.0, 1.0)
    xyzt.requires_grad_(True)
    T = model(xyzt)
    grads = torch.autograd.grad(T, xyzt, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    loss = (grads ** 2).mean()
    loss.backward()

    sync_device()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "batch_points": batch_points,
        "autograd_step_ms": round(elapsed_ms, 2),
        "points_per_sec": round(batch_points / (elapsed_ms / 1000.0), 0),
    }


def run_benchmark():
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Week 4 Day 1] Benchmarking AeroTwin PINN on: {device_name} ({DEVICE})")

    model = AcceleratedHeatPINN().to(DEVICE)
    model.eval()

    # Warmup pass so ROCm kernel compilation isn't counted
    _ = measure_inference_sweep(model, 10_000)

    results = []
    for n_pts in COLLOCATION_SIZES:
        res = measure_inference_sweep(model, n_pts)
        results.append(res)
        print(
            f"  Points: {n_pts:>9,} | Time: {res['inference_ms']:>7.2f} ms | "
            f"Throughput: {res['points_per_sec']:>12,.0f} pts/s | Peak VRAM: {res['peak_vram_mb']:.1f} MB"
        )

    autograd_res = measure_pde_autograd_step(model, 25_000)
    print(
        f"[Autograd] 25K collocation PDE step: {autograd_res['autograd_step_ms']:.2f} ms "
        f"({autograd_res['points_per_sec']:,.0f} pts/s)"
    )

    payload = {
        "metadata": {
            "model": "AeroTwin_Week4_Accelerated_PINN",
            "device": str(DEVICE),
            "device_name": device_name,
            "precision": "FP32",
            "micro_batch_size": MICRO_BATCH_SIZE,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "inference_scaling": results,
        "autograd_step": autograd_res,
    }

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Week 4 Day 1] Saved GPU scaling results -> {OUTPUT_JSON}")


if __name__ == "__main__":
    run_benchmark()