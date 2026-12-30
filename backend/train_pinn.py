
"""Smoke test for the reusable Aero-Twin PyTorch PINN."""

import torch

from pinn_model import ThermalPINN
from physics_losses import physics_loss


def main():
    model = ThermalPINN()

    inputs = torch.rand(32, 4, requires_grad=True)
    predictions = model(inputs)

    loss = physics_loss(inputs, predictions)

    print("Aero-Twin PINN smoke test")
    print("Predictions shape:", tuple(predictions.shape))
    print("Physics loss:", float(loss.detach()))

    assert predictions.shape == (32, 1)
    assert torch.isfinite(loss)

    print("PASS: Model and physics loss are working.")


if __name__ == "__main__":
    main()
