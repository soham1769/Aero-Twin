
"""Reusable PyTorch PINN network for Aero-Twin."""

import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    """Fully connected network for 3D transient temperature prediction."""

    def __init__(self, input_dim=4, hidden_dim=128, hidden_layers=5, output_dim=1):
        super().__init__()

        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]

        for _ in range(hidden_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            ])

        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


if __name__ == "__main__":
    model = ThermalPINN()

    sample = torch.randn(10, 4)
    prediction = model(sample)

    print("PINN model initialized successfully.")
    print("Input shape:", sample.shape)
    print("Output shape:", prediction.shape)
