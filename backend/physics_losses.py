
"""Physics residuals and loss functions for Aero-Twin thermal PINNs."""

import torch


def heat_equation_residual(inputs, temperature, alpha=0.08):
    """
    Compute the 3D transient heat-equation residual.

    inputs columns: x, y, z, t
    temperature: normalized temperature predicted by the network

    PDE: u_t - alpha * (u_xx + u_yy + u_zz) = 0
    """
    if not inputs.requires_grad:
        inputs = inputs.detach().clone().requires_grad_(True)

    gradients = torch.autograd.grad(
        temperature,
        inputs,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    u_t = gradients[:, 3:4]
    second_derivatives = []

    for axis in range(3):
        first_derivative = gradients[:, axis:axis + 1]

        second = torch.autograd.grad(
            first_derivative,
            inputs,
            grad_outputs=torch.ones_like(first_derivative),
            create_graph=True,
            retain_graph=True,
        )[0][:, axis:axis + 1]

        second_derivatives.append(second)

    laplacian = sum(second_derivatives)

    return u_t - alpha * laplacian


def physics_loss(inputs, temperature, alpha=0.08):
    """Mean squared PDE residual."""
    residual = heat_equation_residual(inputs, temperature, alpha)
    return torch.mean(residual ** 2)


def boundary_loss(predicted, target):
    """Boundary-condition mean squared error."""
    return torch.mean((predicted - target) ** 2)


def initial_condition_loss(predicted, target):
    """Initial-condition mean squared error."""
    return torch.mean((predicted - target) ** 2)
