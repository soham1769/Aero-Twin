
# Aero-Twin – Physics and Mathematical Model

## 1. Project Objective

The objective of Aero-Twin is to model and predict temperature distribution in an aerospace turbine blade using Physics-Informed Neural Networks (PINNs).

The physics module establishes the governing heat transfer equations, initial conditions, boundary conditions and numerical simulation baseline.

## 2. Governing Equation

The 3D transient heat diffusion equation is:

∂T/∂t = α(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

Where:

- T = Temperature (K)
- t = Time
- x, y, z = Spatial coordinates
- α = Thermal diffusivity

Thermal diffusivity is defined as:

α = k / (ρ Cp)

Where:

- k = Thermal conductivity
- ρ = Material density
- Cp = Specific heat capacity

## 3. Input and Output Variables

### Inputs

- x: X spatial coordinate
- y: Y spatial coordinate
- z: Z spatial coordinate
- t: Time

### Output

- T(x, y, z, t): Temperature distribution

## 4. Physical Assumptions

1. The material is assumed homogeneous.
2. Thermal diffusivity is constant.
3. Heat transfer is modelled using the transient heat diffusion equation.
4. The numerical demonstration uses a cubic computational domain.
5. No internal heat generation is included in the current numerical solver.
6. The numerical simulation uses fixed ambient-temperature boundaries.

## 5. Initial Conditions

The initial temperature field is defined as:

T(x, y, z, 0) = T_initial(x, y, z)

For the current numerical demonstration:

- Ambient temperature = 300 K
- Localized hot-region temperature = 1200 K
- Hot region is located at the centre of the 3D domain.
- Hot-region radius = 0.10 domain units.

## 6. Boundary Conditions

The current 3D numerical simulation uses fixed-temperature Dirichlet boundary conditions.

T = 300 K on all six domain boundaries.

This represents a simplified constant ambient-temperature boundary.

For future turbine blade modelling, a convective boundary condition can be incorporated:

-k (∂T/∂n) = h(T_surface - T_ambient)

Where:

- k = Thermal conductivity
- h = Convective heat transfer coefficient
- T_surface = Surface temperature
- T_ambient = Ambient temperature
- n = Outward normal direction

Note: The convective boundary condition is part of the proposed physical model and is not yet implemented in the current numerical solver.

## 7. Numerical Simulation Method

The 3D heat equation is solved using the explicit finite difference method.

The spatial discretization is:

T_new = T_old + α Δt ∇²T

The Laplacian is calculated using second-order central differences along X, Y and Z directions.

### Simulation Parameters

- Grid dimensions: 31 × 31 × 31
- Domain length: 1.0
- Thermal diffusivity: 0.08
- Time step: 0.0005
- Number of time steps: 1000
- Total simulation time: 0.5

These are illustrative numerical parameters and are not calibrated turbine material properties.

## 8. Numerical Stability

For the explicit 3D finite difference method, the stability condition is:

α Δt (1/Δx² + 1/Δy² + 1/Δz²) ≤ 1/2

For equal spatial grid spacing:

α Δt / Δx² ≤ 1/6

The current simulation produces:

Stability factor = 0.108

Maximum allowed value = 0.16667

Therefore, the selected time step satisfies the numerical stability condition.

## 9. Physics-Informed Neural Network Formulation

The PINN receives four input variables:

- x
- y
- z
- t

The network predicts:

T(x, y, z, t)

The network uses automatic differentiation to calculate the required derivatives.

### Physics Residual

R = ∂T/∂t - α(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

### Physics Loss

L_physics = Mean(R²)

The overall training objective can include:

L_total = λ_physics L_physics
        + λ_initial L_initial
        + λ_boundary L_boundary

Where the λ terms are loss weights.

## 10. Numerical Simulation Results

The 3D numerical simulation produces the following results:

| Parameter | Result |
|---|---:|
| Initial maximum temperature | 1200 K |
| Middle maximum temperature | 330.24 K |
| Final maximum temperature | 310.94 K |
| Final minimum temperature | 300 K |
| Final mean temperature | 302.18 K |

The maximum temperature decreases over time as heat diffuses from the localized hot region.

## 11. Physics Validation

The following checks are performed:

1. Numerical stability verification.
2. Finite temperature value verification.
3. Minimum temperature verification.
4. Temperature diffusion verification.
5. Boundary condition verification.
6. 3D grid dimension verification.

All six validation checks passed in the current simulation.

Detailed results are available in:

docs/physics_validation_report.md

## 12. Expected Outcome

The physics module provides:

- A mathematical foundation for heat transfer modelling.
- A working 2D heat diffusion demonstration.
- A working 3D transient heat diffusion simulation.
- Temperature distribution visualizations.
- Numerical stability and physics validation.
- Governing equations and physics residuals for PINN integration.

The numerical solver serves as a simplified baseline for future turbine blade digital twin development.
