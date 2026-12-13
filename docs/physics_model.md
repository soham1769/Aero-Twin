

# AeroTwin – Physics Model

## 1. Project Objective
To predict temperature distribution in an aerospace turbine blade using Physics-Informed Neural Networks (PINNs).

## 2. Governing Equation
3D Transient Heat Equation:

∂T/∂t = α(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

## 3. Input Variables
 x: X-coordinate
 y: Y-coordinate
 z: Z-coordinate
 t: Time

## 4. Output
 T: Temperature

## 5. Model
Physics-Informed Neural Network (PINN)

## 6. Physical Assumptions

1. Heat transfer occurs inside a 3D turbine blade.
2. Temperature varies with position (x, y, z) and time (t).
3. The material is assumed to be homogeneous.
4. Thermal diffusivity (α) is assumed constant.
5. Heat transfer is modelled using the transient heat equation.

## 7. Initial Conditions

At the initial time (t = 0), the
temperature distribution inside the
turbine blade is represented by:

T(x, y, z, 0) = T_initial(x, y, z)

## 8. Boundary Conditions

The blade surface exchanges heat
with the surrounding environment.

A convective heat transfer condition
can be represented as:

-k (∂T/∂n) = h (T_surface - T_ambient)

Where:
- k = Thermal conductivity
- h = Convective heat transfer coefficient
- T_surface = Blade surface temperature
- T_ambient = Surrounding temperature
- n = Outward normal direction

## 9. PINN Model Formulation

The Physics-Informed Neural Network (PINN)
takes four inputs:

- x: Spatial coordinate
- y: Spatial coordinate
- z: Spatial coordinate
- t: Time

The network predicts:

- T(x, y, z, t): Temperature

The model is trained using:

1. Initial condition loss
2. Boundary condition loss
3. Physics loss (heat equation residual)

## 10. Governing Physics Residual

R = ∂T/∂t - α(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

The physics loss is:

L_physics = Mean(R²)

## 11. Expected Outcome

The model aims to predict the temperature
distribution inside the turbine blade
at different positions and time steps.
