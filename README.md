# Aero-Twin
Internship Project

Core Concept & Goal

• The Problem: Standard deep learning models need massive datasets (which are expensive to collect in aerospace engineering) and often make physically impossible predictions (such as violating conservation of mass or energy).

• The Solution: A PINN embeds partial differential equations (Navier-Stokes and thermodynamic heat equations) directly into the neural network's loss function. This allows the model to train on very little sensor data while strictly obeying the laws of physics—replacing slow, expensive Computational Fluid Dynamics (CFD) simulations.

Key Tech Stack & Modules

• SciML Engine (PyTorch & DeepXDE): Neural network architecture using automatic differentiation (autograd) to solve forward and inverse PDEs.

• Physics-Based Loss Functions: Custom loss terms penalizing violations of mass, momentum, and energy conservation.

• Data Ingestion & Meshing (Python & NumPy): Converts 3D turbine blade CAD geometries into spatial coordinate grids and collocation points.

• Digital Twin Dashboard (React & Three.js / Plotly 3D): Interactive WebGL 3D visualizer displaying real-time thermal heatmaps over the blade geometry.
