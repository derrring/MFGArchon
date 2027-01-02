- **The two semi-Lagrangian solvers fold every foot into the domain by one rule** (#2815, #2833). Two others put a foot ten or
  more domain lengths past a no-flux wall on a wall. The third could leave a foot just outside the box by rounding, where
  in 1-D `interpolation_method="cubic"` with `diffusion_method="stochastic"` has no value, and the solve was refused.
- **`FPSLSolver` joins the two ends of a periodic axis before it clips a negative density,** and no longer refuses a solve
  because one of the two nodes alone is negative.
