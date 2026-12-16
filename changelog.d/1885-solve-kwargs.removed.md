- **`**kwargs` of `FixedPointSolver.solve` and `NewtonSolver.solve`**, which neither read (#1885). A keyword they do not
  name, such as a misspelled `tolerance=`, now raises `TypeError`; the bound is passed as `tolerance=`.
- **`HJBGFDMSolver._apply_boundary_conditions_to_system`**, a dense boundary writer no path called, and the
  `_bc_handler` only it read (#1885). The sparse writer is GFDM's one boundary writer.
