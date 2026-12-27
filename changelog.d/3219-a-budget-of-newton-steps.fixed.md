- **The n-D HJB-FDM Newton tests the iterate its last allowed step reaches** (#3219). A time step that needed exactly
  `max_newton_iterations` steps was reported as not converged, with a residual below its own tolerance: a direct call
  raised `ConvergenceError`, and `problem.solve()` warned that the step is not a root. It converges now, as in 1-D.
  `NewtonSolver` counts `max_iterations` in steps, on its norm test and on a `converged=` verdict alike; a solve that
  converges at its last step reports `iterations` one above that budget.
