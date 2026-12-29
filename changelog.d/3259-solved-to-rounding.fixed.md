- **HJB-FDM no longer reports a solved step as failed** (#3259). A constant terminal cost beside an exit of another value,
  with no coupling, gave `converged=False` by `problem.solve()` and a `ConvergenceError` from `HJBFDMSolver` alone. Newton
  now also stops where each row of the step is solved to rounding, so an answer can move by rounding. With a caller's
  `jacobian=`, in the fixed-point path and in HJB-GFDM the stop is as it was.
