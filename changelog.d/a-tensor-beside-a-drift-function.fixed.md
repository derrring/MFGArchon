- **`FPFDMSolver` takes a tensor volatility beside a `drift_field` that is a function, whatever the control cost.** It
  refused the solve when the problem's control cost was not quadratic, though such a solve reads no drift from the cost.
