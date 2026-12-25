- **The Newton step of `HJBFDMSolver` and `HJBGFDMSolver` accepts a root whose residual only rounding holds over the bound (#3183).**
  $u$ is stored in doubles, and the diffusion multiplies its rounding by $4D/h^2$. On a fine grid, where $u$ is nearly
  constant in space, that alone was over the stop's bound, and `problem.solve()` returned `converged=False` on a right
  answer: from 101 nodes at volatility 1. The step now also stops where that rounding explains the residual and the
  Newton correction is within the error in $u$ that the bound stands for.
