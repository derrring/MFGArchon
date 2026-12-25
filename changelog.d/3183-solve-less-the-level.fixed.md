- **A constant in `u` no longer makes an HJB step fail, or return a `u` that is off** (#3183, #3188). FDM's and GFDM's
  Newton steps solved for `u` with its level in it, and the diffusion multiplied that level's rounding by up to
  `4 D / h^2`. A step then stalled above its bound, so `problem.solve()` on a uniform equilibrium said
  `converged=False`; on GFDM a step could also stop on a `u` further off than the bound allows, with nothing reported.
  Each step now solves for `u` less a constant near its mean, `base_hjb.level_of_a_step`, forms its bound there, and adds
  the constant back. Where a wall is Dirichlet a row reads `u` itself, and the step is as it was. Every such solve
  without a Dirichlet wall can change in its last digits; the fixed-point path does not change.
