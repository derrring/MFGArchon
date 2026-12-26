- **A constant in `u` no longer stalls an FDM or GFDM Newton step, or returns a `u` that is off** (#3183, #3188). The
  steps solved for `u` with its level in it, and the diffusion multiplied that level's rounding by up to `4 D / h^2`. A
  step then stalled above its bound, so `problem.solve()` on a uniform equilibrium said `converged=False`; on GFDM a step
  could also stop on a `u` further off than the bound allows, with nothing reported. Each step now solves for `u` less a
  constant, `base_hjb.level_of_a_step`, forms its bound there, and adds the constant back.
  - Where a wall is Dirichlet a row reads `u` itself, and no constant is taken out. None is with
    `solver_type="fixed_point"` either.
  - A solve can change `u` by a small part of what the stop allows.
  - 1-D FDM still fails, and says so, on a large constant in the running cost: its step cap is absolute (#3076).
  - GFDM still carries the rounding of a very large constant from one step to the next.
