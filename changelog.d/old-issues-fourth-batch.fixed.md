- **The diffusion of a tensor is one conservative kernel in every dimension** (#2627, #2801, #2632, #2251). On no-flux walls
  and periodic axes it keeps the mass and is self-adjoint, also for a tensor that varies from point to point, which lost mass
  on a periodic axis. A wall's value $g$ enters in 1-D and in three dimensions or more, where it was read as 0, and no flux on
  some walls beside another condition on the others is solved. The copy of it that numba compiled goes, and numba leaves the
  `[all]` extra.
- **Each ghost layer of a linear or quadratic extrapolation continues the line or the parabola** (#1966). With two layers or
  more every layer held the first one's value. `ghost_depth=1`, which every solver uses, is unchanged.
- **A `Hypersphere` far smaller than a segment's distance from it is not missed** (#2793): a particle step could pass through
  a ball whose radius was below about $10^{-8}$ of the step's length.
- **A Hamiltonian that returns one number for a batch of points is refused at every read of an HJB solver** (#2481), where the
  number was used at every point.
- A point at which the signed distance has no gradient has no outward normal: it is refused by name, among others too, where
  its normal was 0 (#2690).
- The check that stops `FPSLSolver` when clipping would add mass weighs a wall node by its half cell (#2261), and
  `shape_functions_and_grads_jax` can be differentiated and mapped by JAX (#1863).
- `QuadraticInteractionEnergy.flat_derivative_at` forms its kernel values in blocks, and no longer needs memory for all
  points against all nodes at once (#2766).
