- **`reinitialize` gave wrong distances at some nodes in 3-D and above,** with `method="fmm"` (the default) and
  `"fsm"`, and with no error (#3161). So did `TimeDependentDomain.evolve_step(reinitialize=True)`,
  `FastMarchingMethod`, `FastSweepingMethod`, `eikonal_corner_update` and `godunov_update_nd`. On 6 x 6 x 11 nodes of
  the unit cube, `"fmm"` gave a node 0.633 as its distance to a sphere of radius 0.3, where the scheme gives 0.561.
  **Compute results in 3-D and above again.** 1-D and 2-D were right.
