- **`reinitialize` gave wrong distances at some nodes in 3-D and above,** with `method="fmm"` (the default) and
  `"fsm"`, and with no error (#3161). So did `TimeDependentDomain.evolve_step(reinitialize=True)`,
  `FastMarchingMethod` and `FastSweepingMethod`. On 6 x 6 x 11 nodes of the unit cube, the distance to a sphere of
  radius 0.3 was 0.633 at a node where the scheme gives 0.561. **Compute 3-D results again.** 1-D and 2-D were right.
