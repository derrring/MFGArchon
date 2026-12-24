- **The level set crosses the seam of a periodic axis** (#2911). `reinitialize` with `"fmm"` (the default) and `"fsm"`,
  `FastMarchingMethod`, `FastSweepingMethod`, `LevelSetEvolver` with `"upwind"` and `"weno5"`, and
  `TimeDependentDomain.evolve_step` treated the seam as a wall, with no error. For a strip of half-width 0.02 about
  x = 0.05 on a period of 1, the distance at x = 0.95 was 0.88 and is 0.08. **Compute results on a periodic grid
  again.** Grids without a periodic axis give the same numbers.
  - Where the last node of a periodic axis repeats the first, these functions read the first node's value and write the
    result to both.
  - `reinitialize(tolerance=...)` defaults to 1e-10 with `"fsm"`, where a cycle's largest change is a length, and stays
    0.01 with `"pde"`. A value you pass is used as it is.
  - `"fsm"` and `FastSweepingMethod` raise `ConvergenceError` when `max_iterations` cycles end before the tolerance is
    met. They returned the unfinished distances.
