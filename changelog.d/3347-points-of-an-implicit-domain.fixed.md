- **A problem on an implicit domain takes the same memory in every unit of length** (#3347). The domain's points were counted
  as its volume over $0.1^d$, and never fewer than 100, so building a problem on a square of side 1000 asked for 100 million of
  them. A domain now has 1,000 points in 1-D and 10,000 above, whatever its size. Assign `domain.num_spatial_points` before the
  problem is built for another number: an array given as `m_initial` or `u_terminal` must have that length, and a density on a
  small part of the domain may need more points to be seen. `FPParticleSolver` returns its density on a grid of about that many
  nodes: on a small domain the grid is finer than before and the solve takes longer, on a large one it is coarser.
- **`solver.solve()` refuses a function given as `u_terminal` or `m_initial` on an implicit domain.** The problem reads it at
  random points of the domain, and a solver with as many points of its own, such as `HJBGFDMSolver` or
  `MeshlessGalerkinFPSolver`, took the values as if they stood at its points, without an error. `solve_hjb_system` and
  `solve_fp_system` take them evaluated at the solver's points, and `FPParticleSolver.solve_fp_system` takes
  `initial_particles=` with a drift function. An array of your own is taken as before.
- An `m_initial` that is 0 at all the random points of an implicit domain is refused with a message that says so, and how to
  draw more.
- A box that a problem holds inside a larger domain can be the domain of a second problem (#3283).
