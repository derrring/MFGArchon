- **A problem on an implicit domain takes the same memory in every unit of length** (#3347). The domain's points were counted
  as its volume over $0.1^d$, and never fewer than 100, so building a problem on a square of side 1000 asked for 100 million of
  them. A domain now has 1,000 points in 1-D and 10,000 above, whatever its size. Assign `domain.num_spatial_points` before the
  problem is built for another number: a density on a small part of the domain may need more. `FPParticleSolver` returns its
  density on a grid of about that many nodes, so the grid is finer than before on a small domain and coarser on a large one.
- **`solver.solve()` refuses a problem on an implicit domain.** The problem holds `u_terminal` and `m_initial` at random points
  of the domain. A solver with as many points of its own, such as `HJBGFDMSolver` or `MeshlessGalerkinFPSolver`, read them as
  values at its own points, without an error. `solve_hjb_system` and `solve_fp_system` take both evaluated at the solver's points.
- An `m_initial` that is 0 at all the random points of an implicit domain is refused with a message that says so, and how to
  draw more.
