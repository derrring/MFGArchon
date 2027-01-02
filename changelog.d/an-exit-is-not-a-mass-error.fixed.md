- **`result.mass_conservation_error` no longer reports the mass that leaves through an exit as an error.** It is `None`, not
  measured, where an exit, a wall with a flux or a `source_term_fp` changes the mass: take the mass at each time level from
  `problem.spatial_measure().integrate(result.M)`. `BaseFPSolver.mass_conservation_error_override`, by which
  `FPParticleSolver` reported the share of its particles that an exit absorbed, is removed.
