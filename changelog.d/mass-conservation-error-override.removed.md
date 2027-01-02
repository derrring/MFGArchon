- **`BaseFPSolver.mass_conservation_error_override` is removed.** `FPParticleSolver` reported by it the share of its particles
  that were absorbed, which is its `total_absorbed / num_particles`. A coupled solve measures the density that it returns.
