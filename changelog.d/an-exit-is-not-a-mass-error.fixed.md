- **`result.mass_conservation_error` no longer reports the mass that leaves through an exit as an error.** It is `None`, not
  measured, where the FP equation can change the mass: with a `source_term_fp`, or a `DIRICHLET`, `ROBIN` or `FLUX` wall. The
  mass at each time level is `problem.spatial_measure().integrate(result.M)`.
- **Under `FPParticleSolver` it is the drift of the density that the solve returns.** It was the share of the particles that
  were absorbed, and so 0 between closed walls also with `kde_method="standard"` or `"beta"`, whose density does not keep the
  mass unless `kde_normalization` asks for it.
- **`FPParticleSolver(num_particles=0)` is refused when it is built,** and not after the solve.
