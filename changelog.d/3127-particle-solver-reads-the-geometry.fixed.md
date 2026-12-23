- **`FPParticleSolver` gives a `CartesianGrid` of your own the density it gives a `TensorProductGrid` with the same nodes
  (#3127).** Before, a solve could finish with no error and a wrong density, in two ways:
  - The gradient of the value function wrapped around at the walls, so a slope of 0.5 was read as -24.5 there, and on a
    periodic axis it was half the slope at the seam.
  - On a grid without an `integrate` method the density was not put back on the mass of `M_initial`: a mass of 3 came
    back as 0.99 in 1-D and 0.75 in 2-D. The mass is now measured on `problem.spatial_measure()`, which
    `problem.initial_mass` reads.
- **`FPParticleSolver` refuses an array on nodes on a geometry that has no grid, such as a `Hyperrectangle` (#3127).** It
  used to read `M_initial`, `drift_field`, `potential_field` and `volatility` on nodes it made up. Pass
  `initial_particles=` with a callable drift and a scalar, constant matrix or callable volatility, which gives what it
  gave before, or pose the problem on a `TensorProductGrid`.
  Three such solves gave the right result before and are refused too: a volatility field with one value at every node
  (pass the scalar); an `M_initial` beside `initial_particles`, with a drift that does not read the density (leave it
  out); and `kde_method="cic"` with no drift or a callable one on a `Mesh1D` with even vertices (use a
  `TensorProductGrid`).
- **`FPParticleSolver` refuses an `M_initial` whose mass is zero or negative (#3127).** It used to sample the particles
  uniformly, or return a density of that mass at t = 0.
- `compute_gradient` in `fp_particle_density`, which nothing called, is removed.
