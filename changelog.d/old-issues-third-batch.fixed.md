- **A solver built for another time grid or another volatility is refused by every coupling loop** (#2446, #2838). A loop
  solved the equations that the solvers were built for and reported them as the problem's. Solvers handed to `solve(Nt=)`
  are built for a problem with that `Nt`. A solver of one's own carries a `problem` with `geometry`, `T` and `Nt`.
- **A function that reads `m` in `FPParticleSolver` is handed the density that the solve returns.** From the second step on, a
  drift function read 0 under `density_mode="query_only"`; with `initial_particles=` it read a multiple of the density that
  depends on the number of particles and the dimension. A volatility function that reads `m` read 0 under
  `drift_needs_density=False`.
- **`query_density(method="kernel")` and `"hybrid"` return a density that integrates to 1** (#2758): they left out the factor
  $(2\pi)^{-d/2}$, and `"hybrid"` the particles past the `k` nearest. `"hybrid"` now takes every particle within five
  bandwidths and does not read `k`.
- **A `nonlocal_operator` can be given on a grid of two or more dimensions** (#2978). It is handed u as a vector, in C order:
  an object whose `@` read the grid's array reshapes the vector itself. One whose shape is not (N, N), for the N points at
  which the HJB solver is handed u, is refused: of shape (1, N) or (N,) it added one number to every point.
- A `state_penalty` that subtracts from the tuple `x`, or reads a coordinate that is not there, is refused by its name
  (#2682).
- **A `BCSegment` of type ROBIN states its `beta`, and so does `uniform_bc("robin")`** (#2586). Without one it was the
  Dirichlet condition $u = g$.
- A potential, a coupling, a congestion factor or a `state_penalty` that returns values with an imaginary part is refused
  (#2891). Its real part was read.
- `interpolate_grid_to_particles` refuses a method it does not know in 2-D and 3-D too, and takes SciPy's others there.
  `estimate_kde_bandwidth` takes positions of shape `(N,)` (#3222).
- A semi-Lagrangian solve that diverges on a periodic domain ends with the error that says so, and no longer hangs (#2502).
