- **A solver built for another time grid or another volatility is refused by every coupling loop** (#2446, #2838). A loop
  solved the equations that the solvers were built for and reported them as the problem's. `solve(Nt=)` is refused together
  with `hjb_solver=` and `fp_solver=`, which keep their own number of steps.
- **A function that reads `m` in `FPParticleSolver` is handed the density that the solve returns.** From the second step on, a
  drift function read 0 under `density_mode="query_only"`; with `initial_particles=` it read between 0.4 and 3 times the
  density, by the number of particles and the dimension. A volatility function that reads `m` read 0 beside a drift that
  does not.
- **`query_density(method="kernel")` and `"hybrid"` return a density that integrates to 1** (#2758): they left out the factor
  $(2\pi)^{-d/2}$, and `"hybrid"` the particles past the `k` nearest. `"hybrid"` now takes every particle within five
  bandwidths and does not read `k`.
- **A `nonlocal_operator` can be given on a grid of two or more dimensions** (#2978), and one that is not of the grid's size is
  refused when the problem is built. So is a `state_penalty` that cannot be evaluated, by its name (#2682).
- **A `BCSegment` of type ROBIN states its `beta`** (#2586). Without one it was the Dirichlet condition $u = g$.
- `CongestionHamiltonian` refuses a congestion factor below 0, where H is concave in $p$ (#2322).
- A potential, a coupling or a congestion factor that returns complex values is refused (#2891). Its real part was read.
- `interpolate_grid_to_particles` refuses a method it does not know in 2-D and 3-D too, and `estimate_kde_bandwidth` takes
  positions of shape `(N,)` (#3222).
- A semi-Lagrangian solve that diverges on a periodic domain ends with the error that says so, and no longer hangs (#2502).
