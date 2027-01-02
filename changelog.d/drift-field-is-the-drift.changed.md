- **`drift_field` is the drift in every density solver that has it**, the $b$ of $dX = b\,dt + \Sigma\,dW$. `FPParticleSolver`
  read an array of that name as the value function, which is `potential_field=` alone now. It takes the drift as a function, or
  as its values at the nodes, `(Nt + 1, *grid_shape, d)`, in 1-D too. `(Nt + 1, N)` is refused under `drift_field=`, and a
  function under `potential_field=`.
- The values of a drift are read in `FPParticleSolver` as a function's are: beside every volatility, `initial_particles=` and
  control cost. In two dimensions and more, where they were taken with `drift_is_precomputed=True`, `M[0]` is `M_initial`
  itself, `preserve_indices=True` returns an `FPParticleResult`, and `density_mode="query_only"` leaves the grid's density at 0.
