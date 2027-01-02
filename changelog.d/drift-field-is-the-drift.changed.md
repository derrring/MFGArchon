- **`drift_field` is the drift in every density solver**, the $b$ of $dX = b\,dt + \Sigma\,dW$. `FPParticleSolver` read an array
  of that name as the value function, which is `potential_field=` alone now. It takes the drift as a function, or as its values
  at the nodes, `(Nt + 1, *grid_shape, d)`, in 1-D too, beside every volatility and `initial_particles` that a function is taken
  with. `(Nt + 1, N)` is refused under `drift_field=`, and a function under `potential_field=`.
