- **A solver that takes one spacing per axis refuses an unevenly spaced axis when it is constructed (#3133, #2567).** On a
  `CartesianGrid` of your own with uneven nodes and one declared spacing, `problem.solve()` converged to a wrong answer
  with no error. A graded `TensorProductGrid` failed later, inside the solve. The message names the axis and how far its
  gaps differ.
  - Affected: `HJBFDMSolver`, `HJBSemiLagrangianSolver`, `HJBWENOSolver`, `FPFDMSolver`, `FPSLSolver` and
    `FPParticleSolver`, as `FPFVMSolver` already did (#3128), and the functions `compute_fp_velocity_field`,
    `build_diffusion_matrix_from_geometry` and `build_advection_matrix_from_geometry`.
  - Use a `TensorProductGrid` with its default `spacing_type`. `HJBGFDMSolver` takes uneven nodes as its collocation
    points.
  - `FPParticleSolver` is refused in every mode. With `density_mode="query_only"`, `initial_particles=` and a drift that
    does not read the density, it never read the nodes and was right on an uneven grid of your own. Give it an even
    `TensorProductGrid` on the same box: the trajectories are the same.
  - Except in `FPParticleSolver`, which also runs without a grid, a geometry of your own that has the traits of a grid
    but is not a `CartesianGrid` is now a `TypeError` that names it.
  - The protocol `OperatorGeometry` no longer asks for `get_grid_spacing`, which nothing reads through it.
