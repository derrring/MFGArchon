- **`eikonal_corner_update`, `identify_corner_points` and `identify_boundary_points`** leave
  `mfgarchon.operators.level_set.eikonal` (#2911). Nothing called them, and both solvers update a corner like any other
  node. `EikonalSolver`, a protocol until now, is the base class of the two solvers.
