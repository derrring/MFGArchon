- **`HJBFDMSolver`'s Newton step above 1-D builds its Jacobian from about ten pairs of residual evaluations, whatever the size of the grid (#3186).**
  It took one pair per node, so a step's cost grew as the square of the number of nodes, and nearly all of a 2-D or 3-D
  `problem.solve()` went there. A residual row reads only the nodes next to its own, so columns that share no row are now
  filled together, and the matrix is the same. `NewtonSolver` takes `jacobian_pattern=` for this: a sparse matrix that is
  nonzero where a residual entry may read an unknown. The step no longer tries JAX first, which failed there wherever JAX
  is installed and warned "JAX autodiff failed".
