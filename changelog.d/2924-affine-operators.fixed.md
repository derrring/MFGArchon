- **`ImplicitHeatSolver` is right with nonzero boundary values (#2924).** It took the values into its matrix, and the solution was
  wrong and often grew without bound: with `alpha=1`, `theta=0.5`, 21 points, a step of 0.00125 and Dirichlet value 1, the
  error at t = 0.1 was 3.6e70. Results computed with a nonzero
  Dirichlet, Neumann or Robin value must be recomputed.
- **For the operators `LaplacianOperator`, `DiffusionOperator`, `PartialDerivOperator`, `DirectDerivOperator`,
  `DivergenceOperator` and `AdvectionOperator`, `op @ u` is now the linear part (#2924).** `op(u)` is unchanged and equals
  `op @ u + op.boundary_term`. With a nonzero boundary value `op @ u` was `op(u)`, which is not linear. An implicit step
  adds `boundary_term` to its right-hand side. SciPy defines a sum or a multiple of operators by `@`, so `(2 * op)(u)` is the
  linear part too.
- `as_scipy_sparse()` exists on all six, is the matrix of `@`, and accepts every wall that the call accepts, Robin and mixed
  walls included (#2924). In `LaplacianOperator` the row of a Dirichlet wall now agrees with `op(u)`; it did not converge.
- The derivatives with `scheme="upwind"` or `"weno5"` choose their stencil from the field. For them `op @ u` stays `op(u)`,
  and `boundary_term` and `as_scipy_sparse()` raise NotImplementedError (#2924).
