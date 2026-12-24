- **`LaplacianOperator` no longer takes `coefficient_field` and `mass_conservative`, nor does `laplacian_operator` take
  `mass_conservative` (#2924).** Only `as_scipy_sparse()` read the field; `op(u)` and `op @ u` ignored it, so the operator and
  its matrix differed. Without a field the flag changed nothing: the matrix conserves mass at a no-flux wall either way.
