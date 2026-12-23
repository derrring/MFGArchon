- **A coupled solve with `HJBFEMSolver` and `FPFEMSolver` built on the problem's own mesh is no longer refused because of
  rounding (#3145).** At order 1 the solvers' points are now the mesh's vertices, bit for bit. They were computed through
  scikit-fem's element map, which can move them by a rounding error, and `problem.solve` then raised "the HJB solver holds its
  values at points that are not those of the problem being solved": on a disc or a polygon at some mesh sizes, for
  example. Order 2 is refused as before.
