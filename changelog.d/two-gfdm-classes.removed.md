- **`NeighborhoodBuilder` and `BoundaryHandler` of `mfgarchon.alg.numerical.gfdm_components` are deleted** (Issue #2084). No solver
  built them any more. `TaylorLeastSquares(...).operator(points, geometry)` has the neighbourhoods and the fits, and the `Cloud`
  that a stencil is given has the boundary nodes with their conditions and normals. Without a solver,
  `geometry.get_boundary_normal(points)` gives the normals of a box, a ball or a grid, at a corner the average of its faces'.
