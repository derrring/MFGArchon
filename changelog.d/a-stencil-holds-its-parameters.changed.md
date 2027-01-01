- **`HJBGFDMSolver` takes `stencil=` and has no default for it** (#2761), and `TaylorLeastSquares` has none for the size of a
  neighbourhood. `delta` was 0.1 in the domain's unit, whatever the spacing of the points.
- What follows `collocation_points` in `HJBGFDMSolver(...)` is keyword-only.
- `TaylorLeastSquares(k_neighbors=k)` without a `delta` scales the kernel of each point by the distance of its farthest
  neighbour. `neighborhood_mode="knn"` took the length of `delta` at every point.
- `solver.hjb_method_name` names the stencil: `GFDM-TaylorLeastSquares`, where it was `GFDM`.
- More neighbours than there are points are refused by name, and so are `boundary_indices` that are not
  integers, and `visibility_samples` beside an obstacle that is no integer of at least 1.
