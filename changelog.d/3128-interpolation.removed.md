- **`InterpolationOperator(grid, points)` is the one way to read a grid field between its nodes, and it refuses a point
  beyond them (#3128).** `GeometryProjector` uses it from a grid to particles, to a mesh and to another grid.

  | removed | use |
  |---|---|
  | `grid.get_interpolator()(u, points)` | `InterpolationOperator(grid, points)(u)`; a single point is `points` of shape (1, d) |
  | `InterpolationOperator(grid_points=..., query_points=..., order=..., extrapolation_mode=...)` | `InterpolationOperator(grid, points)` |
  | `get_interpolator()` on a mesh or a graph | the value at the nearest node: `u[scipy.spatial.KDTree(nodes).query(points)[1]]` |
  | `get_interpolator()` on an implicit domain | nothing; it raised when it was called |

  - **A point beyond the first or the last node now raises a ValueError.** `get_interpolator()` gave the value 0 there, also
    to a point one rounding beyond the wall, and `GeometryProjector` with it, so a projected field held zeros at such points.
    `InterpolationOperator` continued the field linearly in every `extrapolation_mode`, where "constant" was documented as
    NaN and "nearest" as the wall's value.
  - A point beyond an end node by at most 1e-3 of the gap to the next node takes the end node's value.
  - The nodes count, not the domain: where the last node lies inside the wall, a point between the two is refused.
  - On a periodic axis the field now wraps. Outside the nodes it was 0.
  - `order=3` is gone; interpolation is linear. The operator has `as_scipy_sparse()` and a transpose.
