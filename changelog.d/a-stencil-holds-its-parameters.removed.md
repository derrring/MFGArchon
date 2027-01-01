- **The parameters of a stencil are the stencil's and no longer `HJBGFDMSolver`'s** (#2761).

  | before, in `HJBGFDMSolver(problem, points, ...)` | now |
  |---|---|
  | `delta=d` | `stencil=TaylorLeastSquares(delta=d, k_neighbors=k)`, with `k` = 6, 15 or 27 in one, two or three dimensions for the same neighbourhoods at `taylor_order=2`: 3 times the number of derivatives |
  | `delta=d, k_neighbors=k` | `stencil=TaylorLeastSquares(delta=d, k_neighbors=k)` |
  | `delta=d, neighborhood_mode="radius"` | `stencil=TaylorLeastSquares(delta=d)` |
  | `k_neighbors=k, neighborhood_mode="knn"` | `stencil=TaylorLeastSquares(k_neighbors=k)` |
  | `taylor_order=`, `weight_function=`, `obstacle_sdf=`, `visibility_samples=`, `visibility_margin=` | the same names in `TaylorLeastSquares(...)`, and the last three in `PositiveLaplacianWithAdvectionFans(...)` too |
  | `delta=d, stencil=JointSOCP(...)` | `stencil=JointSOCP(TaylorLeastSquares(delta=d, k_neighbors=k), ...)` |
  | `delta=d, stencil=PositiveQPFan(...)` | `stencil=PositiveLaplacianWithAdvectionFans(...)`, which never read `delta` |
  | `llf_augmentation=True, llf_l_H=l, llf_cone_constant=c` | `diffusion_min=c * l * d`, with the `d` of `delta`; `c` was 0.5 by default |
  | `solver.delta`, `solver.taylor_order` and the like | the same names on `solver.stencil`, and on `solver.stencil.fit` under `JointSOCP` |
  | `solver.neighborhoods`, `solver.taylor_matrices` | `TaylorLeastSquares(...).operator(points, geometry)` has both, each a list with one entry per point |
  | `solver.multi_indices`, `solver.n_derivatives` | the operator's `multi_indices`, and their number |
  | `solver.domain_bounds` | `list(zip(*geometry.get_bounds()))` |
  | the obstacle's three parameters of `PositiveQPFanOperator` | the same in the `PositiveLaplacianWithAdvectionFans` it is given |

- **Seven parameters of `HJBGFDMSolver` are deleted with nothing in their place.**
  - `use_ghost_nodes`: a wall's value other than 0 was dropped without a word (#2516), the first ghost of point 0 was read as
    the point itself (#2749), and the Laplacian at such a wall was about half the true one, so that a step did not converge at
    the default tolerance (#3085). Without it a wall's row is its condition. `use_wind_dependent_bc` had no effect beside it.
  - `use_local_coordinate_rotation`: a fit does not depend on the axes it is written in.
  - `adaptive_neighborhoods`, `k_min` and `max_delta_multiplier`, and `solver.adaptive_stats`: under a compact kernel, the
    default among them, the neighbours that were added had no weight (#2286). `k_neighbors` beside `delta` gives more to a
    point with few.
  - `weight_scale`: the Gaussian kernel's width at the points whose stencil one of these had built again, and at no other.
- `PositiveQPFan` is named `PositiveLaplacianWithAdvectionFans`, after the two parts that it builds, and its module
  `gfdm_components.positive_qp_fan` is `gfdm_components.positive_laplacian_with_advection_fans`. Parameters and rows
  are as they were.
