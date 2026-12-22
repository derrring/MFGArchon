- **A geometry no longer builds differential operators; four constructors in `mfgarchon.operators` do (#3128).** This
  changes no result on the library's own grids. On a `CartesianGrid` of your own, two things change:
  - **An operator method you wrote on it is no longer read**: delete it. Before, the solvers read your Laplacian
    and gradient, and `compute_curvature` your gradient and divergence. Where yours differed from the finite-difference
    one, results change.
  - **An operator is refused on an axis whose nodes are not evenly spaced**, so a graded grid whose own methods used its
    real gaps is no longer served by what needs one. `FPFVMSolver`, which used the one spacing the grid declares, refuses
    such a grid when it is constructed. The message names the axis and how far its gaps differ. Nodes rounded by hand
    count as uneven: 31 nodes on [0, 1] rounded to 6 decimals have gaps that differ by 3e-5. For an axis that is
    meant to be even, use a `TensorProductGrid` with its default `spacing_type`.

  What to use on a grid:

  | removed | use |
  |---|---|
  | `grid.get_laplacian_operator()` | `laplacian_operator(grid, bc=grid.get_boundary_conditions())` |
  | `grid.get_gradient_operator()` | `gradient_operator(grid, bc=grid.get_boundary_conditions())`, a tuple; index it for one direction |
  | `grid.get_divergence_operator()` | `divergence_operator(grid, bc=grid.get_boundary_conditions())` |
  | `grid.get_advection_operator(v)` | `advection_operator(grid, v, bc=grid.get_boundary_conditions())`; `conservative=False` is `form="gradient"` |
  | `grid.get_interpolation_operator(points)` | `InterpolationOperator(grid_points=tuple(grid.coordinates), query_points=points)`, which takes the same `order` and `extrapolation_mode` |

  - `bc` is required, and `bc=None` is accepted only on a grid periodic on every axis.
  - A mesh, a network, an implicit domain and a grid with a graded axis are refused by name when the operator is built.
    `FPFVMSolver` refuses them when it is constructed.
  - `compute_advection_term_nd`, `compute_advection_from_drift_nd` and `solve_timestep_explicit_with_drift` take the
    `geometry` in place of `spacing` and `ndim`. The last two now require their boundary condition.
- **These went with them (#3128):**
  - `get_laplacian_operator` and `get_gradient_operator` on every other geometry. On a graph, use
    `get_graph_laplacian()`; `get_graph_laplacian_operator()` was its second name and is gone.
  - `get_stiffness_matrix`, `get_mass_matrix` and `get_fem_basis` on a mesh. Use
    `basis = create_basis(meshdata_to_skfem(mesh.mesh_data))`, then `assemble_stiffness(basis)` and
    `assemble_mass(basis)`; `meshdata_to_skfem` is in `mfgarchon.alg.numerical.fem.mesh_adapter`, the others in
    `mfgarchon.alg.numerical.fem.assembly`.
  - The protocols `SupportsLaplacian`, `SupportsGradient`, `SupportsDivergence`, `SupportsAdvection` and
    `SupportsInterpolation`. `SupportsGraphLaplacian` now asks for `get_graph_laplacian`.
  - The keys `boundary_facets` and `n_dof` of a mesh's `get_boundary_handler()`, which now returns `boundary_nodes` and
    `boundary_faces` from the mesh's own data. On a `Mesh3D` with an internal surface the nodes now include that
    surface's, which they should not (#3131).
