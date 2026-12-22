- **A geometry no longer builds differential operators; four constructors in `mfgarchon.operators` do (#3128).** Results
  are unchanged. On a grid:

  | removed | use |
  |---|---|
  | `grid.get_laplacian_operator()` | `laplacian_operator(grid, bc=grid.get_boundary_conditions())` |
  | `grid.get_gradient_operator()` | `gradient_operator(grid, bc=grid.get_boundary_conditions())`, a tuple; index it for one direction |
  | `grid.get_divergence_operator()` | `divergence_operator(grid, bc=grid.get_boundary_conditions())` |
  | `grid.get_advection_operator(v)` | `advection_operator(grid, v, bc=grid.get_boundary_conditions())`; `conservative=False` is `form="gradient"` |
  | `grid.get_interpolation_operator(points)` | `grid.get_interpolator()` |

  - `bc` is required, and `bc=None` is accepted only on a grid periodic on every axis.
  - A mesh, a network, an implicit domain and a grid with a graded axis are refused by name when the operator is built.
    `FPFVMSolver` refuses the first three when it is constructed.
  - A `CartesianGrid` of your own needs no operator methods, and one you wrote is no longer read: delete it.
- **These went with them (#3128):**
  - `get_laplacian_operator` and `get_gradient_operator` on every other geometry. On a graph, use
    `get_graph_laplacian()`; `get_graph_laplacian_operator()` was its second name and is gone.
  - `get_stiffness_matrix`, `get_mass_matrix` and `get_fem_basis` on a mesh. Use `assemble_stiffness`, `assemble_mass` and
    `create_basis` from `mfgarchon.alg.numerical.fem.assembly`.
  - The protocols `SupportsLaplacian`, `SupportsGradient`, `SupportsDivergence`, `SupportsAdvection` and
    `SupportsInterpolation`. `SupportsGraphLaplacian` now asks for `get_graph_laplacian`.
  - The keys `boundary_facets` and `n_dof` of a mesh's `get_boundary_handler()`, which now returns `boundary_nodes` and
    `boundary_faces` from the mesh's own data. On a `Mesh3D` with an internal surface the nodes now include that
    surface's, which they should not (#3131).
