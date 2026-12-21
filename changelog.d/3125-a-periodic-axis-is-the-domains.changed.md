- **Which axes wrap is the domain's, and a boundary condition governs only the faces that exist** (Issue #3125).
  - A solver's own `boundary_conditions` no longer decides which axes wrap; the grid's `periodic_dims` does. On a grid
    periodic on some axes the BC governs the faces of the others, and on a grid periodic on every axis it is refused
    (next item).
  - On a geometry that declares every axis periodic, a BC carrying any segment or a `default_bc` is refused when it is
    bound (`BoundaryConditions.bind_geometry`): the domain has no face for it to govern. `BoundaryConditions(dimension=d)`
    passes, and so does passing none.
  - A segment naming a face of a periodic axis is refused when the BC is bound, naming the axis: that face does not
    exist.
  - The same two refusals hold for a BC that is used without being bound: one given in `components.boundary_conditions`
    on a geometry that declares none, one handed to `HJBGFDMSolver`, and one passed as `bc=` to a `TensorProductGrid`'s
    `get_laplacian_operator` or `get_gradient_operator`, through which `ImplicitHeatSolver` passes its own. Before, on a
    torus `HJBGFDMSolver` solved as if the first two were not given, and the third decided which axes the operator
    wrapped. A `components.boundary_conditions` bound to another grid whose periodic axes differ from the problem's
    geometry is refused too.
  - `bc=None` governs no face. `PreallocatedGhostBuffer`, `pad_array_with_ghosts` and the operators that take `bc=`
    wrap the axes the geometry declares, or those in `periods=` where no geometry is passed, and refuse `bc=None`
    beside an axis that has no period. Before, `bc=None` wrapped every axis, as if the grid were periodic.
  - At a box corner one of whose faces is periodic, the particle solver's corner order runs over the other faces only:
    a face of a periodic axis wraps by the geometry's declaration and carries no priority, so it no longer decides
    whether a particle at the corner is absorbed.
  - `BaseRLSolver.get_environment_boundary_config` returns `"wrap"` on a geometry periodic on every axis and raises
    `NotImplementedError` on one periodic on some axes only, since `boundary_mode` is one mode for every axis.
  - The meshless Galerkin pair refuses a geometry with a periodic axis (`refuse_what_nitsche_cannot_place`,
    `NotImplementedError`), where it refused a periodic BC.
  - `tensor_calculus.gradient`, `divergence`, `laplacian`, `hessian` and `advection` no longer take a torch tensor
    (`backend=` a `TorchBackend`) on a periodic field: they raise `TypeError` there, as they always did on a walled
    field.
  - `HJBFDMSolver.build_linearized_operator`, and so `BlockIterator(adjoint_mode="jacobian_transpose")`, refuses a
    geometry with a periodic axis (`NotImplementedError`), where it refused a periodic BC.
  - On a 2-D `Hyperrectangle`, `periodic_dims=(0, 0)` and `periodic_dims=(5,)` are refused, naming the repeated or
    out-of-range axis.
