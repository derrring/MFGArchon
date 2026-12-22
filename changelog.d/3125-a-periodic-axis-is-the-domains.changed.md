- **Which axes wrap is the domain's, and a boundary condition governs only the faces that exist** (Issue #3125).
  - A solver's own `boundary_conditions` no longer decides which axes wrap; the grid's `periodic_dims` does. On a grid
    periodic on some axes the BC governs the faces of the others, and on a grid periodic on every axis it is refused
    (next item).
  - **A BC that would condition a face of a periodic axis is refused wherever it meets that axis**, whether it is bound
    (`BoundaryConditions.bind_geometry`) or read beside a geometry or `periods=` without being bound. Two inputs are
    refused: a segment naming a face of a periodic axis, naming the segment and the face, which does not exist; and, on a
    domain periodic on every axis, which has no face, a BC carrying any segment or a `default_bc`.
    `BoundaryConditions(dimension=d)` passes, and so does passing none. The public functions that read a BC handed to
    them this way are `pad_array_with_ghosts`, `PreallocatedGhostBuffer`, `apply_bc`, `LaplacianOperator`,
    `AdvectionOperator`, `DivergenceOperator`, `PartialDerivOperator`, `GradientOperator`, `DirectDerivOperator`,
    `DiffusionOperator`, a `TensorProductGrid`'s `get_laplacian_operator` and `get_gradient_operator` (through which
    `ImplicitHeatSolver` passes its own), `tensor_calculus.diffusion`, `FDMApplicator.enforce_values`,
    `InterpolationApplicator.enforce_values`, `MeshfreeApplicator.apply` and `apply_particles`,
    `ImplicitApplicator.apply`, `ParticleApplicator.apply`, `bc_to_topology_calculator` and
    `create_ghost_buffer_from_bc`, `per_axis_operations`, `HJBGFDMSolver`, and a `components.boundary_conditions` given
    on a geometry that declares none. Before, the BC handed in decided which axes `pad_array_with_ghosts` and a grid's
    operator getters wrapped, so a Dirichlet BC handed beside a periodic grid gave Dirichlet ghosts there, and on a torus
    `HJBGFDMSolver` solved as if a `components.boundary_conditions` or its own BC were not given. A
    `components.boundary_conditions` bound to another grid whose periodic axes differ from the problem's geometry is
    refused too. A segment placed by `region`, `sdf_region` or `region_name` that governs no face the domain has, such
    as one placed only on the seam of a periodic axis, is refused by the same check as on a walled domain.
  - `MeshfreeApplicator`'s `apply` and `apply_particles` refuse a geometry periodic on some axes only
    (`NotImplementedError`): walls beside a periodic axis are not handled there. On a geometry periodic on every axis,
    `apply_particles` wraps every particle. `apply_particle_bc` and `apply_field_bc`, which take a wall action as a
    string, refuse a geometry with a periodic axis: `NotImplementedError` on some axes only, and `ValueError` on every
    axis, where there is no wall. So does `SparseMatrixBuilder.build_laplacian`, whose `boundary_conditions` is a
    wall's, named as a string. `ImplicitApplicator.apply` refuses what `MeshfreeApplicator.apply` refuses.
    `bc_to_topology_calculator` and `create_ghost_buffer_from_bc`, which have no periodic topology, refuse a BC bound
    to a grid that declares a periodic axis (`NotImplementedError`).
  - `TensorProductGrid.set_boundary_conditions(None)` on a grid periodic on every axis leaves
    `BoundaryConditions(dimension=d)`, as construction does, and `solve_fp_nd_full_system` and
    `solve_timestep_explicit_with_drift` default to it there instead of a no-flux BC.
  - `bc=None` governs no face. `PreallocatedGhostBuffer`, `pad_array_with_ghosts` and the operators that take `bc=`
    wrap the axes the geometry declares, or those in `periods=` where no geometry is passed, and refuse `bc=None`
    beside an axis that has no period. A BC bound to a grid, handed with neither, wraps the axes that grid declares,
    and `periods=` that differ from that grid's are refused, `periods={}` ("no axis wraps") included.
    `TensorProductGrid.get_laplacian_operator` and `get_gradient_operator` bind the BC they are handed to their own
    grid, so one bound to another grid gives this grid's operator. Before, `bc=None` wrapped every axis, as if the
    grid were periodic.
  - At a box corner one of whose faces is periodic, the particle solver's corner order runs over the other faces only:
    a face of a periodic axis wraps by the geometry's declaration and carries no priority, so it no longer decides
    whether a particle at the corner is absorbed.
  - `BaseRLSolver.get_environment_boundary_config` returns `"wrap"` on a geometry periodic on every axis and raises
    `NotImplementedError` on one periodic on some axes only, since `boundary_mode` is one mode for every axis.
  - The meshless Galerkin pair refuses a geometry with a periodic axis (`refuse_what_nitsche_cannot_place`,
    `NotImplementedError`), where it refused a periodic BC.
  - `tensor_calculus.gradient`, `divergence`, `laplacian`, `hessian` and `advection`, and `diffusion` with a scalar
    coefficient, no longer take a torch tensor (`backend=` a `TorchBackend`) on a periodic field: they raise `TypeError`
    there, as they always did on a walled field.
  - `HJBFDMSolver.build_linearized_operator`, and so `BlockIterator(adjoint_mode="jacobian_transpose")`, refuses a
    geometry with a periodic axis (`NotImplementedError`), where it refused a periodic BC.
  - On a 2-D `Hyperrectangle`, `periodic_dims=(0, 0)` and `periodic_dims=(5,)` are refused, naming the repeated or
    out-of-range axis.
