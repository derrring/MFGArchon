- **A periodic axis is declared by the domain, and is no longer a boundary condition** (Issue #3125). Build the
  grid with `periodic_dims=`: `TensorProductGrid(bounds, Nx_points, periodic_dims=(0, 1))`, and likewise
  `Hyperrectangle(..., periodic_dims=...)`. `periodic_axes(geometry)` answers which axes wrap and with what period,
  and `periodic_layout` decides each axis's layout from its period, node count and spacing. Removed, each with what
  replaces it:
  - `periodic_bc`, `BCType.PERIODIC`, and `"periodic"` as a BC type: `periodic_dims=` on the domain. On a domain
    periodic on every axis pass no boundary condition, or `BoundaryConditions(dimension=d)`; on one periodic on some
    axes, a BC for the faces of the other axes.
  - `BoundaryConditions.periodic_convention`, `periodic_convention=` on `PreallocatedGhostBuffer` and
    `pad_array_with_ghosts`, `TensorProductGrid.periodic_convention`, `bind_periodic_convention` and
    `with_geometry_periodic_convention`: the layout is read off the period, the node count and the spacing
    (`periodic_layout`).
  - `wrapping_axes`, `periodic_faces`, `periodic_on_every_face` and `periodic_axis_span` in
    `geometry/boundary/conditions.py`, and `declares_periodic` in `geometry/boundary/bc_utils.py`:
    `periodic_axes(geometry)`.
  - `PeriodicTopology`, the `Topology.is_periodic` property, and `GhostBuffer`'s periodic path: `GhostBuffer` takes a
    `BoundedTopology`, a calculator and `dx`, all three required. A periodic axis is filled by
    `PreallocatedGhostBuffer` or `pad_array_with_ghosts`, from the geometry or from `periods=`.
  - `value_gradient`'s `bc` parameter: it reads no boundary condition, and wraps the axes the geometry declares.
  - `TensorProductGrid.get_boundary_handler`'s `"periodic"` key, and its default `bc_type="periodic"`: declare the
    axes with `periodic_dims=`; with no BC stored, the call now needs a `bc_type`.
  - `"periodic"` passed as a BC type to the adjoint operators' matrix builders
    (`alg/numerical/adjoint/operators.py`), `MeshfreeApplicator.apply_particle_bc` and
    `jax_utils.apply_boundary_conditions`. In place of `apply_particle_bc`'s, `apply_particles` with
    `BoundaryConditions(dimension=d)` wraps every particle on a geometry periodic on every axis.
  - A problem pickled by v0.21.0 with a periodic boundary condition no longer loads: its BC names
    `BCType("periodic")`, which no longer exists.
  - Entries of this release that name `periodic_bc`, `BCType.PERIODIC`, `wrapping_axes`, `periodic_convention` or
    `bind_periodic_convention` describe the library before this change.
