- **The seam of a periodic axis is no longer a wall of a grid, a box or a network (#2911).** Domains without a periodic
  axis give the same results.
  - **`signed_distance`** and `contains` of a `Hyperrectangle`, and `get_signed_distance` of both, read only the axes
    with walls. A box periodic in x contains every x. A torus has no boundary, and its distance is minus infinity.
  - **`is_on_boundary`, `get_boundary_normal` and `is_near_corner`** answered True on the seam and gave a normal across
    it. `get_boundary_indices` and `get_boundary_info` follow them. `TensorProductGrid.get_outward_normal` raises
    `ValueError` there.
  - **`project_to_interior`** clipped a point past the seam to it, 1.2 to 1.0 on the unit box; it now wraps, to 0.2.
    **`project_to_boundary`** goes to the nearest wall, and raises `ValueError` where there is none. A union,
    intersection, difference or complement that holds a periodic box contains points past its seam and does not wrap.
  - **`diagnose_adjoint_error`**, given the geometry, no longer counts a difference on the seam as a boundary error.
  - **A network** takes these methods from the base class. A periodic `GridNetwork` has no boundary, and
    `project_to_interior` wraps on it by its width and height. On a network with walls,
    the normal at a corner is now the average of its two sides' instead of the first's, and `project_to_boundary` puts a
    point from outside on the network's box, where it could stay outside.
- **`FPParticleSolver` refuses a domain built on a box with a periodic axis (#2911):** a subclass of `Hyperrectangle`, or
  a union, intersection, difference or complement that holds one. A solve on one ran only if no particle came near the
  axis's ends. Build it on boxes without periodic axes and declare the axes on the grid. A plain periodic box passed as
  `implicit_domain=` to a problem whose geometry has walls there is refused too: its axes were ignored.
- **`FPParticleSolver` raises `RuntimeError` when a particle ends a step outside the grid's box (#2911).** A solve
  on a `ComplementDomain` with a bounding box recorded them without an error, since the domain contains points outside
  that box. Do not use such a result: intersect the domain with the box and solve again.
- **`CollocationSampler`** samples a subclass of `Hyperrectangle` that keeps its `signed_distance` as the box it is, so
  its points differ from before. It refuses a union, intersection, difference or complement that holds a box with a
  periodic axis, and a subclass that has a periodic axis and its own `signed_distance` (#2911).
