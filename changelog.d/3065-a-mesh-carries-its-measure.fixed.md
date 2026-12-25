- **A problem on a mesh measures its density by the mesh's own measure, not by the average over the vertices (#3065).**
  A uniform density of mass 4 on a square of side 2 was reported as mass 1, with no warning. `MeshData.nodal_measure()`
  gives each vertex its share of its cells, on lines, triangles, tetrahedra, quads and hexahedra, and
  `spatial_measure()` returns it under the name `mesh`. A `Mesh1D` was measured correctly, under the name `grid`; its
  name is `mesh` now. **The initial mass reported on a mesh changes, and a density normalised to average 1 over the
  vertices now warns that its mass is not 1.** The outer stop reads the same measure, so a coupled solve on a mesh can
  stop one sweep earlier or later: on 8 of a sample of 40 random meshes it did, and $u$ moved by up to $2.2 \times 10^{-7}$
  and $m$ by up to $5.8 \times 10^{-7}$ of its maximum; on the other 32 nothing moved.
- **`mass_conservation_error` is a number for a coupled solve on a mesh,** where it was `None`. It reads the problem's
  measure, so a grid's own `integrate` is no longer asked: a grid class that overrides `integrate` must override
  `measure_weights` instead.
- **Where a geometry has no measure, the warning says that the initial mass is not known,** and gives the average over
  the points as an average. Before, an average of 1 was reported as mass 1. This covers implicit domains, point clouds
  and mazes in 2-D and 3-D, and a mesh with points in no cell. The text still starts with "initial density mass", so a
  filter on that prefix hides this warning too.
- Quad and hexahedron meshes have element volumes, so `Model(coupling_cost=...)` binds on them at order 1. **A
  problem on a mesh is refused when it is built** if a cell's computed volume is 0 or a cell gives one of its corners no
  positive weight, or if its elements are not order-1 lines, triangles, quads, tetrahedra or hexahedra. Wedges,
  pyramids, polygons, 8-node quads and triangles in 3-D are refused so.
  - The FEM solvers did not take those elements either, nor a cell below $10^{-12}$ of the largest one, such as a flat
    cell among others. A problem on such a mesh could be built for another purpose. Now it is refused, except where a
    flat cell's computed volume rounds to a little above 0: the mesh is then measured with that volume, and FEM refuses
    it as before.
  - **A mesh with a quad or hexahedron that has its nodes in a wrong order or folds far over itself could be solved, and
    its problem is now refused.** Check the order of its nodes first; otherwise mesh that part again. Not every wrong
    order is refused.
- **On a quad or hexahedron folded so far that FEM's quadrature points see it, `mass_conservation_error` includes a gap
  between two measures:** FEM's mass takes the Jacobian's absolute value and the mesh's measure its sign (#3172). On the
  unit square cut into two quads along $(1,0), (c,c), (0,1)$, whose measure is 1, FEM's order-1 mass matrix sums to 1.010
  at $c = 0.40$ and to 1 up to rounding at $c = 0.48$. How much of that gap the error shows depends on the problem.
- A generated tetrahedral mesh's volumes, and the `volume_ratio` and volume figures of its quality metrics, can move by
  rounding, at most $1.6 \times 10^{-15}$ relative on three meshes: `MeshData.compute_element_volumes` computes them, and
  `Mesh3D`'s own formula is gone.
