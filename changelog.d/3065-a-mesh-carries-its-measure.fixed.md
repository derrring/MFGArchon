- **A problem on a mesh measures its density by the mesh's own measure, not by the average over the vertices (#3065).**
  A uniform density of mass 4 on a square of side 2 was reported as mass 1, with no warning. `MeshData.nodal_measure()`
  gives each vertex its share of its cells, on lines, triangles, tetrahedra, quads and hexahedra, and
  `spatial_measure()` returns it under the name `mesh`. A `Mesh1D` was measured correctly, under the name `grid`; its
  name is `mesh` now. **The initial mass reported on a mesh changes, and a density normalised to average 1 over the
  vertices now warns that its mass is not 1.** The outer stop reads the same measure, so a coupled solve on a mesh can
  take one sweep more or less.
- **`mass_conservation_error` is a number for a coupled solve on a mesh,** where it was `None`. It reads the problem's
  measure, so a grid whose own `integrate` disagrees with its `measure_weights` is no longer asked.
- **Where a geometry has no measure, the warning says that the initial mass is not known,** and gives the average over
  the points as an average. Before, an average of 1 was reported as mass 1. This covers implicit domains, point clouds
  and mazes in 2-D and 3-D, and a mesh with points in no cell.
- Quad and hexahedron meshes have element volumes, so `Model(coupling_cost=...)` binds on them at order 1. A mesh cell
  with no volume, or a quad or hexahedron folded over itself, is refused when the problem is built.
