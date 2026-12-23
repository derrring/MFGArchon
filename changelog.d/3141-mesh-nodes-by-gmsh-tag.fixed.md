- **`Mesh2D` and `Mesh3D` join the right points when gmsh does not list its nodes in tag order (#3141).** Before, a mesh
  could be generated with no error and wrong elements: those of a unit disc (`Mesh2D(domain_type="circle")`,
  `mesh_size=0.1`) summed to an area of 153.15. Results computed on a circle, or on a custom or imported geometry whose
  nodes were out of order, were wrong and must be recomputed. The rectangle, the rectangle with a hole, the polygon, the
  sphere, the cylinder and the box with a hole give the meshes they gave before.
- **A mesh's vertices are the nodes of its elements (#3141).** The center of a circle, and the nodes of a surface
  attached to no volume, were kept as vertices of no element. HJB-FEM stopped on such a mesh and now solves on it. In
  `Mesh3D`, the faces of such a surface are no longer listed as boundary faces.
