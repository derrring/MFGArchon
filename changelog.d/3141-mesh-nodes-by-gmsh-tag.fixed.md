- **`Mesh2D` and `Mesh3D` join the right points when gmsh does not list its nodes in tag order (#3141).** Before, a mesh
  could be generated with no error and wrong elements: those of a unit disc (`Mesh2D(domain_type="circle")`,
  `mesh_size=0.1`) summed to an area of 153.15. Results computed on a circle, or on a custom or imported geometry whose
  nodes were out of order, were wrong and must be recomputed. The rectangle, the rectangle with a hole, the polygon, the
  sphere, the cylinder and the box with a hole give the meshes they gave before.
- **A mesh's vertices are the nodes of its elements (#3141).** The center of a circle, and the nodes of a surface
  attached to no volume, were kept as vertices of no element. HJB-FEM stopped on such a mesh and now solves on it. In
  `Mesh3D`, a face with a node outside the elements is no longer listed as a boundary face.
- **`Mesh2D` and `Mesh3D` refuse a model that mixes element types, such as triangles with quads (#3141).** They kept the
  triangles or tetrahedra and left out the rest of the domain. HJB-FEM usually stopped on such a mesh with an unrelated
  error; on a box with one wall in quads it returned a result.
