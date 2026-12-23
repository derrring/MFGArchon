- **A FEM solver refuses a mesh with a vertex in no element among those its elements use (#3147).** On one, `FPFEMSolver`
  returned a density of NaN with only a warning, and `HJBFEMSolver` stopped with "Factor is exactly singular". A gmsh file
  with a circle arc, saved without physical groups, can have such a vertex, the arc's center. The message names
  scikit-fem's `Mesh.remove_unused_nodes()`, which removes them.
