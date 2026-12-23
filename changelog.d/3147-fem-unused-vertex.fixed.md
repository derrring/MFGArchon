- **A FEM solver refuses a mesh with a vertex in no element (#3147).** `FPFEMSolver` returned a density of NaN on one, with
  only a warning, and `HJBFEMSolver` stopped with "Factor is exactly singular". A gmsh file with a circle arc has such a
  vertex, the arc's center. The message names scikit-fem's `Mesh.remove_unused_nodes()`, which removes them.
