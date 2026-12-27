- **`Mesh2D.main_surface` is gone** (#3220). It held a gmsh tag that nothing in the library read, and after a hole was cut
  it named one piece of the domain. A `geometry_func` need not return a surface.
