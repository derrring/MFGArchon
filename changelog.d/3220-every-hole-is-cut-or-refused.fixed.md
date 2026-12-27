- **`Mesh2D` cuts every hole it is given, or refuses the list** (#3220, #3143). A hole of an unknown type, or one
  outside the domain, was left out without a word when a valid hole stood beside it, and a `custom` domain was meshed
  without its holes after a warning: the problem was then solved on another domain. A hole is now read by its own keys,
  and one with a missing, unknown or non-finite entry, with bounds whose minimum is not below their maximum, or that
  removes nothing, is refused by its place in the list. `Mesh3D` refuses the same, where a missing key was a bare
  `KeyError`. The `center` of a circle and of a cylinder is `(x, y)`, and a third entry, which nothing read, is refused.
  An entry is an int or a float. The list is copied when the domain is built, so a hole appended to it afterwards is not
  cut. A disc takes holes now. A polygon, a `custom` domain and an imported one refuse them by name: draw such a domain
  with its holes in a `geometry_func`, with `gmsh.model.occ.cut` and then `gmsh.model.occ.synchronize()`.
