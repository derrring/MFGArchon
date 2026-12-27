- **`Mesh2D` cuts every hole it is given, or refuses the list** (#3220, #3143). A hole of an unknown type, or one
  outside the domain, was left out without a word when a valid hole stood beside it, and a `custom` domain was meshed
  without its holes after a warning: the problem was then solved on another domain. A hole is now read by its own keys,
  and one with a missing, unknown or non-finite entry, with bounds whose minimum is not below their maximum, or that
  removes nothing, is refused by its place in the list. `Mesh3D` refuses the same, where a missing key was a bare
  `KeyError`; a cylinder's `center` is `(x, y)`, and a third entry, which nothing read, is refused. A disc, a polygon,
  a `custom` domain built with `gmsh.model.occ` and an imported surface take holes now. The faces of a solid and a
  domain whose sides cross do not, and are refused.
