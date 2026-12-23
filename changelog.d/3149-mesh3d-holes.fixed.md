- **`Mesh3D` cuts each hole from every volume of the domain (#3149).** It cut each one from a single volume, with no error,
  so on a domain of several volumes a hole could be missing from the mesh. That includes a plain `box` whose first hole
  splits it. Results computed on such a domain must be recomputed.
- **`Mesh3D` keeps a gmsh surface group when cutting the holes leaves its surfaces as they were (#3149).** Before, every
  group on a cut volume lost its surfaces there: a `box` with a hole inside had no `region_1` to `region_6`, and a group
  spanning two volumes kept half its wall with no error. Any other group is dropped, and a warning names it.
- **`Mesh3D` refuses a hole that removes nothing from the domain, or whose type or axis it does not know (#3149).** The
  first and an unknown type were ignored with no message. `holes` on a geometry that mixes shapes of gmsh's OpenCASCADE
  and `geo` kernels is now an error too.
