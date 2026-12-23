- **`Mesh3D` lists only the domain's boundary in `mesh_data.boundary_faces` (#3131).** A surface inside the domain, such
  as the one two volumes share, was listed too: 670 faces where the boundary has 580.
- **`Mesh3D` keeps a gmsh surface group whole or not at all (#3131).** A group is kept if all its faces are on the
  boundary and in no group with a higher tag; otherwise a warning names it, and a boundary condition on it is refused.
  Before, a group that shared a surface with one of a higher tag kept only the rest of its faces. A condition on it
  missed that surface with no error, and results computed with one must be recomputed.
  The group is the one gmsh holds after `holes` are cut: a surface that cutting removed from it is not noticed.
