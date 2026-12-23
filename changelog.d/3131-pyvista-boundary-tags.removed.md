- `MeshData.to_pyvista` no longer writes `boundary_tags` as point data (#3131). The tags are one per boundary face, not one
  per vertex, and nothing in the library read them.
