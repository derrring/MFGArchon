- **`Mesh2D` joins the surfaces of a CAD file that touch or overlap, and refuses them in a `custom` geometry (#3154).** They
  were meshed as unconnected pieces, and twice where they overlap, with no error, as in `Mesh3D` (#3151). Results computed
  on such a domain must be recomputed. The limits are those of `Mesh3D`.
