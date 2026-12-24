- **`Mesh3D` joins the bodies of a CAD file that touch or overlap (#3151).** Bodies that touch without sharing a face were
  meshed as unconnected pieces, so nothing crossed the plane where they meet, and bodies that overlap were meshed twice
  there. Neither gave an error. Results computed on such a file must be recomputed. On a file whose bodies touch, overlap
  or share a face, the numbers of `region_1`, `region_2` and so on can change: a face between two bodies has none now.
- A `custom` geometry with such bodies is refused. Call `gmsh.model.occ.fragment` in the function, and then
  `gmsh.model.occ.synchronize()`, before making groups (#3151). Bodies built with gmsh's `geo` kernel are not checked.
- gmsh can miss an overlap of curved bodies. Such bodies are then neither joined nor refused, and one `fragment` may not be
  enough to join them (#3151).
- Bodies less than about 3e-7 of the file's unit apart count as touching (#3151). This matters for a geometry of micrometers
  written in meters.
