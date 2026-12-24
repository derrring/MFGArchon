- **`CollocationSampler`, `generate_collocation` and `Hyperrectangle.get_collocation_points` measure distance round a
  periodic axis (#2911).** They measured as if its two ends were far apart. Points sampled on a box or grid with a
  periodic axis change; those with walls on every axis are the same, except where a line below says so.
  - **`min_separation`** left points closer than asked across the seam.
  - **`target_mesh_ratio`** pushed points to both ends of a periodic axis, where they nearly coincide, and reported a
    good `mesh_ratio`, `fill_distance` and `separation_distance`. Do not use a convergence study made with such points.
  - **`max_fill_distance`** and the `"lloyd"` method treated the seam as an edge.
  - **Boundary points** are placed only on axes with walls. They were placed on the seam too.
- **`compute_mesh_distances`** takes `periodic_dims`, the axes that wrap. Without it, it still measures as if every axis
  has walls (#2911).
- **`min_separation` with no boundary points** is applied. It was ignored without an error, on boxes with walls too.
- **The boundary count on a box or grid is the count asked for (#2911).** In 3-D and above it differed when the points
  did not divide evenly over the faces: 12 gave 8, and 14 gave 16. A count that cannot be given raises `ValueError`: any
  on a torus, where `generate_collocation` warned and gave none; fewer than the corners, which gave the corners; and
  any but 2 on an interval, which gave repeated points. In 3-D and above the points of a face still lie on its
  diagonal, whatever their number (#3167).
- **`max_fill_distance` with `seed=0`** gives the same points on each run. The seed 0 was read as no seed (#2911).
