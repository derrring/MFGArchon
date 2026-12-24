- **`CollocationSampler`, `generate_collocation` and `Hyperrectangle.get_collocation_points` measure distance round a
  periodic axis (#2911).** They measured as if its two ends were far apart. Points sampled on a box or grid with a
  periodic axis change, except from `"sobol"` and `"uniform"` with no boundary points and none of the options below;
  those with walls on every axis are the same, except where a line below says so.
  - **`"poisson_disk"`**, the default of `generate_collocation`, kept its smallest distance only inside the box.
    `PoissonDiskSampler`, used directly, still treats its box as one with walls.
  - **`min_separation`** left points closer than asked across the seam.
  - **`target_mesh_ratio`** pushed points to both ends of a periodic axis, where they nearly coincide, and reported a
    good `mesh_ratio`, `fill_distance` and `separation_distance`. Do not use a convergence study made with such points.
  - **`max_fill_distance`** and the `"lloyd"` method treated the seam as an edge.
  - **Boundary points** are placed only on axes with walls. They were placed on the seam too.
- **`PoissonDiskSampler` keeps its smallest distance in 5-D and above**, with walls too. It looked for neighbours too few
  cells away: in 6-D it left points at 0.41 where 0.45 was asked for.
- **`compute_mesh_distances`** takes `periodic_dims`, the axes that wrap. Without it, it still measures as if every axis
  has walls (#2911).
- **`min_separation` with no boundary points** is applied, on each domain the sampler takes. It was ignored without an
  error. `boundary_margin`, which defaults to `min_separation`, then also keeps the points sampled that far from the walls
  of a domain with a `signed_distance`; `max_fill_distance` still adds points down to half of
  `min_separation` from them.
- **The boundary count on a box or grid is the count asked for (#2911).** In 3-D it was wrong for more than 8 points:
  12 gave 8, 14 gave 16, and 18 gave 14. A 5-D box had the same fault. A count that cannot be given raises
  `ValueError`: any on a torus, where `generate_collocation` warned and gave none; fewer than the corners, which gave
  the corners; and any but 2 on an interval, which gave repeated points. `sample_boundary(0)` gives none; it gave the
  corners of a box. In 3-D and above the points of a face still lie on its diagonal, whatever their number (#3167).
- **`max_fill_distance` with `seed=0`** gives the same points on each run. The seed 0 was read as no seed (#2911).
