- **`FPParticleSolver`'s density keeps its mass, closes at a periodic seam and falls towards an exit** (#3074, #2804, #1557).
  Each level was scaled on a sum that counts a wall's node as a whole cell, so the mass drifted where no particle leaves. The
  kernel was mirrored at every wall, a periodic end and an exit too: the two ends of a periodic axis had two values for one
  point, and the slope of the density at an exit was forced to 0. The kernel now wraps a periodic axis, and nothing is put back
  at a wall where particles leave. Its width on a periodic axis no longer depends on where the axis is cut. Densities change
  next to walls, and everywhere on a periodic axis.
- `kde_boundary_smoothing` is read by a 1-D solve with a drift function too, where it had no effect.
- The GPU path reconstructs the density as the others do. It read neither `kde_method` nor the walls.
- `kde_method="cic"` gives the two ends of a periodic axis one value. `kde_method="beta"`, whose kernel does not wrap, is refused
  on a periodic axis.
- `reflection_kde` and `renormalization_kde` scale on the part of the box that each point owns, half a cell for a point on a
  wall, and take `periodic_axes=` and `reflects=`.
