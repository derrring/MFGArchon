- **`FPParticleSolver`'s density keeps its mass, closes at a periodic seam and falls towards an exit** (#3074, #2804, #1557). Each
  level holds the mass of the particles still inside. Densities change next to walls, and everywhere on a periodic axis.
- `kde_method="beta"` is refused on a periodic axis, and does not read an exit.
- The GPU path gives the density of the other paths. It read neither `kde_method` nor the walls.
- `kde_boundary_smoothing` is read by a 1-D solve with a drift function too, where it had no effect.
- `reflection_kde` and `renormalization_kde` scale on the part of the box that each point owns, half a cell for a point on a
  wall, and take `periodic_axes=` and `reflects=`.
