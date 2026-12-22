- **A periodic axis wraps at the layout of the grid it is on** (Issue #3125). An operator documented to wrap under
  `bc=None` ("None for periodic") always wrapped at the endpoint-exclusive layout, so on an endpoint-inclusive grid,
  which a periodic `TensorProductGrid` axis is, it treated the repeated endpoint as a distinct node. For
  `LaplacianOperator` on $u = \sin(2\pi x)$ over $[0, 1]$, $\max|Lu + 4\pi^2 u|$ was $1.2 \times 10^{2}$ at 21 nodes
  and $5.0 \times 10^{2}$ at 81, growing as the grid is refined. Given `periods={0: 1.0}` it is now
  $3.2 \times 10^{-1}$ and $2.0 \times 10^{-2}$, second order. `periodic_layout` reads the layout off the period, the
  node count and the spacing.
- **HJB-WENO on a grid periodic on some axes fills the walls' ghosts at the order it asks for.** Before, the ghost
  buffer of a boundary condition periodic on some faces filled every wall ghost at second order whatever order was
  requested, where a grid with walls on every face honoured it. On a 2-D grid periodic in $x$ with no-flux walls in
  $y$, the value function now differs from before by at most $7.3 \times 10^{-5}$, against $\max|U| = 0.8$.
- **`FPParticleSolver` wraps an axis a `Hyperrectangle` declares periodic.** With the problem's boundary conditions
  given in `components.boundary_conditions`, it treated that axis as a wall: its density was the one it computed on
  the same domain with no periodic axis. It now wraps the axis.
