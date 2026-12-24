- **`get_boundary_regions` leaves a periodic axis out, and a periodic network's distances go round (#2911).**
  - **`get_boundary_regions`** on a grid or a `Hyperrectangle` named a `min` and a `max` region for a periodic axis.
    It now lists only the axes with walls, so a torus gives an empty dictionary.
  - **`GridNetwork(periodic=True)`** gave distances as if the grid had ends, off by up to 7 on 6 x 5 nodes. They are
    now the shortest paths on the network's own edges.
  - **`HJBFDMSolver.build_advection_matrix`** raises `NotImplementedError` on a periodic axis. It left
    out the entries across the seam, with no error.
