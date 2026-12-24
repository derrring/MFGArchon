- **A periodic axis has no boundary in the listings, and a periodic network's distances go round (#2911).**
  - **`get_boundary_regions`** on a grid or a `Hyperrectangle` named a `min` and a `max` region for a periodic axis.
    It now lists only the axes with walls, so a torus gives an empty dictionary.
  - **`CollocationSampler`** put boundary points on the seam of a periodic axis, with a normal, beside a wall: 22 of 40
    on a unit square periodic in x. All of them are now on the walls, and none is listed at both ends of a periodic
    axis. On a torus `sample_boundary` returns none, as `generate_collocation` already did.
  - **`GridNetwork(periodic=True)`** gave distances as if the grid had ends, off by up to 7 on 6 x 5 nodes. They are
    now the shortest paths on the network's own edges.
  - **`HJBFDMSolver.build_advection_matrix`** raises `NotImplementedError` on a periodic axis. It built the end rows
    as a wall's, with no error.
