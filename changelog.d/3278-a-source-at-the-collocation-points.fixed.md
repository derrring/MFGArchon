- **HJB-GFDM reads a problem's `source_term_hjb` and `nonlocal_operator` where the density and the value function lie**
  (#3278). They were evaluated at the collocation points beside fields given at the grid's nodes. In 1-D, with the points in
  another order than the nodes, the solve was wrong and said nothing; with fewer points, and on every 2-D grid, it was refused.
