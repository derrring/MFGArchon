- **HJB-GFDM on a periodic axis takes a neighbour across the seam at its own place** (#3308). `stencil=JointSOCP()`
  refused a periodic grid; it solves one now, at second order. `adaptive_neighborhoods=True`,
  `JointSOCP(max_stencil_enlargements=)` and the values handed back on the grid look across the seam too.
- **A stencil that reaches past half a period keeps the weights of both images of a neighbour** (#3278), a wall's stencil
  too. One of them was lost, and the derivatives of a constant were not 0.
