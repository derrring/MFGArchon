- **HJB-GFDM on a periodic axis takes a neighbour across the seam at its own place** (#3308). Howard's upwind advection
  (`inner_solver="howard"` above 1-D, and `HJBHowardSolver`) read it at the far end of the axis and gave a wrong value
  function without an error, or did not converge. `stencil=JointSOCP()` refused a periodic grid; it solves one now, at
  second order. `adaptive_neighborhoods=True`, `JointSOCP(max_stencil_enlargements=)`, the walls of `HJBHowardSolver` and the
  values handed back on the grid look across the seam too.
- **A stencil that reaches past half a period keeps the weights of both images of a neighbour** (#3278), a wall's stencil
  too. One of them was lost, and the derivatives of a constant were not 0.
