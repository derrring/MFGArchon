- **HJB-GFDM on a periodic axis takes a neighbour across the seam at its own place** (#3308). `inner_solver="howard"`, and
  `HJBHowardSolver` with an upwind discretisation, read it at the far end of the axis and gave a wrong value function
  without an error, or did not converge. `stencil=JointSOCP()` refused a periodic grid; it solves one now, at second
  order. `adaptive_neighborhoods=True` and `JointSOCP(max_stencil_enlargements=)` look for neighbours across the seam too.
- **A stencil that reaches past half a period keeps the weights of both images of a neighbour** (#3278). One of them was
  lost, and the Laplacian of a constant was not 0.
