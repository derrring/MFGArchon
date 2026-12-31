- **Above 1-D, HJB-FDM takes Newton's step in full beside a Dirichlet exit below the terminal cost** (#3295). Its line search
  took a small part of the step that brings the exit's value in, so a time step could need hundreds of iterations and
  failed on the default budget. This holds for the library's Hamiltonians and control costs, on the upwind scheme and
  without a `jacobian` of your own. With little or no noise and an exit far below, a time step can still need more than the
  default 30: take `InnerNewton(max_iterations=...)`.
