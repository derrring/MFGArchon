- **Above 1-D, HJB-FDM no longer accepts a step whose exit is off its value** (#3286). Over a horizon $T$ about as small as
  `newton_tolerance`, a solve could return the terminal value on the exit, or one between the two, with `converged=True`. A
  fixed point with a small `relaxation`, and Newton where the exit lies below the values beside it, can now report a step
  that they returned in silence: raise `max_newton_iterations`, and `relaxation` for the fixed point.
