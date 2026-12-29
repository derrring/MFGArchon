- **HJB-FDM no longer accepts a step whose exit is off its value** (#3286). Over a horizon $T$ about as small as
  `newton_tolerance`, a solve could return the terminal value on the exit, or one between the two, with `converged=True`. A
  fixed point with a small `relaxation` can now report a step that it returned in silence: raise `relaxation` or
  `max_newton_iterations`.
