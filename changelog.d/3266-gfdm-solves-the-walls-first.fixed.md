- **HJB-GFDM beside a Dirichlet exit no longer returns another root of a step** (#3266): its line search refused the Newton step
  that solves the walls, and the value function could be wrong by more than its range with `converged=True`. Its stop now asks
  each Dirichlet wall for its value, over a short horizon too.
- **A step of HJB-GFDM whose line search finds no step is reported as failed** (#2380). It took the smallest step instead.
