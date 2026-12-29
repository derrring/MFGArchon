- **A function or a handed array with two values at the two ends of a periodic axis is refused** (#2336). The ends are one
  point. A potential, `state_penalty`, a source, a `PotentialCost` or a callable volatility of $t$ and $x$ is refused when
  the solver that read it on the grid ends (`TwoValuesAtOnePointError`), an initial density, a terminal value or a volatility where a solver
  is handed it, and an obstacle at the step where it gives them. A function that also takes $m$, $v$ or $p$ warns. Before,
  a solve used one of the two values or both and reported `converged=True`. A function of $x$ modulo the period solves as
  before, unless it jumps at the two ends.
