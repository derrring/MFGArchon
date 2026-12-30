- **A function or a handed array with two values at the two ends of a periodic axis is refused** (#2336). The ends are one
  point. A potential, `state_penalty`, a source or a callable volatility of $t$ and $x$ is refused where it is read on the
  grid, and a `PotentialCost` when the problem is built (`TwoValuesAtOnePointError`); an initial density, a terminal value
  or a volatility where a solver is handed it, and an obstacle at the step where it gives them. A function that also takes
  $m$, $v$ or $p$ warns. Before, a solve used one of the two values or both and reported `converged=True`. A periodic
  function solves as before, unless it jumps at the two ends, or its terms cancel to rounding over the whole grid at a time
  when it is read: on an axis $[a, b]$ write it as a function of $(x - a) \bmod (b - a)$.
