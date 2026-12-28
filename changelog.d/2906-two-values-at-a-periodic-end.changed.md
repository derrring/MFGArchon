- **`u_terminal`, `m_initial` or a volatility array with two values at the two ends of a periodic axis is refused** when
  `MFGProblem` is built (#2906). The ends are one point. Before, a solve used one of the two values or both and reported
  `converged=True`. A function that a solve calls, such as a potential or a callable volatility, is not checked (#2336).
