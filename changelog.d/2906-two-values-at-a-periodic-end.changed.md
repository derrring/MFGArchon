- **Data with two values at the two ends of a periodic axis are refused** (#2906). The ends are one point. `u_terminal`
  and `m_initial` are checked when the problem is built. HJB-FDM checks its value function, so it catches the inputs the
  equation reads, and FP-FDM checks the source and the volatility. Before, the solve used one of the two values or both.
  HJB-FDM with `FPParticleSolver` on a periodic axis is refused too where the cost reads the density, until #2804 is
  fixed: that density does not close there.
