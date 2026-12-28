- **An array, or a function of t and x, with two values at the two ends of a periodic axis is refused** when `MFGProblem` is
  built (#2906). The ends are one point. Before, a solve used one of the two values or both and reported `converged=True`.
  The check covers the conditions, the volatility, the potential, `state_penalty`, both source terms and `PotentialCost`. A
  function that names m or v, and a Hamiltonian of your own, are not checked (#2336).
