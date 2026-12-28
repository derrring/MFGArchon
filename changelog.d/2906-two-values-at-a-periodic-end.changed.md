- **An input with two values at the two ends of a periodic axis is refused** when `MFGProblem` is built (#2906). The ends
  are one point. Before, a solve used one of the two values or both and reported `converged=True`. The check covers the
  conditions, the volatility, the Hamiltonian, the source terms, `state_penalty` and the coupling costs.
