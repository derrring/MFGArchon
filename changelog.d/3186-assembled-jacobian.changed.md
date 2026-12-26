- **`HJBFDMSolver`'s Newton step above 1-D assembles its Jacobian from the differences its residual reads (#3186, #3077,
  #1749).** It was differenced from the residual, one pair of evaluations per node, so its cost grew as the square of the
  number of nodes, and its absolute step lost a large `u` to rounding. The Jacobian is now the residual's own derivative,
  as in 1-D, for every volatility kind, advection scheme and wall the step takes, and JAX is no longer tried first.
  - It reads the Hamiltonian's `dp`. A `dp` that is not the derivative of `H` slows the step or fails it, and does not
    change the `u` it accepts, since the stop reads the residual.
  - **A `dp` that is NaN or infinite where the step reads it is refused by name.** A `dp` written `p / |p|`, or
    `p / |p|^0.5` for `H = |p|^1.5 / 1.5`, is NaN at `p = 0`, which a no-flux wall reaches. A script with such a `dp` ran
    before and now raises. Return the value of the derivative at that `p`, or, where `dp` is a `HamiltonianBase`
    subclass's own, leave it out: the library then differences `H`.
