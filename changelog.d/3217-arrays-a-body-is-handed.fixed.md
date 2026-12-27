- **A callable read by name, a Hamiltonian, a control cost or a coupling cost you write can no longer change the
  solve's own arrays** (#3217). A coupling such as `m *= 0.5; return m` changed the density the solve went on with, and
  `problem.solve()` returned another problem's answer with `converged` True. Such a callable, a method of a
  Hamiltonian, a Lagrangian or a control cost, and a coupling cost's or a terminal coupling's energy are now handed
  read-only copies. Such a write is refused, and the message says `read-only`. Write into a copy of your own, `m =
  m.copy()`. A function that numba compiled for a stated signature refuses a read-only array: leave the signature out,
  or hand it a copy. The answers of a function that does not write are unchanged, up to rounding.
