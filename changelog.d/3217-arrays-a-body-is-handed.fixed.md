- **A function you write that changes an array it is handed is refused** (#3217). A coupling such as `m *= 0.5; return m`
  changed the solve's own density, and `problem.solve()` returned another problem's answer with `converged` True. Every
  array handed to a callable, to a method of a Hamiltonian or a Lagrangian you write, or to a coupling cost's energy is
  now read-only, and a write raises numpy's `ValueError: output array is read-only`. Write into a copy, `m = m.copy()`.
  A function that numba compiled for a stated signature refuses a read-only array with a `TypeError`: leave the
  signature out, or hand it a copy. The answers of a function that does not write are unchanged.
