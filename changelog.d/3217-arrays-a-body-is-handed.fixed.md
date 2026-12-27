- **A function you write that writes into an array of the solve's is refused** (#3217). A coupling such as
  `m *= 0.5; return m` changed the solve's own density, and `problem.solve()` returned another problem's answer with
  `converged` True. The solve's arrays are now handed read-only to a callable, to a method of a Hamiltonian you write and
  to a coupling cost's or a terminal coupling's energy, and such a write raises numpy's `ValueError`. Write into a copy,
  `m = m.copy()`. Numpy does not check `np.add.at`, scipy's `overwrite_a` and `overwrite_b`, or an in-place torch
  operation: those still need the copy, and nothing refuses them. A function that numba compiled for a stated signature
  refuses a read-only array: leave the signature out, or hand it a copy. The answers of a function that does not write
  are unchanged, up to rounding where a control returns float32, which is now read in double precision.
