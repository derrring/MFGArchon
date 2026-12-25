- **`problem.solve()` and `FixedPointIterator` damp by Aitken relaxation by default (#3181).** It was a constant 0.5, under
  which the README's example and tutorial 01 ended with `converged=False`. Aitken relaxation computes one damping
  factor for $u$ and $m$ at every sweep, from the last two sweeps. The two examples now start from a density of mass 1
  and converge in 21 and 58 sweeps.
  - It is `DampingPolicy.aitken(start=0.5)`, on every route that takes `damping=`. There is no proof that it converges for
    a nonlinear map, and a solve that does not converge says `converged=False`. Where the discretised problem has more
    than one solution, it can end at another one than the constant 0.5 did.
  - To keep the old default, pass `damping=DampingPolicy.constant(0.5)`, or set it as `PicardConfig.damping`.
  - The block iterators, `GraphMFGSolver`, `RegimeSwitchingIterator`, `MultiPopulationIterator` and the warm-up of
    `NewtonMFGSolver` keep the constant 0.5, and `FictitiousPlayIterator` its harmonic average.
