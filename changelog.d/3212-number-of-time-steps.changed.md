- **`Nt` is an integer of at least 1, and anything else is refused by name** (#3212): by `MFGProblem` in both forms, by
  `solve(Nt=...)`, by `StochasticMFGProblem` and by `VariationalMFGProblem`. `Nt=0` was solved, with `converged=True`, the
  terminal condition for `U` and the initial density for `M`; `True` was read as 1, and `solve(Nt=8.0)` was accepted on a
  problem of 8 steps. A numpy integer is taken, and held as an `int`. `FPFDMSolver.solve_fp_system` handed a drift array
  with no rows now fails instead of returning an array with no rows.
