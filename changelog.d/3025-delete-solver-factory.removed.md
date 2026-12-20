- **`SolverFactory` is deleted** (user ruling, #3025), with its module `mfgarchon.factory.solver_factory` and its
  exports from `mfgarchon` and `mfgarchon.factory`. `problem.solve()` replaces it: pass a configuration as
  `problem.solve(config=...)`, or a hand-built pair as `problem.solve(hjb_solver=..., fp_solver=...)`. Its two callers,
  the CLI's `solve` and tutorial 04, raised `ValueError` in it, since neither passed an HJB and an FP solver; both now
  call `problem.solve()`.
- **The CLI's `--solver-type`, `--preset`, `--progress`/`--no-progress`, `--timing`/`--no-timing`, `--warm-start`,
  `--return-structured` and `--profile` are deleted** (#3025). `--profile` was read by nothing, and the others only on
  `SolverFactory`'s path. A configuration file's `solver` section holds `max_iterations` and `tolerance`, and its
  `execution` section `verbose`; any other key in either is refused by name with `InvalidConfigurationError`.
