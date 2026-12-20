- **`SolverFactory` is deleted** (user ruling, #3025), with its module `mfgarchon.factory.solver_factory` and its
  exports from `mfgarchon` and `mfgarchon.factory`. `problem.solve()` replaces it: pass a configuration as
  `problem.solve(config=...)`, or a hand-built pair as `problem.solve(hjb_solver=..., fp_solver=...)`. Its two callers,
  the CLI's `solve` and tutorial 04, raised `ValueError` in it, since neither passed an HJB and an FP solver; both now
  call `problem.solve()`.
- **The CLI's `--solver-type`, `--preset`, `--progress`/`--no-progress`, `--timing`/`--no-timing`, `--warm-start`,
  `--return-structured` and `--profile`, and `solve`'s positional problem file and `--problem-class`, are deleted**
  (#3025). `--profile`, the problem file and `--problem-class` were read by nothing; `solve` solves the CLI's sample
  problem. The other options were read only on `SolverFactory`'s path.
- **A CLI configuration file holds `solver.max_iterations` and `solver.tolerance`** (#3025). `solve` refuses any other
  key in it with `InvalidConfigurationError`, naming it as `section.key`, and a section that is not a mapping, naming
  the section: the command line's values, its defaults included, overrode the file's `problem`, `execution` and `io`
  sections. `config generate` writes those two keys at `PicardConfig`'s defaults.
