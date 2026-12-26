- **`SolverFactory` is deleted** (user ruling, #3025), with its module `mfgarchon.factory.solver_factory` and its
  exports from `mfgarchon` and `mfgarchon.factory`. `problem.solve()` replaces it: pass a configuration as
  `problem.solve(config=...)`, or a hand-built pair as `problem.solve(hjb_solver=..., fp_solver=...)`. Its two callers,
  the CLI's `solve` and tutorial 04, raised `ValueError` in it, since neither passed an HJB and an FP solver; both now
  call `problem.solve()`.
- **The CLI's `--solver-type`, `--preset`, `--progress`/`--no-progress`, `--timing`/`--no-timing`, `--warm-start`,
  `--return-structured` and `--profile`, and `solve`'s positional problem file and `--problem-class`, are deleted**
  (#3025). `--profile`, the problem file and `--problem-class` were read by nothing; `solve` solves the CLI's sample
  problem. The other options were read only on `SolverFactory`'s path.
- **The CLI's configuration file is deleted** (user ruling, #3025): the options `--config` and `--save-config`, the
  commands `config generate` and `config validate`, and `load_config_file`, `save_config_file` and `merge_configs` in
  `mfgarchon.utils.cli`. The CLI reads only its command line: `--T`, `--Nt`, `--xmin`, `--xmax` and `--Nx` for the
  sample problem, `--max-iterations`, `--tolerance` and `--verbose`/`--quiet` for its solve, and `--output` for its
  result. A solver configuration kept in a file is read by the caller, with `tomllib` for TOML, and handed to
  `MFGSolverConfig.model_validate`, whose result goes to `problem.solve(config=...)`;
  `model_dump_json(exclude_unset=True)` writes a record (`docs/user/configuration_system.md`).
