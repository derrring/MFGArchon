- **A `drift_field=` given to a coupling iterator is refused where its FP solver cannot take one** (#3082). The density was
  solved with no drift at all. `FPSLSolver`, `FPFEMSolver`, `MeshlessGalerkinFPSolver` and `FPNetworkSolver` form their drift
  from the value function. `FPParticleSolver` read an array as the value function; it takes the drift as a function.
- **`generate_maze` follows its `seed`** (#1742), and no longer runs forever with `algorithm="wilsons"`. `MazeGeometry.generate`
  builds a new maze each time it is called; a second call left the first maze as it was, or added passages to it.
- A problem built with `state_penalty=` can be pickled (#3031), and so can a `ConvergenceError`, which broke the process pool
  that a worker raised it in (#2855).
- Building an `MFGNotebookReporter` or a `MeshPipeline` no longer creates its output directory. It is created when a file is
  written (#1929).
