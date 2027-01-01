- **A `drift_field=` given to a coupling iterator is refused where its FP solver cannot take one** (#3082), when the iterator
  is built. Over `FPFEMSolver`, `MeshlessGalerkinFPSolver` and `FPNetworkSolver`, which form their drift from the value
  function, the density was solved with no drift at all. A drift of zeros, for which that was right, is refused too.
  `FPParticleSolver` read an array as the value function. It takes the drift as a function, which raised an error before.
- **A maze follows its `seed`** (#1742), and leaves the random numbers of the program as they were. `generate_maze` and
  `HybridMazeGenerator` give another maze for a seed than before, and that one at each call. `generate_maze` no longer runs
  forever with `algorithm="wilsons"`. `MazeGeometry.generate` builds a new maze each time it is called; a second call left the
  first maze as it was, or added passages to it.
- A problem built with `state_penalty=` can be pickled (#3031), and so can a `ConvergenceError`, which broke the process pool
  that a worker raised it in (#2855).
- Building an `MFGNotebookReporter` or a `MeshPipeline` no longer creates its output directory. It is created when a file is
  written (#1929).
- **`FPParticleSolver` with a drift given as a function, or a volatility that is not a number, ends at T** (#2412). It made
  one step more, so that the last density and the last particles were those of $T + \Delta t$, and the result had
  `Nt + 2` levels. With `initial_particles=` the first level is the density of those particles; it was 0 (#2821).
- **`BaseHJBSolver.solve()` freezes the density at the uniform one of mass 1** on a mesh, on a network and on an implicit domain
  above 1-D. It was 1 over the length of the first side. On a network the mass is the sum over the nodes.
- **`BaseFPSolver.solve()` refuses a problem with a `source_term_fp`,** which it dropped. `problem.solve()` hands the source on.
- `ImplicitDomain.compute_volume` gives the same estimate at every call, and leaves `np.random` as it was.
