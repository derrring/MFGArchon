- **A solver of your own whose `inner_solve_failures()` returns a list** is read: a coupled solve over a failed step does not
  report convergence. Only a tuple was. An answer that is no collection of `InnerSolveFailure` is refused at the first sweep.
- `GraphMFGSolver` refuses by name a solver of your own that does not name `source_term`, where it raised a `TypeError`.
- `MultiPopulationIterator` takes a density solver of your own that does not name `show_progress`, where it raised a
  `TypeError`.
