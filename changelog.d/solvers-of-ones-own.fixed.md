- **A solver of your own whose `inner_solve_failures()` returns a list** is read: a coupled solve over a failed step does not
  report convergence. Only a tuple was.
- `MultiPopulationIterator` takes a density solver of your own that does not name `show_progress`, where it raised a
  `TypeError`.
