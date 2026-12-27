- **A coupled solve that reports `converged=True` returns the pair its tolerance judged** (#3210). It returned the
  damped update of that pair, whose own change no sweep had measured, and which could be over the tolerance: 9 times it
  in the issue's example at a tolerance of 1e-2. It holds for `problem.solve()` and for every coupling iterator.
  Answers of converged solves move by one update, which is of the tolerance's size. The pair returned now is one update
  earlier, so at the same tolerance it is in general farther from the fully converged pair on the same grid, and in the
  default 1-D solves compared still within the tolerance; a smaller `tolerance` brings it closer. This is not the
  distance to the solution of the PDE, which the grid decides. A start whose first sweep meets the
  criterion is returned as it was given, with `mass_conservation_error` None.
