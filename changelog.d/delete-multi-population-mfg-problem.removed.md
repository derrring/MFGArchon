- **`MultiPopulationMFGProblem` and `MultiPopulationMFGProtocol` are deleted** (the user's ruling of 2026-11-29,
  #1919), with their module `mfgarchon.extensions.multi_population`, their exports from `mfgarchon.extensions`, and the
  example `examples/advanced/multi_population_capacity.py`. No route read its populations, coupling matrix, labels or
  per-population methods: `problem.solve()`, the grid solvers and the network solvers solved it as one population
  without an error, and distinct per-population volatilities were all solved at population 0's, until #3018 refused it
  on every route. Build an `MFGProblem` for the population to solve. `mfgarchon.core.multi_population.MultiPopulationProblem`,
  a list of `MFGProblem`s that `MultiPopulationIterator` solves together, stays (#2173).
