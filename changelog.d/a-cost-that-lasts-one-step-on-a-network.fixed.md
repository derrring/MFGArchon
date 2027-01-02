- **`NetworkHJBSolver` no longer passes over a cost that lasts one time step.** Its integrator chose steps longer than the
  grid's where the value function was flat, and a potential or a density that is nonzero for one step was lost without a word.
