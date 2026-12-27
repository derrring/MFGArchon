- **`docs/user/CONVENTIONS.md` states the rules and their limits, in half its former length** (Issue #3195). What a check
  samples, what one run measured and how a rule came about are in the issues it cites. Every section keeps its number and
  its title. New on the page: a solver called on its own reads none of the problem's sources; a `SeparableHamiltonian`
  subclass that redefines `__call__` must redefine `dp` and `optimal_control`; a method named `m_initial` or
  `coupling_cost` on a problem's subclass is read by no solve; the negative values that a step may set to 0. Corrected
  against the library: the solvers and velocities each FP solver takes, the shapes a callable is handed, and which
  conditions refuse a non-finite value.
