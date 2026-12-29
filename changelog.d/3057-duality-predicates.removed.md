- **`NumericalScheme.is_discrete_dual()` and `.requires_renormalization()`, and `DualityValidationResult.requires_renormalization()`**
  (#3057). Nothing in the library read them. The first held for pairs whose halves are not each other's transpose (#1866,
  #3083), and the library renormalizes no density. `check_solver_duality(hjb, fp).status` says how the library classes a
  pair.
