- **`DualHamiltonian(alpha_bounds=, n_search=)` and `LagrangianBase.legendre_transform(alpha_bounds=, n_search=)`**
  (Issue #3092). `DualHamiltonian(lagrangian)` and `L.legendre_transform()` take no box and no grid size. The box is
  the Lagrangian's `control_bounds()`, and the search is its own `conjugate_argmax`.
