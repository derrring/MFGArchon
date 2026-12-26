- **Three functions that nothing calls are removed** (#1919, #3067).
  - `mfgarchon.utils.pde_coefficients.resolve_volatility`, which read `sigma` or a default from a dict.
  - `mfgarchon.utils.acceleration.compute_convergence_error`, the change of U plus that of M, each in the Euclidean norm
    of its array and relative to the old iterate. Use `sweep_change`: it returns the two apart, in the L2 norm of time
    and the problem's grid, relative to the new iterate. With JAX installed, every call raised
    `ConcretizationTypeError`.
  - `MFGProblem.get_hjb_hamiltonian_jacobian_contrib`, which returned `None` for every problem. A Hamiltonian's finite
    difference Jacobian is still `HamiltonianBase.jacobian_fd`.
