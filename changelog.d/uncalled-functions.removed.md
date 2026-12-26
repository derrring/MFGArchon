- **Three functions that nothing calls are removed** (#1919, #3067). None needs a replacement.
  - `mfgarchon.utils.pde_coefficients.resolve_volatility`, which read `sigma` or a default from a dict.
  - `mfgarchon.utils.acceleration.compute_convergence_error`. It raised JAX's `ConcretizationTypeError` on every call,
    because it was compiled by `jit` and converted its result to a `float`.
  - `MFGProblem.get_hjb_hamiltonian_jacobian_contrib`, which returned `None` for every problem. A Hamiltonian's finite
    difference Jacobian is still `HamiltonianBase.jacobian_fd`.
