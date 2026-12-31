- **`solver_type`, `max_newton_iterations`, `relaxation` and `jacobian` of `HJBFDMSolver` move to its inner solver, and `on_inner_failure="fallback"` is gone** (#1749). The attributes `solver_type`, `max_newton_iterations`, `relaxation` and `nonlinear_solver` go with them; `inner_solver` is what solves a step. What follows `numerical_hamiltonian` is keyword-only, so that an old positional call is refused rather than read one place off.

  | before | now |
  |---|---|
  | `solver_type="fixed_point"` | `inner_solver="fixed_point"` |
  | `max_newton_iterations=50` | `inner_solver=InnerNewton(max_iterations=50)` |
  | `solver_type="fixed_point", max_newton_iterations=50, relaxation=0.5` | `inner_solver=InnerFixedPoint(max_iterations=50, relaxation=0.5)` |
  | `jacobian=f` | `inner_solver=InnerNewton(jacobian=f)` |
  | `on_inner_failure="fallback"` | a function that tries one and then the other, with `on_inner_failure="record"`: `docs/user/numerical_methods.md`, *Your own solver of a step*. An error that Newton's method raises is the function's to catch |

- **`NonlinearSolver` and `FixedPointSolver` are deleted** (#1749). `InnerFixedPoint` solves an HJB step; for another equation write the loop `x = x + relaxation * (G(x) - x)`.
