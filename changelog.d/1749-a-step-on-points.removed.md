- **`HJBHowardSolver`, `inner_solver="howard"` and `max_newton_iterations` of `HJBGFDMSolver` are deleted** (#1749, #3059). One step equation serves HJB-FDM and HJB-GFDM, and what solves it is its inner solver. `HJBHowardSolver` read its running cost and its control from the caller and not from the problem.

  | before | now |
  |---|---|
  | `HJBGFDMSolver(..., max_newton_iterations=50)` | `HJBGFDMSolver(..., inner_solver=InnerNewton(max_iterations=50))` |
  | `HJBGFDMSolver(..., stencil=PositiveQPFan(), inner_solver="howard")` | `HJBGFDMSolver(..., stencil=PositiveLaplacianWithAdvectionFans(), inner_solver="policy_iteration")`, or without `inner_solver` |
  | `HJBGFDMSolver(..., inner_solver="howard")` with another stencil, in 1-D | `HJBGFDMSolver(...)`: Newton's method solves the same centred equation |
  | the same above 1-D, whose advection was one-sided | `stencil=PositiveLaplacianWithAdvectionFans()` in 2-D, which is one-sided too and monotone. Newton's method on the other stencils is centred, and another scheme |
  | `HJBHowardSolver(problem, provider, discretisation="guarded_fan", use_provider_bc_rows=True, control_cost=c, max_iter=50)` | `HJBGFDMSolver(problem, points, stencil=PositiveLaplacianWithAdvectionFans(), inner_solver=InnerPolicyIteration(max_iterations=50))`, with `c` in the problem's Hamiltonian |
  | `HJBHowardSolver(problem, provider, alpha_star=a, running_cost=r)`, where `a` minimises the problem's cost | `HJBGFDMSolver(problem, points, ...)`, which takes the control and its cost from the problem's Hamiltonian |
  | the same for an `a(t, x, m)` that minimises nothing, which gives the value under that control | `HJBGFDMSolver` on the fit or `JointSOCP(...)`, for a Hamiltonian linear in $p$: $H(t, x, p, m) = -a \cdot p - \lvert a\rvert^2 / 2 - r$, a subclass of `HamiltonianBase` with `dp` $= -a$. Its advection is centred, and was one-sided by default. Its walls are the condition's, and were by default the value of the nearest inner point |

- **`HJBGFDMSolver.approximate_derivatives(u, i)` and `compute_all_derivatives(u)` are deleted.** On a stencil that has a gradient, `solver.rows.gradient[k] @ u` is the derivative along axis k at every point, and `solver.rows.laplacian @ u` the Laplacian. `PositiveLaplacianWithAdvectionFans()` has none, and no Laplacian at a wall. On every cloud `TaylorLeastSquares(...).operator(points, geometry).approximate_derivatives_at_point(u, i)` gives every derivative of the fit.
