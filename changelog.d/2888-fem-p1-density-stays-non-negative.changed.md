- **The default pair on a mesh keeps the density at or above zero, and solves problems at a small volatility that it
  used to lose** (#2888). **Breaking:** `problem.solve()` on a `Mesh1D`, `Mesh2D` or `Mesh3D` returns other values where
  the density used to go negative, and takes fewer sweeps, each of which costs more. **Recompute a stored result whose
  `M.min()` is below 0.**
  - **The density's step.** An order-1 step on a line, triangles or tetrahedra that comes out negative is replaced by
    a flux-corrected one: the step with an artificial diffusion, plus the part of the removed flux that leaves no node
    below 0. It keeps the mass balance. On smooth densities its error falls at second order, as before; the source
    proves no rate. The method is in Barrenechea, John and Knobloch, *Finite element methods respecting the discrete
    maximum principle for convection-diffusion equations* (arXiv:2204.07480), § 8.4. A step that is not negative is the
    one it was.
  - **The value function's step.** `HJBFEMSolver` solves it by Newton's method by default, for both orders. It used to
    take the Hamiltonian at the previous sweep's gradient, and with a coupling that diverged at a small volatility.
    Where both converge, a whole solve takes 1.5 to 2.4 times as long, on the problems measured.
  - **Read `converged`.** At a volatility of 0.1 or less, or with a strong coupling, a solve can still need more than
    the default 100 sweeps, or not converge.
  - **A problem this can lose:** an exit that costs more than the terminal cost has a steep layer, where Newton's
    method can fail. The way back is `HJBFEMSolver(problem, use_newton=False)`, a new argument, in
    `problem.solve(hjb_solver=..., fp_solver=FPFEMSolver(problem))`.
  - **`HJBFEMSolver(problem).solve()` runs now, for order 1.** It was refused, since the old step needs a previous
    sweep.
  - Order 2, quadrilaterals, hexahedra and the meshless Galerkin pair keep their density step, and report a negative
    value as before.
