- **The default pair on a mesh keeps the density at or above zero and lets no mass in through an exit, and solves problems
  at a small volatility that it used to lose** (#2888). **Breaking:** `problem.solve()` on a `Mesh1D`, `Mesh2D` or
  `Mesh3D` returns other values where the density used to go negative or an exit used to let mass in, and takes fewer
  sweeps, each of which costs more. **Recompute a stored result whose `M.min()` is below 0, and one with an exit whose
  mass rises**: such a solve could report `converged=True` with a mass many times that of `m_initial`.
  - **The density's step.** An order-1 step on a line, triangles or tetrahedra that comes out negative, or lets mass in
    through an exit (a Dirichlet wall of value 0), is replaced by a flux-corrected one: the step with an artificial
    diffusion, plus the part of the removed flux for which each node gives at most what it holds. It keeps the mass
    balance. On smooth densities its error falls at second order, as before; the source proves no rate. The method is in
    Barrenechea, John and Knobloch, *Finite element methods respecting the discrete maximum principle for
    convection-diffusion equations* (arXiv:2204.07480), § 8.4. Every other step is the one it was. What the data take
    below 0, by a sink, a negative load or a negative boundary value, stays and is reported.
  - **The value function's step.** `HJBFEMSolver` solves it by Newton's method by default, for both orders. It used to
    take the Hamiltonian at the previous sweep's gradient, and with a coupling that diverged at a small volatility.
    Where both converge, the whole solve usually takes longer.
  - **Newton's first correction takes the Hamiltonian at `p = 0`**, on the meshless pair with `use_newton=True` too. Begun
    from the next level's gradient, it could converge at an exit to a second solution of the step, which is wrong.
  - **Read `converged`.** At a volatility of 0.1 or less, or with a strong coupling, a solve can still need more than
    the default 100 sweeps, or not converge.
  - **An exit that costs more than the terminal cost** has a steep layer, where the value function's step can fail. The
    solve then takes long and is not converged, or raises. It could converge before, to a density that had gained mass.
  - **`HJBFEMSolver(problem, use_newton=False)`**, a new argument, keeps the old step of the value function, which costs less.
  - **`HJBFEMSolver(problem).solve()` runs now, for order 1.** It was refused, since the old step needs a previous
    sweep.
  - Order 2, quadrilaterals, hexahedra and the meshless Galerkin pair keep their density step, and report a negative
    value as before. FP-FEM also reports what it lets in at an exit, in a warning and as `entered` in
    `result.metadata["fp_negative_density"]`.
