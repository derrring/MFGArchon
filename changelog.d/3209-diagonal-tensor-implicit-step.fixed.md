- **FP-FDM steps a constant diagonal volatility tensor implicitly, as it steps a scalar** (#3209). On `FDM_UPWIND` and
  `FDM_CENTERED` it took a forward Euler step with no check on the time step. Past that step's limit the density
  oscillated from node to node, and `problem.solve()` could return it with `converged=True`.
  - A density computed with a diagonal tensor changes, by an amount that goes down as the grid is refined: in one
    coupled run by 3.2e-02 on 21 x 21 nodes and 1.0e-02 on 41 x 41. Recompute one whose time step was above
    `1 / (2 sum_i A_ii / h_i^2 + sum_i |b_i| / h_i)`, with `A = 1/2 Sigma Sigma^T` and `b` the drift.
  - `FDM_CENTERED` now applies its own advection with a diagonal tensor. It used the upwind one.
  - A Dirichlet exit, a prescribed-flux wall, a capped exit and a velocity handed as `drift_field` are taken with a
    diagonal tensor. Each was refused.
  - Any other tensor, and a tensor beside a callable drift, is still stepped by forward Euler. A time step past that
    limit is now a `ValueError` that names the limit and an `Nt` that meets it. In 3-D the 2 is 9/4 for a tensor with
    off-diagonal entries. For a tensor that varies in space the limit is each node's own, and a step just inside it
    can still be unstable beside a wall on a coarse grid: halve `dt` and compare.
