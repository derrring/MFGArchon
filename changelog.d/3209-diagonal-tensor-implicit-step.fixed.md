- **FP-FDM steps a constant diagonal volatility tensor implicitly, as it steps a scalar** (#3209). On `FDM_UPWIND` and
  `FDM_CENTERED` it took a forward Euler step with no check on the time step. Past that step's limit the density
  oscillated from node to node, and `problem.solve()` could return it with `converged=True`.
  - A density computed with a diagonal tensor changes, by an amount that goes down as the grid is refined: in one
    coupled run by 3.2e-02 on 21 x 21 nodes and 1.0e-02 on 41 x 41. Recompute one whose time step was above
    `1 / (2 sum_i (A_ii / h_i^2 + max |b_i| / h_i))`, with `A = 1/2 Sigma Sigma^T` and `b` the drift.
  - `FDM_CENTERED` now applies its own advection with a diagonal tensor. It used the upwind one.
  - A Dirichlet exit, a prescribed-flux wall, a capped exit and a velocity handed as `drift_field` are taken with a
    diagonal tensor. Each was refused.
  - Any other tensor, and a tensor beside a callable drift, is still stepped by forward Euler. A time step past
    `1 / (2 sum_i A_ii / h_i^2 + outflow)` at a node is now a `ValueError` that names the limit and an `Nt` that meets
    it, the outflow being the drift's upwind one over the node's control volume, half a spacing wide at a wall. For a
    diagonal tensor, varying or not, a step inside it is stable. In 3-D the 2 is 9/4 for a tensor with off-diagonal
    entries. Where such a tensor, or the drift beside it, changes from node to node, a step inside the limit can still
    be unstable: halve `dt` and compare.
