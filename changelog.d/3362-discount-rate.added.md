- **`Model(discount_rate=)`** (Issue #3362). The HJB equation takes a term `rho u`, with `rho` a number or a function of `t`
  and `x`. Every HJB solver reads it but `HJBSemiLagrangianSolver`, which refuses a problem that has one, since it would solve
  the game without it.
