- **`newton_tolerance` is relative on the weak-form HJB solvers too** (`HJBFEMSolver`, and `MeshlessGalerkinHJBSolver`,
  with `use_newton=True`), as on FDM and GFDM (#3065). The Newton solve of a step stops when its last correction over
  $\Delta t$ is within the bound `base_hjb.hjb_step_threshold` forms. Before, it stopped on an absolute $10^{-6}$, so the
  answer depended on the units of $u$: HJB-FEM order 1 with $u$ of size about $10^{-6}$ and a control cost of 0.1 was
  off by 4 times the range of $u$, with no error raised. **An explicit value is reinterpreted without an error, and a
  value that is not a finite number greater than 0 is refused.** The default is $10^{-6}$ as before.
- **The weak-form Newton solve takes up to 100 corrections a step by default,** where `max_newton_iterations` was 30: with
  streamline diffusion it converges linearly, and the relative bound is the tighter one where $u$ is of order 1. On two
  sets of random problems the corrections per step rose there from 6.1 and 6.5 to 8.7 and 11.6 on average; without
  streamline diffusion they rose by 0.3 to 1.1 on average. A step that fails costs up to 100 corrections before it says
  so. The Picard branch, the default on both solvers, has no inner stop and does not change.
