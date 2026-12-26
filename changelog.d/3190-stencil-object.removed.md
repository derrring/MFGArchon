- **`HJBGFDMSolver(stencil=)` replaces seven parameters** (#3190). It takes `None`, `JointSOCP(...)` or
  `PositiveQPFan(...)`, both from `mfgarchon.alg.numerical.gfdm_components`. No weight and no solution changes.

  | old | new |
  |---|---|
  | `monotonicity_scheme="none"`, or nothing | nothing, or `stencil=None` |
  | `monotonicity_scheme="joint_socp"` | `stencil=JointSOCP()` |
  | `monotonicity_application="precompute"` | nothing: it had no effect |
  | `socp_max_stencil_enlargements=n` | `JointSOCP(max_stencil_enlargements=n)` |
  | `socp_enlargement_step=k` | `JointSOCP(enlargement_step=k)` |
  | `check_dmp=True` | `JointSOCP(check_dmp=True)`: it had no effect with another choice |
  | `monotonicity_scheme="positive_qp_fan"`, not in a release | `stencil=PositiveQPFan()` |
  | `positive_qp_fan=GuardedFanParameters(...)`, not in a release | `stencil=PositiveQPFan(...)` |
  | `socp_allow_relaxed_rows=True`, not in a release | `JointSOCP(allow_relaxed_rows=True)` |
  | `solver.monotonicity_scheme`, `solver.check_dmp` | `solver.stencil`, `solver.stencil.check_dmp`. Choose them when you build the solver, since the weights of the choice are built there |
  | `solver.qp_optimization_level`, `solver.monotonicity_application` | nothing: the first restated the choice, the second had no effect |

  - The default no longer warns. Its stencils are not monotone, and the docstring of `stencil` says so.
  - `solver.hjb_method_name` is `"GFDM-JointSOCP"` where it was `"GFDM-JointSOCP-precompute"`.
  - `GFDMConfig.monotonicity_scheme` is removed. `HJBGFDMSolver.from_config` read it, and takes `stencil=` beside the
    config instead.
