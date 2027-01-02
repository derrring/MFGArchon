- **Seven parameters of the semi-Lagrangian solvers** (#3199). The first four are parts of `step=` now, on both solvers. The last three were of `HJBSemiLagrangianSolver` only.

  | before | now |
  |---|---|
  | `cfl_target=0.5, max_substeps=200` | `step=SemiLagrangianStep(foot=NodeGradientFoot(cfl_target=0.5, max_substeps=200))` |
  | `enable_adaptive_substepping=False` | `step=SemiLagrangianStep(foot=NodeGradientFoot(cfl_target=None))` |
  | `diffusion_theta=1.0`, `0.5`, `0.75` | `step=SemiLagrangianStep(diffusion="backward_euler")`, which is the default, `diffusion="crank_nicolson"`, `diffusion=ImplicitDiffusion.theta(0.75)` |
  | `use_jax=` | nothing |
  | `use_rbf_fallback=`, `rbf_kernel=` | nothing: an interpolation that fails raises its error |

- **`interpolate_value_1d`, `interpolate_value_nd` and the fallbacks of `hjb_sl_interpolation`, `cfl_substeps`, `check_substep_settings`, `DEFAULT_CFL_TARGET` and `DEFAULT_MAX_SUBSTEPS` of `hjb_sl_characteristics`, and `check_diffusion_theta`, `positivity_edge` and `DEFAULT_DIFFUSION_THETA` of `hjb_sl_adi`** (#3199).
