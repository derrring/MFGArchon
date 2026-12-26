- **Options that were accepted and had no effect are deleted** (#3192). A caller drops the option: no default solve
  changes.

  | where | deleted | what it did |
  |---|---|---|
  | `HJBSemiLagrangianSolver` | `characteristic_solver` | nothing beyond round-off, since the velocity is constant over a step and every value traced the same foot. The exception is a foot more than ten domain lengths away, with sub-stepping off: `"rk4"` then clamped it at a wall |
  | | `ode_rtol`, `ode_atol`, `optimization_method`, `max_char_iterations` | nothing |
  | `HJBSemiLagrangianSolver.get_solver_info()` | the keys `optimization`, `characteristic_solver`, `max_iterations` | restated those options |
  | `hjb_sl_characteristics.trace_characteristic_backward_1d`, `_nd` | `method`, `ode_rtol`, `ode_atol` | as above |
  | `HJBGFDMSolver` | `congestion_mode`, `derivative_method` | one legal value each |
  | | `rbf_kernel`, `rbf_poly_degree` | nothing |
  | `HJBWENOSolver` | `weno_m_parameter` | one legal value |
  | | `weno_variant="weno-js"` | the same scheme as `"weno5"`: use that |
  | `get_graph_distance`, `compute_all_pairs_distance` of the graph classes and of `SupportsGraphDistance` | `weighted` | nothing. The distance they return is the one with `weighted` left out |
  | `mfgarchon.config` | `SLConfig.rk_order`, `GFDMConfig.congestion_mode`, `GFDMConfig.derivative` and its class `DerivativeConfig` | set the options above |

  - `HJBSemiLagrangianSolver` takes every parameter after `interpolation_method` by keyword only, so an old positional
    call is refused.
  - `LocalRBFOperator` and `create_operator(method="rbf")`, with its other spellings `"rbf-fd"` and `"local_rbf"`, are
    deleted: no solver could use them. Use `TaylorOperator`, `create_operator(method="direct")`.
  - `Mesh2D` and `Mesh3D` refuse a keyword that the chosen shape does not read, with a `TypeError` that names it. Before,
    `Mesh2D(domain_type="circle", raduis=2.0)` was a circle of the default radius. `bounds` is one of these keywords:
    only `"rectangle"` and `"box"` read it. Their attribute `kwargs` is deleted, and so is the key `bounds` of a 2-D
    mesh's `metadata`: read `bounds` on the geometry.
