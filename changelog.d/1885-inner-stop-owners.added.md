- **`SpatialMeasure.mean(field, rows=None)` and `SpatialMeasure.l2_deviation(field, rows=None)`**, beside `l2_norm`:
  the measure's mean, and the L2 distance from it, optionally over a boolean mask of rows, in the measure restricted to
  them; and `SpatialMeasure.point_average(n)`, the measure `spatial_measure()` falls back to (#1885).
- **`base_hjb.hjb_step_threshold`**, the one place the inner HJB stop's bound is formed, and
  **`base_hjb.checked_inner_tolerance`**, the one refusal of `newton_tolerance` (#1885).
- **`convergence_metrics.space_time_l2(history, dt, *, l2)`**, the space-time L2 that `l2_change` and
  `NewtonMFGSolver`'s outer phase read (#1885).
