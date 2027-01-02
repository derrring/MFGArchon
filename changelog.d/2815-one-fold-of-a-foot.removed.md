- **`apply_boundary_conditions_1d`, `apply_boundary_conditions_nd`, `reflect_into_domain`, `trace_characteristic_backward_1d` and
  `trace_characteristic_backward_nd` of `hjb_sl_characteristics` are deleted** (#2815).
  `fold_into_domain(x - dt * velocity, xmin, xmax, "reflect")` in the same module gives a folded foot.
