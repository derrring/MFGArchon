- **HJB-FDM solves 1-D by the step that solves 2-D and 3-D** (#2199). Values move by rounding, or by what the tolerance on
  the residual leaves open. In 1-D, `solver_type="fixed_point"` and `on_inner_failure="fallback"` do what they say now, where
  Newton's method ran and the failed step was recorded. A density or a terminal value of another size than the grid is refused.
