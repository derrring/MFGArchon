- **HJB-FDM solves 1-D by the step that solves 2-D and 3-D** (#2199). Values move by rounding, or by what the tolerance on
  the residual leaves open. In 1-D the fixed point runs where it is asked for, where Newton's
  method ran. A density or a terminal value of another size than the grid is refused.
