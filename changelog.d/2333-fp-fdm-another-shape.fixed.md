- **`FPFDMSolver` refuses arrays of another shape** (#2333): a `potential_field` or `drift_field` with another number of time
  levels, nodes or components, and what a drift function returns. Fewer levels were solved as a shorter horizon, and in 2-D
  a field without its components was taken as the speed along every axis, or along the first one only.
- **`advection_scheme="divergence_centered"` is refused where `FPFDMSolver`'s step is upwind** (#3309): a drift given as a
  function, and a volatility tensor that is not a constant diagonal one. The upwind scheme ran in its place, and said nothing.
