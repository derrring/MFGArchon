- An array over time that a solver reads, `potential_field=`, `drift_field=`, `M_density=`, `cross_density=` or
  `U_coupling_prev=`, has the problem's `Nt + 1` levels, or is refused. Several solvers marched another number of levels
  at the problem's step, so over another horizon, or read the first rows (#3273).
- `InterpolationApplicator.enforce_values` writes the value with which a Robin face's own `alpha`, `beta` and `value`
  hold, where it wrote one value for every Robin condition. It needs `spacing=` there (#2374).
- `zero_drift()` is taken above 1-D, by `FPFDMSolver` and by `FPParticleSolver` (#3320).
- A volatility given as a number and as a field of that number has one diffusion to the last bit (#2428).
