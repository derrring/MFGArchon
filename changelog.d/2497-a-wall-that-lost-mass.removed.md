- **FP-FDM's helpers that lost mass at a wall** (#2497): `fp_fdm_bc.add_boundary_no_flux_entries`, whose wall row leaked
  under a drift, and the parameters `scheme` and `mass_conservative` of `compute_advection_from_drift_nd`, whose defaults
  leaked at a wall. No solver read them so, and nothing replaces them: the solver's own walls keep the mass.
