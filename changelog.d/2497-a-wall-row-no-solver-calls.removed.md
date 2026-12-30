- **FP-FDM's helpers that no solver called** (#2497): `fp_fdm_bc.add_boundary_no_flux_entries`, a wall that lost mass
  under a drift, and the parameters `scheme` and `mass_conservative` of `compute_advection_from_drift_nd`, which every
  caller set alike. Nothing replaces them: the solver's own walls keep the mass.
