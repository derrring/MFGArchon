- **`fp_fdm_advection.compute_advection_term_nd` is removed** (#3209). Use
  `compute_advection_from_drift_nd(M, drift_from_value_function(U, coupling_coefficient, geometry), geometry, bc)`.
