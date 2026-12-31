- **The five functions of `base_hjb.py` that solved a 1-D HJB step apart from the other dimensions are deleted** (#2199):
  `compute_hjb_residual`, `compute_hjb_jacobian`, `newton_hjb_step`, `solve_hjb_timestep_newton` and
  `solve_hjb_system_backward`. Call `HJBFDMSolver(problem).solve_hjb_system(M_density, U_terminal, U_coupling_prev)`, which
  solves every dimension.
