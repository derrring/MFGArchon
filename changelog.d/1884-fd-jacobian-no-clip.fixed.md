The 1-D HJB Newton step's Jacobian no longer clips the momentum at |p| = 1e6 (#1884).

Where |p| exceeded the limit, that row's Hamiltonian block came out zero: the Jacobian of a different operator, exactly where the gradient is steepest. Nothing reported it.

The unused helpers `_clip_p_values` and `_calculate_p_values` are removed.
