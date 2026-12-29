- **`newton_tolerance` is the inner HJB stop's relative tolerance** (#1885). On 1-D and n-D FDM (Newton, the fixed
  point and its fallback) and on GFDM, a step from `U^{n+1}` to `U^n` stops at the first iterate `u` with
  `||F_n(u)|| <= tau_n = rtol (osc U^{n+1} + dt osc_P F_n(U^{n+1})) / T + rho_n`, `rtol` being `newton_tolerance`.
  The norm is the problem's measure's L2, `osc` is the L2 distance from the measure's mean, `P` the rows that hold the
  PDE, and `rho_n = 100 eps (||U^{n+1}|| + dt ||F_n(U^{n+1})||) / dt` keeps the bound above rounding. So the stop
  adds about `rtol` to `u`'s error relative to its oscillation, at any scale of `u`, and under a constant added to `u`
  until `u`'s size exceeds `rtol dt / (100 eps T)` times its oscillation; past that, `rho_n` sets the bound, which is
  double precision's limit. The default, 1e-6, is unchanged; an explicit value is reinterpreted without an error.
  This replaces the absolute bound on `||F||_2 * sqrt(dx)` that the § 9 entry on the Newton tolerance and #1878's
  entry on `hjb_residual_norm` describe, and on n-D FDM and GFDM an unscaled `||F||_2`. `docs/user/CONVENTIONS.md`
  § *The measure*, *What a tolerance bounds*, states the stop. The weak-form Newton path takes the same bound (#3065).
  Beside a Dirichlet wall, FDM and GFDM read the wall's value too (#3259's entry).
- **A `newton_tolerance` that is not a finite number greater than 0 is refused** with a `ValueError`, on each of
  those paths, by `base_hjb.checked_inner_tolerance` (#1885). GFDM stored it unchecked, and FDM's check let NaN
  through.
- **The line searches' merits and the 1-D Newton step cap read the measure's L2,** so each merit decreases the
  quantity the stop reads, a Dirichlet wall's rows apart (#1885). The steps, the Armijo constant and the cap's value
  are unchanged.
- **`base_hjb.hjb_residual_norm(residual, measure)`** takes the problem's `SpatialMeasure` in place of `dx` (#1885).
- **`NewtonSolver` and `FixedPointSolver` take a required `norm=`** at construction, the norm their stop, line search
  and record read, and each `solve` takes its bound as `tolerance=`. One built with `tolerance=None` refuses a solve
  that hands it none (#1885). `NewtonMFGSolver`'s outer phase hands its Newton solver the space-time L2 of the U and M
  residuals in the problem's measure.
- **`HJBFDMSolver` refuses a `solver_type` other than `"fixed_point"` or `"newton"`** at construction, with a
  `ValueError` that names it (#1885). 1-D ignored the value, and n-D ran any value other than `"fixed_point"` as
  Newton.
