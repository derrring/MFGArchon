- **`with_conditions` refuses another horizon `T` on a problem whose volatility is a field with a time axis** (#3230). It
  kept the rows and read them at the new levels, so a field sampled over [0, 1] was solved as sigma(t/2) on [0, 2] with
  `converged=True`. Build a new `MFGProblem` from a `Model` whose volatility is sampled over the new horizon, or give the
  volatility as a callable of `t`. The same `T`, and a volatility that has no time axis, rebuild as before.
