- **`with_domain` refuses a domain with other points on a problem that holds values at its points** (#3235): a volatility
  with one value or one tensor per point, `nonlocal_operator`, and a source that `create_lions_source` or
  `create_nonlocal_source` returned. It kept each and read it at the new points wherever there were as many, so a field
  sampled over [0, 1] was solved as sigma(x/2) on [0, 2] with `converged=True`. Build a new `MFGProblem` on the new
  domain, with each given for its points, or give the volatility as a callable of `x`. A domain with the same points,
  such as one with other boundary conditions, rebuilds as before.
