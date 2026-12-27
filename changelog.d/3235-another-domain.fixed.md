- **`with_domain` refuses a domain with other points on a problem that holds values at its points** (#3235): a volatility
  with one value or one tensor per point, and `nonlocal_operator`, a matrix between the points. It kept both and read them
  at the new points wherever there were as many, so a field sampled over [0, 1] was solved as sigma(x/2) on [0, 2] with
  `converged=True`. Build a new `MFGProblem` on the new domain with the input built on its points, or give the volatility
  as a callable of `x`. A domain with the same points, such as one with other boundary conditions, rebuilds as before.
