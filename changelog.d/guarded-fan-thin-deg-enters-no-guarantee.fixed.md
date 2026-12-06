- **`GuardedFanParameters.thin_deg` no longer claims to enter the scheme's constant.** Its docstring said the
  smallest gap's sine, with the widest gap's, bounds a control's sector coordinates, and that the smaller of the two
  enters the scheme's constant. `thin_deg` selects rays: neither the monotonicity argument nor the fan constant uses
  it. In a sector of aperture `theta` with rays `z0, z1`, a control `alpha = l0 z0 + l1 z1` with `l0, l1 >= 0` has
  `l0|z0| + l1|z1| <= |alpha|/cos(theta/2)`, with equality at `l0|z0| = l1|z1|`, and the docstring now states this
  bound. `HJBGFDMSolver`'s `positive_qp_fan` parameter said its values are validated against the range the scheme's
  monotonicity argument supports; it now says the range the scheme supports. Behaviour is unchanged.
