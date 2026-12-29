- **HJB-FDM's Newton also stops where a step's residual is rounding and within `newton_tolerance` of `u`'s own oscillation** (#3259).
  A constant terminal cost beside an exit of another value now converges, unless `u` comes to rest on a constant. An answer can move
  within what `newton_tolerance` allows.
