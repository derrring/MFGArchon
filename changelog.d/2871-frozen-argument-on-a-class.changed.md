- **A `HamiltonianBase` or `LagrangianBase` subclass may not freeze `t`, `x`, `p`, `alpha` or `m` by keyword in a
  `functools.partial` method** (#2871). A solve passes each of them, so the frozen value was overridden without an error.
