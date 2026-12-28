- **A `HamiltonianBase` or `LagrangianBase` subclass may not have a `functools.partial` method that freezes by keyword an
  argument the library's method requires** (#2871): `t`, `x`, `m`, and `p` or `alpha`. Every call passes it, so the frozen
  value was overridden without an error.
