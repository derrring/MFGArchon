- **Five shape assertions and two tests in `tests/unit/test_operators/`, the sweep's second round of the area** (Issue
  #3088). Each checked only a shape. The oracle its test keeps refuses, by itself, every wrong shape tried; for the
  potential's `weights`, which that oracle does not read, other tests in the area refuse it through the library's
  own readers.
  `test_zero_spacing_returns_zero` asserted the zero `gradient_nd` hard-codes at or below a spacing of 1e-14, which #2573
  already records. `test_none_is_byte_identical_unit` compared a call with the same call, since `coefficient_field`
  defaults to `None`. Git history is the archive.
