- **Five shape assertions and one test in `tests/unit/test_operators/`, the sweep's second round of the area** (Issue
  #3088). Each checked only a shape. The oracle its test keeps refuses, by itself, every wrong shape tried; for the
  potential's `weights`, which that oracle does not read, other tests in the area refuse it through the library's
  own readers.
  `test_zero_spacing_returns_zero` asserted the zero `gradient_nd` hard-codes below a spacing of 1e-14, which #2573
  already records. Git history is the archive.
