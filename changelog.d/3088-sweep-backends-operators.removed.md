- **Tests and assertions in `tests/unit/test_backends/` and `tests/unit/test_operators/` that fall in the suite
  sweep's two layers** (Issue #3088, the first of its PRs by area). Deleted: assertions that cannot fail or whose
  expected value has no source outside the library (a shape, a type check that is all its assertion asserts, a
  constant the library declares, a `repr`), and assertions on which internal route was taken. A refusal test keeps
  its raise and loses its match on the message's wording; where removing the refusal lets its input return a wrong
  result without an error, the test now names the exception class and a token for the refused input, or the class
  alone where the message names no input (`AGENTS.md` § *Admission*). Git history is the archive.
