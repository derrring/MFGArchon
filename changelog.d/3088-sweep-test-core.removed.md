- **Tests and assertions in `tests/unit/test_core/` that fall in the suite sweep's two layers** (Issue #3088).
  Deleted: assertions that cannot fail (a default the library supplies read back, an absence with no presence beside
  it, an input that cannot express the property), whose expected value has no source outside the library (a label or
  a fallback the library hard-codes), that check only that code runs, returns finite values or has a shape, or that
  read which internal function was called; tests left with no assertion; and the helpers only those tests used. A
  refusal test keeps its raise, through the exception class the refusal raises, and matches a token naming the
  refused input in place of the message's wording (`AGENTS.md` § *Admission*). Git history is the archive.
