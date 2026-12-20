- **Tests and assertions in `tests/unit/test_core/` that fall in the suite sweep's two layers** (Issue #3088).
  Deleted: assertions that cannot fail (a default the library supplies read back, an absence with no presence beside
  it, an input that cannot express the property), whose expected value has no source outside the library (a label or
  a fallback the library hard-codes), that rot silently when the interface moves (`hasattr`, a signature, the
  `TypeError` a wrong argument raises), or that check only that code runs, returns finite values or has a shape;
  assertions on a message's wording, on which internal function was called, or made through a patched private
  function; a source scan with an exemption list; one-off before/after comparisons; the second of two tests that pin
  one property on the same input; tests left with no assertion; and the helpers only those tests used. A
  refusal test keeps its raise, through the exception class the refusal raises, and matches a token naming the
  refused input in place of the message's wording (`AGENTS.md` § *Admission*). Git history is the archive.
- **`NOT_HELD` and `CHECKED_SCALARS` on Hamiltonian and Lagrangian classes** (Issue #3088). Beside `HELD_SOURCES`,
  they listed a class's constructor parameters that construction does not read, and the scalars its constructor
  refuses. No library code read either; the test that held every class to them is deleted with the sweep. A subclass
  that sets either needs no replacement. `HELD_SOURCES` stays, and `QuadraticMFGHamiltonian` still refuses a
  `coupling_coefficient` that is NaN or infinite.
