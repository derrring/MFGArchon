- **A config field is read when the caller set it, not when its value differs from a default** (Issue #2266). The
  translator passed a field on only when its value differed from the Pydantic default, which is sound only where that
  default equals the reader's own. Where the two disagreed, a user who wrote the config's documented default got the
  reader's different value: `NewtonConfig.max_iterations = 10` ran 30 iterations, and
  `SLConfig.interpolation_method = "cubic"` ran linear under `SL_LINEAR`. The rule is `field in model_fields_set`: a
  field the caller set is passed on whatever its value, and an untouched config passes nothing. The solver sections it
  was written for are removed in this release (#3193); it holds for `backend.type`, the one field the translator still
  hands on, and `picard`'s settings are read by it (#2922).

  **Ordering.** This lands after #2250 and could not have landed before it. Passing on
  a set field means `config.backend.type = "numpy"` — the documented default — starts
  arriving at `FixedPointIterator`, where before #2250 it raised
  `AttributeError: 'str' object has no attribute 'zeros'`. Fixing this rule first would have turned a
  crash on non-default backends into a crash on the default one.

  Refusing a field no route reads (`backend.device`, `backend.precision`, the fields of `logging`) asks about effect
  and still compares values: writing a field's own default asks for nothing the library is not already doing.

- **`model_fields_set` means what it says** (Issue #2266). A `model_validator(mode="after")` that *assigns* is
  recorded by Pydantic exactly as a caller's value would be, so a fresh config of a solver section reported fields
  nobody had set, and the translator refused configurations nobody had configured. Those sections are removed (#3193);
  a census builds every config model in the package fresh and requires that none reports a field. What a record
  written with `exclude_unset` holds is #3118's entry.

- **The coupling loop resolves a backend name and refuses one it cannot write into** (Issue #2250,
  revised after review). A backend *object* is passed through and a *name* is resolved via
  `create_backend` — a `NumPyBackend` object solved end to end before this change, so refusing it
  would have been a capability regression, and the repository's own
  `examples/basic/solvers/acceleration_comparison.py`, since deleted (#3181), assigned one. Whether the allocated array can
  be **written** is checked at the allocation, in `allocate_state_arrays`, not in the constructor:
  `self.backend` is a public attribute that callers assign *after* construction, so a constructor
  guard cannot see that path and — with the allocation branch present — would silently ignore it.
  jax and torch are refused there with a message naming #1922 instead of failing deep in the solve.
