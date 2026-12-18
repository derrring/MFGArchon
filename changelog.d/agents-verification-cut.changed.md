- **AGENTS.md: the verification that proved absences is cut; a duplicate is removed, not held** (user ruling,
  2026-12-18), in § *Admission*, § *Local patches are the anti-pattern*, § *Review before merge* and § *GitHub
  issue/PR management*.
  - Class 1 is the test's own assertion turning red under its regression; whether another committed test also
    turns red is not asked. A refusal test is class 1 by reading, one per refusal that `docs/user/CONVENTIONS.md`
    or the refusing call's docstring states, asserting the exception class and a token naming the input.
  - An added test owes its class, the source of its expected value and its red run. A test a change breaks is
    repaired, not judged; no other test is judged by a change.
  - The suite sweep deletes, by reading and without a run, the assertions in the two layers, and keeps every
    other; it deletes nothing in `tests/unit/test_docstring_examples_2346.py` or
    `tests/unit/test_geometry/test_tensor_grid_docstring_examples.py` until #2346 settles where they belong.
  - A deletion owes the search for its dependents and the kill-matrix node removal; only a target of
    `scripts/oracle_pins.txt` is held for a ruling.
  - A census no longer draws its axes from every source of the values, and is not drawn a second time; a PR-body
    sentence no longer owes a mutant; the one-owner trial on #3087 ends.
  - An evidence comment holds the command, the sha or shas and the rows a claim reads, on an issue the PR or its
    plan addresses, or on the PR.
  - Removing a duplicate: the user rules which place stays, one PR deletes the others and moves their callers,
    with a census by name search and one comparison of base and head on the moved callers' inputs.
  - A rule in AGENTS.md that proves wrong or costs more than it catches is revised or deleted as soon as that is
    seen.
