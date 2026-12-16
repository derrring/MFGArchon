- **The local gate holds the number of committed tests to a baseline** (#3088), per the user ruling of
  2026-12-16 (#3088 comment 7766837309):
  - `scripts/check_test_count.py` counts test functions and collected nodes over `tests/` with every marker
    selected, and `scripts/local_ci.sh` fails when either differs from `scripts/test_count_baseline.json`;
    a PR that adds or deletes tests records the new count in its own diff with `--write-baseline`;
  - it refuses to count, rather than report fewer tests, when a module skips at import, as one that needs an
    optional extra the gate's interpreter lacks does;
  - AGENTS.md § *Admission*: the review checks each committed or updated test against the four classes, and one
    whose class, source or red run is missing is deleted before merge, as a must-fix; the approving session
    records each merge's change and takes the count to the user after three merged increases in a row.
