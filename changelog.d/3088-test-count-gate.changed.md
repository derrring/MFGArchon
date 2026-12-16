- **The local gate holds the number of committed tests to a baseline** (#3088), per the user ruling of
  2026-12-16 (#3088 comment 7766837309):
  - `scripts/check_test_count.py` counts test functions and collected nodes over `tests/` with every marker
    selected, and `scripts/local_ci.sh` fails when either differs from `scripts/test_count_baseline.json`;
    a PR whose change moves the count records it in its own diff with `--write-baseline`;
  - the gate cannot run, rather than report fewer tests, when a test module skips at import, as one that needs
    an optional extra the gate's interpreter lacks does: today the full gate needs cvxpy;
  - AGENTS.md § *Admission*: the review reads every test the diff adds or changes, since a swap leaves the
    count equal, and checks each against the four classes; one whose class, source or red run is missing is
    deleted before merge, as a must-fix; the approving session records each merge's change, and a third PR in
    a row that raises the count goes back to the user before it merges.
