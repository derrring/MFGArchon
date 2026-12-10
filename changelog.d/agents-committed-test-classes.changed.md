- **AGENTS.md: verifying a change and committing a test are two acts** (user rulings, 2026-12-10), in § *Admission*,
  *Closing out a fix*, *Local patches are the anti-pattern* and *Review before merge*.
  - Every change is verified by a run that would go red if it were wrong, and the run is recorded in the evidence comment.
  - Before 1.0 a test is committed only as a pin on a silent wrong result that no committed oracle catches, an external
    oracle, a labelled defect pin, or a guard on an instrument the gate runs.
  - A test that passes when the library is wrong is never committed.
  - An existing test is judged assertion by assertion when a change forces an edit to it, and the suite sweep deletes
    what falls in either of two layers.
