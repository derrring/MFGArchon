- **AGENTS.md: the suite sweep keeps only the four classes, each with its evidence** (#3088), in § *Admission*.
  User rulings of 2026-12-16 (#3088 comment 7764818191):
  - the sweep keeps an assertion only when it is in one of the four classes and its evidence is shown, and deletes
    every other; before, it deleted two layers and left the rest until a change touched the test;
  - a class-1 claim needs a run in which the test's own assertion turns red under a mutation that removes the fix of
    the defect it names, for a refusal test every refusal on its route; without one it is deleted, unless the test
    names an open issue;
  - two tests or rows that the sweep's runs turn red under the same mutations pin one property, and one goes;
  - each row of a parametrized test, and each case of a loop over inputs, stays only with its own class and evidence.
  A class-2 assertion the sweep keeps meets the three readings already required of an oracle target. A one-owner
  scan is still decided by its own paragraph.
