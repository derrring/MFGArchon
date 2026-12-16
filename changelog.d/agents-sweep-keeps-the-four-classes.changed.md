- **AGENTS.md: the suite sweep keeps only the four classes, each with its evidence** (#3088), in § *Admission*.
  User rulings of 2026-12-16 (#3088 comments 7764818191, 7766443510, 7767044465 and 7767282390):
  - before 1.0 the sweep keeps an assertion only when it is in one of the four classes and its evidence is shown,
    and deletes every other; before, it deleted two layers and left the rest until a change touched the test;
  - that rule does not reach a held deletion the approving session keeps, a class-1 claim whose test names an
    open issue, or a one-owner scan; the sweep deletes nothing in a test or row that loads a problem in a layout
    an earlier version saved, or in the two docstring-example files until #2346 settles where they belong;
  - a class-1 claim needs a run in which the test's own assertion turns red under the regression it names, with
    the committed oracles green; without one it is deleted, unless the test names an issue open at the sha of the
    evidence runs;
  - a class-2 assertion the sweep keeps meets the three readings already required of an oracle target;
  - of two tests that the sweep's runs turn red under exactly the same mutations, one goes; two rows of one test
    likewise, once each has been judged for its own class;
  - each row of a parametrized test, and each case of a loop over inputs, stays only with its own class and evidence;
  - a check that executes the advice a library message gives stays in the sweep only with a class and its evidence.
