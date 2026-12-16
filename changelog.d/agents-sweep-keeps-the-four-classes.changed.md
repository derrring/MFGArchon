- **AGENTS.md: the suite sweep keeps only the four classes, each with its evidence** (#3088), in § *Admission*.
  User rulings of 2026-12-16 (#3088 comments 7764818191 and 7766443510):
  - before 1.0 the sweep keeps an assertion only when it is in one of the four classes and its evidence is shown,
    and deletes every other; before, it deleted two layers and left the rest until a change touched the test;
  - a class-1 claim needs a run in which the test's own assertion turns red under the regression it names, with
    the committed oracles green; without one it is deleted, unless the test names an issue open at the sha of the
    evidence runs;
  - a class-2 assertion the sweep keeps meets the three readings already required of an oracle target;
  - two tests that the sweep's runs turn red under exactly the same mutations pin one property, and one goes; two
    rows of one test likewise, once each has been judged for its own class;
  - each row of a parametrized test, and each case of a loop over inputs, stays only with its own class and evidence;
  - a one-owner scan is still decided by its own paragraph.
