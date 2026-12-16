- **AGENTS.md: the rule questions the suite sweep raised** (#3088), in § *Admission*, *Removal before 1.0* and *Local
  patches are the anti-pattern*.
  - User rulings of 2026-12-11 and 2026-12-13:
    - a wrong result also includes another valid method than the one the caller selected, an ignored value, a
      silent choice between two readings, a NaN, a seed that does not take effect, an in-place change to the
      caller's input, and a hang past the caller's budget; cost and code path are not wrong results, and a warning
      that is the only signal is not a refusal;
    - class 1's committed oracles are the class-2 tests, wherever they live and `slow` ones included, read from a
      run of every test the mutated code reaches; a refusal test's input is judged with every refusal on its
      route letting it through, a recorded fallback running in a refusal's place;
    - a test restating the code's formula is not an independent oracle; class 4 covers a tool a tracked workflow
      runs or a rules file requires maintainers to run; each public constructor with a retired keyword gets a
      `TypeError` test naming it;
    - a change touches a test, and the test is judged, when the change forces an edit to it or edits a fixture or
      helper the test reads so that what the test receives from it, or what an assertion inside it checks,
      changes;
    - a finiteness assertion in a test that names a regression giving a NaN or an infinity without an error is
      judged by class 1 rather than never committed;
    - the suite sweep only deletes, apart from replacing a band that is the only detector of a named rival,
      rewriting a class-1 refusal test that matches wording, and moving a marker that takes tests out of a gate
      tier to the narrowest scope that needs it; it deletes no duplicate, and deletes an unconditionally skipped
      test;
    - the pickle layout migrations stay, with their tests;
    - item 4: a comparison of a user's callable at sampled points holds no fact unless a structure the protocol
      states bounds the callable between the points;
    - `scripts/oracle_pins.txt`: a behavioural pin over a consumer of a convention whose ruling names an owner is
      committed only where class 1 holds.
  - Proposed by the approving session:
    - a deletion searches for its dependents, lists what it leaves unnamed under *Known pin gaps*, and removes the
      deleted test's kill-matrix node by script; a test an open issue names as evidence is not deleted without
      the user, and neither is a mutation's only credited node; a deletion § *Admission* makes, with the
      corrections it owes, touches no other test, and an assertion inside a shared fixture or helper, or a
      fixture's parameter row, is deleted only where each reader's judgement deletes it;
    - what a kept assertion reads through is judged with it;
    - a refusal test is judged for the one defect it names, through a token that discriminates;
    - an oracle's red that is the library refusing the mutated configuration on its own input does not count
      against a candidate.
