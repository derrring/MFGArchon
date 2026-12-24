# Which tests are committed

This is § *Admission* of `AGENTS.md`, moved here on 2026-12-24. It binds as that file does, and code, issues and
changelog fragments that cite `AGENTS.md` § *Admission* mean this text. Another section named
here is in `AGENTS.md` or in `.github/PULL_REQUESTS.md`.

Before a stable version, write few tests; a necessary oracle is exempt (user ruling, 2026-09-10).

**Verifying a change and committing a test are two acts** (user ruling, 2026-12-10). Every change other
than to prose alone (`AGENTS.md`, `.github/PULL_REQUESTS.md`, this file, text under `docs/`, a changelog fragment, a comment) is verified by a run that would go red if the change were wrong, and that run goes into the evidence
comment with its command and sha; a fix whose symptom cannot be reproduced closes instead under
*Known pin gaps* (§ *Closing out a fix*; § *Review before merge*, Blocker). A committed test is
one every later change must pass, so before 1.0 a test is committed only in the four classes below.
For each assertion, name the change that would turn it red, and ask whether that change is a defect
or a redesign. A rename, a moved owner, a narrowed input contract, a reworded message and a
reorganised call path are redesigns, and an assertion that only a redesign turns red pins the
arrangement.

**Do not write a test because a change "should have one":** a test is justified by a failure it discriminates.

**A new test must be one of these, and the PR says which:**

1. **It pins a silent wrong result.** A regression it names would give a wrong result without an
   error, and under that regression the test's own assertion turns red: the traceback's last frame
   is an `assert` in the test or `DID NOT RAISE`, and one under `mfgarchon/` is not its own red (user
   ruling, 2026-12-10). Whether another committed test turns red under the same regression is not
   asked (user ruling, 2026-12-18). A mutation the library does not refuse is such a regression.
   `scripts/discrimination_killmatrix.json` maps node ID → mutations killed, over the non-`slow`
   selection only: a kill there is a candidate, confirmed by running the test under the mutation (its
   `old`→`new` in `MUTATIONS`, `scripts/test_discrimination.py`, applied in a detached worktree) and
   reading its own assertion fail. A refusal test is in this class by reading, one test for each
   refusal that `docs/user/CONVENTIONS.md` or the refusing call's docstring states, written in the
   refusal-test form below; it owes no run with the refusal let through (user ruling, 2026-12-18). A
   pin that item 4 of § *Local patches are the anti-pattern* commits is in this class too, through its
   own red run. **A confirmed kill is evidence FOR keeping a test; the matrix's complement is not a delete-list.** The
   kill-matrix sweep validates this ground and only this one, while a test earns its place on any of the four
   here, so the zero-killer set is full of classes 2–4 that are invisible to it. Deleting on a zero count is the
   error #1715 and #1901 already record.

   **A kill counts only when the test's own assertion turns red.** The matrix records every `FAILED` or `ERROR`
   node, and every test of a module that fails to collect, as a kill (`_FAILED` and `killed = set(run.failed)` in
   `scripts/test_discrimination.py`), so a mutation the library refuses while a problem is built is killed by every
   test that builds one (#2901's consistency check refuses `optimal_control_sign` that way, for the costs it checks). A `match=` that misses on
   a refusal that still raises, or an exact comparison that differs by rounding, is not the property failing either.

   **Every count is over `tests` under `scripts/ci_markers.txt`**, which leaves out `slow`, and over a fixed, small
   alphabet of mutations (`MUTATIONS`; `test_the_mutation_list_matches_the_parametrisation` owns the count):
   `kill_count: 2` means two defenders *in that selection*, and a test pinning a convention outside the alphabet reads
   zero however sharp it is. A cost quoted over the excluded tests takes numerator and denominator from the same set;
   a run over part of the set gives no per-test figure, and the marker filter is not a knob that could be widened.

   **Re-running the kill-matrix sweep is not the price of admission.** When to re-record, its recipe and its cost are
   in `scripts/test_discrimination.py`'s docstring. Write **both** files from the one run.

   A PR that deletes a test the matrix credits removes, by script, that test's node ID from the
   matrix's `killed_by` and from each mutation's `killed` list, lowers each such mutation's
   `kill_count` in both files by the number removed, and changes nothing else but the status below,
   `_measured_at` included; `test_every_killer_node_id_still_resolves` fails while the node ID stays
   in `killed_by`. A mutation whose
   `kill_count` reaches 0 gets `status` `UNCOVERED` in both files and joins the matrix's `uncovered`.
   This is not a re-record, which the one-run rule above governs, and the re-record after the suite
   sweep supersedes it. Where two open PRs remove nodes, the second to merge re-runs its removal on
   the merged files.

2. **It is an external oracle** — a law the scheme must reproduce, computed independently of it.
   `M(0) @ expm(Qt)`, `rho_i * exp(v_n*dx/D)`, an LQG closed form, an Itô isometry. These do not rot
   when the API moves, because they pin mathematics rather than signatures. A test that restates the
   code's formula is not an independent oracle (user ruling, 2026-12-11), so it is not in this class.
3. **It is a labelled defect pin** carrying its own retirement condition, so fixing the defect trips
   it and the failure message is the instruction. An xfail is one when its reason names the defect's
   issue and says to remove the mark, and `raises=` names the exception the defect produces;
   `xfail_strict = true` in `pytest.ini` trips it once the defect is fixed.
4. **It guards an instrument**: one the gate runs — the capability matrix, the ratchets, their baselines in `scripts/` —
   or a tool that a tracked workflow runs or a rules file requires maintainers to run (user ruling, 2026-12-11).

**A wrong result** is, first, a value the selected method does not give. It also includes a value
computed by another valid method than the one the caller selected, or with a value the caller handed ignored, or
with one of two readings of an input chosen silently; a NaN; a seed that does not take effect; an
in-place change to the caller's input; and a hang that ignores a budget the caller set. The cost of a
computation and the code path it takes are not wrong results, and returning `None` is an honest
report. A tolerance the library loosens is judged by what it lets through. A warning that is the only
signal is not a refusal: it becomes one, or the decision is returned as a value (user rulings,
2026-12-11). A function the package exports and documents is public interface even with no caller in
the library, and whether to delete one is decided symbol by symbol under #1919 (user ruling,
2026-12-11).

**A test that passes when the library is wrong is never committed** (user ruling, 2026-12-10). Its
forms:
- it cannot fail: both sides come from one path, it never calls the code under test, its input cannot
  express the property (§ *The dimension must be able to express the property under test*), its
  bound is looser than the defect it names, or it asserts an absence through a channel that can
  miss what it looks for (a captured log, a filter, a lookup by name) with no presence assertion
  through the same channel (§ *Capturing a log record in a test*);
- its expected value has no source: a captured current output, or a constant the library
  hard-codes, asserted as the right answer. In the suite sweep's area PRs, a recorded level band of
  an oracle cell that is the only detector of a named rival is replaced by a one-sided bound with a
  source, the rival's measured error over a stated factor, with a run under that rival that turns
  the bound red, and the other bands are retired (user ruling, 2026-12-11). A constant that a
  published definition, a user ruling or `docs/user/CONVENTIONS.md` fixes has a source; a seeded
  stochastic count has none;
- it rots silently when the interface moves: `hasattr`, a signature, the `TypeError` a wrong
  argument raises, each still passing while measuring nothing. An assertion of one of this bullet's
  forms that a named silent defect turns red is judged by the four classes instead: each public
  constructor with a retired keyword gets one parametrized test asserting `TypeError` and the
  keyword's name, since a `**kwargs` added later would swallow the keyword silently (#2419) (user
  ruling, 2026-12-11), and the PR that retires a keyword adds its row;
- for numerical code, it checks only that the code runs, returns finite values or has a shape.
  Whether a configuration can solve at all is the capability matrix's question. An assertion that
  values are finite, in a test that names a regression that would give a NaN or an infinity without
  an error, is judged by class 1 instead: a test that adds it owes its red run (user ruling,
  2026-12-13).

**For each test it adds, the PR body states** its class above and the source of its expected value,
and the evidence comment holds the run that turned its assertion red, under the defect it names or
with the property it claims broken; a refusal test that class 1 admits by reading owes no run. An
assertion rewritten to check a property it did not check before is added; a new expected value for
the property it checked is a repair (below). A test the change only
repairs (below) owes none of this (user ruling, 2026-12-18). A review's findings are what the change
is verified against, not a list of tests to commit.

**The number of committed tests is held to a baseline** (user ruling, 2026-12-16, #3088 comment
7766837309). `scripts/check_test_count.py`, in `scripts/local_ci.sh`, fails when the test functions or
the collected nodes differ in number from `scripts/test_count_baseline.json`, and the gate cannot run
when a test module skips at import. A PR whose change moves either number records it in its own diff
(`--write-baseline`), whether it adds or deletes tests or adds a value a test is parametrized over.
A test swapped for another leaves the count equal, so the review reads every test the diff adds
rather than the number, and checks each against the four classes. A test the PR adds that lacks, in
the body and its evidence comment, what the paragraph above asks of it is deleted before merge, as a must-fix (§ *Review before merge*); one that a held deletion (below) or
§ *Removal before 1.0* keeps goes to the user instead. A PR's own gate run
prints its change in functions and nodes against the merge base, and at each merge the approving
session records the change its baseline diff makes. When two PRs merged in a row have each raised
the functions or the nodes, a third that raises either goes back to the user before it merges; a
merge that raises neither ends the row.

**A refusal test asserts that the input is refused, through the exception class the refusal raises
and not a broader one, and which input the message names, by a token a reader can grep for.** It
does not assert the message's wording. Where the input offers nothing to name (an empty call), the
exception class alone is asserted. A check that executes the advice a message gives is not a wording
assertion, and it stays (user ruling, 2026-12-11). An empirical claim that a library message makes
with no source is removed from the message (user ruling, 2026-12-11). A verdict label an instrument
prints, an enumerated status, or a number the test computes and a message carries is a value, not
wording.

**A test a change breaks is repaired, not judged** (user ruling, 2026-12-18). A fixture or a call in
the test's own text that the change broke is updated, since the test's subject did not move. An
assertion on a value that the change turned red is a changed result, and the change is wrong until
its evidence shows the result was meant to change; then the assertion is updated, except one whose
expected value was captured from the library's own output, such as a table of measured errors
recorded at a sha, which is deleted. An assertion on a name, a signature, a
message's wording or a call path that the change turned red is deleted rather than updated, unless
it is in one of the four classes, since the suite sweep would delete it. A change judges no test it
did not break, through a fixture, a helper or otherwise; the rest is the suite sweep's (below). A
test left with no assertion is deleted whole.

**An assertion that another assertion the test keeps, by whichever rule keeps it, reads through** — a
count of the recorded calls its values come from, the table a one-owner check reads, a precondition
that lets the kept assertion fail (a shape or convergence check before an oracle), a check that the
input reaches the path the kept assertion pins, a non-vacuity guard, a refusal test's no-raise
control — follows that assertion, in a change's repair and in the suite sweep: it is updated, or
deleted together with the assertions that read through it.

A deletion, at an edit or in the suite sweep, that makes a `scripts/oracle_pins.txt` claim false
corrects the claim. Before a test, helper or fixture is deleted, the PR searches the tracked tree,
and the open issues with their comments, for its name, and for its file's stem when the file goes;
the kill-matrix files are left to class 1's paragraph on them. A tracked file that reads or names
it, a sentence under `docs/` included, is corrected in the PR or keeps it, and an open issue that
relies on it gets a comment. A name private to its module is searched in that module, and in the
module's importers when the file goes. A target of `scripts/oracle_pins.txt`, or any test or row
inside one, is not deleted without the user (a held deletion), whichever rule would delete it, and
the PR body lists it; in the suite sweep (#3088) the approving session decides it in the user's
place, and the PR body lists each deletion with the rule that deletes it (user ruling, 2026-12-14).

**The suite sweep**, before 1.0, deletes by reading, without a run, every assertion in the two layers
below, and keeps every other (user ruling, 2026-12-18, #3088). The sweep deletes nothing in a test or row that
loads a problem in a layout an earlier version saved, these being the tests of the pickle layout
migrations (§ *Removal before 1.0*), and nothing in `tests/unit/test_docstring_examples_2346.py` or
`tests/unit/test_geometry/test_tensor_grid_docstring_examples.py` until #2346 settles where they
belong (user rulings, 2026-12-11, #3088 comment 7615370272, and 2026-12-16, comments 7767044465 and
7767282390). It
judges assertion by assertion, and row by row for a parametrized test or a loop over inputs. The two
layers, except where a form above sends an assertion to the four classes (user ruling, 2026-12-10):
- never committed at any stage: the forms listed above;
- not committed before 1.0: an assertion on a message's wording, on which internal function was
  called, or through a patched private function; a source scan with an exemption list, other than a
  one-owner scan (below); a one-off before/after comparison kept as a test.

Of two tests that a reader sees pin one property on the same input, one goes: the one whose expected
value has a source outside the library stays, and failing that, the cheaper one; two rows or cases
of one test are judged the same way. This is read, not measured. A test left with no
assertion is deleted whole, with any fixture or helper that only deleted tests used. A
refusal test that matches the message's wording is rewritten to the refusal-test form above (the
exception class and a token), not deleted. An unconditionally skipped test is deleted; where its
skip records a suspected defect, an issue is filed first (user ruling, 2026-12-11). The suite sweep
only deletes: it changes no test's input and tightens no tolerance (user ruling, 2026-12-11). The sweep's exceptions are three: the band replacement of the
never-committed forms (user ruling, 2026-12-11); the refusal-test rewrite above; and moving a
marker that takes tests out of a gate tier to the narrowest scope that needs it (user ruling,
2026-12-13, for the last two). Deleting a row, or a case of a loop over inputs, is a deletion and
not a change of input, and the corrections a deletion owes (above) are not changes to a test. An
assertion inside a fixture or helper, or a row that a fixture's parameters give, belongs to every
test that reads it, and is deleted only where the sweep's reading of each of those tests deletes it. A
deletion made under § *Admission*, at an edit or in the suite sweep, obliges no change to any
other test, and neither do the corrections it owes.

**A one-owner scan** is an assertion that reads `mfgarchon/` source and fails when a place other than
the owner decides a fact, whatever its file is called; the other assertions in its file are judged
like any other. It is deleted only once its fact is held by guarantee 1 or 2 of § *Local patches are
the anti-pattern*, item 4; where only the scan holds it, an issue moving the fact to one of them is
filed first, and the scan stays until that issue closes (user ruling, 2026-12-10). This paragraph,
and not the suite sweep or a change's repair of the tests it breaks, decides such a scan (user ruling, 2026-12-16). A change that edits it deletes the allowance
of each member it removes and follows what it renames or moves. It adds no allowance unless a
partial-fix admission of that section covers the place, and adds or moves no exclusion unless the
plan approver rules that the place is not a member (item 2); the PR body names which. In place of a class, the PR body names this rule and the issue that holds the fact, and
the evidence comment holds the scan's run at the head and on one planted decider.

The sweep's PRs go by area, and the kill matrix is re-recorded
once, after the last.

**State in the test the convention it defends.** The Joplin `[Principle] Conventions Index` is a private note a reader
outside this machine cannot open, and it and the mutations in `scripts/discrimination_baseline.json` are nearly
disjoint (#2227): neither is the list. A test defending something on neither is admissible under class 1 or 2 on its
own merits.

**Nothing here licenses deleting a test on a count.** The deletable sets are the structurally tautological one, found
by **reading**, the assertions a change deletes when it breaks them, and what the suite sweep deletes; never the inert
one, found by counting, inside which #1715 records five genuine cross-path pins (#1901). The four classes are
judgements: apply them by reading the candidate, and for class 1, other than a refusal it admits by reading, by running
it under its regression, never by matching a keyword.

**Where an admitted test lives** (this obliges no test):

| Code type | Test type |
|:----------|:----------|
| `problem.solve()`, config, core infrastructure | `tests/unit` or `tests/integration` |
| New HJB/FP solver | one oracle there (an exact or manufactured solution) |
| Visualization | an example in `examples/`, which holds complete user workflows, not algorithm tests |
| Utility function | `tests/unit` |

`tests/unit` and `tests/integration` run in the local gate on every push, and on GitHub in the smoke subset,
`python-compat.yml`, `discrimination.yml`, nightly and release.

**The discrimination figures are not written here.** `./scripts/local_ci.sh` prints them beside the suite result, with
its own staleness flag. Read the vector, not the fraction (#2148): `scripts/discrimination_baseline.json` holds the
per-convention kill counts, and an aggregate cannot show a convention held by two tests. The distinct-test figure is
in `scripts/discrimination_killmatrix.json` and nowhere else; summing the baseline's counts counts a test once for
each mutation it kills.
