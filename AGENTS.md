# MFGArchon project instructions

`AGENTS.md` is this repository's authoritative project guidance, and `CLAUDE.md` is a symlink to the same bytes.
Project facts, rulings and operating procedures are owned here and must not depend on a central project manifest. Incident
evidence stays in this repository's issues, pull requests, docs, code, tests or git history. A lesson is recorded
outside the repository only when it stays true with MFGArchon's names and facts removed.

---

## Scope

### MFGArchon and mfg-research

MFGArchon is the public package: core infrastructure (solvers, backends, config, geometry, visualization), classical
numerical methods (FDM, FEM, GFDM) and standard examples (LQ, crowd motion, traffic flow, tutorials). mfg-research is
the private repository for unpublished and experimental methods: it **imports** MFGArchon but **never modifies** it. A
method comes here once it is published and tested.

The neural and RL families (DGM, PINN, Actor-Critic, PPO: `alg/neural/` and `alg/reinforcement/`) were deleted, not
frozen: built before the geometry and boundary-condition layer, they had no seam to it. If either paradigm returns, it
returns designed around the geometry/BC layer rather than beside it. There is no `archive/` either: git history is the
archive (#1710).

**Migration (research → infra)**: when research matures — verify it by a run that would go red if it were wrong and
commit only what § *Admission* admits, write docs, ensure API consistency, open a PR in MFGArchon.

### Bug fixes from research

Before modifying MFGArchon for a bug found in mfg-research:
1. A GitHub issue holds quantified validation evidence, anchored so it does not expire (§ *Closing out a fix*).
2. A standalone validation experiment in mfg-research demonstrates the fix, and is re-run against it.
3. The approach is discussed and approved before the code changes.
4. Reference the validation experiment in code comments:
```python
# Issue #542 fix. Validated in:
# mfg-research/experiments/crowd_evacuation_2d/runners/exp14b_fdm_bc_fix_validation.py
```

Keep changes minimal + focused, with no legacy fallback: use the mature utility directly.

### Layers (user ruling, 2026-11-10; #2938)

The package has seven layers, low to high: base, numerics, geometry, operators, model, solve, entry. Which module sits in which layer is `scripts/check_layering.py`'s `LAYERS` table, and only there.

- **A lower layer does not import an upper one:** not at module level, not inside a function, and not through a re-export. The rule is about the direction of source dependencies: importing a submodule still runs its parent's `__init__.py`.
- **An owner lives in the module that defines its meaning.** Where one file mixes a generic computation with a domain decision, split the two before deciding a direction.
- **A lower layer that needs something from an upper one asks for the smallest capability it needs,** and the protocol sits on the side that owns that capability's meaning. `types` is not a place to park a cycle.
- **A package `__init__` re-exports names of its own layer or below.**
- Imports of third-party packages, torch and jax among them, are outside the rule: only `mfgarchon`'s modules have layers.

**One owner, run twice.** `scripts/check_layering.py --root .` runs in `scripts/local_ci.sh` and in CI's quick-checks job (user rulings, 2026-11-11 and 2026-11-12). Its docstring states what it counts, what it reads and what it cannot follow (#2945).

**Its exception lists are the ratchet.**
- `EDGE_EXCEPTIONS`, keyed by importer, upper target and position. Each line names the stage of #2938 that removes it.
- `UNRESOLVED_EXCEPTIONS`, keyed by importer, source, name and position.
- `DYNAMIC_SITES`, keyed by module and mechanism.

A key not in its list fails the check, and so does a listed key the scan no longer finds. A further site of a listed key passes. A PR that removes an edge deletes its line in the same diff. A new upward edge fails the gate: move the owner, or ask for the capability as above.

**The path of `from P import ...` is an edge,** even when every name it binds is a submodule of `P`. Whether such a path counts is #2938's deferred path-target ruling ([the record](https://github.com/derrring/MFGArchon/issues/2938#issuecomment-6809169856)). It reopens when a layering stage's upward edge is a path edge that the ruling would remove.

---

## Conventions

### Primary API pattern

The domain model **is** the API: no premature convenience or factory explosion, and wrappers wait until after 1.0:
```python
problem = MFGProblem(...)
result = problem.solve()                                     # Auto Mode
result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)    # Safe Mode: pick the scheme
result = problem.solve(hjb_solver=hjb, fp_solver=fp)         # Expert Mode: bring your own pair
result = problem.solve(max_iterations=200, tolerance=1e-8)   # explicit params, not magic "mode=" strings
```

No interface is fixed for v1.0 yet, so user-facing text does not call any constructor form "the v1.0 API" (user ruling, 2026-10-12). `MFGProblem(model=Model(...), domain=..., conditions=Conditions(...))` is "the model/domain/conditions form", and `MFGProblem(geometry=, components=, ...)` is "the components= form".

Imports, and the notation `u(t,x)`, `m(t,x)` in code, plots and documents:
```python
from mfgarchon import MFGProblem, BoundaryConditions
from mfgarchon.types import NumericalScheme
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging
```

### Naming a parameter (user ruling, 2026-12-14)
A qualifier that changes the kind of the object goes first: `terminal_coupling` is $G[m(T)]$, an object of its own and not the running coupling taken at $T$, and `conditional_terminal_cost` is a terminal cost that takes $\theta$. A qualifier written as a subscript goes after its object: a time or a place of a symbol of the problem (`m_initial` for $m_0$, `u_terminal` for $u_T$, `theta_initial`), and max, min, mean, rel or tol, abbreviated or spelled out, on any object, even where it changes the object's kind (`kappa_max` for $\kappa_{\max}$, `cfl_max`, `stagnation_tol`). A name in words whose qualifier only places the object, such as `initial_guess`, is not ruled. These clauses govern a name the library does not yet declare; a new declaration of a name it already declares keeps that name. An existing name that reads against them, such as `max_iterations`, is renamed only on the user's ruling for that name, in one PR that renames every declaration of it (§ *Removal before 1.0*). A family of descriptions of the game given per value of the common noise $\theta$ goes into the existing `hamiltonian=` or `lagrangian=`, as a type that says it is a family, and takes no parameter of its own: two parameters stating one description are two owners of it (§ *Local patches are the anti-pattern*).

### Physics conventions → `docs/user/CONVENTIONS.md`
The library's conventions are stated in `docs/user/CONVENTIONS.md` and only there; this file does not restate them.
Cite a rule by its section name, never by line number. Where the code does not yet meet a convention, the file says so
and points at the tracking issue; #2429 collects them.

### The library does not repair data

A value the computation produced, or the caller supplied, is not moved to where the code would like it to be, whatever the quantity: no clip, floor, renormalization, filled NaN or fallback of the library's own, warned or not (maintainer ruling, #1884; user ruling, 2026-11-04). A step is the method's only if its equations or a cited source define it; describing it does not qualify. Refuse it, report it with its size, or expose the bound as a parameter the caller sets. Any other change is the caller's, because it changes the equation solved. `docs/user/CONVENTIONS.md` § *The measure* states the input-side rule for rescaling a caller's density. Not repairs in this sense include:

- **The operator itself**: a projection onto an admissible set (a bounded cost's proximal map or
  optimal control, an obstacle projection, a closest-point query the caller asked for), a blend
  weight, a kernel's compact support. A position clamped onto a wall while a boundary condition is
  applied is not this case: that clamp chooses the condition (see #2485, class 10).
- **A clamp bounded by a refusal**: `clip_nonnegative_or_raise` zeroes a negative density only while
  that adds at most its `threshold` of the mass, and raises beyond it. The default threshold,
  `MAX_CLIP_MASS_FABRICATION`, is admitted (ruled 2026-10-04). A threshold set to a scheme's own tolerance is
  not admitted until ruled, and the open case is on #2485.
- **What is not data**: an array index, an optimiser's start, library-generated points, a diagnostic's denominator.

#2485 classifies the `np.clip` calls against this and lists the other shapes it keeps; the
`np.maximum(·, 0)` clamps are not yet classified.

### Package management
**Dependencies.** `[project].dependencies` in `pyproject.toml` is the one list of what an install guarantees: there is one base install, and an extra only adds to it. A package on the list is imported plainly: no code, test or document decides what happens without it, and a missing one is Python's own `ModuleNotFoundError`. A package outside the list may be guarded, whether an extra adds it or the project does not declare it. Support dev (`pip install -e .`) and user installs.

### Output, plots and logging

- **Anchor an output path to the project root, never the working directory:** `Path(__file__).resolve().parent.parent
  / "results"`, not `Path("results")` or `os.getcwd()`, which nest under a `cd`.
- **Output directories**: `examples/outputs/[category]/` and `benchmarks/results/`, both gitignored; never the root.
- **`.gitignore` patterns stay targeted:** root-level only, `/*.png` and `/*_analysis.py` (not a global `*.png`), and
  always `!examples/**/*.py`, `!tests/**/*.py`, `!docs/**/*.md`.
- **Plotting**: matplotlib with `plt.show()`; Plotly or Bokeh on request.
- **A research report** (an algorithm comparison, a convergence or validation study) is a notebook, tracked with
  cleared outputs and an exported HTML.
- **A long computation** (a GFDM run, a Picard sweep) saves after each iteration, appending to HDF5 with its metadata,
  so a crash loses nothing. Run it in the background, monitor it through its log, and do not cap its time.
- **Logging and progress bars** — use `create_progress_bar()`:
```python
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging
from mfgarchon.utils.progress import create_progress_bar
configure_research_logging("session_name", level="INFO"); logger = get_logger(__name__)
progress = create_progress_bar(range(max_iterations), verbose=True, desc="Picard")
for i in progress:
    progress.update_metrics(error=error)        # a typed Protocol (#587): no hasattr on a progress bar
    if converged: progress.log("Converged!"); break
```

---

## Testing

### Admission — a test earns its place before it is written (#2227)

Before a stable version, write few tests; a necessary oracle is exempt (user ruling, 2026-09-10).

**Verifying a change and committing a test are two acts** (user ruling, 2026-12-10). Every change other
than to prose alone (this file, text under `docs/`, a changelog fragment, a comment) is verified by a run that would go red if the change were wrong, and that run goes into the evidence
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
   here, so the zero-killer set is full of classes 2–4 that are invisible to it. `test_discrimination_ratchet.py`
   must be subtracted from any such count: `--ignore={SELF_TESTS}` removes it from every run, because it
   fails under *every* mutation and would add +1 to every kill count. Deleting on a zero count is the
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

No library module has an `if __name__ == "__main__":` block; the CLI entry point `utils/cli.py` is the one exception.

### The dimension must be able to express the property under test

A test in a dimension that cannot express the property is not a weak test — **it cannot fail at all**, and it reads
exactly like a passing one.

- **Needs $d \geq 2$**: a normal/tangential decomposition, an axis pairing, a corner, a transpose, anisotropy. A 1-D
  wall's normal is always the coordinate axis and there is no tangential component, so a scheme that mishandles the
  tangential part passes 1-D by construction.
- **Fully expressed in $d = 1$**: sign conventions, time-stepping order, convergence criteria, scalar contracts,
  source-term plumbing. Here 2-D buys runtime and nothing else.

**The discriminator is measurable, so do not argue it.** Write a mutation that breaks the property, run it in 1-D, and
read the difference. `max|diff| = 0` in 1-D means a test § *Admission* admits must go up a dimension. It does not mean
going up is sufficient: a 2-D fixture that is symmetric in the relevant variable cannot express a defect in that
variable either. A half-period wavenumber, so that the mirror ghost and the periodic ghost stop coinciding, and an
asymmetry between the axes, so that a transposed field shows, are what let a fixture separate a defect from its
absence. A 2-D test whose 1-D reduction separates the same mutants owes its runtime an explanation, and a test of a
directional property, in any dimension, owes a mutant showing it can fail.

### Capturing a log record in a test

Use the **`mfg_caplog`** fixture (`tests/conftest.py`), never plain `caplog`: whether `caplog` sees an mfgarchon record
depends on the pytest version (#2083). `logger=` is required — there is no root to fall back to, and the no-argument
form would capture nothing silently.

```python
def test_the_drift_is_reported(mfg_caplog):
    with mfg_caplog.at_level(logging.WARNING, logger="mfgarchon.alg....fp_gfdm"):
        solver.solve_fp_system(m0, drift)
    assert mfg_caplog.messages  # or .records for the LogRecord itself
```

**Pair every absence assertion with a presence assertion on the same logger name.** `assert not mfg_caplog.records` is
satisfied by a misspelt name exactly as by a solve that did not warn.

### Closing out a fix — name the oracle, or say there isn't one

"Add a test" is **not** the default close-out for a fix here. State which of these the fix ends with, in the PR body,
in this order of preference:

1. **An external oracle** — a law the scheme must reproduce, computed independently of the scheme: regime masses
   against `M(0) @ expm(Qt)`, an LQG analytic solution, a closed form. It cannot go tautological when the two paths are
   later consolidated, which is what kills agreement tests.
2. **A mutation-verified convention pin** — the mutation stated, with the run in which the pin's own assertion turned
   red under it. It is committed only where § *Admission* admits it; otherwise its run stays in the evidence comment.
3. **A capability cell** — when the question is "can this configuration solve at all". Deliberately fixed-size: the
   matrix must not grow with the library.
4. **A happy-path run that went red with the fix reverted** — recorded in the evidence comment and not committed,
   saying what it would not catch. It is not a reason to add a test.

"There is no oracle for this yet" is an acceptable close-out and a fileable issue; for a fix whose symptom can be
reproduced, that run, red at the base and green at the head, is still owed. A green suite is not evidence: independent
review has found defects with the full local gate green (#1802).

**The discrimination figures are not written here.** `./scripts/local_ci.sh` prints them beside the suite result, with
its own staleness flag. Read the vector, not the fraction (#2148): `scripts/discrimination_baseline.json` holds the
per-convention kill counts, and an aggregate cannot show a convention held by two tests. The distinct-test figure is
in `scripts/discrimination_killmatrix.json` and nowhere else; summing the baseline's counts counts a test once for
each mutation it kills.

**A quantified claim must be anchored or it expires**, in an issue and above all in its title, which is what a reader
takes without opening anything. Write it over something that cannot move — a commit sha, a count over past commits, a
published constant — or name the command that owns it. A claim quantified over the current tree drifts the moment
someone fixes it; one quantified over immutable history cannot. When a re-derivation moves the number, move the title
with it in the same pass.

---

## Development workflow

A rule here states what to do and why. An incident, a measurement or a figure that supports it stays in the issue or pull request that holds it; a passage here that holds one is rewritten to its rule. A rule in this file that proves wrong, or that costs more than it catches, is revised or deleted as soon as that is seen, not worked around (user ruling, 2026-12-18).

### Removal before 1.0 (user rulings, 2026-11-09)
Before 1.0 nothing is deprecated. A name, parameter, keyword or value the library no longer wants is deleted in the PR that replaces it, with a `removed` changelog fragment naming it and what replaces it. It is not kept behind a warning, an alias, a redirect, or a stub that raises.
- No `DeprecationWarning` or `PendingDeprecationWarning` is added, and no deprecation or retirement decorator. A retired name is not refused by name: Python's own `TypeError`, `AttributeError` or `ImportError` names it. The exception is a function that swallows unknown keywords (`**kwargs`): drop the `**kwargs` if no caller needs it; otherwise refuse the retired keyword by name, inline, and the PR says which.
- A symbol another of the user's repositories uses is deleted only on the user's ruling, and that repository's migration is the user's.
- The pickle layout migrations stay, and so do their tests, because a pickle saved by a released version may need to load before 1.0 (user ruling, 2026-12-11); nothing in § *Admission* deletes those tests.
- The `removed` fragment is the record, and git history is the archive.

The input contract is `docs/user/CONVENTIONS.md`. Code that reads a user's input accepts no form the contract does not name. A defect in reading a form is fixed by refusing it there, and widening the contract is the user's ruling, written there before the code.

This repository is pre-1.0: fix a cross-cutting defect at the highest owning abstraction and remove
the redundant path instead of preserving a local fork. Breaking changes accumulate as `changelog.d/` fragments (#1521) and ship in the current `v0.MINOR.x` patch line unless the
maintainer explicitly chooses a minor release; do not add compatibility shims for unreleased code.

### Local patches are the anti-pattern (user ruling, 2026-10-12; #2626)

The paragraph above states the target. A **local patch** fixes a defect where it was found while other members of its class remain, which that paragraph rules out. The level is chosen when the work is planned, so the plan and the PR body of every defect fix carry a **class line**, whose class is the fact its item 1 names:

1. the fact the defect is about — the quantity, meaning, layout or decision several components must agree on — named, with its tracking issue;
2. its owner, and its members: a member is a place that decides the fact on its own, other than the owner, or a reader that disagrees with the owner. A place that reads the owner and agrees with it is not a member; a place that decides on its own is a member even when it agrees today. The census in item 3 finds them; its list, each place with the source it asks and whether it agrees with the owner on identical inputs, goes in the plan, and its head run in an evidence comment the PR body links. The plan's author opens the fact's tracking issue if none exists, one issue per fact;
3. a census selected by what is called, handed or held, or by input and route, not by the found defect's own predicate. Its candidates also include, drawn by script, every caller and reader of each symbol (a function, method, class, attribute or module-level name) that the change deletes, moves or alters in behaviour (a docstring or comment alone is not a change in behaviour): direct callers under `mfgarchon/`, followed up to a name the public API exports. The symbols are named at plan and read again from the diff at the head; their callers are drawn at the base sha, and at the head for those still present. Item 2's definition decides which candidates are members. The census states what its finder cannot follow (a `getattr`, a registry, a method name several classes share), and it must find, at both shas, a place known to decide or read the fact, reached through a re-export, as its control. A list of the routes or classes the fact is thought to reach is not enough on its own, because it holds only the places its author expected. The plan names the inputs, configurations and uses the census holds constant, its axes (user ruling, 2026-11-26). The plan's approver names the census, and runs it if the author has not;
4. what holds the fact to one owner. In this order of preference: the fact made once, by the owner, and handed to every component that needs it, so that no second place can decide it; where the components are built apart, a refusal by the owner where they meet; and a committed pin (user ruling, 2026-12-18). The plan says which the fix gives. A comparison of a user's callable at sampled points, at construction or at a read, is none of these three unless a structure the protocol states bounds the callable between the points: it refuses what shows at its points and passes what lies between them, so a class line does not name it as what holds a fact, and a defect found between its points is answered by the fact made once by its owner (guarantee 1), a check at every read, or the user's stated responsibility, not by another point (user ruling, 2026-12-11). Before 1.0 a pin is committed only where a second place deciding the fact would return a wrong result without an error, which is § *Admission*'s class 1, and it is behavioural: each row is an input the census's axes name on which a second place deciding returns a wrong result, and the pin moves when the owner's answer changes. A structural check, one that fails when a second place decides and is shown to fail on a planted one, where the census's finder can follow the deciding places (otherwise the plan says so), belongs to the census: it runs at the head in scratch, its output goes in the evidence comment beside the census's, and it is not committed before 1.0 (user ruling, 2026-12-10). In it, an allowance that covers nothing fails it. Where a partial fix pins a remaining member, the pin is a class-3 xfail (§ *Admission*), and the remaining members are listed in item 5's issue. An existing one-owner scan is kept or deleted as § *Admission*'s paragraph on a one-owner scan says. Where a committed pin is owed and cannot be written yet, the body lists it under *Known pin gaps* as having no oracle yet, with the issue that records it and, where the symptom can be reproduced, that run, the one reason § *Closing out a fix* accepts for a claimed fix. A count of members is not a committed check: it holds only at the sha it ran at;
5. class fix (no member left at the head: the others deleted or made readers of the owner) or partial fix; for a partial fix, which admission below holds, and an open issue this PR does not close that lists the remaining members.

A partial fix is admitted only when:
- it is one stage of a class fix whose remaining stages are named, in order, in an issue comment that records the plan's approval by someone other than its author and that the class line links;
- the class fix waits on a ruling that is not the author's to make, or on code outside this repository, and the issue that records it as open is named; or
- it is a one-line truth repair (a false message or comment), and the class's other members are listed in an open issue this PR does not close.

Urgency is not an admission: it changes the order of work, not its level. Nor is "keep changes minimal + focused" (§ *Bug fixes from research*): that bounds a change to its defect's class.

**A correction to test text alone owes no census, owner or one-owner check** (user ruling, 2026-12-10). Such a correction is a diff confined to `tests/` that changes only a message a test prints (an assertion's or `pytest.fail`'s) or a docstring, and no statement a test executes or value it asserts. A message another test matches, by `match=`, by a positional pattern such as `still_refused`'s, by `fnmatch_lines` or by `in str(…)`, is an asserted value; an edit that moves a line a test locates by number, as an added docstring can, changes a value it asserts. Its class line keeps items 1 and 5 only. The fact is the false sentence, with its tracking issue. The class fix corrects every copy of the sentence that a search of the tracked tree finds, and the PR body gives the search's command and the sha it ran at. A partial fix keeps the admissions above. A copy outside `tests/` takes the correction out of this paragraph. The one file outside `tests/` the diff may change is `scripts/citation_baseline.json`: the citation ratchet reads `tests/` too, so a corrected `path.py:NNN` citation in a docstring is recorded with `python scripts/check_citations.py --write-baseline`. A number or a universal claim in a corrected sentence still sits beside the command that shows it and that command's sha. Under § *Review before merge* the correction is not a claimed fix and adds no test, so it owes no pin and no red run. The cost accepted: a copy the search missed can stay wrong, which misleads a developer reading the test and changes no result a user gets.

The class line is checked when the plan is approved, and again at review (§ *Review before merge*).

How soon a class is searched follows its worst known member. Wrong with no error on `problem.solve()`'s default scheme, warned or not: class fix and census now. Off it: an issue and its own plan, unless *Before filing an issue* ledgers it as low priority. A raise: *Before filing an issue*.

A census is written at plan, by script, and re-run at the head. A member present at the base sha that the census did not hold when this PR's plan was first approved with the member's class line is a missed member, whatever finds it after that approval: the head's draw (item 3) or a review (user rulings, 2026-11-29). A review tries one case on an axis the census held constant, one the plan names or another. A missed member goes to the approver. A second miss, or a second blocker in code the previous round added, returns to the plan.

**Removing a duplicate** (user ruling, 2026-12-18). Where two or more places do one job — two classes, two code paths, two ways of declaring one input — the user rules which stays, and one PR deletes the others and moves their callers to it. Its census is the callers and readers of each deleted symbol, found by searching the tracked tree for the symbol's name, a string, a `getattr` or a registry use included. Its evidence is the gate and one comparison run: on each moved caller's input, the deleted place's result at the base against the survivor's at the head, with each difference the ruling intends named in the PR body. It owes no census script beyond that search; where it fixes a defect, its class line names the survivor as owner and the first guarantee of item 4 as what holds the fact. § *Removal before 1.0* and § *Review before merge* apply to it as to any PR. A duplicate found during other work is filed as § *Before filing an issue* says, and its removal waits for the user's ruling on which place stays.

### A PR stays at its plan (user ruling, 2026-10-25)

The plan approved for a PR fixes its scope, as its class line (§ *Local patches are the anti-pattern*) fixes its fact and members. A finding made during the work that is neither in the plan nor a member of the class its class line names goes through § *GitHub issue/PR management*'s *Before filing an issue*, and the work continues on the plan. Its author does not widen the PR on their own judgement. A member of that class found during the work is not such a finding: § *Local patches are the anti-pattern* decides it. Nor is anything § *Review before merge* makes a blocker in the diff, including a defect the diff newly exposes: the PR fixes it.

A finding is **structural** when any of these holds:
- it falsifies the plan's premise or its acceptance check;
- it concerns a convention or an owner that several implementations share, so fixing it at one site would fork the convention;
- it is a default-path wrong result, present at the base sha, in code the PR already changes;
- it changes a denominator the gate prints for #2512 (`scripts/check_oracle_pins.py` over `scripts/oracle_pins.txt`).

The author sends a structural finding to the plan's approver in one line and keeps working the plan. The approver rules whether the PR takes it or it goes through *Before filing an issue*; anything the first paragraph has the PR fix, the PR takes. For a finding present at the base sha that is not a member of a class line the plan names, the default is *Before filing an issue*, which decides whether it is folded, ledgered, or given an issue and a plan of its own; the PR takes it only when the class fix of a class line its approved plan already names, or the stage of that fix this PR carries, cannot be completed without it, and the ruling names which (user ruling, 2026-11-27; #3007, class lines 5–7). The default changes where the fix lands, not how soon: § *Local patches are the anti-pattern*'s paragraph on how soon a class is searched still sets the order. A PR that takes it records this where the plan's approval is recorded (for a defect fix, the issue comment that holds it), and the PR body and its class lines follow. From review 1 on, the finding's fix is a class fix with its own class line; for a defect present at the base sha, § *Review before merge*'s bullet on a defect that predates the PR already requires this.

### Branches & PRs
- **Branch naming (MANDATORY)**: `<type>/<short-description>` — `feature/ fix/ chore/ docs/ refactor/ test/`.
- **Never commit directly to `main`.** The server enforces it: a ruleset on `main` requires a pull request, signed commits and the fast-tier status checks, and refuses a force push or deletion; re-check with `gh api repos/derrring/MFGArchon/rules/branches/main`. The local hook does not check the ref. Create the PR when you push; delete merged branches.
- **Prune local branches periodically**: `./scripts/prune_local_branches.sh` **classifies and prints evidence; it never deletes**, because
  each of its signals can be wrong in a way that costs unmerged work. Read the branch, record the sha, then
  `git branch -D`. `git status` does not show a worktree under the ignored `.claude/worktrees/`; use
  `git worktree list`.
- **PR granularity is a preference, not a mandate.** Granular (one fix / PR) is fine; batch *related, low-risk* fixes into one PR (one commit each, `Closes #A #B #C`) when the plan is made, to save CI runs. Split out anything *risky / independent / large (>~1d)* regardless.
- **Changelog per PR (#1521)**: add a `changelog.d/<slug>.<category>.md` fragment, as `changelog.d/README.md` says —
  do **not** edit `CHANGELOG.md`.
- **Before merge**: the **local** full suite is authoritative — `./scripts/local_ci.sh` (see *Pre-commit / pre-merge checks*). GitHub's PR checks are a fast tier only and green there is **not** sufficient.
- **Review before merge (MANDATORY)**: run an **independent adversarial review** of the PR before merging — a fresh reviewer (subagent / cross-model / worktree-isolated), *not* just author self-review. Merge only when it returns MERGE-OK, or after fixing every blocker it raises and re-reviewing. Local-green ≠ correct. A review blocks only on substance (user ruling, 2026-10-08):
  - **Blocker**: a behaviour defect in the diff; a user-facing false statement (docs, error message, changelog) that would lead a user to solve a different problem; or a claimed fix with no test that goes red without it, committed only where § *Admission* admits it and otherwise kept in scratch with its run in the evidence comment, unless the body lists it under *Known pin gaps* as having no oracle yet, with the issue that records it, and the evidence comment holds a run of its symptom red at the base and green at the head wherever the symptom can be reproduced (user rulings, 2026-11-26 and 2026-12-10); or a partial fix that no admission in § *Local patches are the anti-pattern* covers, whatever its class line says. Fix it, then re-review. For a user-facing false statement, the re-review reads only the corrected text, since a corrected statement needs a second reader too. It counts as the next of the PR's three reviews.
  - **A refusal, a warning and the advice in either say what was run**: what has cleared the case, and on what. They state no universal ("any", "always", a mechanism given as the reason for every case), because one input nobody ran refutes it, and the review then rebuilds the sentence rather than the fix.
  - **Must-fix, no re-review**: a false number or claim in a test docstring, a comment or the PR body, or in user-facing text where it would not lead a user to solve a different problem; or a missing or incomplete class line; or a test the PR adds without what § *Admission* asks of an added test, which is deleted rather than supplied unless § *Admission* sends it to the user (user ruling, 2026-12-16). Correct it, re-run the check, state the command and its output in the PR, and merge without another review round.
  - **Should-fix**: wording, clarity, style. Fix it or file it; it never blocks.
  - A review whose findings are all must-fix or should-fix returns MERGE-OK, and the must-fix corrections are a condition of merging.
  - After a MERGE-OK, its must-fix and should-fix corrections merge without a further review, whatever they touch; a test they add needs the red run § *Admission* asks of an added test. A Blocker's correction is re-reviewed whatever it touches.
  - **A re-review is narrow** (user rulings, 2026-10-13). Review 1 reads the whole PR. Every later review reads only each finding of the review before it with the change that answers it, every file the fix round touched, the PR body's class line and gating claims at the new head, and a regression pass over the PR's own tests and the gate's result; it does not re-read what did not change. When the only blockers were user-facing false statements, it reads only the corrected text, as the Blocker bullet says. Whatever it finds is classified as above.
  - **A code change ordered between reviews owes its reach first** (user ruling, 2026-10-20). The order — the author's, a reviewer's prescription, or a ruling — states the reach: the inputs each condition the change adds, removes or alters admits, and every reader of each value it removes, moves or adds, found by following the code path. The session that pushes it does not push an order without one. Before the next review, the change is measured at the base sha and the head on one case of each input class — one combination of the branches those readers take, and of where each value a reader compares with another comes from — not only on the probe that raised the finding, and an evidence comment states each case beside its command and both shas, which the PR body links. Evidence counts only for the classes it holds a case of. The statement owes no test row; a missing or incomplete one is a must-fix, as a class line is.
  - **A boundary or geometric-kernel PR is fuzzed before review 1** (user rulings, 2026-10-26 and 2026-10-27). Its author runs a seeded fuzz with an oracle written from the rules, not from the code, and at least one rival that must fire on it. Its inputs are aimed at the edge of each branch condition the diff adds, removes or alters. For a boundary, that means starts and ends, each exactly on the face, inside the tolerance, just past it or clear, with every BC kind and priority the code reads. For a kernel, it means n, d, the sample's shape, scale per axis and placement, and the bandwidth, with samples at the edge of each refusal (a point, a line, a plane, a sample thin in its own units) and against walls and corners. The PR's plan names the population against the code's branch table, and the rival it must catch. When a correction after a review adds kernel or predicate logic, that logic gets a fuzz of its own before the next review, whose population reaches the branches it adds. The fuzz stays in scratch; a pin it motivates is committed only when § *Admission* admits it.
  - **A defect that predates the PR stays out of its fix rounds** (user ruling, 2026-10-20). A defect present at the base sha, found once review 1 has begun, goes through § *GitHub issue/PR management*'s *Before filing an issue*, unless its fix is a class fix with its own class line (§ *Local patches are the anti-pattern*) that the approver admits under § *A PR stays at its plan*. A defect the diff newly exposes is a behaviour defect in the diff.
  - **The PR body carries claims, not tallies** (user ruling, 2026-10-13). It states what changed, the class line where the PR fixes a defect, and the evidence for each claim that gates the merge. A class line there is its fact with its tracking issue, its owner, the check that holds it, and class or partial fix with the admission and the open issue that lists the remaining members; the census's runs stay in the plan and the evidence comment. Every number in it sits beside the command that printed it and the sha it ran at; a number with no command is not written, except the one-line record of each review (its number, verdict and tokens), which stays in the body. Measurements no gating claim rests on go in a comment on an issue the PR addresses, which the body links. A review rebuilds the claims that gate the merge. A number no gating claim rests on is not rebuilt: it moves to the issue comment or is deleted, as a must-fix.
  - **An evidence comment carries what a claim reads, once** (user ruling, 2026-11-27; #3002). A comment on an issue the PR or its plan addresses, or on the PR where it addresses none, holds the command, the sha or shas, and the output rows a claim in it reads; a reader who wants the rest runs the cited command at the cited sha. A script's source goes up once per version and is cited after that by its comment id, the number in the comment's URL. Such a comment restates no ruling, plan or earlier comment, and links them instead, because a copy costs each reader who opens it and does not follow its source. In such a comment a count, and in such a comment or the body a universal claim (one over every member of a set, such as "all", "each", "every", "any", "always", "none", "never" or "no") or a claim that something was checked or confirmed, is written after its command has run and sits beside that command and its sha or shas; the review record's line in the body keeps the exemption the bullet above gives it.
  - **A review's checkouts are worktrees, not copies, and they leave with the review** (user ruling, 2026-11-11). Whoever puts a review's base or head on disk, the reviewer or the session that dispatches it, takes `git worktree add --detach <scratch>/<name> <sha>`, or `mkdir -p <dir> && git archive <sha> | tar -x -C <dir>` where it needs no git, and the session that opened it removes it once the review has returned: `git worktree remove <scratch>/<name>`, or `rm -rf <dir>` for an archive. `git worktree remove` deletes ignored caches without `--force` and refuses only on a tracked change or an untracked file, which a read-only review should not have made, so read `git -C <scratch>/<name> status` before adding `--force`. A script run there imports the main checkout unless `PYTHONPATH` names the worktree (#1868). A recursive copy of a working tree carries its ignored directories along (`.venv`, `.mypy_cache`, `__pycache__`), and macOS's daily `/usr/libexec/tmp_cleaner` deletes a file under `/tmp` only once its access, modification and change times are all more than three days old, so a long session's copies outlive their reviews.

### GitHub issue/PR management

**What needs no per-item approval.** Filing an issue under the filing rule, a comment, a label, a fold line, a push and opening a PR need no per-item approval. A merge needs none when its last review is MERGE-OK, its gate is green and it is not a partial fix. Everything else stays with the user: a merge with a Blocker outstanding or under an admission, the third of three PRs in a row that raise the test count (§ *Admission*), a fourth review, a change to `AGENTS.md`, anything sent to an external contributor, and any ruling other than a plan approver's on its plan's scope and structure, or than the approving session's on the suite sweep's held deletions (§ *Admission*).

**A quantified claim in an issue — above all in its title — must be anchored or it expires**; see § *Closing out a fix*, which owns the rule.

**Every issue carries all 4 label dimensions**: `priority:` (high/medium/low), `area:` (algorithms/config/core/documentation/geometry/performance/testing/visualization), `size:` (small=hrs–1d / medium=1–3d / large=1+wk), `type:` (bug/enhancement/chore/refactor/infrastructure/research/type-checking/question). Multiple `area:` allowed; one `priority:`/`size:` each. Family prefixes: `family:` (a defect family), `blocks:` (what an issue stands in front of). Workflow-state prefixes: `status:` (blocked/in-review/needs-testing), `resolution:` (merged/superseded/wontfix/duplicate/invalid). Bare, and no others (GitHub conventions): `good first issue`, `help wanted`, `automated`, `chore`, `documentation`.

```bash
gh issue edit N --add-label "priority: medium,area: algorithms,size: small,type: enhancement"
gh pr create --title "…" --body "Fixes #N" --label "priority: medium,area: algorithms,size: small,type: enhancement,status: in-review"
```
Bugs go to GitHub issues (`gh issue create`), not to `docs/bugs/*.md`.

**Before filing an issue** (user rulings, 2026-10-09, 2026-10-18, 2026-10-19 and 2026-12-07). Search issues by family label, `gh issue list --label "family: <name>" --state all --limit 1000`, and by code site or owner, `gh issue list --search "<name>" --state all --limit 1000`. Leave out any `in:` qualifier, so the search reads comments too: folds and ledger entries sit in comments. `--state all` brings in the closed issues the reopen case needs. 1000 is the search API's cap. Piped or with `--json`, a smaller limit truncates without any sign, and so does the cap, so a result as long as its limit may have been cut off. Then take the first of these that applies:
1. **Open a new issue** when the finding needs a separate decision, or when folding would lose its priority or size, even if an open issue's fix or approved staged plan covers it. A default-path wrong result "pre-empts as before" (#2573), so folding it into a lower-priority issue loses its priority. During the #2512 phase, a low-priority behaviour defect off the default path that this case would open is ledgered instead (case 4), and its decision is made when the ledger is triaged (user ruling, 2026-12-07).
2. **Fold it** when an open issue's fix would also fix the finding, or when an open issue carries an approved staged plan for the finding's family whose change would remove it. Being in the same family is not enough: the fix or the plan must cover it. Comment there with the reproducer, and add a checklist line (`- [ ]`) under `## Folded findings` in that issue's body, creating the heading if it is absent and leaving the rest of the body unchanged.
3. **Reopen** a closed issue with the same cause, rather than filing a new one.
4. **Ledger it**, during the #2512 phase, when it is a low-priority behaviour defect off the default path, a duplicate or a dead surface: one line in the phase ledger, #2573, with the command that shows it. A pin gap, where the code is right and only the pin could be stronger, and a claimed fix with no oracle yet (§ *Admission*, § *Review before merge*), go under "Known pin gaps" in the body of the PR they concern. Anything where `problem.solve()` with the default scheme can return a wrong result without an error, and any medium-or-higher behaviour defect, is never a ledger line.
5. Otherwise **open a new issue**: the finding needs a fix that no open issue makes (different code or owner).

**Before merging** (user ruling, 2026-10-18). Search open issues for the functions and files the diff changes (`gh issue list --search "<name>" --limit 1000`, again with no `in:` qualifier), and judge each hit as still live or fixed. An issue the diff fixes is closed by reference (`Fixes #N`) or, found at merge, closed with the commit named. Report each issue the merge closed beyond the PR's `Fixes` list, or that there was none.

**Before closing an issue, or opening a PR for it**, read the *original* issue, not the commit messages: check every
acceptance criterion, answer every discussion point, confirm every subtask, and record any deviation in the issue before
closing it.

### Version-bump checklist
In a single commit:
1. `pyproject.toml` — `version = "X.Y.Z"` + inline `# vX.Y.Z: <one-line scope>`.
2. `CHANGELOG.md` — collate the `changelog.d/` fragments into a new `## [X.Y.Z] - YYYY-MM-DD` section: `python scripts/collate_changelog.py --version X.Y.Z --date $(date +%F)`, paste it under the new heading, then `git rm changelog.d/*.md` (keep the README).
3. `scripts/citation_baseline.json` — re-record it: `python scripts/check_citations.py --write-baseline`. Step 2 moves `changelog.d/` prose into `CHANGELOG.md`, which the citation ratchet exempts, so **both its pins fire on a correct release**. This is mechanical and expected; the gate says so in its own message.

Do **not** edit: `mfgarchon/utils/version.py` (reads `importlib.metadata`; `mfgarchon/__init__.py` re-exports it as
`__version__`), backend version reporting (external libs), historical version notes in docstrings. Sanity check:
`grep -rn "^version =\|^__version__ =" pyproject.toml mfgarchon/` — only the `version =` line of `pyproject.toml`
should change.

### Pre-commit / pre-merge checks
```bash
pytest tests/unit/test_affected_module.py            # iterate on the affected module
./scripts/local_ci.sh --fast                         # lint/format/ratchet only — this is the one you run
./scripts/local_ci.sh                                # THE GATE — the pre-push hook runs this
./scripts/local_ci.sh --release                      # the gate with @slow; every slow: oracle target must pass — at a version bump
ruff check mfgarchon/affected_module.py && ruff format --check mfgarchon/affected_module.py
mypy mfgarchon/affected_module.py
```
**Do not run the full gate by hand before pushing — the `pre-push` hook runs it.** Running it manually and then pushing
pays for it twice, and the second run is the one that decides. After every edit, `ruff check --fix … && ruff format …`
or `./scripts/local_ci.sh --fast`, and the test files you touched, by path; when behaviour could have changed, the
blast radius **by path**, not by `-k` name match; at the boundary, **`git push`**, and the hook runs the gate once. Run
it by hand only to *read* its diagnostics (discrimination fraction, capability baseline, fail-fast counts), and then
push with `--no-verify` only if the working tree has not moved since.

Between fix rounds, push, so the hook runs the gate, and run what the fix's reach touches and the red runs for the tests the round adds. The second stack (main's `.venv`, beside `mfg_env`) and a repeated fuzz run once, when a review returns MERGE-OK; a failure there that does not reproduce at the base sha is a Blocker, and one that does goes through *Before filing an issue*. Logic a correction adds still gets its own fuzz before the next review.

**Ruff is pinned** (reproducible formatting, no surprise CI failures). Update it by hand, with
`python scripts/update_ruff_version.py --update`.

**Set `MFG_PYTHON`; the gate binds `PYTHONPATH` itself** (#2154). `MFG_PYTHON` is **not optional when a virtualenv is
active**, because the gate's `CANDIDATES` try `python` and `python3` on `PATH` before `mfg_env`.

**Do not give a worktree its own virtualenv.** An activated venv satisfies the gate's probe in full, so nothing about the
selection looks wrong while it runs the wrong toolchain. `uv sync` reproduces the project's resolved set; ruff is not
in it and has one owner: `uv pip install "ruff==$(python scripts/update_ruff_version.py --print-current)"`. Treat the
gate's `WARN ruff <version> ran, but .pre-commit-config.yaml pins <version>` as a refusal.

`local_ci.sh` runs `-n auto` (xdist parallel) and skips `slow`. If you invoke pytest by hand, match that: a bare
`pytest tests/` is *serial* and includes `@slow`, which takes **hours** (not a hang — Issue #1522). The per-test
`timeout` in `pytest.ini` (pytest-timeout) is the safety net for a genuine infinite loop.

**CI shape — the full suite runs LOCALLY, not on GitHub:**

| Tier | What | Where |
|:-----|:-----|:------|
| Gate (authoritative) | fail-fast ratchet, capability matrix, test count (cannot run unless every test module imports), full suite (CI marker set, `-n auto`, no coverage) | **local**, `./scripts/local_ci.sh` |
| Release gate | the gate with `@slow` included; every `slow:` target of `scripts/oracle_pins.txt` must pass in that run; refuses before any check unless `cvxpy` and `gmsh` import; prints the commit and whether the tree is clean; skips the warning ratchet | **local**, `./scripts/local_ci.sh --release`, once at a version bump's commit, beside the regular gate on the same commit |
| PR checks | syntax, ruff format+lint, fail-fast ratchet, imports, **smoke subset** (`test_core` + `test_backends`) | GitHub `ci.yml` |
| Backstop | full suite **incl. `@slow`**, excluding `@manual`; plus the capability matrix + its self-test | GitHub `nightly.yml` |
| Release | full suite incl. `@slow`, excluding `@manual`, with coverage | GitHub `ci.yml` on `release` |

**The consequence you must not forget:** a GitHub-green PR has NOT had its tests run. The gate is `scripts/local_ci.sh`, run by the pre-push hook; state its result in the PR. A regression outside `test_core`/`test_backends` will otherwise reach `main` and only surface in nightly.

---

## Documentation

### Three-tier policy

| Content | Location |
|---------|----------|
| User docs (tutorials, guides, API) | `docs/user/` (public) |
| Theory & design, architecture, roadmaps | **Joplin MFG notebook** (private) |
| Development guides (coding style, CI/CD, tooling) | `mfg-research/docs/archon-notes/development/` |
| Research notes (experiments, analysis) | `mfg-research/docs/`, `experiments/*/docs/` |
| Completed/historical | `mfg-research/docs/archon-notes/archive/` |

Never create `docs/theory|development|architecture/` in mfgarchon; never put internal planning or theory in the public
repo; never create markdown design docs in repos — use Joplin. Cross-repo: design in Joplin → GitHub issue → implement
with issue ref → update user docs if user-facing → bidirectional-link Joplin + issue. The division between Joplin and
archon-notes, and plans with their naming, status prefixes and lifecycle, are the Joplin Dev `[Principle]` note
"Joplin MFG vs archon-notes — doc division of labor"; do not start a second cross-Plan roadmap. Write a summary
document only at phase completion, a milestone or an investigation's conclusion, and **ask first**.
