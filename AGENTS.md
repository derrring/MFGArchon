# MFGArchon project instructions

`AGENTS.md` is this repository's authoritative project guidance. `CLAUDE.md` is only a
compatibility symlink to the same bytes. Cross-project guidance may be supplied by the host, but
project facts, rulings, and operating procedures are owned here and must not depend on a central
project manifest. Keep incident evidence in this repository's issues, docs, code, tests, or git
history. Record a separately generalized cross-project lesson outside the repository only when it
remains true after the MFGArchon-specific names and facts are removed.

---

## 🎯 Repository Mission & Scope ⚠️ CRITICAL

### MFGArchon: Public Infrastructure Package
Production-ready infrastructure for Mean Field Games research and applications.

**Scope**: ✅ core infrastructure (solvers, backends, config, geometry, visualization); ✅ classical numerical algorithms (FDM, FEM, GFDM); ⛔ the neural and RL families (DGM, PINN, Actor-Critic, PPO) are **out of scope as code (deleted); the direction stays open** — see the next section; ✅ standard examples (LQ, crowd motion, traffic flow, tutorials).

### `alg/neural/` and `alg/reinforcement/` were deleted, not frozen

They are gone: designed before the geometry and boundary-condition layer this library is built
on, they had no seam to make them BC-aware. The gap was architectural, not a set of defects to patch.

Git history is the archive, the same reasoning that removed `archive/` in #1710. If either
paradigm returns, it returns designed around the geometry/BC layer rather than beside it.

### MFG-Research: Private Research Repository
Novel/experimental algorithms, unpublished methods. **Key principle**: MFG-Research **imports** MFGArchon but **never modifies** it.

### Decision criteria

| Criterion | MFGArchon (Public) | MFG-Research (Private) |
|:----------|:-----------------|:-----------------------|
| Maturity | Production-ready, tested | Experimental |
| Publication | Published methods | Unpublished |
| Stability | Pre-1.0; breaking changes ship as changelog fragments | Breaking changes OK |
| Documentation | Comprehensive | Minimal |
| Testing | Admitted tests only (§ *Admission*) | Exploratory |

**Migration (research → infra)**: when research matures — verify it by a run that would go red if it were wrong and commit only what § *Admission* admits, write docs, ensure API consistency, open a PR in MFGArchon.

### Bug fixes from research ⚠️ CRITICAL
Before modifying MFGArchon for a bug found in mfg-research:
1. GitHub issue with quantified validation evidence — anchored so it does not expire (§ *Closing out a fix*).
2. Standalone validation experiment in mfg-research demonstrating the fix.
3. Discussion + approval of approach.
4. Reference the validation experiment in code comments:
```python
# Issue #542 fix. Validated in:
# mfg-research/experiments/crowd_evacuation_2d/runners/exp14b_fdm_bc_fix_validation.py
```
Keep changes minimal + focused; no legacy fallbacks (use mature utilities directly); run tests before and after; verify by re-running the research experiment.

---

## 🏗️ Repository Structure

**Top-level**: `mfgarchon/` (package), `tests/`, `benchmarks/`, `examples/` (`basic/ advanced/ applications/ tutorials/ validation/ outputs/`), `scripts/`, `changelog.d/`, `docs/`. There is no `archive/`: git history is the archive (#1710).

**Package** (`mfgarchon/`): `alg/ backends/ config/ core/ extensions/ factory/ geometry/ operators/ types/ utils/ visualization/`.

### Layers ⚠️ (user ruling, 2026-11-10; #2938)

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

## 🎨 MFGArchon-specific conventions

### Primary API pattern
The domain model **is** the API (kernel scope discipline: no premature convenience/factory explosion — wrappers wait until post-1.0):
```python
problem = MFGProblem(...)
result = problem.solve()                                     # Auto Mode
result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)    # Safe Mode: pick the scheme
result = problem.solve(hjb_solver=hjb, fp_solver=fp)         # Expert Mode: bring your own pair
result = problem.solve(max_iterations=200, tolerance=1e-8)   # explicit params, not magic "mode=" strings
```
There is no factory to reach for.

No interface is fixed for v1.0 yet, so user-facing text does not call any constructor form "the v1.0 API" (user ruling, 2026-10-12). `MFGProblem(model=Model(...), domain=..., conditions=Conditions(...))` is "the model/domain/conditions form", and `MFGProblem(geometry=, components=, ...)` is "the components= form".

### Naming a parameter (user ruling, 2026-12-14)
A qualifier that changes the kind of the object goes first: `terminal_coupling` is $G[m(T)]$, an object of its own and not the running coupling taken at $T$, and `conditional_terminal_cost` is a terminal cost that takes $\theta$. A qualifier written as a subscript goes after its object: a time or a place of a symbol of the problem (`m_initial` for $m_0$, `u_terminal` for $u_T$, `theta_initial`), and max, min, mean, rel or tol, abbreviated or spelled out, on any object, even where it changes the object's kind (`kappa_max` for $\kappa_{\max}$, `cfl_max`, `stagnation_tol`). A name in words whose qualifier only places the object, such as `initial_guess`, is not ruled. These clauses govern a name the library does not yet declare; a new declaration of a name it already declares keeps that name. An existing name that reads against them, such as `max_iterations`, is renamed only on the user's ruling for that name, in one PR that renames every declaration of it (§ *Removal before 1.0*). A family of descriptions of the game given per value of the common noise $\theta$ goes into the existing `hamiltonian=` or `lagrangian=`, as a type that says it is a family, and takes no parameter of its own: two parameters stating one description are two owners of it (§ *Local patches are the anti-pattern*).

### Import style
```python
from mfgarchon import MFGProblem, BoundaryConditions
from mfgarchon.types import NumericalScheme
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging
```

### Mathematical typesetting & emoji
There is no local override to the host's cross-project typography rules. Project notation is `u(t,x)`, `m(t,x)`.

### Physics conventions → `docs/user/CONVENTIONS.md`
The library's conventions are stated in `docs/user/CONVENTIONS.md` and only there; this file does not
restate them. Cite a rule by its section name, never by line number. The sections a code change most
often needs: *The HJB equation, and the sign of every term in it*; *Hamiltonian and Lagrangian* (one
drift owner, and what the FP solver receives); *Volatility and diffusion* (the kinds, the per-solver
table, the one converter); *Callable signatures*; *Arrays, grids and time*. Where the code does not yet
meet a convention, the file says so and points at the tracking issue; #2429 collects them.

### The library does not repair data ⚠️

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

### File-path anchoring ⚠️ CRITICAL
Anchor output paths to **project root**, never CWD: ✅ `Path(__file__).resolve().parent.parent / "results"` or `${hydra:runtime.cwd}/results`; ❌ `Path("results")` / `os.getcwd()` (recursive nesting under `cd`).

---

## 🧪 Testing — repo strategy

### Admission ⚠️ — a test earns its place before it is written (#2227)

Before a stable version, write few tests; a necessary oracle is exempt (user ruling, 2026-09-10).

**Verifying a change and committing a test are two acts** (user ruling, 2026-12-10). Every change other
than to prose alone (this file, text under `docs/`, a changelog fragment, a comment) is verified by a run that would go red if the change were wrong, and that run goes into the evidence
comment with its command and sha; a fix whose symptom cannot be reproduced closes instead under
*Known pin gaps* (§ *Closing out a fix*). A committed test is
one every later change must pass, so before 1.0 a test is committed only in the four classes below.
For each assertion, name the change that would turn it red, and ask whether that change is a defect
or a redesign. A rename, a moved owner, a narrowed input contract, a reworded message and a
reorganised call path are redesigns, and an assertion that only a redesign turns red pins the
arrangement.

**Do not write a test because a change "should have one".** Most of this suite was deleted for being
unauditable; adding to it casually is how it got there.

**A new test must be one of these, and the PR says which:**

1. **It pins a silent wrong result.** A regression it names would give a wrong result without an
   error, and under that regression the test's own assertion turns red while the committed oracles
   stay green (user ruling, 2026-12-10). A mutation the library does not refuse is such a regression.
   `scripts/discrimination_killmatrix.json` maps node ID → mutations killed, over the non-`slow`
   selection only: a kill there is a candidate, confirmed by running the test under the mutation (its
   `old`→`new` in `MUTATIONS`, `scripts/test_discrimination.py`, applied in a detached worktree) and
   reading its own assertion fail: the traceback's last frame is an `assert` in the test or
   `DID NOT RAISE`, and one under `mfgarchon/` is not a kill. Whether the committed oracles stay green
   is read from a run, under the mutation, of every test the mutated code reaches, `slow` ones
   included, with that selection's command in the evidence comment: the committed oracles are the
   class-2 tests, wherever they live, and each test other than the one under judgement that goes red,
   by its assertion or by an error, is read for whether it is one (user ruling, 2026-12-13, #3088
   comment 7666788044). A red that is the library refusing the mutated configuration on that test's
   own input does not count against the test under judgement. A selection drawn from per-test
   coverage contexts cannot see, or credits to the first test only, code that runs once per process:
   at import, at class definition, or into a cache; for such code the run takes every test. A worker
   that dies can take other workers' contexts with it, so before a selection is read, every test the
   run held has a context or has been run again in a process that did not die, and the data holds a
   context for a test known to reach the mutated code. A refusal test is in
   this class when its input would give a wrong result without an error once every refusal on its
   route lets it through, with the fallback a refusal replaced running in its place where the
   repository records one (user ruling, 2026-12-11), and so is a pin that item 4 of § *Local patches
   are the anti-pattern* commits. A row whose input carries a second defect besides the one the
   refusal test names is not in this class; the test is in it through a row whose input carries the
   named defect alone, a case of a loop over inputs counting as a row, or, at an edit, through a
   replaced input, which owes the red run. **A confirmed kill of a mutation no committed oracle turns red under is evidence FOR keeping a test; the matrix's complement is not a delete-list.** The
   kill-matrix sweep validates this ground and only this one, while a test earns its place on any of the four
   here, so the zero-killer set is full of classes 2–4 that are invisible to it. `test_discrimination_ratchet.py`
   must be subtracted from any such count: `--ignore={SELF_TESTS}` removes it from every run, because it
   fails under *every* mutation and would add +1 to every kill count. Deleting on a zero count is the
   error #1715 and #1901 already record.

   **A kill counts only when the test's own assertion turns red.** A mutation the library refuses
   while a problem is built is killed by every test that builds one: #2901's consistency check
   refuses `optimal_control_sign` that way, for the costs it checks. The matrix records every
   `FAILED` or `ERROR` node, and every test of a module that fails to collect, as a kill
   (`_FAILED` and `killed = set(run.failed)` in `scripts/test_discrimination.py`), so it cannot tell
   the two apart. A kill that admits a test is confirmed by running the test under the mutation and
   reading its own assertion fail. A `match=` that misses on a refusal that still raises, or an exact
   comparison that differs by rounding, is not the property failing either.

   **Kill count is a property column, not a criterion**, neither sufficient nor necessary. Not
   sufficient: a test can kill a mutation incidentally while pinning nothing it claims. Not necessary,
   and this is the direction that is invisible: the mutations are a **fixed, small alphabet**
   (`MUTATIONS` declares them and `test_the_mutation_list_matches_the_parametrisation` owns the count),
   so a test pinning a convention outside it reads zero however sharp it is.

   **And every count is over `tests` under `scripts/ci_markers.txt`, a selection whose complement is
   not merely unmeasured but unmeasurable by this instrument.** The excluded set is disproportionately
   the oracles, because value correlates with runtime, runtime with `slow`, and `slow` with exclusion.

   A cost quoted over the excluded tests takes numerator and denominator from the same set. A run over
   part of the set gives no per-test figure, and does not license widening the marker filter.

   So `kill_count: 2` means two defenders *in that selection*, and the marker filter is not a knob
   that could be widened. Re-running the kill-matrix sweep is not the price of
   admission, so re-measure only when adding a mutation. It leaves mutations in the tree when killed
   (#1849, #2229), and it is **expensive**. Derive its current cost, which is a property of the file
   beside it:

   ```bash
   "$MFG_PYTHON" -c "import json; d = json.load(open('scripts/discrimination_killmatrix.json')); print((d['baseline_seconds'] + sum(m['seconds'] for m in d['mutations'].values())) / 60)"
   ```

   ⚠️ **Run it in a detached worktree or the kills are fake.** The script mutates the checkout in
   place (`REPO = Path(__file__).resolve().parent.parent`) and its own docstring records #1677 — a
   run that leaves the *original* module imported gives all-zero kills that read as "nothing
   discriminates". Both `.venv` and `mfg_env` editable-install `mfgarchon` to the main checkout, so
   that is the tree an import can fall back to. Setuptools *appends* `_EditableFinder` to
   `sys.meta_path`, after `PathFinder`, so under `-c` and `-m`, which both put cwd on `sys.path`, a
   `cd <worktree>` alone resolves `mfgarchon` to the worktree with no `PYTHONPATH`. **Not under script
   form**: `python scripts/foo.py` puts the *script's* directory on `sys.path[0]` and never cwd, and the
   import then falls through to the editable install. Bind `PYTHONPATH` because of that asymmetry, and
   because `_assert_import_is_the_mutated_tree` in `scripts/test_discrimination.py` then *confirms* the
   tree rather than you assuming it. The recipe:

   ```bash
   git worktree add --detach /tmp/wt-discrim <sha>
   cd /tmp/wt-discrim && PYTHONPATH=/tmp/wt-discrim "$MFG_PYTHON" scripts/test_discrimination.py \
       --json scripts/discrimination_killmatrix.json \
       --write-baseline scripts/discrimination_baseline.json
   ```

   Before recording, compare the sweep's kill lists with the latest `kill-matrix-shard-*` artifacts of
   `discrimination.yml` (kept 90 days), and remove by script any pair the runner cannot fire, since
   `$MFG_PYTHON` holds backends the runner does not install.

   Write **both** files from the one run: `--write-baseline` alone leaves the matrix at the old run,
   which the script says in its own error message.

   **The two JSONs land inside the worktree, so copy them back and tear it down** — neither is
   automatic, and a worktree `git status` cannot see:

   ```bash
   cp /tmp/wt-discrim/scripts/discrimination_killmatrix.json scripts/ \
     && cp /tmp/wt-discrim/scripts/discrimination_baseline.json scripts/ \
     && git worktree remove --force /tmp/wt-discrim && git worktree prune
   ```

   `--force` is **required**, not a convenience: the sweep leaves mutations in the tree when killed,
   so the worktree is dirty by construction and plain `git worktree remove` refuses it every time. The
   `&&` chain is what makes that safe: `--force` deletes the only copy of a long measurement, so a
   failed `cp` must not reach it. The `cp` clobbers silently, so check `git status` afterwards
   rather than assuming you were the only writer.

   And **do not let two sessions write these files**: they are one artifact pair recorded by one run,
   `git status` shows no sign of another checkout mid-sweep, and the second writer silently wins.

   A PR that deletes a test the matrix credits removes, by script, that test's node ID from the
   matrix's `killed_by` and from each mutation's `killed` list, lowers each such mutation's
   `kill_count` in both files by the number removed, and changes nothing else, `_measured_at`
   included; the edit-time list below says how its body lists the credits. A deletion that would
   bring a `kill_count` to 0 removes a mutation's only credited node, and is made only with the
   user's agreement, or in the suite sweep with the approving session's (the held deletions below;
   user ruling, 2026-12-14); once it is agreed, that mutation's `status` becomes `UNCOVERED` in both files and
   the mutation joins the matrix's `uncovered`.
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
  an error, is judged by class 1 instead, and stays where, under that regression, its own assertion
  turns red while the committed oracles stay green (user ruling, 2026-12-13).

**For each test it commits or updates, the PR body states** its class above and the source of its
expected value, and the evidence comment holds the run that turned its assertion red, under the
defect it names or with the property it claims broken. Updating a test commits it again, except a
correction to its text alone (§ *Local patches are the anti-pattern*), which owes no red run. A review's
findings are what the change is verified against, not a list of tests to commit.

**The number of committed tests is held to a baseline** (user ruling, 2026-12-16, #3088 comment
7766837309). `scripts/check_test_count.py`, in `scripts/local_ci.sh`, fails when the test functions or
the collected nodes differ in number from `scripts/test_count_baseline.json`, and the gate cannot run
when a test module skips at import. A PR whose change moves either number records it in its own diff
(`--write-baseline`), whether it adds or deletes tests or adds a value a test is parametrized over.
A test swapped for another leaves the count equal, so the review reads every test the diff adds or
changes rather than the number, and checks each against the four classes. A test the PR commits or
updates whose class, source or red run the paragraph above does not find in the body and its
evidence comment is deleted before merge, as a must-fix (§ *Review before merge*); one the held
deletions (below) or § *Removal before 1.0* keep goes to the user instead. A PR's own gate run
prints its change in functions and nodes against the merge base, and at each merge the approving
session records the change its baseline diff makes. When two PRs merged in a row have each raised
the functions or the nodes, a third that raises either goes back to the user before it merges; a
merge that raises neither ends the row.

**A refusal test asserts that the input is refused, through the exception class the refusal raises
and not a broader one, and which input the message names, by a token a reader can grep for.** It
does not assert the message's wording. A check that executes the advice a message gives is not a
wording assertion, and it stays (user ruling, 2026-12-11), though the suite sweep keeps it only with a
class and its evidence (user ruling, 2026-12-16). An empirical claim that a library message makes with
no source is removed from the message (user ruling, 2026-12-11). The token is one absent from whatever the input
raises once every refusal of the defect the test names is removed from its route. Where there is no
such token, because the input offers nothing to name (an empty call) or what still raises names it
in the same words, the exception class alone is asserted, provided nothing of that class is raised
once those refusals are removed, and the PR body says why. Where something of that class is still
raised, either the input carries a second defect, and class 1's sentence on a second defect decides
it, or Python refuses the input without the library, and the test is not in class 1 through that
input. A verdict label
an instrument prints, an enumerated status, or a number the test computes and a message carries is a
value, not wording.

**An existing test is judged when a change touches it, assertion by assertion, and row by row for a
parametrized test or a loop over inputs.** A change touches a test when it forces an edit to it, and
also when it edits a fixture or helper the test reads so that a value the test receives from it, or
what an assertion inside it checks, changes; an edit that changes neither, such as a refactor that
hands every reader the same values, touches no reader through the fixture or helper (user ruling,
2026-12-13). A reader whose own text such an edit forces to change, as a rename does, is touched by
that forced edit. What a test receives from a fixture or helper is what its assertions read from
it: from a dict of allowances that a scan takes as its default, the site list the scan returns,
filtered as the test filters it (user ruling, 2026-12-13). A touched test is judged as follows:
- an assertion on a name, a signature, a message's wording or a call path that the change turned red
  is deleted, not updated, unless it is in one of the four classes;
- an assertion on a value that the change turned red is a changed result, and the change is wrong
  until its evidence shows the result was meant to change. Then the assertion is updated if it is
  itself in one of the four classes, its expected value having a source outside the library or its
  regression named, and deleted if not. A value captured from the library's own output, such as a
  table of measured errors recorded at a sha, is not re-captured: it is deleted;
- a fixture or a call in the test's own text that the change broke is updated, since the test's
  subject did not move; the test is then updated, owes its class and red run like any updated test
  (above), and is deleted if no assertion of it is in one of the four classes. A test the change
  touches through a fixture or helper it reads, outside its own text, is judged as an updated one
  (user ruling, 2026-12-13);
- an updated assertion owes the red run a committed one owes. One whose red run cannot be produced
  passes when the library is wrong, and is deleted;
- where a change touches two tests that pin one property, the covered one goes; the one whose
  expected value has a source outside the library stays, and failing that, the cheaper one (user
  ruling, 2026-12-11);
- the test stays while an assertion in one of the four classes remains. The PR body lists each
  assertion it deletes, each row it deletes by its node ID or, in a loop, by its value, and each test
  it deletes whole, with the
  mutations the kill matrix credits to its test, each confirmed or refuted by running it as class 1
  says, or says there were none.

**An assertion that another assertion the test keeps, by whichever rule keeps it, reads through** — a
count of the recorded calls its values come from, the table a one-owner check reads, a precondition
that lets the kept assertion fail (a shape or convergence check before an oracle), a check that the
input reaches the path the kept assertion pins, a non-vacuity guard, a refusal test's no-raise
control — is judged with that assertion and not alone, at an edit and in the suite sweep: it is
updated, or deleted together with the assertions that read through it.

A deletion, at an edit or in the suite sweep, that leaves an input, a door, a branch, a confirmed
defect or a named rival that the deleted test names, in its name, docstring, parameters or asserted
values, with no remaining test naming it lists that under the body's *Known pin gaps* as having no
oracle yet, with the issue that records it; one that makes a
`scripts/oracle_pins.txt` claim false corrects the claim. Before a test, helper or fixture is
deleted, the PR searches the tracked tree, and the open issues with their comments, for its name,
and for its file's stem when the file goes; the kill-matrix files are left to class 1's paragraph on
them. A tracked file that reads or names it, a sentence under `docs/` included, is corrected in the
PR or keeps it, an open issue that relies on it gets a comment, and the body lists each hit that
reads or names it, with what was done. A name private to its module is searched in that module,
and in the module's importers when the file goes. A target of `scripts/oracle_pins.txt` or any
test or row inside one, a test or test file an open issue names as evidence, as a reproducer or as
a thing to keep, and a mutation's only credited node (class 1's paragraph on the kill matrix) are
not deleted without the user (the held deletions), whichever rule would delete them, and the PR body
lists them. In the suite sweep (#3088) the approving session decides them in the user's place, and
the PR body lists each deletion with the rule that deletes it (user ruling, 2026-12-14). There an
oracle target is judged too: its reference has a source, a closed form that solves the stated
problem with its boundary conditions, a published result or a convergence order; its tolerance
follows from that source, or is a named rival's measured error over a stated factor, as for a
recorded level band above; and it goes red under the defect it is said to catch. One that fails any
of the three is deleted, its part in `scripts/oracle_pins.txt` returns to `-` under a comment naming
the reason, and #2512 gets a comment, since its count moves. An issue whose recorded user ruling
orders the deletion, or one filed for a skip (below), does not hold the test.

**The suite sweep**, before 1.0, keeps an assertion only when it is in one of the four classes and its
evidence is shown, and deletes every other (user ruling, 2026-12-16, #3088 comment 7764818191). That
rule does not reach a held deletion the approving session keeps (above), a class-1 claim whose test
names an open issue, or a one-owner scan (both below). The sweep deletes nothing in a test or row that
loads a problem in a layout an earlier version saved, these being the tests of the pickle layout
migrations (§ *Removal before 1.0*), and nothing in `tests/unit/test_docstring_examples_2346.py` or
`tests/unit/test_geometry/test_tensor_grid_docstring_examples.py` until #2346 settles where they
belong (user rulings, 2026-12-11, #3088 comment 7615370272, and 2026-12-16, comments 7767044465 and
7767282390). It
judges assertion by assertion, and row by row for a parametrized test or
a loop over inputs: each row or case stays only with its own class and evidence. An assertion in either
of two layers is deleted without a run, except where a form above sends it to the four classes (user
ruling, 2026-12-10, adopting the two layers the approving session proposed):
- never committed at any stage: the forms listed above;
- not committed before 1.0: an assertion on a message's wording, on which internal function was
  called, or through a patched private function; a source scan with an exemption list, other than a
one-owner scan (below); a one-off
  before/after comparison kept as a test.

Any other assertion stays only with its evidence:
- class 1: a run in which the test's own assertion turns red under the regression it names, for a
  fixed defect with its fix removed and for a refusal test with every refusal on its route removed,
  while the committed oracles stay green as class 1 says. A class-1 claim with no such run is deleted,
  unless the test names an issue that is open at the sha the evidence runs are made at (user ruling,
  2026-12-16). The regression is the claim's own, so a test the kill matrix credits with nothing is not
  thereby without a run;
- class 2: the three readings of an oracle target above (user ruling, 2026-12-16);
- classes 3 and 4: what their definitions name, the defect's issue for a pin and the instrument for a
  guard.

Of two tests that the sweep keeps by their class and evidence, neither of them among the exceptions
above, and that its runs turn red under exactly the same mutations, at least one, one goes, as at an edit: the one whose expected value has a
source outside the library stays, and failing that, the cheaper one. Two rows or cases of one test are judged the same
way, once each has been judged for its own class (user rulings, 2026-12-16). Each sweep PR's evidence
comments list each assertion or row it keeps, with its class and its evidence, or with the rule that
keeps it without one. A test left with no
assertion is deleted whole, with any fixture or helper that only deleted tests used. A class-1
refusal test that matches the message's wording is rewritten to the refusal-test form above (the
exception class and a token), not deleted. An unconditionally skipped test is deleted; where its
skip records a suspected defect, an issue is filed first (user ruling, 2026-12-11). The suite sweep
only deletes: it changes no test's input and tightens no tolerance, which wait for a change that
touches the test (user ruling, 2026-12-11); what touches a test is
said before the edit-time list. The sweep's exceptions are three: the band replacement of the
never-committed forms (user ruling, 2026-12-11); the refusal-test rewrite above; and moving a
marker that takes tests out of a gate tier to the narrowest scope that needs it (user ruling,
2026-12-13, for the last two). Deleting a row, or a case of a loop over inputs, is a deletion and
not a change of input, and the corrections a deletion owes (above) are not changes to a test. An
assertion inside a fixture or helper, or a row that a fixture's parameters give, belongs to every
test that reads it, and is deleted only where the judgement of each of those tests deletes it. A
deletion made under § *Admission*, at an edit or in the suite sweep, touches no other test, and
neither do the corrections it owes.

**A one-owner scan** is an assertion that reads `mfgarchon/` source and fails when a place other than
the owner decides a fact, whatever its file is called; the other assertions in its file are judged
like any other. It is deleted only once its fact is held by guarantee 1 or 2 of § *Local patches are
the anti-pattern*, item 4; where only the scan holds it, an issue moving the fact to one of them is
filed first, and the scan stays until that issue closes (user ruling, 2026-12-10). This paragraph,
and not the suite sweep or the edit-time list, decides such a scan (user ruling, 2026-12-16). A change that edits it deletes the allowance
of each member it removes and follows what it renames or moves. It adds no allowance unless a
partial-fix admission of that section covers the place, and adds or moves no exclusion unless the
plan approver rules that the place is not a member (item 2); the PR body names which. In place of a class, the PR body names this rule and the issue that holds the fact, and
the evidence comment holds the scan's run at the head and on one planted decider.

The sweep's PRs go by area, and the kill matrix is re-recorded
once, after the last.

**Three questions, three sections. None overrules another.**

| question | answered by |
|---|---|
| what does a **fix** end with? | § *Closing out a fix* — and *"there is no oracle for this yet"* plus a filed issue is an accepted close-out that writes **no test**, with the symptom's run where it can be reproduced |
| does a proposed **test** earn its place? | here |
| **where** does an admitted test live? | the table below, under this same `##`. It says which *kind* a thing gets **if** a test is written; it does not oblige one |

This section and § *Closing out a fix* differ in order and in membership. A happy-path run that
went red with the fix reverted can be an honest way to **close** a fix, recorded and saying what it
would not catch; it is not a reason to **add** a test, and it is never committed. Committing a test for it
anyway is the moment to file the "no oracle yet" issue instead.

**"Which convention does it defend" is a question, not a lookup.** The Joplin `[Principle]
Conventions Index` and the mutations in `scripts/discrimination_baseline.json` are nearly disjoint (#2227),
and neither is the list. A test defending something on neither is admissible under class 1 or 2 on its
own merits. The index is a private Joplin note that a reader outside this machine cannot open, so state
the convention in the test rather than cite the index.

**Nothing here licenses deleting a test on a count.** The deletable sets are the structurally
tautological one, found by **reading**, the assertions an edit's judgement deletes, and what the
suite sweep deletes (above); inert-by-counting is a different set, and #1715 records five
genuine cross-path pins inside it. The four classes are judgements: apply them by reading the candidate, and for class 1 by running
it under its regression, never by matching a keyword.

Cross-project testing discipline governs what a change's verification covers (edge/stress/failure cases, "coverage = paths whose failure you'd catch"); § *Admission* decides what of it is committed. This section governs **where** an admitted test lives — a hybrid approach for research code that evolves fast:

- **Unit tests (`tests/unit`, `tests/integration`)** — public APIs (`problem.solve()`), core infra (config/problem/result/backend), numerical correctness that must not regress. They run in the local gate on every push, and on GitHub in the smoke subset, `python-compat.yml`, `discrimination.yml`, nightly and release.
- **Examples (`examples/`)** — complete user workflows, not quick algorithm testing.
- **No `if __name__ == "__main__":` block in a library module.** The CLI entry point `utils/cli.py` is the one exception.

| Code type | Test type |
|:----------|:----------|
| `problem.solve()`, config system | Unit |
| New HJB/FP solver | Unit: one oracle (an exact or manufactured solution) |
| Visualization | An example in `examples/` |
| Utility function | Unit |

### The dimension must be able to express the property under test ⚠️

Not "prefer 2D" and not "1D is cheaper". The rule is that **a test in a dimension that cannot
express the property is not a weak test — it cannot fail at all**, and it reads exactly like a
passing one.

- **Needs d ≥ 2**: anything involving a normal/tangential decomposition, an axis pairing, a corner,
  a transpose, or anisotropy. A 1D wall's normal is always the coordinate axis and there is no
  tangential component, so a scheme that mishandles the tangential part passes 1D by construction.
  Note the scope: d ≥ 2 is **necessary** for these, not sufficient.
- **Fully expressed in d = 1**: sign conventions, time-stepping order, convergence criteria, scalar
  contracts, source-term plumbing. Here 2D buys runtime and nothing else.

**The discriminator is measurable, so do not argue it.** Write a mutation that breaks the property,
run it in 1D, and read the difference.

**`max|diff| = 0` in 1D means a test § *Admission* admits must go up a dimension. It does not mean going up is
sufficient.** A 2D fixture that is symmetric in the relevant variable cannot express a defect in
that variable either, and it looks exactly as healthy as one that can.

Two things make a fixture able to separate a defect from its absence: a half-period wavenumber, so the mirror
ghost and the periodic ghost stop coinciding; and an asymmetry between the axes, so transposing the
field is detectable. Neither is about dimension. **The question is never "is this 2D" — it is "can this fixture express the defect",
and dimension is only the first thing that can make the answer no.**

The burden runs both ways: a 2D test whose 1D reduction separates the same mutants owes its runtime
an explanation, and a test of a directional property — in any dimension — owes a mutant showing it
can fail.

This is the cross-project "non-discriminating test data" rule applied to dimension — the same shape
as a uniform density that cannot separate a gradient-form bug from a correct scheme.

### Capturing a log record in a test ⚠️

Use the **`mfg_caplog`** fixture (`tests/conftest.py`), never plain `caplog`. `MFGLogger` sets
`propagate = False` (`logger.py:211`), so whether `caplog` sees an mfgarchon record differs by
pytest version, and the two in use here — the gate interpreter's and the one `uv run --group dev`
resolves — disagree. `mfg_caplog` removes the dependence.

```python
def test_the_drift_is_reported(mfg_caplog):
    with mfg_caplog.at_level(logging.WARNING, logger="mfgarchon.alg....fp_gfdm"):
        solver.solve_fp_system(m0, drift)
    assert mfg_caplog.messages  # or .records for the LogRecord itself
```

`logger=` is required — there is no root to fall back to, and the no-argument form would capture
nothing silently.

**A *wrong* name is the same failure wearing a different face, and the fixture does not catch it.**
`assert not mfg_caplog.records` is satisfied by a typo exactly as it is by a solve that did not warn.
The discipline that catches it is at the call site: **pair every absence assertion with a presence
assertion on the same logger name**, so a typo fails the presence half loudly.

### Closing out a fix ⚠️ — name the oracle, or say there isn't one

"Add a test" is **not** the default close-out for a fix here. Most of this suite does not react when
the physics the library exists to get right is broken, and the conventions that are defended are
defended very unevenly.

**The current numbers are not written here, on purpose.** `./scripts/local_ci.sh` prints them beside
the suite result, with its own staleness flag when the suite has moved since the baseline was
recorded. A fraction copied into this file goes stale the day the mutation list or the suite moves.

**The same expiry governs a quantified claim in an issue; where the number is mandatory
(§ *Bug fixes from research*), so is the anchor.** Write it over something that cannot move — a
commit sha, a count over past commits, a published constant — or name the command that owns it.
A count of solvers that drop a source term expires on the next fix; the same sentence at a named sha
does not, and neither does a count of the tests one campaign added, which is quantified over history
rather than over the tree. That is the whole test: **a claim quantified over the current
tree drifts the moment someone fixes it; one quantified over immutable history cannot.** It also
runs backwards — read what an existing claim quantifies over and you know whether it has already
expired, without executing it.

The **title** carries this hardest, because it is what a reader takes without opening anything. When
a re-derivation moves the number, move the title with it in the same pass.

**Read the vector, not the fraction** — an aggregate over the whole suite cannot show a convention
held by two tests, which is the thing you would act on (#2148). Two cautions when you do:
`scripts/discrimination_baseline.json` holds the per-convention kill counts — the vector. The
distinct-test figure the gate prints is in `scripts/discrimination_killmatrix.json` and nowhere
else; summing the baseline's counts does not give it, because a test that kills several mutations is
counted in each.
**Inert is not the same as worthless.** The deletable sets are the **structurally tautological**
one, found by reading, the assertions § *Admission* deletes at an edit, and what its suite sweep
deletes; never the inert one,
found by counting (#1901, #1715).

So state which of these the fix ends with, in the PR body, in this order of preference:

1. **An external oracle** — a law the scheme must reproduce, computed independently of the scheme.
   Regime masses against `M(0) @ expm(Qt)`; an LQG analytic solution; a closed form. Cannot go
   tautological when the two paths are later consolidated, which is what kills agreement tests.
2. **A mutation-verified convention pin** — the mutation stated, with the run in which the pin's own
   assertion turned red under it. Unverified, a
   pin is a claim about discrimination with no measurement behind it. It is committed only where
   § *Admission* admits it; otherwise its run stays in the evidence comment.
3. **A capability cell** — when the question is "can this configuration solve at all". Deliberately
   fixed-size: the matrix must not grow with the library.
4. **A happy-path run that went red with the fix reverted** — recorded in the evidence comment and
   not committed, saying what it would not catch.

"There is no oracle for this yet" is an acceptable close-out and a fileable issue; for a fix whose symptom can be reproduced, that run, red at the base and green at the head, is still owed. A green suite is not evidence: independent review has found defects with the full local gate green (#1802).

Adding tests must be justified by a failure they discriminate, not by "should test more". Assert on
the relevant disagreement, not merely on validity; every defect above sat on a covered line.

**Each behaviour the change gives the library, as the PR body states it, meets a mutant** (user
ruling, 2026-11-26). Before review 1, and before the next review for a sentence a fix round adds: for
each sentence that says what the change makes the library do on some input, alter the code it
describes, in a detached worktree as § *Admission* runs the kill-matrix sweep, and name the test that turns red,
a `slow` one run by path included. The test is committed only when § *Admission* admits it, and otherwise stays in scratch with its
run in the evidence comment (user ruling, 2026-12-10). That comment holds its source, the mutant, and its
command and output under the mutant and at the head, with the sha. The body gives them as a table: the sentence, the
mutant, the test it turns red, and whether that test is committed. A
sentence that carries its own command and sha (a reach case, a fuzz result) is
evidence already, and this does not apply to it. A sentence with no red test goes under the body's
*Known pin gaps*: there is no oracle yet, with the issue that records it. That closes the sentence's row,
for a claimed fix too (§ *Review before merge*). The change still owes the run § *Admission* requires;
for a claimed fix with no oracle, that run is of the symptom the fix addresses, red at the base and
green at the head, wherever the symptom can be reproduced (user ruling, 2026-12-10). A named mutant catches what a
reviewer would otherwise find a round later.

---

## 🔧 Development workflow

A rule here states what to do and why. An incident, a measurement or a figure that supports it stays in the issue or pull request that holds it; a passage here that holds one is rewritten to its rule.

### Removal before 1.0 ⚠️ (user rulings, 2026-11-09)
Before 1.0 nothing is deprecated. A name, parameter, keyword or value the library no longer wants is deleted in the PR that replaces it, with a `removed` changelog fragment naming it and what replaces it. It is not kept behind a warning, an alias, a redirect, or a stub that raises.
- No `DeprecationWarning` or `PendingDeprecationWarning` is added, and no deprecation or retirement decorator. A retired name is not refused by name: Python's own `TypeError`, `AttributeError` or `ImportError` names it. The exception is a function that swallows unknown keywords (`**kwargs`): drop the `**kwargs` if no caller needs it; otherwise refuse the retired keyword by name, inline, and the PR says which.
- A symbol another of the user's repositories uses is deleted only on the user's ruling, and that repository's migration is the user's.
- The pickle layout migrations stay, and so do their tests, because a pickle saved by a released version may need to load before 1.0 (user ruling, 2026-12-11); nothing in § *Admission* deletes those tests.
- The `removed` fragment is the record, and git history is the archive.

The input contract is `docs/user/CONVENTIONS.md`. Code that reads a user's input accepts no form the contract does not name. A defect in reading a form is fixed by refusing it there, and widening the contract is the user's ruling, written there before the code.

This repository is pre-1.0: fix a cross-cutting defect at the highest owning abstraction and remove
the redundant path instead of preserving a local fork. Breaking changes accumulate as `changelog.d/` fragments (#1521) and ship in the current `v0.MINOR.x` patch line unless the
maintainer explicitly chooses a minor release; do not add compatibility shims for unreleased code.

### Local patches are the anti-pattern ⚠️ (user ruling, 2026-10-12; #2626)

The paragraph above states the target. A **local patch** fixes a defect where it was found while other members of its class remain, which that paragraph rules out. The level is chosen when the work is planned, so the plan and the PR body of every defect fix carry a **class line**, whose class is the fact its item 1 names:

1. the fact the defect is about — the quantity, meaning, layout or decision several components must agree on — named, with its tracking issue;
2. its owner, and its members: a member is a place that decides the fact on its own, other than the owner, or a reader that disagrees with the owner. A place that reads the owner and agrees with it is not a member; a place that decides on its own is a member even when it agrees today. The census in item 3 finds them; its list, each place with the source it asks and whether it agrees with the owner on identical inputs, goes in the plan, and its head run in an evidence comment the PR body links. The plan's author opens the fact's tracking issue if none exists, one issue per fact;
3. a census selected by what is called, handed or held, or by input and route, not by the found defect's own predicate. Its candidates also include, drawn by script, every caller and reader of each symbol (a function, method, class, attribute or module-level name) that the change deletes, moves or alters in behaviour (a docstring or comment alone is not a change in behaviour): direct callers under `mfgarchon/`, followed up to a name the public API exports. The symbols are named at plan and read again from the diff at the head; their callers are drawn at the base sha, and at the head for those still present. Item 2's definition decides which candidates are members. The census states what its finder cannot follow (a `getattr`, a registry, a method name several classes share), and it must find, at both shas, a place known to decide or read the fact, reached through a re-export, as its control. A list of the routes or classes the fact is thought to reach is not enough on its own, because it holds only the places its author expected. The plan names the inputs, configurations and uses the census holds constant, its axes (user ruling, 2026-11-26). The axes are drawn, by script, from every source of the values the fact's deciders and readers take in (what computes, updates, initialises or returns them), not from the cases found so far (user ruling, 2026-11-27; #3002 plan v1.2). The plan's approver names the census, and runs it if the author has not. Before approving, the approver has the census drawn a second time by a fresh read-only reviewer, neither the plan's author nor its approver, at the base sha, and at the PR's head for a plan revised once code exists, given the plan's statement of the change (item 1's fact, the owner, and the symbols named at plan) but not its census, so that a census drawn only from the author's model of the change is checked by another reader before code is built on it. Each place or axis it finds goes into the plan, with how the plan treats it, before the plan is approved. A plan revised after a review, or whose statement of the change changes, owes a fresh draw by a new reviewer, but writing in the places or axes a second or fresh draw found does not. The drawer is not one of the PR's three reviews (user ruling, 2026-11-28);
4. what holds the fact to one owner. In this order of preference: the fact made once, by the owner, and handed to every component that needs it, so that no second place can decide it; where the components are built apart, a refusal by the owner where they meet; the census of item 3 at each change; and a committed pin (user ruling, 2026-12-10, taken as a trial, #3087). A change re-runs the census when its diff touches a file #3087 lists for the fact. The plan says which the fix gives. A comparison of a user's callable at sampled points, at construction or at a read, is none of these four unless a structure the protocol states bounds the callable between the points: it refuses what shows at its points and passes what lies between them, so a class line does not name it as what holds a fact, and a defect found between its points is answered by the fact made once by its owner (guarantee 1), a check at every read, or the user's stated responsibility, not by another point (user ruling, 2026-12-11). Before 1.0 a pin is committed only where a second place deciding the fact would return a wrong result without an error that no committed oracle catches, which is § *Admission*'s class 1, and it is behavioural: each row is an input the census's axes name on which a second place deciding returns a wrong result, and the pin moves when the owner's answer changes. A structural check, one that fails when a second place decides and is shown to fail on a planted one, where the census's finder can follow the deciding places (otherwise the plan says so), belongs to the census: it runs at the head in scratch, its output goes in the evidence comment beside the census's, and it is not committed before 1.0 (user ruling, 2026-12-10). In it, an allowance that covers nothing fails it. Where a partial fix pins a remaining member, the pin is a class-3 xfail (§ *Admission*), and the remaining members are listed in item 5's issue. A PR whose class line gives guarantee 1, 2 or 3 records its fact on #3087, and whoever files or fixes a second place deciding a fact listed there records it there, as that issue says; whether this item stays is the user's decision, made from that issue. An existing one-owner scan is kept or deleted as § *Admission*'s paragraph on a one-owner scan says. Where a committed pin is owed and cannot be written yet, the body lists it under *Known pin gaps* as having no oracle yet, with the issue that records it and, where the symptom can be reproduced, that run, the one reason § *Closing out a fix* accepts for a claimed fix. A count of members is not a committed check: it holds only at the sha it ran at;
5. class fix (no member left at the head: the others deleted or made readers of the owner) or partial fix; for a partial fix, which admission below holds, and an open issue this PR does not close that lists the remaining members.

A partial fix is admitted only when:
- it is one stage of a class fix whose remaining stages are named, in order, in an issue comment that records the plan's approval by someone other than its author and that the class line links;
- the class fix waits on a ruling that is not the author's to make, or on code outside this repository, and the issue that records it as open is named; or
- it is a one-line truth repair (a false message or comment), and the class's other members are listed in an open issue this PR does not close.

Urgency is not an admission: it changes the order of work, not its level. Nor is "keep changes minimal + focused" (§ *Bug fixes from research*): that bounds a change to its defect's class.

**A correction to test text alone owes no census, owner or one-owner check** (user ruling, 2026-12-10). Such a correction is a diff confined to `tests/` that changes only a message a test prints (an assertion's or `pytest.fail`'s) or a docstring, and no statement a test executes or value it asserts. A message another test matches, by `match=`, by a positional pattern such as `still_refused`'s, by `fnmatch_lines` or by `in str(…)`, is an asserted value; an edit that moves a line a test locates by number, as an added docstring can, changes a value it asserts. Its class line keeps items 1 and 5 only. The fact is the false sentence, with its tracking issue. The class fix corrects every copy of the sentence that a search of the tracked tree finds, and the PR body gives the search's command and the sha it ran at. A partial fix keeps the admissions above. A copy outside `tests/` takes the correction out of this paragraph. The one file outside `tests/` the diff may change is `scripts/citation_baseline.json`: the citation ratchet reads `tests/` too, so a corrected `path.py:NNN` citation in a docstring is recorded with `python scripts/check_citations.py --write-baseline`. A number or a universal claim in a corrected sentence still sits beside the command that shows it and that command's sha. Under § *Review before merge* the correction is neither a claimed fix nor a test change, and owes no pin and no revert-red evidence. The cost accepted: a copy the search missed can stay wrong, which misleads a developer reading the test and changes no result a user gets.

The class line is checked when the plan is approved, and again at review (§ *Review before merge*).

How soon a class is searched follows its worst known member. Wrong with no error on `problem.solve()`'s default scheme, warned or not: class fix and census now. Off it: an issue and its own plan, unless *Before filing an issue* ledgers it as low priority. A raise: *Before filing an issue*.

A census is written at plan, by script, and re-run at the head. A member present at the base sha that the census did not hold when this PR's plan was first approved with the member's class line, every draw before that approval included, is a missed member, whatever finds it after that approval: the head's draw (item 3), a fresh draw, or a review (user rulings, 2026-11-29). A review tries one case on an axis the census held constant, one the plan names or another. A missed member goes to the approver. A second miss, or a second blocker in code the previous round added, returns to the plan.

### A PR stays at its plan ⚠️ (user ruling, 2026-10-25)

The plan approved for a PR fixes its scope, as its class line (§ *Local patches are the anti-pattern*) fixes its fact and members. A finding made during the work that is neither in the plan nor a member of the class its class line names goes through § *GitHub issue/PR management*'s *Before filing an issue*, and the work continues on the plan. Its author does not widen the PR on their own judgement. A member of that class found during the work is not such a finding: § *Local patches are the anti-pattern* decides it. Nor is anything § *Review before merge* makes a blocker in the diff, including a defect the diff newly exposes: the PR fixes it.

A finding is **structural** when any of these holds:
- it falsifies the plan's premise or its acceptance check;
- it concerns a convention or an owner that several implementations share, so fixing it at one site would fork the convention;
- it is a default-path wrong result, present at the base sha, in code the PR already changes;
- it changes a denominator the gate prints for #2512 (`scripts/check_oracle_pins.py` over `scripts/oracle_pins.txt`).

The author sends a structural finding to the plan's approver in one line and keeps working the plan. The approver rules whether the PR takes it or it goes through *Before filing an issue*; anything the first paragraph has the PR fix, the PR takes. For a finding present at the base sha that is not a member of a class line the plan names, the default is *Before filing an issue*, which decides whether it is folded, ledgered, or given an issue and a plan of its own; the PR takes it only when the class fix of a class line its approved plan already names, or the stage of that fix this PR carries, cannot be completed without it, and the ruling names which (user ruling, 2026-11-27; #3007, class lines 5–7). The default changes where the fix lands, not how soon: § *Local patches are the anti-pattern*'s paragraph on how soon a class is searched still sets the order. A PR that takes it records this where the plan's approval is recorded (for a defect fix, the issue comment that holds it), and the PR body and its class lines follow. From review 1 on, the finding's fix is a class fix with its own class line; for a defect present at the base sha, § *Review before merge*'s bullet on a defect that predates the PR already requires this.

### Version-bump checklist ⚠️ MANDATORY
In a single commit:
1. `pyproject.toml:11` — `version = "X.Y.Z"` + inline `# vX.Y.Z: <one-line scope>`.
2. `CHANGELOG.md` — collate the `changelog.d/` fragments into a new `## [X.Y.Z] - YYYY-MM-DD` section: `python scripts/collate_changelog.py --version X.Y.Z --date $(date +%F)`, paste it under the new heading, then `git rm changelog.d/*.md` (keep the README). Keep-a-Changelog categories. *One-time (#1521):* the pre-#1521 `## [Unreleased]` block is promoted by hand at the first release after #1521; from then on fragments own the changelog.
3. `scripts/citation_baseline.json` — re-record it: `python scripts/check_citations.py --write-baseline`. Step 2 moves `changelog.d/` prose into `CHANGELOG.md`, which the citation ratchet exempts, so **both its pins fire on a correct release**. This is mechanical and expected; the gate says so in its own message.

Do **not** edit: `mfgarchon/utils/version.py` (reads `importlib.metadata`; `mfgarchon/__init__.py` re-exports it as `__version__`), backend version reporting (external libs), historical version notes in docstrings. Sanity check: `grep -rn "^version =\|^__version__ =" pyproject.toml mfgarchon/` — only `pyproject.toml:11` should change.

### Branches & PRs
- **Branch naming (MANDATORY)**: `<type>/<short-description>` — `feature/ fix/ chore/ docs/ refactor/ test/`.
- **Never commit directly to `main`.** The server enforces it: a ruleset on `main` requires a pull request, signed commits and the fast-tier status checks, and refuses a force push or deletion; re-check with `gh api repos/derrring/MFGArchon/rules/branches/main`. The local hook does not check the ref. Create the PR when you push; delete merged branches.
- **Prune local branches periodically**: `./scripts/prune_local_branches.sh` **classifies and prints evidence; it never deletes.** Deletion stays manual because each of its three signals can be wrong in a way that costs unmerged work — the content check reverse-applies against the *working tree* rather than `main`, so its verdict moves with the checkout and with uncommitted edits; the merged-PR check matches head-ref *names*, and a head-ref name can belong to more than one merged PR; and a 3–4 digit run in a branch name may be a grid size rather than an issue. Read the branch, record the sha, then `git branch -D`. The script aborts rather than guessing if the merged-PR fetch looks truncated. Note `git status` never reports what a worktree costs: one `??` entry at best, and nothing at all under an ignored path such as `.claude/worktrees/` (`.gitignore:77`), so use `git worktree list`.
- **PR granularity is a preference, not a mandate.** Granular (one fix / PR) is fine; batch *related, low-risk* fixes into one PR (one commit each, `Closes #A #B #C`) when the plan is made, to save CI runs. Split out anything *risky / independent / large (>~1d)* regardless.
- **Changelog per PR (#1521)**: add a `changelog.d/<slug>.<category>.md` fragment (category ∈ `added/changed/removed/fixed`) — do **not** edit `CHANGELOG.md`. Fragments are separate files, so PRs never conflict on the changelog (batched or not). See `changelog.d/README.md`.
- **Before merge**: the **local** full suite is authoritative — `./scripts/local_ci.sh` (see *Pre-commit / pre-merge checks*). GitHub's PR checks are a fast tier only and green there is **not** sufficient.
- **Review before merge (MANDATORY)**: run an **independent adversarial review** of the PR before merging — a fresh reviewer (subagent / cross-model / worktree-isolated), *not* just author self-review. Merge only when it returns MERGE-OK, or after fixing every blocker it raises and re-reviewing. Local-green ≠ correct. A review blocks only on substance (user ruling, 2026-10-08):
  - **Blocker**: a behaviour defect in the diff; a user-facing false statement (docs, error message, changelog) that would lead a user to solve a different problem; or a claimed fix with no test that goes red without it, committed only where § *Admission* admits it and otherwise kept in scratch with its run in the evidence comment, unless the body lists it under *Known pin gaps* as having no oracle yet, with the issue that records it, and the evidence comment holds a run of its symptom red at the base and green at the head wherever the symptom can be reproduced (user rulings, 2026-11-26 and 2026-12-10); or a partial fix that no admission in § *Local patches are the anti-pattern* covers, whatever its class line says. Fix it, then re-review. For a user-facing false statement, the re-review reads only the corrected text, since a corrected statement needs a second reader too. It counts as the next of the PR's three reviews.
  - **A refusal, a warning and the advice in either say what was run**: what has cleared the case, and on what. They state no universal ("any", "always", a mechanism given as the reason for every case), because one input nobody ran refutes it, and the review then rebuilds the sentence rather than the fix.
  - **Must-fix, no re-review**: a false number or claim in a test docstring, a comment or the PR body, or in user-facing text where it would not lead a user to solve a different problem; or a missing or incomplete class line; or a test the PR commits or updates without the class, source and red run § *Admission* asks of it, which is deleted rather than supplied unless § *Admission* sends it to the user (user ruling, 2026-12-16). Correct it, re-run the check, state the command and its output in the PR, and merge without another review round.
  - **Should-fix**: wording, clarity, style. Fix it or file it; it never blocks.
  - A review whose findings are all must-fix or should-fix returns MERGE-OK, and the must-fix corrections are a condition of merging.
  - After a MERGE-OK, its must-fix and should-fix corrections merge without a further review, whatever they touch; a test change among them needs revert-red evidence, and a deleted test the list § *Admission* asks for. A Blocker's correction is re-reviewed whatever it touches.
  - **A re-review is narrow** (user rulings, 2026-10-13). Review 1 reads the whole PR. Every later review reads only each finding of the review before it with the change that answers it, every file the fix round touched, the PR body's class line and gating claims at the new head, and a regression pass over the PR's own tests and the gate's result; it does not re-read what did not change. When the only blockers were user-facing false statements, it reads only the corrected text, as the Blocker bullet says. Whatever it finds is classified as above.
  - **A code change ordered between reviews owes its reach first** (user ruling, 2026-10-20). The order — the author's, a reviewer's prescription, or a ruling — states the reach: the inputs each condition the change adds, removes or alters admits, and every reader of each value it removes, moves or adds, found by following the code path. The session that pushes it does not push an order without one. Before the next review, the change is measured at the base sha and the head on one case of each input class — one combination of the branches those readers take, and of where each value a reader compares with another comes from — not only on the probe that raised the finding, and an evidence comment states each case beside its command and both shas, which the PR body links. Evidence counts only for the classes it holds a case of. The statement owes no test row; a missing or incomplete one is a must-fix, as a class line is.
  - **A boundary or geometric-kernel PR is fuzzed before review 1** (user rulings, 2026-10-26 and 2026-10-27). Its author runs a seeded fuzz with an oracle written from the rules, not from the code, and at least one rival that must fire on it. Its inputs are aimed at the edge of each branch condition the diff adds, removes or alters. For a boundary, that means starts and ends, each exactly on the face, inside the tolerance, just past it or clear, with every BC kind and priority the code reads. For a kernel, it means n, d, the sample's shape, scale per axis and placement, and the bandwidth, with samples at the edge of each refusal (a point, a line, a plane, a sample thin in its own units) and against walls and corners. The PR's plan names the population against the code's branch table, and the rival it must catch. When a correction after a review adds kernel or predicate logic, that logic gets a fuzz of its own before the next review, whose population reaches the branches it adds. The fuzz stays in scratch; a pin it motivates is committed only when § *Admission* admits it.
  - **A defect that predates the PR stays out of its fix rounds** (user ruling, 2026-10-20). A defect present at the base sha, found once review 1 has begun, goes through § *GitHub issue/PR management*'s *Before filing an issue*, unless its fix is a class fix with its own class line (§ *Local patches are the anti-pattern*) that the approver admits under § *A PR stays at its plan*. A defect the diff newly exposes is a behaviour defect in the diff.
  - **The PR body carries claims, not tallies** (user ruling, 2026-10-13). It states what changed, the class line where the PR fixes a defect, and the evidence for each claim that gates the merge. A class line there is its fact with its tracking issue, its owner, the check that holds it, and class or partial fix with the admission and the open issue that lists the remaining members; the census's runs stay in the plan and the evidence comment. Every number in it sits beside the command that printed it and the sha it ran at; a number with no command is not written, except the one-line record of each review (its number, verdict and tokens), which stays in the body. Measurements no gating claim rests on go in a comment on an issue the PR addresses, which the body links. A review rebuilds the claims that gate the merge. A number no gating claim rests on is not rebuilt: it moves to the issue comment or is deleted, as a must-fix.
  - **An evidence comment carries what a claim reads, once** (user rulings, 2026-11-27 and 2026-11-30; #3002). A comment on an issue the PR or its plan addresses, or on the PR where it addresses none, holds the command, the sha or shas, the output rows a claim in it reads and the control rows the claim rests on, and no other rows; a reader who wants the rest runs the cited command at the cited sha. A count or a universal claim quotes the total its script prints, how many members the claim covers and how many satisfy it, and a script that prints none gets a new version that does; of the rows behind the total, the comment posts, besides its control rows, only those that contradict the claim and those a rule in this file lists, such as a census's members. A re-run of the same script version at another sha posts the rows whose output differs from the cited run at its sha, its control rows and the number of rows that agree; a census's members, and a case or a control that a rule in this file requires at each sha, are posted at each. A script's source goes up once per version and is cited after that by its comment id, the number in the comment's URL. A comment superseded whole starts with `[SUPERSEDED <date>] SUPERSEDED-BY: <comment id>`, its successor names it, and it is then minimized (`gh api graphql`, mutation `minimizeComment` on its `node_id`, classifier `OUTDATED`); a comment that a re-run of the same script version cites is not superseded, and one superseded in part starts with `[PARTIALLY-SUPERSEDED <date>] SUPERSEDED-BY: <comment id>` and stays shown. Such a comment restates no ruling, plan or earlier comment, and links them instead, because a copy costs each reader who opens it and does not follow its source. In such a comment a count, and in such a comment or the body a universal claim (one over every member of a set, such as "all", "each", "every", "any", "always", "none", "never" or "no") or a claim that something was checked or confirmed, is written after its command has run and sits beside that command and its sha or shas; the review record's line in the body keeps the exemption the bullet above gives it.
  - **A review's checkouts are worktrees, not copies, and they leave with the review** (user ruling, 2026-11-11). Whoever puts a review's base or head on disk, the reviewer or the session that dispatches it, takes `git worktree add --detach <scratch>/<name> <sha>`, or `mkdir -p <dir> && git archive <sha> | tar -x -C <dir>` where it needs no git, and the session that opened it removes it once the review has returned: `git worktree remove <scratch>/<name>`, or `rm -rf <dir>` for an archive. `git worktree remove` deletes ignored caches without `--force` and refuses only on a tracked change or an untracked file, which a read-only review should not have made, so read `git -C <scratch>/<name> status` before adding `--force`. A script run there imports the main checkout unless `PYTHONPATH` names the worktree (#1868). A recursive copy of a working tree carries its ignored directories along (`.venv`, `.mypy_cache`, `__pycache__`), and macOS's daily `/usr/libexec/tmp_cleaner` deletes a file under `/tmp` only once its access, modification and change times are all more than three days old, so a long session's copies outlive their reviews.

### GitHub issue/PR management ⚠️ MANDATORY

**What needs no per-item approval.** Filing an issue under the filing rule, a comment, a label, a fold line, a push and opening a PR need no per-item approval. A merge needs none when its last review is MERGE-OK, its gate is green and it is not a partial fix. Everything else stays with the user: a merge with a Blocker outstanding or under an admission, the third of three PRs in a row that raise the test count (§ *Admission*), a fourth review, a change to `AGENTS.md`, anything sent to an external contributor, and any ruling other than a plan approver's on its plan's scope and structure, or than the approving session's on the suite sweep's held deletions (§ *Admission*).

**A quantified claim in an issue — above all in its title — must be anchored or it expires**; see § *Closing out a fix*, which owns the rule.

**Every issue carries all 4 label dimensions**: `priority:` (high/medium/low), `area:` (algorithms/config/core/documentation/geometry/performance/testing/visualization), `size:` (small=hrs–1d / medium=1–3d / large=1+wk), `type:` (bug/enhancement/chore/refactor/infrastructure/research/type-checking/question). Multiple `area:` allowed; one `priority:`/`size:` each. Family prefixes: `family:` (a defect family), `blocks:` (what an issue stands in front of). Workflow-state prefixes: `status:` (blocked/in-review/needs-testing), `resolution:` (merged/superseded/wontfix/duplicate/invalid). Bare, and no others (GitHub conventions): `good first issue`, `help wanted`, `automated`, `chore`, `documentation`.

```bash
gh issue edit N --add-label "priority: medium,area: algorithms,size: small,type: enhancement"
git checkout -b feature/descriptive-name
gh pr create --title "…" --body "Fixes #N" --label "priority: medium,area: algorithms,size: small,type: enhancement,status: in-review"
```
Feature process: issue (labelled) → branch → core code in `mfgarchon/<sub>` → examples → verification (§ *Admission*) → docs → benchmarks → label PR to match.

**Before filing an issue** (user rulings, 2026-10-09, 2026-10-18, 2026-10-19 and 2026-12-07). Search issues by family label, `gh issue list --label "family: <name>" --state all --limit 1000`, and by code site or owner, `gh issue list --search "<name>" --state all --limit 1000`. Leave out any `in:` qualifier, so the search reads comments too: folds and ledger entries sit in comments. `--state all` brings in the closed issues the reopen case needs. 1000 is the search API's cap. Piped or with `--json`, a smaller limit truncates without any sign, and so does the cap, so a result as long as its limit may have been cut off. A second place deciding a fact #3087 lists is also recorded there (§ *Local patches are the anti-pattern*, item 4). Then take the first of these that applies:
1. **Open a new issue** when the finding needs a separate decision, or when folding would lose its priority or size, even if an open issue's fix or approved staged plan covers it. A default-path wrong result "pre-empts as before" (#2573), so folding it into a lower-priority issue loses its priority. During the #2512 phase, a low-priority behaviour defect off the default path that this case would open is ledgered instead (case 4), and its decision is made when the ledger is triaged (user ruling, 2026-12-07).
2. **Fold it** when an open issue's fix would also fix the finding, or when an open issue carries an approved staged plan for the finding's family whose change would remove it. Being in the same family is not enough: the fix or the plan must cover it. Comment there with the reproducer, and add a checklist line (`- [ ]`) under `## Folded findings` in that issue's body, creating the heading if it is absent and leaving the rest of the body unchanged.
3. **Reopen** a closed issue with the same cause, rather than filing a new one.
4. **Ledger it**, during the #2512 phase, when it is a low-priority behaviour defect off the default path, a duplicate or a dead surface: one line in the phase ledger, #2573, with the command that shows it. A pin gap, where the code is right and only the pin could be stronger, and a sentence § *Closing out a fix* or § *Admission* sends there, go under "Known pin gaps" in the body of the PR they concern. Anything where `problem.solve()` with the default scheme can return a wrong result without an error, and any medium-or-higher behaviour defect, is never a ledger line.
5. Otherwise **open a new issue**: the finding needs a fix that no open issue makes (different code or owner).

**Before merging** (user ruling, 2026-10-18). Search open issues for the functions and files the diff changes (`gh issue list --search "<name>" --limit 1000`, again with no `in:` qualifier), and judge each hit as still live or fixed. A hit on #3087 for a file the diff changes re-runs that fact's census (§ *Local patches are the anti-pattern*, item 4). An issue the diff fixes is closed by reference (`Fixes #N`) or, found at merge, closed with the commit named. Report each issue the merge closed beyond the PR's `Fixes` list, or that there was none.

### Ruff pinning
Pin the ruff version (reproducible formatting, no surprise CI failures). Update it by hand, with `python scripts/update_ruff_version.py --update`.

### `.gitignore` — targeted patterns (preserve valuable code) ⚠️
Root-level only: `/*.png`, `/*_analysis.py` (not global `*.png`). Always `!examples/**/*.py`, `!tests/**/*.py`, `!docs/**/*.md`.

### Pre-commit / pre-merge checks
```bash
pytest tests/unit/test_affected_module.py            # iterate on the affected module
./scripts/local_ci.sh --fast                         # lint/format/ratchet only — this is the one you run
./scripts/local_ci.sh                                # THE GATE — the pre-push hook runs this; see the note below
./scripts/local_ci.sh --release                      # the gate with @slow; every slow: oracle target must pass — at a version bump
ruff check mfgarchon/affected_module.py && ruff format --check mfgarchon/affected_module.py
mypy mfgarchon/affected_module.py
```
⚠️ **Do not run the full gate by hand before pushing — the `pre-push` hook runs it.** Running it
manually and then pushing pays for it twice, and the second run is the one that decides. The ladder
for this repo is:

| step | command |
|---|---|
| after every edit | `ruff check --fix … && ruff format …`, or `./scripts/local_ci.sh --fast` |
| after every edit | the test files you touched, by path |
| when behaviour could have changed | the blast radius **by path**, not by `-k` name match |
| at the boundary | **`git push`** — the hook runs the gate, once |

The one case for running it by hand: you need to *read* its diagnostics (discrimination fraction,
capability baseline, fail-fast counts) rather than just pass. Then run it, and push with
`--no-verify` only if the working tree has not moved since.

Between fix rounds, push, so the hook runs the gate, and run what the fix's reach touches and the mutants for the pins and scratch tests the round adds. The second stack (main's `.venv`, beside `mfg_env`) and a repeated fuzz run once, when a review returns MERGE-OK; a failure there that does not reproduce at the base sha is a Blocker, and one that does goes through *Before filing an issue*. Logic a correction adds still gets its own fuzz before the next review.

⚠️ **From a `git worktree` the gate names the tree it measured, and refuses if it is the wrong
one.** `gate package : <path>` sits beside `gate interpreter`, in the head and in the pasted tail,
and `scripts/local_ci.sh` exits before any check when that path is not under the tree being gated
(#2154).

**No static count tells you which steps import.** `capability_census.py` calls
`importlib.import_module(package)`, a real in-process import that no import-shaped text pattern and
no AST import-scan can see. Run the blocking finder over the actual invocation instead.

**Set `MFG_PYTHON`; `PYTHONPATH` is not yours to remember** — the gate binds it for itself
(#2154) — bound onto its own `scripts/*.py` invocations, deliberately **not** an `export`, because
`-P` removes CWD from `sys.path` but not `PYTHONPATH`, and an exported root re-arms the `-m`
shadowing the `-P` exists to prevent. That is what makes the pre-push hook usable from a worktree. `MFG_PYTHON` stays yours:
interpreter selection is a judgement the gate cannot make for you, and it is **not optional when a
virtualenv is active**, because the gate's `CANDIDATES=(python python3 <mfg_env>)` tries PATH first.

⚠️ **Do not give a worktree its own virtualenv.** The hazard is the activated venv itself, whatever
it holds: it satisfies the gate's probe in full, so nothing about the selection looks wrong while it
runs the wrong toolchain and reports warning identities the pinned one cannot emit. `uv sync`
reproduces the project's resolved set; ruff is not in it and has one owner:
`uv pip install "ruff==$(python scripts/update_ruff_version.py --print-current)"`.

The gate names the mismatch while it happens, in a line that reads as a nag: `WARN ruff <version> ran,
but .pre-commit-config.yaml pins <version>`. Treat that WARN as a refusal.

⚠️ `local_ci.sh` runs `-n auto` (xdist parallel) + skip `slow` for you. If you invoke pytest by hand, match that: a bare `pytest tests/` is *serial* and includes `@slow`, which takes **hours** (not a hang — Issue #1522). A 900s per-test `timeout` (pytest-timeout) is the safety net for a genuine infinite loop. Set `MFG_PYTHON` if `python` is not the env you want.

**CI shape — the full suite runs LOCALLY, not on GitHub:**

| Tier | What | Where |
|:-----|:-----|:------|
| Gate (authoritative) | fail-fast ratchet, capability matrix, test count (cannot run unless every test module imports, cvxpy today), full suite (CI marker set, `-n auto`, no coverage) | **local**, `./scripts/local_ci.sh` |
| Release gate | the gate with `@slow` included; every `slow:` target of `scripts/oracle_pins.txt` must pass in that run; refuses before any check unless `cvxpy` and `gmsh` import; prints the commit and whether the tree is clean; skips the warning ratchet | **local**, `./scripts/local_ci.sh --release`, once at a version bump's commit, beside the regular gate on the same commit |
| PR checks | syntax, ruff format+lint, fail-fast ratchet, imports, **smoke subset** (`test_core` + `test_backends`) | GitHub `ci.yml` |
| Backstop | full suite **incl. `@slow`**, excluding `@manual`; plus the capability matrix + its self-test | GitHub `nightly.yml`, 03:00 |
| Release | full suite incl. `@slow`, excluding `@manual`, with coverage | GitHub `ci.yml` on `release` |

**The consequence you must not forget:** a GitHub-green PR has NOT had its tests run. The gate is `scripts/local_ci.sh`, run by the pre-push hook; state its result in the PR. A regression outside `test_core`/`test_backends` will otherwise reach `main` and only surface in nightly.

---

## 📚 Documentation

### Three-tier policy ⚠️ CRITICAL

| Content | Location |
|---------|----------|
| User docs (tutorials, guides, API) | `docs/user/` (public, future book) |
| Theory & design, architecture, roadmaps | **Joplin MFG notebook** (private) |
| Development guides (coding style, CI/CD, tooling) | `mfg-research/docs/archon-notes/development/` |
| Research notes (experiments, analysis) | `mfg-research/docs/`, `experiments/*/docs/` |
| Completed/historical | `mfg-research/docs/archon-notes/archive/` |

**Joplin ↔ archon-notes split**: see the Joplin Dev `[Principle]` note "Joplin MFG vs archon-notes — doc division of labor" (Joplin = evergreen knowledge-graph; archon-notes = git-versioned chronicle + dev handbook). Rules: never create `docs/theory|development|architecture/` in mfgarchon; never put internal planning/theory in the public repo; never create markdown design docs in repos — use Joplin. Cross-repo: design in Joplin → GitHub issue → implement with issue ref → update user docs if user-facing → bidirectional-link Joplin + issue.

### Development Plan Management
Plans, their naming, status prefixes and lifecycle: Joplin `MFG/Dev/Dev Principles` →
`[Principle] Joplin MFG vs archon-notes — doc division of labor` § Plan management.
Agent-facing rule not already stated above: do not start a second cross-Plan roadmap.

### Progressive logging ⚠️
Log incrementally, summarize at milestones only. During work: technical notes + TodoWrite, no frequent summaries. Bugs → GitHub issues (`gh issue create`), not `docs/bugs/*.md`. Create a summary only at phase completion / milestone / investigation conclusion — and **ask first**.

---

## 🎨 Visualization & Output

- **Plotting**: matplotlib with immediate `plt.show()` (primary); Plotly/Bokeh on demand. Publication-ready; notation `u(t,x)`, `m(t,x)`.
- **Notebook-based reporting** ⚠️ is the primary research-output form (algorithm comparisons, convergence, validation). Track `.ipynb` with cleared outputs + exported HTML.
- **Output dirs**: `examples/outputs/` and `benchmarks/results/`, both gitignored. Python scripts → `examples/outputs/[category]/`, never root.
- **Incremental data saving** ⚠️: long computations (GFDM, Picard sweeps) save after each iteration to HDF5 (append + metadata) — a crash must not lose progress.
- **Heavy tasks** ⚠️: never cap timeouts on long solvers; run in background (`run_in_background` / `&`); monitor via logs; trust incremental saves.

---

## 📊 Package management
**Dependencies.** `[project].dependencies` in `pyproject.toml` is the one list of what an install guarantees: there is one base install, and an extra only adds to it. A package on the list is imported plainly: no code, test or document decides what happens without it, and a missing one is Python's own `ModuleNotFoundError`. A package outside the list may be guarded, whether an extra adds it or the project does not declare it. Support dev (`pip install -e .`) and user installs.

---

## 🪵 Logging & progress bars
```python
from mfgarchon.utils.mfg_logging import get_logger, configure_research_logging
from mfgarchon.utils.progress import create_progress_bar, solver_progress
configure_research_logging("session_name", level="INFO"); logger = get_logger(__name__)
progress = create_progress_bar(range(max_iterations), verbose=True, desc="Picard")
for i in progress:
    progress.update_metrics(error=error)        # type-safe Protocol (Issue #587) — no hasattr
    if converged: progress.log("Converged!"); break
```
Rich-only backend (v0.16.15+; external tqdm removed — legacy alias kept). Use `create_progress_bar()`; no hasattr checks on progress bars.

---

## 📜 Solo Maintainer's Protocol
1. Propose in issue → 2. implement in a feature-branch PR → 3. **independent adversarial review** (fresh reviewer, not just self-review — mandatory, see *Branches & PRs*) → 4. **verify issue completion** → 5. merge under § *Review before merge* with the gate green and all checks passing.

**Issue-completion verification** ⚠️ (before closing an issue / opening a PR): read the *original* issue (not commit messages); check every acceptance criterion; answer every discussion point; confirm all subtasks; document deviations (update the issue before closing). Anti-pattern: closing on commit messages without re-reading the requirements.
