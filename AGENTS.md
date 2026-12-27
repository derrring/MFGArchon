# MFGArchon project instructions

`AGENTS.md` is this repository's authoritative project guidance, and `CLAUDE.md` is a symlink to the same bytes.
Project facts, rulings and operating procedures are owned here, in
`tests/ADMISSION.md` and in `.github/PULL_REQUESTS.md`, and must not depend on a central project manifest. Incident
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

`scripts/check_layering.py` is the rule's one owner; its docstring states where it runs, its exception lists, what it counts and what it cannot follow. A new upward edge fails the gate: move the owner, or ask for the capability as above.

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

#2485 classifies the `np.clip` calls against this and lists the other shapes it keeps.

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
- No library module has an `if __name__ == "__main__":` block; the CLI entry point `utils/cli.py` is the one exception.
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

Before a stable version, write few tests; a necessary oracle is exempt (user ruling, 2026-09-10). A committed test is
one every later change must pass.

**Verifying a change and committing a test are two acts** (user ruling, 2026-12-10). Every change other than to prose
alone is verified by a run that would go red if the change were wrong, and that run goes into the evidence comment with
its command and sha; a fix whose symptom cannot be reproduced closes under § *Closing out a fix*. Committing a test is
the exception.

**The text of this section is `tests/ADMISSION.md`. Read it whole before you add, change or delete a test, helper or
fixture, delete a name the package exports, review a pull request that does either, or work on the suite sweep
(#3088).** "§ *Admission*" means that text.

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

**A quantified claim must be anchored or it expires**, in an issue and above all in its title, which is what a reader
takes without opening anything. Write it over something that cannot move — a commit sha, a count over past commits, a
published constant — or name the command that owns it. A claim quantified over the current tree drifts the moment
someone fixes it; one quantified over immutable history cannot. When a re-derivation moves the number, move the title
with it in the same pass.

---

## Development workflow

A rule here or in `.github/PULL_REQUESTS.md` states what to do and why. An incident, a measurement or a figure that supports it stays in the issue or pull request that holds it; a passage that holds one is rewritten to its rule. A rule in this file, `tests/ADMISSION.md` or `.github/PULL_REQUESTS.md` that proves wrong, or that costs more than it catches, is revised or deleted as soon as that is seen, not worked around (user ruling, 2026-12-18).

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

### Plans, pull requests, issues and releases

**The text of these sections is `.github/PULL_REQUESTS.md`: *Local patches are the anti-pattern*, *A PR stays at its
plan*, *Branches & PRs* with *Review before merge*, *GitHub issue/PR management* with *Before filing an issue*, and
*Version-bump checklist*. Read it whole before you plan or approve the fix of a defect or the removal of a duplicate,
create or delete a branch or a worktree, open, push to, comment on, review or merge a pull request, file, comment on or
close an issue, or bump the version.** A reference to one of them as a section of this file means that text.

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
| Gate (authoritative) | fail-fast ratchet, capability matrix, test count (cannot run unless every test module imports), full suite (CI marker set, `-n auto`, no coverage), the python blocks of the user pages (cannot run without gmsh) | **local**, `./scripts/local_ci.sh` |
| Release gate | the gate with `@slow` included; every `slow:` target of `scripts/oracle_pins.txt` must pass in that run; refuses before any check unless `cvxpy` and `gmsh` import; prints the commit and whether the tree is clean; skips the warning ratchet | **local**, `./scripts/local_ci.sh --release`, once at a version bump's commit, beside the regular gate on the same commit |
| PR checks | syntax, ruff format+lint, fail-fast ratchet, imports, **smoke subset** (`test_core` + `test_backends`) | GitHub `ci.yml` |
| Backstop | full suite **incl. `@slow`**, excluding `@manual`, `@optional_torch`, `@benchmark`, `@experimental` and `@environment`; plus the capability matrix + its self-test | GitHub `nightly.yml` |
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
