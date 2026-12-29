# Plans, pull requests, issues and releases

These sections bind as `AGENTS.md` does. A section named here that is not in this file is in `AGENTS.md`, except
§ *Admission*, which is `tests/ADMISSION.md`.

### Local patches are the anti-pattern (user ruling, 2026-10-12)

A **local patch** corrects a defect where it was found and leaves other places that decide the same fact on their own.

- **Before planning a fix, name the fact** (a quantity, a meaning, a layout, a decision) and search the tracked tree for
  every place that decides it. Choose one owner and delete the others in the same PR, or make them read the owner.
- **The best fix leaves no second place that can decide.** Where the parts are built apart, the owner refuses a mismatch
  where they meet. A committed test is the last choice.
- **A partial fix needs the user's word** and an open issue that lists the places left.
- **What comes first:** a wrong answer without an error from `problem.solve()`'s default. Any other defect is an issue
  with its own plan.
- **Rewrite rather than patch.** When a correction needs a correction, go back to the plan.

**Removing a duplicate** (user ruling, 2026-12-18). The user rules which of the places stays. One PR deletes the others and
moves their callers, and compares the two once on the callers' own inputs.

### A PR stays at its plan (user ruling, 2026-10-25)

A finding outside the plan becomes an issue, and the work goes on. Send it to the plan's approver in one line when it shows
the plan's premise false, or when it is a wrong answer of the default solve in the code being changed. The approver rules
where it is fixed.

### What a PR says

1. **What changed**, and what a user sees that they did not see before.
2. **Why:** the issue. For a defect, the fact, its owner now, and any place left.
3. **How it was checked:** for a change to code, the command that would fail if the change were wrong, and its result.

Nothing else is owed, beyond what `AGENTS.md` and `tests/ADMISSION.md` ask a PR to say: no census, no table of
measurements, no comment of evidence. A number stands beside the command that printed it, or is left out. A changelog
fragment (`changelog.d/README.md`) says in one or two sentences what a user must know.

### Review before merge (MANDATORY)

One reader who did not write the change reads the whole diff, the body and the user-facing text. One review is the rule; a
second or third happens only for a Blocker. **Three is the most without the user**, and a fourth is theirs to approve.

- **A Blocker** is a behaviour defect in the diff, a false statement that would lead a user to solve another problem, or a
  partial fix without the user's word. The reviewer shows it by a run or by the line.
- **Everything else** is corrected and merged without another review.
- **A Blocker's correction is reviewed again.** That review reads the correction and what it touches, and nothing else.
- **A second Blocker in the same part means the approach is wrong.** Rewrite that part from its plan, or drop it from the PR; do
  not patch the patch.
- **A defect that predates the PR** is an issue, not a Blocker.
- **Code that decides geometry or boundary conditions** is run by its author, before the review, on random inputs at the
  edges of its conditions, against an answer that does not come from the code.
- **User-facing text states the contract:** what the code computes, the condition it needs and its known limits. It holds no
  number from one run.

The reviewer's checkout leaves with the review (`git worktree remove`, or the archive's directory).

### Branches and merges

- Branch names are `<type>/<short-description>`: `feature/ fix/ chore/ docs/ refactor/ test/`. `main` takes pull requests
  only. Delete a merged branch; `./scripts/prune_local_branches.sh` lists the candidates and deletes nothing.
- Batch related, low-risk fixes. Split out what is risky or independent.
- The pre-push hook runs the gate that the change needs (`AGENTS.md` § *Pre-commit / pre-merge checks*). A green GitHub check
  is not the gate.
- **Without asking:** an issue, a comment, a label, a push, a PR, and the merge of a full fix with MERGE-OK and a green gate.
- **The user decides:** a merge with a Blocker, a fourth review, a partial fix, the third PR in a row that raises the test count, a change to
  `AGENTS.md`, `tests/ADMISSION.md` or this file, what stays of a duplicate, and anything sent to an outside contributor.

### Issues

- **Search first, closed ones and comments too:** `gh issue list --search "<name>" --state all --limit 1000`. Comment on an
  open issue whose fix would also fix the finding; reopen one with the same cause; otherwise file a new one. A finding not worth
  an issue is not recorded.
- Every issue has one `priority:`, one `size:`, one `type:` and at least one `area:` label.
- A number in a title carries its commit or is left out.
- `Fixes #N` closes one issue; repeat the word for each. Before closing one, read its original text and check each criterion.

### Version-bump checklist
In a single commit:
1. `pyproject.toml` — `version = "X.Y.Z"` + inline `# vX.Y.Z: <one-line scope>`.
2. `CHANGELOG.md` — collate the `changelog.d/` fragments into a new `## [X.Y.Z] - YYYY-MM-DD` section: `python scripts/collate_changelog.py --version X.Y.Z --date $(date +%F)`, paste it under the new heading, then `git rm changelog.d/*.md` (keep the README).
3. `scripts/citation_baseline.json` — re-record it: `python scripts/check_citations.py --write-baseline`. Step 2 moves `changelog.d/` prose into `CHANGELOG.md`, which the citation ratchet exempts, so **both its pins fire on a correct release**. This is mechanical and expected; the gate says so in its own message.
4. `uv.lock` — run `uv lock`. The one line it changes is this package's `version`.

Do **not** edit: `mfgarchon/utils/version.py` (reads `importlib.metadata`; `mfgarchon/__init__.py` re-exports it as
`__version__`), backend version reporting (external libs), historical version notes in docstrings. Sanity check:
`grep -rn "^version =\|^__version__ =" pyproject.toml mfgarchon/` — only the `version =` line of `pyproject.toml`
should change.
