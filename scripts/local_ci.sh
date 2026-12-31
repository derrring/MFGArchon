#!/usr/bin/env bash
# The gate before every merge. GitHub's PR checks run a smoke subset; the full suite runs here, and with @slow in the
# nightly workflow.
#
# Usage:  ./scripts/local_ci.sh            # full gate
#         ./scripts/local_ci.sh --fast     # skip the test suite (lint/format/ratchet only)
#         ./scripts/local_ci.sh --text     # --fast, the user pages and the tests that read README; gate_hook.sh
#                                          # chooses it for a push that changes only text
#         ./scripts/local_ci.sh --release  # the full gate with @slow (#3057)
# probe_modules lists what each needs to import.
set -uo pipefail

FAST=0
TEXT=0
RELEASE=0
[[ "${1:-}" == "--fast" ]] && FAST=1
[[ "${1:-}" == "--text" ]] && FAST=1 && TEXT=1
[[ "${1:-}" == "--release" ]] && RELEASE=1
cd "$(dirname "$0")/.."


# The gate could not measure: exit 2, and the line `GATE CANNOT RUN`, by which gate_hook.sh tells it from a red gate.
# The pre-push hook may run this script without the project's environment on its PATH, so it is not a rare case.
cannot_run() {  # environment failure: say what was measured, and exit distinguishably
  printf '\n\033[31mGATE CANNOT RUN\033[0m -- %s\n' "$1"
  # The checks that ran before it still stand.
  if [[ ${verdicts:-0} -eq 0 ]]; then
    printf 'This is an ENVIRONMENT failure, not a code failure: nothing was measured, so it says\n'
    printf 'nothing about whether the change is sound. Activate the env (conda activate mfg_env)\n'
  else
    printf 'This is an ENVIRONMENT failure, not a code failure. The %d verdict(s) above did run and\n' "$verdicts"
    printf 'stand; everything from this check onward was NOT measured. Activate the env\n'
    printf '(conda activate mfg_env)\n'
  fi
  printf 'or set MFG_PYTHON to an interpreter with that tooling installed.\n'
  exit 2
}

# What the run at hand imports. `mfgarchon` is not among them: where the package does not import, the checks that need
# it fail, since that is a fault of the code and not of the environment.
# - yaml: the workflow step reads it, and only the `dev` group declares it.
# - cvxpy, gmsh, torch, jax: the suite skips the tests of one that is absent, and passes. AGENTS.md says which they
#   are.
# - gmsh under --text: docs/user/mesh_domains.md generates a mesh.
probe_modules() {
  if [[ $FAST -eq 0 ]]; then printf 'yaml, numpy, pytest, xdist, cvxpy, gmsh, torch, jax'
  elif [[ $TEXT -eq 1 ]]; then printf 'yaml, numpy, pytest, xdist, gmsh'
  else printf 'yaml'; fi
}

# `PY=$(resolved_python ...)` runs in a subshell, so the probe's stderr goes to a file. Both paths are made here,
# where the traps below remove them.
PROBE_ERR_FILE=$(mktemp 2>/dev/null) || PROBE_ERR_FILE=""
PROBE_DIR=$(mktemp -d 2>/dev/null) || PROBE_DIR=""
# Inside the package that mypy checks, so that a setting which silences that package silences the probe too.
MYPY_PROBE="mfgarchon/config/_gate_probe.py"
# INT and TERM exit: a trap that only cleans up lets the script go on, and an interrupted run would print a verdict.
# CENSUS_OWNED is set only where this script chose the path, so that a file the caller named is not removed.
CENSUS_OWNED=""
ORACLE_JUNIT=""
trap 'rm -f "$PROBE_ERR_FILE" "$MYPY_PROBE" ${CENSUS_OWNED:+"$CENSUS_OWNED"} ${ORACLE_JUNIT:+"$ORACLE_JUNIT"}; rm -rf "$PROBE_DIR"' EXIT
trap 'rm -f "$PROBE_ERR_FILE" "$MYPY_PROBE" ${CENSUS_OWNED:+"$CENSUS_OWNED"} ${ORACLE_JUNIT:+"$ORACLE_JUNIT"}; rm -rf "$PROBE_DIR"; exit 130' INT TERM
# Five lines, since a SyntaxError's `File ...` line comes before its source and caret.
probe_err() { [[ -n "$PROBE_ERR_FILE" ]] && tail -5 "$PROBE_ERR_FILE" 2>/dev/null; }

# resolved_python <candidate> [with_package]: the absolute path of a candidate that has the tools, else failure.
# The probe runs in an empty directory with -P, since the source tree in the current directory would answer for a
# package that is not installed. The path is made absolute, since `.venv/bin/python` would not be found from there. The
# token says that Python ran it: `echo` would exit 0 too.
resolved_python() {
  local candidate=$1 want_package=${2:-} out modules
  candidate=$(command -v "$candidate" 2>/dev/null) || return 1
  [[ -n "$candidate" ]] || return 1
  [[ "$candidate" == /* ]] || candidate="$PWD/$candidate"
  modules=$(probe_modules)
  [[ -n "$want_package" ]] && modules="mfgarchon, $modules"
  out=$(cd "$PROBE_DIR" && "$candidate" -P -c "import $modules, sys; sys.stdout.write('MFGARCHON_OK')" 2>"${PROBE_ERR_FILE:-/dev/null}")
  [[ "${out##*$'\n'}" == "MFGARCHON_OK" ]] || return 1
  # ruff and mypy are part of the choice: refused after it, the candidates further down would not be tried.
  (cd "$PROBE_DIR" && "$candidate" -P -m ruff --version) >/dev/null 2>>"${PROBE_ERR_FILE:-/dev/null}" || return 1
  (cd "$PROBE_DIR" && "$candidate" -P -m mypy --version) >/dev/null 2>>"${PROBE_ERR_FILE:-/dev/null}" || return 1
  printf '%s' "$candidate"
  return 0
}

# This directory is the script's own: that it cannot be made says nothing about an interpreter.
[[ -n "$PROBE_DIR" ]] || cannot_run "could not create a scratch directory (mktemp -d failed).
No interpreter was probed, so this says nothing about any of them."

# An MFG_PYTHON that is set, be it empty, is used or nothing is: a search past it would gate with an interpreter that
# nobody named.
CANDIDATES=(python python3 /opt/homebrew/Caskroom/miniforge/base/envs/mfg_env/bin/python)

if [[ -n "${MFG_PYTHON+x}" ]]; then
  PY=$(resolved_python "$MFG_PYTHON") \
    || cannot_run "MFG_PYTHON=${MFG_PYTHON:-<empty>} is unusable: it must exist and import
$(probe_modules) plus ruff and mypy, probed from a scratch directory outside the source tree.
ruff is deliberately absent from the dev group (#2172): its version has one owner,
.pre-commit-config.yaml, and is read at runtime. 'uv sync' and 'uv venv' install no pip, so use
whichever installer that environment has:
    uv pip install \"ruff==\$(python scripts/update_ruff_version.py --print-current)\"
    pip install     \"ruff==\$(python scripts/update_ruff_version.py --print-current)\"
cvxpy, gmsh, torch and jax are optional packages outside the dev group: CONTRIBUTING.md has the install command.
$(probe_err)
It is set explicitly, so it is used or nothing is: this does NOT fall back to another interpreter."
else
  # First one that imports the package too, which is the project's own where there is one.
  PY=""
  for candidate in "${CANDIDATES[@]}"; do
    if PY=$(resolved_python "$candidate" with_package); then break; fi
    PY=""
  done
  # Then any with the tools, so that the checks report a package that does not import.
  if [[ -z "$PY" ]]; then
    for candidate in "${CANDIDATES[@]}"; do
      if PY=$(resolved_python "$candidate"); then break; fi
      PY=""
    done
  fi
  [[ -n "$PY" ]] || cannot_run "no interpreter found with $(probe_modules) plus ruff and mypy.
ruff is deliberately absent from the dev group (#2172): its version has one owner,
.pre-commit-config.yaml, and is read at runtime. 'uv sync' and 'uv venv' install no pip, so use
whichever installer that environment has:
    uv pip install \"ruff==\$(python scripts/update_ruff_version.py --print-current)\"
    pip install     \"ruff==\$(python scripts/update_ruff_version.py --print-current)\"
cvxpy, gmsh, torch and jax are optional packages outside the dev group: CONTRIBUTING.md has the install command.
$(probe_err)"
fi

# -m, since the directory of a pyenv or uv shim holds no ruff. -P, since -m puts the current directory first on
# sys.path, where a `ruff/` in the tree would answer for the linter.
RUFF=("$PY" -P -m ruff)

# For the scripts that import mfgarchon. sys.path[0] is scripts/ there, so without this tree on the path the checkout
# of an editable install answers, which from a worktree is another one (#2154).
# Not exported: ruff, mypy and pytest run with -P, and an exported path would give the tree back to them.
PYS=(env "PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}" "$PY")

# Printed again beside the verdict: the last lines are the ones that get read.
printf 'gate interpreter : %s (%s)\n' "$PY" "$("$PY" -V 2>&1)"
printf 'gate ruff        : %s\n' "$("${RUFF[@]}" --version 2>&1)"
printf 'gate mypy        : %s\n' "$("$PY" -P -m mypy --version 2>/dev/null || echo unknown)"
if [[ $RELEASE -eq 1 ]]; then
  # The commit that a release verdict is about, and whether the tree is that commit. It is measured again at the
  # end. A git that fails is reported as failed, and not as a clean tree.
  gate_commit() {
    local sha status
    sha="$(git rev-parse HEAD 2>&1)" || { printf 'unknown (git rev-parse HEAD failed: %s)' "${sha%%$'\n'*}"; return; }
    status="$(git status --porcelain 2>&1)" || { printf '%s (unknown: git status failed: %s)' "$sha" "${status%%$'\n'*}"; return; }
    if [[ -z "$status" ]]; then
      printf '%s (clean)' "$sha"
    else
      printf '%s (dirty: git status --porcelain lists %s path(s))' "$sha" "$(printf '%s\n' "$status" | wc -l | tr -d ' ')"
    fi
  }
  GATE_COMMIT="$(gate_commit)"
  printf 'gate mode        : --release (@slow included)\n'
  printf 'gate commit      : %s\n' "$GATE_COMMIT"
  printf 'gate mode        : a release verdict also needs a regular-gate run (./scripts/local_ci.sh) on the same commit, which holds the warning ratchet this run skips\n'
fi
# Asked as the scripts are launched, from scripts/ and with PYS: at the root `python -c` finds this tree whatever the
# scripts would import.
GATE_PKG=$( (cd scripts && "${PYS[@]}" -c 'import mfgarchon,pathlib;print(pathlib.Path(mfgarchon.__file__).resolve().parent)') 2>/dev/null || echo unknown )
printf 'gate package     : %s\n' "$GATE_PKG"
# Equal paths, with symlinks resolved: a worktree can lie inside the main checkout, so a prefix would match both.
# `unknown` is a package that does not import, which the checks report.
if [[ "$GATE_PKG" != unknown && "$GATE_PKG" != "$(pwd -P)/mfgarchon" ]]; then
  cannot_run "the gate imported mfgarchon from $GATE_PKG
but it is gating $(pwd -P). Every verdict below would be about the other tree, so none is produced.
From a worktree this is #2154: the scripts resolve through setuptools' editable finder, whose
mapping names the original checkout, unless this tree is on their PYTHONPATH -- which the PYS array
above puts there. Reaching this line means the tree has no importable mfgarchon of its own: check
that you are in the repository root and that the package directory is present.
(cannot_run's closing advice below is about the interpreter and does not apply here; its remedy is
fixed text shared by every caller.)"
fi

# A line marked `# MUTATED` is wrong on purpose. One in the package was left there by hand or by a killed run of the
# mypy step, and the checks would judge code that nobody wrote (#1849).
if MUTATED_LEFTOVER=$(grep -rn '# MUTATED' mfgarchon/ 2>/dev/null) && [[ -n "$MUTATED_LEFTOVER" ]]; then
  cannot_run "a mutation marker is still in the source tree. Restore the file, or delete it if git
does not track it, and re-run.

$MUTATED_LEFTOVER"
fi

fail=0
step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }
check() {
  verdicts=$((${verdicts:-0} + 1))
  if [[ $1 -eq 0 ]]; then printf '\033[32mPASS\033[0m %s\n' "$2"
  else printf '\033[31mFAIL\033[0m %s\n' "$2"; fail=1; fi
}

# .pre-commit-config.yaml owns ruff's version. Another version is a warning: it may format differently, and the run is
# still worth having. The reader's stderr is shown, since an empty answer turns the warning off. `$PWD`, since a
# relative `$0` no longer resolves after the `cd` above.
RUFF_PIN=$("${PYS[@]}" -P "$PWD/scripts/update_ruff_version.py" --print-current) || RUFF_PIN=""
RUFF_HAVE=$("${RUFF[@]}" --version 2>/dev/null | awk '{print $2}')
if [[ -n "$RUFF_PIN" && -n "$RUFF_HAVE" && "$RUFF_PIN" != "$RUFF_HAVE" ]]; then
  printf '\033[33mWARN\033[0m ruff %s in the gate interpreter, but .pre-commit-config.yaml pins %s -- formatting may disagree with CI\n' \
    "$RUFF_HAVE" "$RUFF_PIN"
fi

step "Ruff format"
# The whole repository, as pyproject.toml filters it. Do not pass file names: ruff then skips the filters and reads
# any file as Python, and `ruff format` rewrites YAML or JSON that parses.
"${RUFF[@]}" format --check .; check $? "ruff format --check ."

step "Ruff lint (full ruleset, includes tests/ which CI does not)"
"${RUFF[@]}" check .; check $? "ruff check ."

# ci.yml's scope and flags: others here would let the two disagree (#2107). `--follow-imports=silent` leaves out the
# errors of dependencies without annotations.
step "MyPy type gate (config subpackage -- mirrors the blocking job in ci.yml)"
# A control first, since a silenced mypy passes too: a file with a type error that mypy must report. It sees a setting
# for the whole subpackage, and not one inside another file. The probe's name stays fixed, since .gitignore lists it:
# under another one, a killed run's leftover could be committed.
# -P for the reason given at RUFF.
printf '# MUTATED -- local_ci.sh mypy control. A leftover means a gate run was killed; DELETE THIS\n# FILE (rm -f mfgarchon/config/_gate_probe.py): it is untracked and gitignored, so git neither restores\n# nor lists it.\ndef _gate_probe() -> int:\n    x: int = "not an int"\n    return x\n' > "$MYPY_PROBE"
# Another run on this checkout uses the same path, and may have removed the file.
[[ -f "$MYPY_PROBE" ]] || cannot_run "the mypy control's probe could not be written to $MYPY_PROBE,
or was removed before it could be read -- a concurrent gate run on this checkout is the usual
cause. Nothing about the type gate was verified, so its result is not reported."
# The planted error's own code, and not mypy's exit status, which a file cut short would set too. Captured first:
# under pipefail a pipe would return mypy's 1 also where grep matches.
_probe_out=$("$PY" -P -m mypy "$MYPY_PROBE" --follow-imports=silent 2>&1)
if ! grep -q '\[assignment\]' <<<"$_probe_out"; then
  rm -f "$MYPY_PROBE"
  cannot_run "the mypy control did not report the assignment error planted in $MYPY_PROBE. Either
mypy is silenced in mfgarchon.config -- check for an ignore_errors override or a disabled error
code -- or the probe was not written whole. Nothing about the type gate was verified."
fi
rm -f "$MYPY_PROBE"

_mypy_out=$("$PY" -P -m mypy mfgarchon/config --follow-imports=silent 2>&1)
_mypy_rc=$?
printf '%s\n' "$_mypy_out"
# mypy's exit status does not say whether it could not run or found an error, so that is read off its output. What is
# not recognised here counts as an error in the code.
_mypy_env_fault=""
grep -q "Error importing plugin" <<<"$_mypy_out" && _mypy_env_fault="a mypy plugin failed to load"
# A module that is not found is the environment's fault only where pyproject.toml declares it. Else it is a wrong
# import.
while read -r _m; do
  [[ -n "$_m" ]] || continue
  if grep -qE "^\s*[\"']${_m}([\"'~=<>!\[]|\s|$)" pyproject.toml; then
    _mypy_env_fault="the declared dependency '${_m}' is not installed"
    break
  fi
# On one line first: mypy wraps its output, at some widths inside the phrase.
done < <(tr '\n' ' ' <<<"$_mypy_out" | grep -oE 'library stub for module named "[^"]+"' | sed 's/.*"\(.*\)"/\1/' | cut -d. -f1)

if [[ -n "$_mypy_env_fault" ]]; then
  cannot_run "$_mypy_env_fault, so mypy could not analyse the subject -- this is not a type error in
the code. See its output above. Install the dev extra into $PY and re-run."
fi
check $_mypy_rc "mfgarchon/config type-checks clean (the gate that otherwise only runs on GitHub)"

step "Workflow integrity"
# A workflow that parses can still be dead: GitHub rejects a file whose `needs:` names a job that is not there, and
# then runs none of its jobs.
"$PY" -P -c "
import sys, yaml, pathlib
bad = []
for f in sorted(pathlib.Path('.github/workflows').glob('*.y*ml')):
    try:
        d = yaml.safe_load(open(f)) or {}
    except Exception as e:
        bad.append(f'{f}: does not parse: {e}')
        continue
    jobs = d.get('jobs') or {}
    if not jobs:
        bad.append(f'{f}: declares no jobs')
        continue
    for name, job in jobs.items():
        needs = job.get('needs')
        if needs:
            needs = [needs] if isinstance(needs, str) else needs
            for n in needs:
                if n not in jobs:
                    bad.append(f'{f}: job {name!r} needs {n!r}, which is not defined -- GitHub will reject the whole file')
        if not (job.get('steps') or job.get('uses')):
            bad.append(f'{f}: job {name!r} has no steps')
for b in bad:
    print(b)
sys.exit(1 if bad else 0)
"
check $? "workflows parse, declare jobs, and have no dangling needs"

# A ratchet that has stopped seeing reports a stable or falling count. Here each one shows that it finds a planted
# case.
step "Ratchet self-tests (the instruments, before their numbers)"
# This gate makes no network call: family-emptied.yml runs the `--online` half of family_queue's self-test.
for _selftest in check_fail_fast check_assertion_strength check_citations check_warnings check_manifests check_mypy_scope check_docstring_kwargs family_queue check_oracle_pins check_layering; do
  "${PYS[@]}" "scripts/${_selftest}.py" --self-test || { check 1 "ratchet self-tests: ${_selftest} cannot see what it counts"; }
done
check 0 "every fast ratchet still detects what it claims to detect"

step "Fail-fast ratchet"
"${PYS[@]}" scripts/check_fail_fast.py --path mfgarchon --check-baseline scripts/fail_fast_baseline.json
check $? "no new silent fallbacks vs baseline"

# A package that is imported at module level and not declared raises ImportError on a fresh install once no other
# package brings it. A guarded import does not: it is reported and fails nothing.
step "Manifest ratchet"
"${PYS[@]}" scripts/check_manifests.py
check $? "every unguarded import is declared in pyproject.toml"

# An example that passes a keyword its callee no longer has (#2346). It parses the examples and runs none, so it covers
# those that nothing runs.
step "Docstring keyword ratchet"
"${PYS[@]}" scripts/check_docstring_kwargs.py --check-baseline scripts/docstring_kwargs_baseline.json
check $? "no docstring example newly passes a keyword its callee does not have"

# Quantities with one owner. It fails in both directions, so that a consolidation is recorded. Its exit 2 says that a
# search pattern no longer finds its own control, so that no verdict is given.
step "Single-source ratchet"
"${PYS[@]}" scripts/check_single_source.py --baseline scripts/single_source_baseline.json
check $? "no new site restating a single-owner quantity"

# `path.py:NNN` in tracked prose. One is judged where its own line names a symbol, and the baseline records which have
# drifted from theirs (#2102). A version bump turns this red, since it moves citations into the exempt CHANGELOG.md:
# .github/PULL_REQUESTS.md, *Version-bump checklist*, says when to record the baseline again.
step "Citation ratchet"
"${PYS[@]}" scripts/check_citations.py --check-baseline scripts/citation_baseline.json
check $? "no citation newly entered the review queue, and none left it unrecorded"

# A lower layer of mfgarchon does not import an upper one (user ruling, 2026-11-11, #2938). The script lists the
# exceptions. An unlisted one fails, and so does a listed one that is gone.
step "Layering check (a lower layer does not import an upper one)"
"${PYS[@]}" scripts/check_layering.py --root .
check $? "every upward import, unresolved owner and dynamic site is listed, and every listed one exists"

# One count for each package that mypy scans, `config` included; the mypy step above gates `config` alone. It fails in
# both directions. A package that mypy's settings exclude has a status and no count, since its silence is not zero
# errors.
step "MyPy scope ratchet (the subpackages the gate step does not check)"
"${PYS[@]}" scripts/check_mypy_scope.py --check-baseline scripts/mypy_scope_baseline.json
check $? "no package's type-error count moved, and none left the scan"

if [[ $FAST -eq 0 || $TEXT -eq 1 ]]; then
  # In page order, as a reader would run them (#3024).
  step "The user pages run"
  "${PYS[@]}" scripts/check_doc_pages.py
  check $? "every python block of the user pages runs, in page order"

  # Minutes, so not in the regular gate: the nightly run holds it between releases.
  if [[ $RELEASE -eq 1 ]]; then
    step "The examples run"
    "${PYS[@]}" scripts/check_doc_pages.py --examples
    check $? "every script and notebook under examples/ runs to its end"
  fi
fi

if [[ $TEXT -eq 1 ]]; then
  # README's first example, its install commands and its list of packages.
  step "The tests that read README"
  PYTHONSAFEPATH=1 "$PY" -P -m pytest -q --disable-warnings \
    tests/unit/test_install_commands_name_real_extras_2167.py \
    tests/unit/test_required_packages_are_imported_plainly_2930.py \
    tests/integration/test_readme_example_3181.py
  check $? "README's first example holds, every install command names a real extra, and README lists what pyproject requires"
fi

if [[ $FAST -eq 0 ]]; then
  # Every cell is a coupled solve that an external oracle judges. A cell that recovers fails too, until the baseline
  # records it.
  step "Capability matrix (public solve surface vs external oracles)"
  "${PYS[@]}" scripts/capability_matrix.py --self-test
  check $? "the capability cells still go red under injected drift"

  "${PYS[@]}" scripts/capability_matrix.py --check-baseline scripts/capability_baseline.json
  check $? "no capability change vs baseline"

  step "Test suite (CI marker set, xdist parallel, no coverage)"
  # PYTHONSAFEPATH beside -P: xdist's workers do not inherit the flag. --disable-warnings hides the summary alone, and
  # tests/conftest.py writes the warnings' identities to MFGARCHON_WARNING_CENSUS for the ratchet below (#2119).
  if [[ -z "${MFGARCHON_WARNING_CENSUS:-}" ]]; then
    CENSUS_OWNED="${TMPDIR:-/tmp}/mfgarchon-warnings.$$.json"
    export MFGARCHON_WARNING_CENSUS="$CENSUS_OWNED"
  fi
  # The suite's results, for its last step. The nonce says that the file is this run's.
  ORACLE_JUNIT="${TMPDIR:-/tmp}/mfgarchon-gate-junit.$$.xml"
  ORACLE_NONCE="gate-$$-$RANDOM"
  rm -f "$ORACLE_JUNIT"
  MARKERS="$(cat "$(dirname "$0")/ci_markers.txt")"
  if [[ $RELEASE -eq 1 ]]; then
    # The regular marker set minus its `not slow and `; a set that no longer starts that way is refused, not guessed at.
    [[ "$MARKERS" == "not slow and "* ]] || cannot_run "--release: ci_markers.txt does not start with 'not slow and ': $MARKERS"
    MARKERS="${MARKERS#not slow and }"
  fi
  PYTHONSAFEPATH=1 "$PY" -P -m pytest tests/ -n auto \
    -m "$MARKERS" \
    -q --durations=10 --disable-warnings \
    -o junit_family=xunit1 -o "junit_suite_name=$ORACLE_NONCE" --junitxml="$ORACLE_JUNIT"
  check $? "full suite"

  # The suite lists no warnings, so the new ones are reported here.
  if [[ $RELEASE -eq 1 ]]; then
    # The baseline holds the regular marker set's warnings, and the @slow tests emit their own.
    printf '\n\033[33mSKIPPED\033[0m warning ratchet (--release: its baseline is the regular marker set)\n'
  else
    "${PYS[@]}" scripts/check_warnings.py
    check $? "no warning identity appeared that the baseline does not hold"
  fi

  # A marker, a rename, a skip or an --ignore takes a test out of the suite and leaves it green (#1875).
  # "$PY" and not PYS: the check collects the files as the suite's line does.
  step "The tests #2512 counts passed in this run"
  PIN_ARGS=(--junit "$ORACLE_JUNIT" --nonce "$ORACLE_NONCE")
  [[ $RELEASE -eq 1 ]] && PIN_ARGS+=(--release)
  "$PY" scripts/check_oracle_pins.py "${PIN_ARGS[@]}"
  check $? "every oracle cell, row, convention and pin #2512 pins passed in this suite run"
else
  printf '\n\033[33mSKIPPED\033[0m test suite (%s)\n' "$1"
fi

# Two reports, not checks: how many tests assert only what a wrong answer of the right shape would pass too, and how
# the number of test functions differs from main's (tests/ADMISSION.md).
if [[ $FAST -eq 0 ]]; then
  "${PYS[@]}" scripts/check_assertion_strength.py || true
fi
"${PYS[@]}" scripts/check_test_count.py || true

printf '\ngate interpreter : %s (%s)\n' "$PY" "$("$PY" -V 2>&1)"
printf 'gate ruff        : %s\n' "$("${RUFF[@]}" --version 2>&1)"
printf 'gate mypy        : %s\n' "$("$PY" -P -m mypy --version 2>/dev/null || echo unknown)"
printf 'gate package     : %s\n' "$GATE_PKG"
# Here too, since the lines at the head are far above the verdict.
if [[ -n "$RUFF_PIN" && -n "$RUFF_HAVE" && "$RUFF_PIN" != "$RUFF_HAVE" ]]; then
  printf '\033[33mWARN\033[0m ruff %s ran, but .pre-commit-config.yaml pins %s\n' "$RUFF_HAVE" "$RUFF_PIN"
fi
[[ $TEXT -eq 1 ]] && printf 'gate mode        : text only, no test suite ran\n'
[[ $RELEASE -eq 1 ]] && printf 'gate mode        : --release; a release verdict also needs a regular-gate run (./scripts/local_ci.sh) on the same commit, which holds the warning ratchet this run skips\n'
if [[ $RELEASE -eq 1 ]]; then
  GATE_COMMIT_END="$(gate_commit)"
  if [[ "$GATE_COMMIT_END" == "$GATE_COMMIT" ]]; then
    printf 'gate commit      : %s, measured again at the end\n' "$GATE_COMMIT_END"
  else
    printf 'gate commit      : at the end %s; at the start %s: the two measurements differ\n' "$GATE_COMMIT_END" "$GATE_COMMIT"
  fi
fi
if [[ $fail -eq 0 ]]; then
  printf '\033[32mGATE GREEN\033[0m -- safe to push.\n'
else
  printf '\033[31mGATE RED\033[0m -- do not push.\n'
fi
exit $fail
