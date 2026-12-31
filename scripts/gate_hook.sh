#!/usr/bin/env bash
# The pre-push hook's way to run scripts/local_ci.sh. It is not a second gate: it runs that one, keeps its whole
# output in a file, prints a short summary and passes the exit code on.
#
# The summary is short because pre-commit writes a hook's output in one call to a pipe that can be non-blocking. More
# than the pipe holds, 64 KB, ends pre-commit with an error of its own, in place of what the gate said (#2117). A red
# gate's output can be longer than that.
set -uo pipefail

# A name for each process, since two gates at once would write into one file and one summary would then speak of the
# other run. The last line printed names the file.
LOG="${MFGARCHON_GATE_LOG:-${TMPDIR:-/tmp}/mfgarchon-gate.$$.log}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# A push that changes only text runs no test suite (user ruling, 2026-12-29): each path is a `.md` file or the
# citation baseline, which a text change re-records. pre-commit names the two ends of the push. A name that is unset,
# a git that fails, an empty list or one other path leaves the full gate.
# Limit: the commit pushed before this one is taken to have passed a gate, which a push with --no-verify did not run.
# Limit: of a push of several branches, pre-commit names the first only.
if [[ $# -eq 0 && -n "${PRE_COMMIT_FROM_REF:-}" && -n "${PRE_COMMIT_TO_REF:-}" ]] &&
  CHANGED=$(git -C "$HERE/.." diff --no-renames --name-only "$PRE_COMMIT_FROM_REF" "$PRE_COMMIT_TO_REF" --) &&
  [[ -n "$CHANGED" ]]; then
  grep -qvE '\.md$|^scripts/citation_baseline\.json$' <<<"$CHANGED"
  [[ $? -eq 1 ]] && set -- --text  # 1: no line is anything else. 2 is an error, and leaves the full gate.
fi

# Not inside `if ! ...; then`: there `$?` is the status of the negation, and a red gate would come back as 0.
"$HERE/local_ci.sh" "$@" >"$LOG" 2>&1
rc=$?

# Colours off first: an escape sits between FAIL and the space after it, so `grep 'FAIL '` would miss every verdict.
# LC_ALL=C and grep -a: in a UTF-8 locale BSD sed stops at the first invalid byte and drops the rest.
plain() { LC_ALL=C sed $'s/\033\\[[0-9;]*m//g' "$LOG"; }

# The gate prints the lines about its tools at its head and at its end; once is enough here. The failures are capped
# and the verdict below is not, or many failing tests would push it out.
plain | grep -aE '^gate [a-z]+ +:' | awk '!seen[$0]++' || true
plain | grep -aE '^(FAILED|ERROR) |^(FAIL|WARN) ' | head -40
plain | grep -aE '^(PASS|SKIPPED) ' | head -20
# Read once into a variable: with `grep -q` in a pipe, sed dies of SIGPIPE at the first match, and pipefail makes that
# the pipe's status.
verdict=$(plain | grep -aE '^GATE (GREEN|RED|CANNOT RUN)' || true)
case "$verdict" in
  *"GATE CANNOT RUN"*)
    # The whole paragraph: it says what was measured and how to repair the environment, and it is short.
    plain | sed -n '/^GATE CANNOT RUN/,$p'
    ;;
  "") printf 'GATE VERDICT MISSING -- the gate did not reach its own conclusion\n' ;;
  *)  printf '%s\n' "$verdict" ;;
esac
printf 'gate log (%s lines, %s bytes): %s\n' "$(wc -l <"$LOG" | tr -d ' ')" "$(wc -c <"$LOG" | tr -d ' ')" "$LOG"
exit "$rc"
