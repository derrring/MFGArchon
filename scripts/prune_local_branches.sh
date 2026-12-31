#!/usr/bin/env bash
# Prints what is known about each branch: whether its work has landed on main. It deletes nothing, and says what it saw
# and not what to do.
# `git branch --merged` cannot tell, since a squash merge leaves no commit of the branch on main.
set -euo pipefail

# Sourced, this file defines `absorbed` and runs nothing, so that a test can call it.
_PRUNE_SOURCED=0
[[ "${BASH_SOURCE[0]}" != "${0}" ]] && _PRUNE_SOURCED=1

if [[ "$_PRUNE_SOURCED" -eq 0 && -n "${1:-}" ]]; then
  echo "This tool takes no arguments and does not delete. It prints evidence; you decide." >&2
  exit 2
fi

if [[ "$_PRUNE_SOURCED" -eq 0 ]]; then
  cd "$(git rev-parse --show-toplevel)"
fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

# Whether the branch adds nothing to main: merging it leaves main's tree as it is.
# A branch that was squash-merged is recognised only until main changes the same lines again; then the merge conflicts
# and the branch reads as not landed. So `absorbed` may miss a landed branch, and never takes an unlanded one for landed.
# The name of a merged pull request is read first.
absorbed() {
  local mb tree main_tree
  mb=$(git merge-base origin/main "$1" 2>/dev/null) || return 1
  git diff --quiet "$mb" "$1" 2>/dev/null && return 2   # 2 = no content difference, distinct from absorbed
  main_tree=$(git rev-parse "origin/main^{tree}" 2>/dev/null) || return 1
  tree=$(git merge-tree --write-tree origin/main "$1" 2>/dev/null) || return 1
  [[ "$tree" == "$main_tree" ]]
}

if [[ "$_PRUNE_SOURCED" -eq 1 ]]; then
  return 0 2>/dev/null || true
fi
if ! git merge-tree --write-tree HEAD HEAD >/dev/null 2>&1; then
  echo "ABORT: this git has no \`merge-tree --write-tree\` (needs >= 2.38). Without it every branch" >&2
  echo "       would classify as not-absorbed, which reads as 'nothing to prune' rather than as a" >&2
  echo "       broken check. Found: $(git --version)" >&2
  exit 1
fi

REPO_SLUG=$(gh repo view --json nameWithOwner -q .nameWithOwner)

git worktree list --porcelain | awk '/^branch /{sub("refs/heads/","",$2); print $2}' | sort -u > "$TMP/held.txt"

TOTAL=$(gh api "search/issues?q=repo:${REPO_SLUG}+is:pr+is:merged&per_page=1" -q .total_count)
# gh exits 0 with no output where the key is missing, and an empty number would pass the comparison below.
[[ "$TOTAL" =~ ^[0-9]+$ ]] || { echo "ABORT: could not read the merged-PR total." >&2; exit 1; }
gh pr list --state merged --limit $((TOTAL + 50)) --json headRefName -q '.[].headRefName' | sort -u > "$TMP/merged.txt"
GOT=$(wc -l < "$TMP/merged.txt")
if [[ "$GOT" -lt $((TOTAL / 2)) ]]; then
  echo "ABORT: fetched $GOT merged head refs against $TOTAL merged PRs -- looks truncated." >&2
  exit 1
fi
# A list cut short would report an open branch as landed.
OPEN_TOTAL=$(gh api "search/issues?q=repo:${REPO_SLUG}+is:pr+is:open&per_page=1" -q .total_count)
[[ "$OPEN_TOTAL" =~ ^[0-9]+$ ]] || OPEN_TOTAL=0
gh pr list --state open --limit $((OPEN_TOTAL + 50)) --json headRefName -q '.[].headRefName' | sort -u > "$TMP/open.txt"


: > "$TMP/disposable.txt"
printf '%-46s %s\n' "BRANCH" "OBSERVED"
while read -r b; do
  if grep -qxF "$b" "$TMP/held.txt";   then printf '%-46s %s\n' "$b" "held by a worktree"; continue; fi
  if grep -qxF "$b" "$TMP/open.txt";   then printf '%-46s %s\n' "$b" "head ref of an OPEN pr"; continue; fi
  if grep -qxF "$b" "$TMP/merged.txt"; then
    printf '%-46s %s\n' "$b" "head ref of a merged pr (NAME match only; shas not compared)"
    echo "$b" >> "$TMP/disposable.txt"; continue
  fi
  set +e; absorbed "$b"; rc=$?; set -e
  case "$rc" in
    0) printf '%-46s %s\n' "$b" "merging it into origin/main changes nothing"; echo "$b" >> "$TMP/disposable.txt"; continue ;;
    2) printf '%-46s %s\n' "$b" "no content difference from its merge-base (empty commits only)"; continue ;;
  esac
  n=$(grep -oE '[0-9]{3,4}' <<<"$b" | head -1 || true)
  st=""
  if [[ -n "$n" ]]; then
    st=$(gh issue view "$n" --json state -q .state 2>/dev/null || true)
    [[ -z "$st" ]] && st=$(gh pr view "$n" --json state -q .state 2>/dev/null || true)
  fi
  case "$st" in
    MERGED) printf '%-46s %s\n' "$b" "name contains $n, which is MERGED (no relation established)"
            echo "$b" >> "$TMP/disposable.txt" ;;
    OPEN)   printf '%-46s %s\n' "$b" "name contains $n, which is OPEN" ;;
    CLOSED) printf '%-46s %s\n' "$b" "name contains $n, CLOSED -- closed does not mean merged" ;;
    *)      printf '%-46s %s\n' "$b" "unmerged, no reference found" ;;
  esac
done < <(
  # Local and remote ones: a branch may exist on one side only. `lstrip=2` and not `short`, which writes `heads/<name>`
  # where a tag has the same name.
  { git for-each-ref refs/heads/ --format='%(refname:lstrip=2)'
    git for-each-ref refs/remotes/origin/ --format='%(refname:lstrip=3)'
  } | grep -vxE 'main|HEAD' | sort -u
)

echo
echo "$(wc -l < "$TMP/disposable.txt" | tr -d ' ') branch(es) show evidence of having landed."
echo "Read the branch before acting. Two of the three signals above are weak by construction:"
echo "  - the merged-pr signal compares NAMES; names are reused after a merge."
echo "  - a 3-4 digit run in a branch name may be a grid size, not an issue number."
echo "A name may exist locally, on origin, or both -- the scopes are pooled above because a branch"
echo "invisible in one of them is exactly what this script existed to miss. Delete accordingly:"
echo "  local : git branch -D <name>            (record the sha first -- -D discards the reflog)"
echo "  remote: git push origin --delete <name> (record the sha first -- there is no reflog there)"
