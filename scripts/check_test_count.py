#!/usr/bin/env python3
"""Print how this tree changes the number of test functions against `main`, and how the last commits on `main` did.

Which tests are committed is tests/ADMISSION.md, and the third PR in a row that raises their number goes to the user (user
ruling, 2026-12-16). The number is that of the lines `def test_` under tests/, which git reads for any commit without a
collection. A report: it fails nothing. A commit on `main` that leaves the number as it was does not end a row of rises.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHOWN = 5


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, stdout=subprocess.PIPE, text=True, check=True).stdout.strip()


def functions_in_tests(commit: str | None = None) -> int:
    """How many test functions `commit` holds; the working tree without one."""
    tree = [commit] if commit else []
    options = ["-hcE"] if commit else ["--untracked", "-hcE"]
    found = git("grep", *options, r"^[[:space:]]*(async )?def test_", *tree, "--", "tests")
    return sum(map(int, found.splitlines()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-ref", default="origin/main", help="ref whose merge base with HEAD is compared with")
    base_ref = parser.parse_args().base_ref
    base = git("merge-base", "HEAD", base_ref)

    here, before = functions_in_tests(), functions_in_tests(base)
    print(f"test functions: {here} here, {before} at {git('log', '-1', '--format=%h %cs', base)}: {here - before:+d}")

    changes, count = [], functions_in_tests(base_ref)
    for commit in git("rev-list", "--first-parent", "--min-parents=1", "--max-count=50", base_ref).splitlines():
        if len(changes) == SHOWN:
            break
        earlier = functions_in_tests(f"{commit}^")
        if earlier != count:
            changes.append(count - earlier)
            print(f"  {count - earlier:+5d}  {git('log', '-1', '--format=%h %s', commit)}")
        count = earlier
    if here > before and len(changes) >= 2 and min(changes[:2]) > 0:
        print("At least the third rise in a row: it goes to the user (tests/ADMISSION.md).")


if __name__ == "__main__":
    main()
