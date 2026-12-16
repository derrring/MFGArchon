#!/usr/bin/env python3
"""Hold the number of committed tests to a recorded baseline: test functions and collected nodes.

User ruling, 2026-12-16 (#3088 comment 7766837309): before 1.0 a test is committed only in the four
classes of AGENTS.md § Admission, and nothing stopped a PR from adding one outside them. The count is
held exactly. A rise fails until the PR's own diff raises the baseline, which puts every addition in
the diff its review reads. A fall fails until the baseline records it, because the slack a deletion
left would let a later addition through without touching this file.

WHAT IT COUNTS: pytest's own collection of `tests/` with every marker selected (`-m ""`), read from
the session's items once collection has finished. Nodes are the items; functions are the item ids
with the parametrisation removed, so an inherited test method counts once per class that runs it.

THE REFUSAL (exit 2). A module that skips at import, as `pytest.importorskip("cvxpy")` at module level
does, yields no items and no error, and `--collect-only` reports only a smaller total. Measured
2026-12-16 at 2879d20f9: an interpreter without cvxpy collects 10,231 nodes where one with it
collects 10,268, the 37 missing from two modules and named nowhere in pytest's output. Read as a
count, that is 37 deleted tests. So a collection report that skipped or failed refuses the count,
naming the module and its reason, and the gate is run under an interpreter that imports every
optional dependency a test module needs at import.

THE DELTA is printed against the baseline as committed at `git merge-base HEAD <ref>` (default
`origin/main`), with that commit's sha and date. A remote-tracking ref nobody has fetched gives an
older base, and the delta then includes every PR merged since; the date is printed so that shows.
It informs; the verdict is the comparison with the baseline in this tree.

SELF-TEST, run first inside --check-baseline and --write-baseline: a two-file project in a temporary
directory must count 2 functions and 4 nodes, and adding a module that skips at import must make the
count refuse. Without the second half the refusal is a branch nothing has seen fire.

Exit codes: 0 count equals the baseline; 1 it differs; 2 the count was refused or could not be made.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = REPO / "scripts" / "test_count_baseline.json"
PYTEST_ARGS = ["--collect-only", "-qq", "-m", "", "-p", "no:cacheprovider", "tests"]

_COLLECTOR = r"""
import json, sys
import pytest

class _Collector:
    def __init__(self):
        self.refused = []
        self.ids = None

    def pytest_collectreport(self, report):
        if report.skipped or report.failed:
            longrepr = report.longrepr
            reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr).strip().splitlines()[-1:]
            self.refused.append({"node": report.nodeid, "outcome": report.outcome, "reason": str(reason)})

    def pytest_collection_finish(self, session):
        self.ids = [item.nodeid for item in session.items]

collector = _Collector()
rc = int(pytest.main(sys.argv[2:], plugins=[collector]))
with open(sys.argv[1], "w") as fh:
    json.dump({"rc": rc, "refused": collector.refused, "ids": collector.ids}, fh)
"""


class CountRefusedError(Exception):
    """The count does not cover the suite, or could not be taken."""


def count(cwd: Path, pytest_args: list[str]) -> dict[str, int]:
    """Collect in a child interpreter and return {"functions", "nodes"}; raise CountRefusedError otherwise."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "collected.json"
        proc = subprocess.run(
            [sys.executable, "-P", "-c", _COLLECTOR, str(out), *pytest_args],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        if not out.exists():
            raise CountRefusedError(f"the collector wrote nothing (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
        result = json.loads(out.read_text())
    if result["refused"]:
        lines = [f"  {r['node']}: {r['outcome']} -- {r['reason']}" for r in result["refused"]]
        raise CountRefusedError(
            "these modules were not collected, so their tests are missing from the count:\n"
            + "\n".join(lines)
            + "\nRun the gate under an interpreter that imports what they need (MFG_PYTHON=...)."
        )
    if result["rc"] != 0:
        raise CountRefusedError(f"pytest --collect-only exited {result['rc']}:\n{proc.stdout[-2000:]}")
    ids = result["ids"] or []
    if not ids:
        raise CountRefusedError("collection returned no tests")
    return {"functions": len({i.split("[", 1)[0] for i in ids}), "nodes": len(ids)}


def self_test() -> None:
    """Raise CountRefusedError unless the counter counts a known project and refuses a skipped module."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pytest.ini").write_text("[pytest]\n")
        (root / "test_plain.py").write_text(
            textwrap.dedent("""
                import pytest

                def test_one():
                    pass

                @pytest.mark.parametrize("x", [1, 2, 3])
                def test_three(x):
                    pass
            """)
        )
        args = [
            "--collect-only",
            "-qq",
            "-p",
            "no:cacheprovider",
            "-c",
            str(root / "pytest.ini"),
            "--rootdir",
            str(root),
            str(root),
        ]
        got = count(root, args)
        if got != {"functions": 2, "nodes": 4}:
            raise CountRefusedError(f"self-test: a project of 2 functions and 4 nodes counted as {got}")
        (root / "test_skipped.py").write_text(
            'import pytest\npytest.importorskip("a_module_no_environment_has_3088")\n\ndef test_hidden():\n    pass\n'
        )
        try:
            got = count(root, args)
        except CountRefusedError as exc:
            if "test_skipped.py" not in str(exc):
                raise CountRefusedError(f"self-test: the refusal did not name the skipped module: {exc}") from None
        else:
            raise CountRefusedError(f"self-test: a module skipped at import was counted as {got} instead of refused")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def print_delta(live: dict[str, int], baseline: Path, base_ref: str) -> None:
    try:
        base = _git("merge-base", "HEAD", base_ref)
        stamp = _git("log", "-1", "--format=%h %cs", base)
    except subprocess.CalledProcessError:
        print(f"delta: no merge base of HEAD and {base_ref}, so no delta")
        return
    try:
        old = json.loads(_git("show", f"{base}:{baseline.resolve().relative_to(REPO).as_posix()}"))
    except (subprocess.CalledProcessError, ValueError):
        print(f"delta: no baseline at the merge base {stamp} of HEAD and {base_ref}, so no delta")
        return
    parts = ", ".join(f"{k} {live[k] - old[k]:+d}" for k in ("functions", "nodes"))
    print(f"delta against the merge base {stamp} of HEAD and {base_ref}: {parts}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-baseline", type=Path, metavar="FILE")
    mode.add_argument("--write-baseline", type=Path, metavar="FILE", nargs="?", const=DEFAULT_BASELINE)
    mode.add_argument("--show", action="store_true", help="print the live counts and exit")
    parser.add_argument(
        "--base-ref", default="origin/main", help="ref whose merge base with HEAD the delta is taken against"
    )
    args = parser.parse_args()

    try:
        if not args.show:
            self_test()
        live = count(REPO, PYTEST_ARGS)
    except CountRefusedError as exc:
        print(f"REFUSED: {exc}")
        return 2
    print(f"collected: {live['functions']} test functions, {live['nodes']} nodes")

    if args.show:
        return 0
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(live, indent=2) + "\n")
        print(f"wrote {args.write_baseline}")
        return 0

    try:
        recorded = json.loads(args.check_baseline.read_text())
        recorded = {k: int(recorded[k]) for k in ("functions", "nodes")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"REFUSED: cannot read the baseline {args.check_baseline}: {exc!r}")
        return 2
    print_delta(live, args.check_baseline, args.base_ref)
    if live == recorded:
        print(f"equal to the baseline: {recorded['functions']} functions, {recorded['nodes']} nodes")
        return 0
    for k in ("functions", "nodes"):
        if live[k] != recorded[k]:
            print(f"{k}: {live[k]} collected, {recorded[k]} in the baseline ({live[k] - recorded[k]:+d})")
    print(
        "A PR that adds or deletes tests records the new count in its own diff:\n"
        "    python scripts/check_test_count.py --write-baseline\n"
        "and its review checks each added or updated test against AGENTS.md § Admission."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
