#!/usr/bin/env python3
"""Hold the number of committed tests to a recorded baseline: test functions and collected nodes.

User ruling, 2026-12-16 (#3088 comment 7766837309): before 1.0 a test is committed only in the four
classes of AGENTS.md § Admission, and nothing stopped a PR from adding one outside them. The count is
held exactly. A rise fails until the PR's own diff raises the baseline, and a fall fails until the
baseline records it, because the slack a deletion left would let a later addition through without
touching this file. Two things the count does not separate: a PR that deletes one test and adds
another leaves both numbers equal, so the review reads the tests the diff touches rather than this
number; and a library change can move the node count with no test in the diff, as a new member of
an enum that a test is parametrised over does.

WHAT IT COUNTS: pytest's own collection of `tests/` with every marker selected (`-m ""`), read from
the session's items once collection has finished. Nodes are the items; functions are the item ids
with the parametrisation removed, so an inherited test method counts once per class that runs it.

THE REFUSALS. A module that skips at import, as `pytest.importorskip("cvxpy")` at module level does,
yields no items and no error; `--collect-only -q` prints the skips only as a number
(`collected 10231 items / 2 skipped`). Measured 2026-12-16 at 2879d20f9: an interpreter without
cvxpy collects 10,231 nodes where one with it collects 10,268, the 37 missing from two modules that
pytest's output does not name. Read as a count, that is 37 deleted tests. So a module skipped at
collection refuses the count with exit 3, naming the module: the environment, not the code, and the
gate stops as it does for any environment failure. A module that fails to collect is a code failure
and refuses with exit 2, as does a collection that imported `mfgarchon` from another tree, since an
enum a test is parametrised over decides node counts. `PYTEST_ADDOPTS` is removed from the
collection's environment, because a `-k`, `--deselect` or `--ignore` there would change the count.

THE DELTA is printed against the baseline as committed at `git merge-base HEAD <ref>` (default
`origin/main`), with that commit's sha and date. A remote-tracking ref nobody has fetched gives an
older base, and the delta then includes every PR merged since; the date is printed so that shows.
On `main` itself the merge base is HEAD and the delta is 0, so a merged PR's change is read from
its baseline diff. The delta informs; the verdict is the comparison with the baseline in this tree.

SELF-TEST, run first inside --check-baseline and --write-baseline: a two-file project in a temporary
directory must count 2 functions and 4 nodes; adding a module that skips at import must refuse as the
environment, naming it; and a module that fails at import must refuse as code. Without those halves
each refusal is a branch nothing has seen fire.

Exit codes: 0 count equals the baseline; 1 it differs; 2 refused for a code or instrument reason;
3 refused because a module skipped at collection.
"""

from __future__ import annotations

import argparse
import json
import os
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
package = getattr(sys.modules.get("mfgarchon"), "__file__", None)
with open(sys.argv[1], "w") as fh:
    json.dump({"rc": rc, "refused": collector.refused, "ids": collector.ids, "package": package}, fh)
"""


class CountRefusedError(Exception):
    """The count does not cover the suite, or could not be taken: a code or instrument reason."""


class SkippedAtImportError(CountRefusedError):
    """A module skipped at collection, which an interpreter without an optional dependency causes."""


def count(cwd: Path, pytest_args: list[str], package_root: Path | None = None) -> dict[str, int]:
    """Collect in a child interpreter and return {"functions", "nodes"}; raise CountRefusedError otherwise.

    With `package_root`, the collection must have imported `mfgarchon` from under it.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "collected.json"
        proc = subprocess.run(
            [sys.executable, "-P", "-c", _COLLECTOR, str(out), *pytest_args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        if not out.exists():
            raise CountRefusedError(f"the collector wrote nothing (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
        result = json.loads(out.read_text())
    failed = [r for r in result["refused"] if r["outcome"] == "failed"]
    skipped = [r for r in result["refused"] if r["outcome"] != "failed"]
    if failed:
        lines = [f"  {r['node']}: {r['reason']}" for r in failed]
        raise CountRefusedError("these modules failed to collect, a code failure to fix:\n" + "\n".join(lines))
    if skipped:
        lines = [f"  {r['node']}: {r['reason']}" for r in skipped]
        raise SkippedAtImportError(
            "these modules skipped at collection, so their tests are missing from the count:\n"
            + "\n".join(lines)
            + "\nRun the gate under an interpreter that imports what they need (MFG_PYTHON=...)."
        )
    if result["rc"] != 0:
        raise CountRefusedError(
            f"pytest --collect-only exited {result['rc']}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    if package_root is not None:
        package = result["package"]
        if package is None or not Path(package).resolve().is_relative_to(package_root.resolve()):
            raise CountRefusedError(f"collection imported mfgarchon from {package}, not from {package_root}")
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
        except SkippedAtImportError as exc:
            if "test_skipped.py" not in str(exc):
                raise CountRefusedError(f"self-test: the refusal did not name the skipped module: {exc}") from None
        else:
            raise CountRefusedError(f"self-test: a module skipped at import was counted as {got} instead of refused")
        (root / "test_skipped.py").unlink()
        (root / "test_broken.py").write_text(
            "import a_module_no_environment_has_3088\n\ndef test_hidden():\n    pass\n"
        )
        try:
            got = count(root, args)
        except SkippedAtImportError as exc:
            raise CountRefusedError(
                f"self-test: a module that fails at import was refused as the environment: {exc}"
            ) from None
        except CountRefusedError as exc:
            if "test_broken.py" not in str(exc):
                raise CountRefusedError(f"self-test: the refusal did not name the broken module: {exc}") from None
        else:
            raise CountRefusedError(f"self-test: a module that fails at import was counted as {got} instead of refused")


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
        live = count(REPO, PYTEST_ARGS, package_root=REPO)
    except SkippedAtImportError as exc:
        print(f"REFUSED: {exc}")
        return 3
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
        "A PR whose change moves the count records it in its own diff:\n"
        "    python scripts/check_test_count.py --write-baseline\n"
        "and its review checks each added or updated test against AGENTS.md § Admission."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
