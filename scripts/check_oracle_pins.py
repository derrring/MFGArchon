#!/usr/bin/env python3
"""Fail if a test that #2512's progress counts did not pass in the gate's own run (#1875).

`scripts/oracle_pins.txt` declares the oracle cells, (b) rows, conventions and pins #2512 counts, and the oracle cells of
a family ruled experimental, which it counts on their own line (#3057).
`scripts/local_ci.sh` runs the suite with `-o junit_family=xunit1 -o junit_suite_name=<nonce>
--junitxml=<file>`, and this reads that run's own results: a target counts only if it PASSED there.
It reports, per target:

- ``ok``: passed in this run;
- ``SKIPPED``: skipped or xfailed in this run;
- ``FAILED``: failed or errored;
- ``NOT RUN``: collected by pytest, but not in this run: deselected by a marker, or excluded by an
  ``--ignore``, a ``norecursedirs`` or a ``-k``;
- ``MISSING``: not collected at all, through a rename or a deleted file.

It exits 1 if any target is not ``ok``. It also exits 1, with its own message, if the results file is
missing, empty, unparseable, not xunit1, lists no tests, or carries another run's nonce, so a leftover
file from an earlier green run cannot stand in for a run that crashed before writing; and if pytest
cannot collect the manifest's files, through a broken import for instance. It prints how many declared
items of each kind are met. A ``-`` target declares a part nothing pins yet: it counts in the
denominator and keeps its label unmet. These lines are what a merge report quotes for #2512; the check
does not hold the denominators themselves, only that every listed target passed.

A ``slow:`` target names a test marked ``slow``, or a file holding some, which the regular gate deselects. There a
node the run did not hold reads ``NOT RUN (slow)`` only if pytest collects it under ``-m slow``: the label stays
unmet and the step does not fail. Any other outcome is judged as an ordinary target's, so a slow test that ran and
failed, a skip anywhere in a ``slow:`` file, a node another marker deselected, or a node renamed away still fails.
Under ``--release``, the mode ``local_ci.sh --release`` runs, a ``slow:`` target is an ordinary target: it counts
only if it PASSED in that run, and a skip, an xfail, a deselection or a missing node fails the step and names it.
The release check prints one line for each ``slow:`` target, ``ok`` included, and the results file it read and
when that file was written (#3057).

Two readings fail safe rather than silently. The node ID is rebuilt from JUnit's ``file``, the file
that defines the test function, so a test collected from another file (an inherited test method, an
imported test function) reads NOT RUN. A non-strict ``xfail`` that passes reads ``ok``: its body ran
and passed, and this repository sets ``xfail_strict = true``.

Usage:
    python scripts/check_oracle_pins.py --junit FILE --nonce NONCE   # the gate step, after the suite
    python scripts/check_oracle_pins.py --junit FILE --nonce NONCE --release   # local_ci.sh --release
    python scripts/check_oracle_pins.py --self-test                  # offline; no pytest run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "scripts" / "oracle_pins.txt"
KIND_ORDER = ("oracle", "experimental", "row", "convention", "pin")
UNPINNED = "-"
SLOW = "slow:"
SLOW_NOT_RUN = "NOT RUN (slow)"
_WORST = {"passed": 0, "skipped": 1, "failed": 2}


class ResultsError(Exception):
    """The run's results cannot be read as this run's results."""


class CollectionError(Exception):
    """pytest cannot collect the manifest's files, so NOT RUN cannot be told from MISSING."""


def node_of(target: str) -> str:
    """The node ID or file a target names, without its ``slow:`` prefix."""
    return target[len(SLOW) :] if target.startswith(SLOW) else target


def read_manifest(path: Path) -> list[tuple[str, str, str]]:
    """``(kind, label, target)`` per non-comment line; ``target`` is ``-`` for a declared, unpinned part, and may carry
    the ``slow:`` prefix."""
    entries = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        if len(parts) != 3:
            raise SystemExit(f"{path}:{number}: expected '<kind> <label> <target>', got {line!r}")
        if parts[0] not in KIND_ORDER:
            raise SystemExit(f"{path}:{number}: unknown kind {parts[0]!r}; the kinds are {', '.join(KIND_ORDER)}")
        entries.append((parts[0], parts[1], parts[2]))
    return entries


def read_results(path: Path, nonce: str) -> dict[str, str]:
    """Node ID -> ``passed`` / ``skipped`` / ``failed`` from an xunit1 JUnit file written by this run."""
    if not path.is_file():
        raise ResultsError(f"no results file at {path}: the suite did not write one")
    if path.stat().st_size == 0:
        raise ResultsError(f"the results file {path} is empty")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ResultsError(f"the results file {path} does not parse: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    names = {suite.get("name") for suite in suites}
    if names != {nonce}:
        raise ResultsError(
            f"the results file {path} belongs to another run (suite name {sorted(map(str, names))}, expected {nonce!r})"
        )
    results: dict[str, str] = {}
    for case in root.iter("testcase"):
        file, classname, name = case.get("file"), case.get("classname") or "", case.get("name")
        if not file or not name:
            raise ResultsError(f"a test case in {path} has no file or name: is junit_family xunit1?")
        module = file[: -len(".py")].replace("/", ".")
        classes = classname[len(module) :].lstrip(".").split(".") if classname.startswith(module) else []
        nodeid = "::".join([file, *[c for c in classes if c], name])
        tags = {child.tag for child in case}
        outcome = "failed" if tags & {"failure", "error"} else ("skipped" if "skipped" in tags else "passed")
        # A test function imported into another module reports under its defining file, so its two elements
        # rebuild to one node ID. The worse outcome stands, so a passing copy cannot hide a failing one.
        results[nodeid] = max(outcome, results.get(nodeid, "passed"), key=_WORST.__getitem__)
    if not results:
        raise ResultsError(f"the results file {path} lists no tests")
    return results


def read_population(returncode: int, stdout: str, files: list[str], stderr: str = "") -> set[str]:
    """The node IDs a ``--collect-only --verbosity=-1`` run printed, or CollectionError if it did not run."""
    if returncode not in (0, 5):
        raise CollectionError(
            f"pytest exit {returncode} collecting {len(files)} files:\n{stdout[-1500:]}{stderr[-1500:]}"
        )
    population = {line.strip() for line in stdout.splitlines() if "::" in line}
    if returncode == 0 and not population:
        raise CollectionError(
            f"pytest collected from {len(files)} files but no node ID could be read:\n{stdout[-1500:]}"
        )
    return population


def collect_population(files: list[str], marker: str | None = None, root: Path = REPO) -> set[str]:
    """Every node ID pytest collects from ``files`` under ``root`` in the suite line's environment: with no marker
    selection, or only the nodes ``-m marker`` selects."""
    existing = [f for f in files if (root / f).is_file()]
    if not existing:
        return set()
    # The suite line's own environment. Its flags are not reused: the collection adds --collect-only,
    # -p no:cacheprovider, and an explicit level, not -q, because pytest.ini's addopts adds --verbose and only
    # -1 prints one node ID a line.
    env = dict(os.environ, PYTHONSAFEPATH="1")
    cmd = [sys.executable, "-P", "-m", "pytest", "--collect-only", "--verbosity=-1", "-p", "no:cacheprovider"]
    if marker is not None:
        cmd += ["-m", marker]
    run = subprocess.run([*cmd, *existing], cwd=root, capture_output=True, text=True, env=env)
    return read_population(run.returncode, run.stdout, existing, run.stderr)


def evaluate(
    entries,
    results: dict[str, str],
    population: set[str],
    release: bool = False,
    slow_marked: frozenset[str] | set[str] = frozenset(),
) -> tuple[int, list[str]]:
    """Exit status and report lines for ``entries`` against one run's ``results``. Outside ``release``, a node of a
    ``slow:`` target that the run did not hold, and that ``slow_marked`` holds, reads ``NOT RUN (slow)`` and does
    not fail; a whole file reads so only when every other node in it passed."""
    words = {"passed": "ok", "skipped": "SKIPPED", "failed": "FAILED"}
    status_of: list[tuple[tuple[str, str, str], str]] = []
    for entry in entries:
        target = node_of(entry[2])
        if target == UNPINNED:
            status_of.append((entry, UNPINNED))
            continue
        deselected_slow = entry[2].startswith(SLOW) and not release
        if "::" in target:
            if target in results:
                status = words[results[target]]
            elif target not in population:
                status = "MISSING"
            else:
                status = SLOW_NOT_RUN if deselected_slow and target in slow_marked else "NOT RUN"
        else:
            tests = sorted(n for n in population if n.startswith(target + "::"))
            if not tests:
                status = "MISSING"
            else:
                outcomes = [
                    results.get(n) or ("not run (slow)" if deselected_slow and n in slow_marked else "not run")
                    for n in tests
                ]
                for outcome, word in (("failed", "FAILED"), ("not run", "NOT RUN"), ("skipped", "SKIPPED")):
                    if outcome in outcomes:
                        status = f"{word} ({outcomes.count(outcome)} of {len(tests)} tests)"
                        break
                else:
                    status = SLOW_NOT_RUN if "not run (slow)" in outcomes else "ok"
        status_of.append((entry, status))

    # A label is met only when it has at least one target, no `-` part, and every target passed.
    lines_of: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for (kind, label, _), status in status_of:
        lines_of[kind][label].append(status)
    lines = [
        f"{status:12s} {kind} {label}  {target}"
        for (kind, label, target), status in status_of
        if status not in ("ok", UNPINNED) or (release and target.startswith(SLOW))
    ]
    for kind in sorted(lines_of, key=KIND_ORDER.index):
        met = {
            label: UNPINNED not in statuses and all(s == "ok" for s in statuses)
            for label, statuses in lines_of[kind].items()
        }
        families: dict[str, list[bool]] = defaultdict(list)
        for label, ok in met.items():
            if "/" in label:
                families[label.split("/", 1)[0]].append(ok)
        detail = (
            " (" + ", ".join(f"{fam} {sum(v)}/{len(v)}" for fam, v in sorted(families.items())) + ")"
            if families
            else ""
        )
        lines.append(f"{kind}: {sum(met.values())}/{len(met)}{detail}")
    bad = any(status not in ("ok", UNPINNED, SLOW_NOT_RUN) for _, status in status_of)
    return (1 if bad else 0), lines


def check(manifest: Path, junit: Path, nonce: str, release: bool = False, root: Path = REPO) -> tuple[int, list[str]]:
    entries = read_manifest(manifest)
    try:
        results = read_results(junit, nonce)
    except ResultsError as exc:
        return 1, [f"the instrument did not run: {exc}"]
    try:
        files = sorted({node_of(t).split("::", 1)[0] for _, _, t in entries if t != UNPINNED})
        population = collect_population(files, root=root)
        # Which nodes of the `slow:` targets' files are slow-marked: the only nodes the regular gate may leave unrun.
        slow_files = sorted({node_of(t).split("::", 1)[0] for _, _, t in entries if t.startswith(SLOW)})
        slow_marked = set() if release else collect_population(slow_files, marker="slow", root=root)
    except CollectionError as exc:
        return 1, [f"pytest could not list the manifest's tests, so their targets cannot be read: {exc}"]
    return evaluate(entries, results, population, release, slow_marked)


def _junit(cases: str, name: str = "run-1") -> str:
    return f'<testsuites><testsuite name="{name}" tests="1">{cases}</testsuite></testsuites>'


def self_test() -> int:
    """Every status, the whole-file arm, the met rule, the kinds, the ``slow:`` prefix in both modes and only on
    slow-marked nodes, eight ways the results and collection fail, and ``check()`` run end to end on a tree of its
    own, so the ``-m slow`` collection runs."""
    failures: list[str] = []
    passed = '<testcase file="t/a.py" classname="t.a" name="test_p"/>'
    in_class = '<testcase file="t/a.py" classname="t.a.TestK" name="test_k[1]"/>'
    skipped = '<testcase file="t/a.py" classname="t.a" name="test_s"><skipped message="x"/></testcase>'
    failed = '<testcase file="t/a.py" classname="t.a" name="test_f"><failure message="x"/></testcase>'
    # test_f imported into t/b.py: a second element that rebuilds to test_f's node ID, and passes
    imported_copy = '<testcase file="t/a.py" classname="t.b" name="test_f"/>'
    # Three files each holding a slow-marked node the run deselected: beside it, t/e.py has a fast test skipped,
    # t/g.py a fast test another marker deselected, and t/h.py a fast test that passed.
    beside_slow = (
        '<testcase file="t/e.py" classname="t.e" name="test_fast"><skipped message="x"/></testcase>'
        '<testcase file="t/h.py" classname="t.h" name="test_fast"/>'
    )
    population = {
        "t/a.py::test_p",
        "t/a.py::TestK::test_k[1]",
        "t/a.py::test_s",
        "t/a.py::test_f",
        "t/a.py::test_d",
        "t/b.py::test_q",
        "t/e.py::test_fast",
        "t/e.py::test_slow",
        "t/g.py::test_fast",
        "t/g.py::test_slow",
        "t/h.py::test_fast",
        "t/h.py::test_slow",
    }
    slow_marked = {"t/a.py::test_d", "t/b.py::test_q", "t/e.py::test_slow", "t/g.py::test_slow", "t/h.py::test_slow"}
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good.xml"
        good.write_text(_junit(passed + in_class + skipped + failed + imported_copy + beside_slow))
        results = read_results(good, "run-1")

        def expect(target: str, word: str) -> None:
            # slow_marked is passed to show an ordinary target ignores it: test_d is slow-marked and still NOT RUN
            status, lines = evaluate([("oracle", "c/x", target)], results, population, slow_marked=slow_marked)
            if status != (0 if word == "ok" else 1) or (word != "ok" and not lines[0].startswith(word)):
                failures.append(f"{target}: expected {word}, got status {status}, {lines}")

        expect("t/a.py::test_p", "ok")
        expect("t/a.py::TestK::test_k[1]", "ok")  # a class in classname rebuilds the node ID
        expect("t/a.py::test_s", "SKIPPED")
        expect("t/a.py::test_f", "FAILED")  # its passing imported copy does not hide the failure
        expect("t/a.py::test_d", "NOT RUN")  # collected, absent from the run: deselected
        expect("t/a.py::gone", "MISSING")
        expect("t/a.py", "FAILED")  # the whole-file arm: one failed test of five
        expect("t/b.py", "NOT RUN")  # the whole-file arm: its one test deselected
        expect("t/c.py", "MISSING")
        cell = [
            ("oracle", "c/x", "t/a.py::test_p"),
            ("oracle", "c/x", "t/a.py::test_d"),
            ("oracle", "c/y", UNPINNED),
            ("oracle", "c/z", "t/a.py::test_p"),
            ("oracle", "c/z", UNPINNED),
        ]
        _, lines = evaluate(cell, results, population)
        if lines[-1] != "oracle: 0/3 (c 0/3)":
            failures.append(f"a line not run, a `-` cell, and a `-` part beside a passing line must count 0/3: {lines}")
        # An experimental label, met or with a `-` part, leaves the oracle line as it was and has its own (#3057).
        status, lines = evaluate(
            [*cell, ("experimental", "e/x", "t/a.py::test_p"), ("experimental", "e/y", UNPINNED)], results, population
        )
        if status != 1 or lines[-2:] != ["oracle: 0/3 (c 0/3)", "experimental: 1/2 (e 1/2)"]:
            failures.append(f"an experimental label must count on its own line, not under oracle: {status}, {lines}")
        status, lines = evaluate(
            [("convention", "C1", "t/a.py::test_p"), ("convention", "C2", UNPINNED)], results, population
        )
        if status != 0 or lines != ["convention: 1/2"]:
            failures.append(f"a declared, unpinned item counts in the denominator and never fails: {status}, {lines}")
        # `slow:` in the regular gate: a deselected slow-marked node reads NOT RUN (slow), unmet, and does not fail
        # the step; passed counts; a slow test that ran and failed, or is gone, still fails. In a `slow:` file only
        # the slow-marked nodes may go unrun: a skip there, or a fast node another marker deselected, fails, and so
        # does a single `slow:` node that is not slow-marked (#3064 review 1).
        for target, label_line, want_status, word in (
            ("slow:t/a.py::test_d", "oracle: 0/1 (s 0/1)", 0, SLOW_NOT_RUN),
            ("slow:t/b.py", "oracle: 0/1 (s 0/1)", 0, SLOW_NOT_RUN),
            ("slow:t/h.py", "oracle: 0/1 (s 0/1)", 0, SLOW_NOT_RUN),
            ("slow:t/a.py::test_p", "oracle: 1/1 (s 1/1)", 0, None),
            ("slow:t/a.py::test_f", "oracle: 0/1 (s 0/1)", 1, "FAILED"),
            ("slow:t/a.py::gone", "oracle: 0/1 (s 0/1)", 1, "MISSING"),
            ("slow:t/e.py", "oracle: 0/1 (s 0/1)", 1, "SKIPPED (1 of 2 tests)"),
            ("slow:t/g.py", "oracle: 0/1 (s 0/1)", 1, "NOT RUN (1 of 2 tests)"),
            ("slow:t/g.py::test_fast", "oracle: 0/1 (s 0/1)", 1, "NOT RUN "),
        ):
            status, lines = evaluate([("oracle", "s/x", target)], results, population, slow_marked=slow_marked)
            named = word is None or (lines[0].startswith(word) and lines[0].endswith(target))
            if status != want_status or lines[-1] != label_line or not named:
                failures.append(
                    f"regular gate, {target}: expected status {want_status}, a {word!r} line naming it and "
                    f"{label_line!r}, got {status}, {lines}"
                )
        # `slow:` under --release: only `passed` in this run counts. A skip (an xfail reads as one in xunit1), a
        # deselection, a missing node or a failure fails the step and names the target.
        for target, word in (
            ("slow:t/a.py::test_p", "ok"),
            ("slow:t/a.py::test_s", "SKIPPED"),
            ("slow:t/a.py::test_d", "NOT RUN"),
            ("slow:t/a.py::gone", "MISSING"),
            ("slow:t/a.py::test_f", "FAILED"),
            ("slow:t/b.py", "NOT RUN"),
            ("slow:t/h.py", "NOT RUN (1 of 2 tests)"),
        ):
            status, lines = evaluate(
                [("oracle", "s/x", target)], results, population, release=True, slow_marked=slow_marked
            )
            met = lines[-1] == "oracle: 1/1 (s 1/1)"
            if word == "ok":
                # the release log states each slow: target's outcome, so a passed one prints an ok line by name
                if status != 0 or not met or not lines[0].startswith("ok ") or not lines[0].endswith(target):
                    failures.append(
                        f"--release, {target}: a passed slow target must count as met and print an ok line naming "
                        f"it: {status}, {lines}"
                    )
            elif status != 1 or not lines[0].startswith(word) or target not in lines[0] or met:
                failures.append(f"--release, {target}: expected a failing {word} line naming it, got {status}, {lines}")
        typo = Path(tmp) / "typo.txt"
        typo.write_text("oracel c/x t/a.py::test_p\n")
        try:
            read_manifest(typo)
            failures.append("a manifest line with an unknown kind was accepted")
        except SystemExit as exc:
            if "unknown kind" not in str(exc):
                failures.append(f"a manifest line with an unknown kind was refused, but not as one: {exc}")

        # Each way the inputs can fail must reach its own arm: an empty file would otherwise read as
        # unparseable, and a collection that printed nothing would read as every target MISSING.
        (Path(tmp) / "empty.xml").write_text("")
        (Path(tmp) / "bad.xml").write_text("<testsuites><testsuite")
        (Path(tmp) / "none.xml").write_text(_junit(""))
        (Path(tmp) / "xunit2.xml").write_text(_junit('<testcase classname="t.a" name="test_p"/>'))
        carriers = {
            "missing": (lambda: read_results(Path(tmp) / "nope.xml", "run-1"), "no results file"),
            "empty": (lambda: read_results(Path(tmp) / "empty.xml", "run-1"), "is empty"),
            "unparseable": (lambda: read_results(Path(tmp) / "bad.xml", "run-1"), "does not parse"),
            "not xunit1": (lambda: read_results(Path(tmp) / "xunit2.xml", "run-1"), "is junit_family xunit1?"),
            "free of tests": (lambda: read_results(Path(tmp) / "none.xml", "run-1"), "lists no tests"),
            "another run's": (lambda: read_results(good, "run-2"), "belongs to another run"),
            "uncollectable": (lambda: read_population(2, "ERROR collecting t/a.py", ["t/a.py"]), "pytest exit 2"),
            "unreadable": (lambda: read_population(0, "<Module a.py>", ["t/a.py"]), "no node ID could be read"),
        }
        for case, (call, says) in carriers.items():
            try:
                call()
            except (ResultsError, CollectionError) as exc:
                if says not in str(exc):
                    failures.append(f"an input that is {case} was refused, but not as {case}: {exc}")
                continue
            failures.append(f"an input that is {case} was accepted")
        if read_population(5, "", ["t/a.py"]) != set():
            failures.append("a collection that finds no tests (exit 5) must leave every target MISSING")

        # check() end to end on a tree of its own, so the `-m slow` collection itself runs: in t/x.py a fast test
        # the run did not hold (another marker deselected it) fails the step; in t/y.py only the slow-marked test is
        # missing from the run, and it reads NOT RUN (slow).
        tree = Path(tmp) / "tree"
        (tree / "t").mkdir(parents=True)
        (tree / "pytest.ini").write_text("[pytest]\nmarkers =\n    slow: a slow test\n")
        slow_mark = "@pytest.mark.slow"
        body = f"import pytest\n\n\n{slow_mark}\ndef test_s():\n    pass\n\n\ndef test_f():\n    pass\n"
        (tree / "t" / "x.py").write_text(body + "\n\ndef test_m():\n    pass\n")
        (tree / "t" / "y.py").write_text(body)
        (tree / "pins.txt").write_text("oracle s/x slow:t/x.py\noracle s/y slow:t/y.py\n")
        ran = tree / "ran.xml"
        ran.write_text(
            _junit(
                '<testcase file="t/x.py" classname="t.x" name="test_f"/>'
                '<testcase file="t/y.py" classname="t.y" name="test_f"/>'
            )
        )
        status, lines = check(tree / "pins.txt", ran, "run-1", root=tree)
        want = ["NOT RUN (1 of 3 tests) oracle s/x  slow:t/x.py", "NOT RUN (slow) oracle s/y  slow:t/y.py"]
        if status != 1 or lines[:2] != want:
            failures.append(f"check() on its own tree: expected exit 1 and {want}, got {status}, {lines}")
    if failures:
        print("self-test: FAILED\n  " + "\n  ".join(failures))
        return 1
    print(
        "self-test: ok (every status, the whole-file arm, the met rule, the kinds, slow: in both modes and only on "
        "slow-marked nodes, eight failed inputs, check() on a tree of its own)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--nonce")
    parser.add_argument(
        "--release", action="store_true", help="a slow: target must pass in this run (local_ci.sh --release)"
    )
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.junit is None or args.nonce is None:
        parser.error("--junit and --nonce are required: this reads the gate's own run")
    if args.release:
        written = (
            datetime.fromtimestamp(args.junit.stat().st_mtime).isoformat(timespec="seconds")
            if args.junit.is_file()
            else "no such file"
        )
        print(f"release check: slow: targets must pass in this run; results read from {args.junit}, written {written}")
    status, lines = check(args.manifest, args.junit, args.nonce, args.release)
    print("\n".join(lines))
    return status


if __name__ == "__main__":
    sys.exit(main())
