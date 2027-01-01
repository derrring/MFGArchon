#!/usr/bin/env python3
"""No warning enters the suite unseen: the warnings of a run, held against a baseline (#2119).

    python scripts/check_warnings.py                     # the census that the last run wrote
    python scripts/check_warnings.py --show              # the same census, listed
    python scripts/check_warnings.py --write-baseline
    python scripts/check_warnings.py --self-test

The gate hides pytest's listing of warnings. Instead `tests/conftest.py` writes a census of them during the gate's own run,
to the path in MFGARCHON_WARNING_CENSUS. A warning is known there by its file, its type and the start of its text, with
every number as N. How often it came is not compared: that differs from run to run.

A warning that the baseline does not have fails. One that is gone is printed and passes, since a deleted test and a repaired
cause both remove warnings. It stays in the baseline until the next --write-baseline, and is not new if it comes back before.

Exit 0: no new warning. 1: a new one. 2: nothing was measured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "warning_baseline.json"

#: A run with fewer outcomes was cut short or only collected, and its census would read as warnings that are gone.
MIN_TESTS = 500


def read_census(path: Path) -> dict:
    census = json.loads(path.read_text())
    if census["tests_run"] < MIN_TESTS:
        raise ValueError(
            f"the census holds {census['tests_run']} test outcomes, and a run of the suite at least {MIN_TESTS}"
        )
    return census


def write(baseline: Path, census: dict) -> None:
    """A version that conftest.py could not read would stand in the baseline as a move on every other machine."""
    unread = {n: v for n, v in census["toolchain"].items() if str(v).startswith(("ambiguous:", "unreadable"))}
    if unread:
        raise ValueError(f"the environment does not say its own versions: {unread}")
    content = {
        "occurrences_when_written": census["occurrences"],
        "toolchain_when_written": census["toolchain"],
        "identities": sorted(census["identities"]),
    }
    baseline.write_text(json.dumps(content, indent=2) + "\n")


def compare(recorded: dict, census: dict) -> int:
    was, now = set(recorded["identities"]), set(census["identities"])
    for title, moved in (("NEW warnings", now - was), ("Warnings that are gone", was - now)):
        if moved:
            print(f"{title} ({len(moved)}):")
            print("\n".join("    " + identity.replace("\t", "  |  ") for identity in sorted(moved)))
    if now - was:
        print("Fix the cause, or record it by --write-baseline and say why in the commit.")
    if now != was:
        before, after = recorded["toolchain_when_written"], census["toolchain"]
        for name in sorted(before.keys() & after.keys()):
            if before[name] != after[name]:
                print(f"Since the baseline {name} went from {before[name]} to {after[name]} (None: not installed).")
    print(f"{len(now)} different warnings now, {len(was)} in the baseline")
    return 1 if now - was else 0


def self_test() -> int:
    """Each case goes through `main`, and has to give its exit code and name what moved."""
    import contextlib
    import io
    import tempfile

    def census(*identities: str, tests_run: int = MIN_TESTS, **toolchain: str) -> str:
        return json.dumps(
            {
                "identities": identities,
                "occurrences": 3,
                "tests_run": tests_run,
                "toolchain": {"numpy": "1", **toolchain},
            }
        )

    cases = {
        "nothing moved": (census("a", "b"), [], 0, ""),
        "a new one beside one that is gone": (census("a", "c"), [], 1, "NEW warnings (1):\n    c"),
        "one that is gone": (census("a"), [], 0, "gone (1):\n    b"),
        "another numpy": (census("a", numpy="2"), [], 0, "numpy went from 1 to 2"),
        "a run cut short": (census("a", "b", tests_run=MIN_TESTS - 1), [], 2, "CANNOT RUN"),
        "a census without its number of tests": ('{"identities": []}', [], 2, "CANNOT RUN"),
        "no census": (None, [], 2, "CANNOT RUN"),
        "a baseline from an unclear environment": (
            census("a", numpy="ambiguous:1|2"),
            ["--write-baseline"],
            2,
            "CANNOT",
        ),
        "a baseline written anew": (census("a", "c"), ["--write-baseline"], 0, ""),
    }
    wrong = []
    for what, (text, arguments, code, said) in cases.items():
        with tempfile.TemporaryDirectory() as scratch:
            baseline, path = Path(scratch, "baseline.json"), Path(scratch, "census.json")
            write(baseline, json.loads(census("a", "b")))
            if text is not None:
                path.write_text(text)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                got = main(["--census", str(path), *arguments], baseline)
            written = json.loads(baseline.read_text())["identities"]
            expected = ["a", "c"] if arguments and code == 0 else ["a", "b"]
            if got != code or said not in output.getvalue() or written != expected:
                wrong.append(f"{what}: exit {got}, baseline {written}, {output.getvalue()!r}")
    print("\n".join(["check_warnings self-test: FAILED", *wrong]) if wrong else "check_warnings self-test: OK")
    return 1 if wrong else 0


def main(arguments: list[str] | None = None, baseline: Path = BASELINE) -> int:
    parser = argparse.ArgumentParser(description="No warning enters the suite unseen.")
    parser.add_argument("--census", type=Path, default=Path(os.environ.get("MFGARCHON_WARNING_CENSUS", "")))
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(arguments)
    if args.self_test:
        return self_test()
    try:
        census = read_census(args.census)
        if args.show:
            print("\n".join(identity.replace("\t", "  |  ") for identity in census["identities"]))
            return 0
        if args.write_baseline:
            write(baseline, census)
            return 0
        return compare(json.loads(baseline.read_text()), census)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"CANNOT RUN, and nothing is known of the warnings: {error!r}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
