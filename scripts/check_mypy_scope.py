#!/usr/bin/env python3
"""The number of type errors in each package of mfgarchon, held against a baseline (#2295).

    python scripts/check_mypy_scope.py --check-baseline scripts/mypy_scope_baseline.json
    python scripts/check_mypy_scope.py --write-baseline
    python scripts/check_mypy_scope.py --self-test

The gate asks `mfgarchon/config` and `mfgarchon/factory` to be free of type errors. This keeps the others from getting
worse. It fails where a count falls too, so that the baseline stays true: record it, and say in the commit why it moved.

**Beside the errors it records how many files mypy read in each package.** A package that `[tool.mypy] exclude` names has no
row. One that a change of the settings drops falls to 0 files and is reported. Without the files it would read as clean.

**The counts belong to an environment.** Another version of numpy moves them on the same tree (#2592). So the baseline names
python's minor version, mypy's and numpy's, and with others the check refuses to compare.

Exit 0: as recorded. 1: something moved. 2: nothing was measured.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).resolve().parent / "mypy_scope_baseline.json"


def environment() -> dict[str, str]:
    versions = {name: metadata.version(name) for name in ("mypy", "numpy")}
    return {"python": f"{sys.version_info.major}.{sys.version_info.minor}", **versions}


def mypy_says() -> str:
    """One run over the whole package, with a log line for each file that mypy reads."""
    command = [sys.executable, "-P", "-m", "mypy", "mfgarchon", "--follow-imports=silent", "--no-pretty", "-v"]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    return done.stdout + done.stderr


def count(said: str) -> dict[str, dict[str, int]]:
    """``{package: {"files": ..., "errors": ...}}``. A file directly under mfgarchon/ counts under "(root)". Both sums are
    held against mypy's own, or a change in the form of its output would read as an improvement."""

    def per_package(pattern: str) -> Counter[str]:
        paths = [Path(path).parts for path in re.findall(pattern, said, re.MULTILINE)]
        return Counter(parts[1] if len(parts) > 2 else "(root)" for parts in paths)

    files = per_package(r"^LOG: +Found source: +BuildSource\(path='([^']+)'")
    errors = per_package(r"^([^:\s]+):\d+:(?:\d+:)? error:")
    read = re.search(r"(?:checked|found in) (\d+) source file", said)
    found = re.search(r"^Found (\d+) error", said, re.MULTILINE)
    clean = "Success: no issues found" in said
    if not read or not (found or clean):
        raise RuntimeError("mypy gave no summary. It ended with:\n" + said[-1500:])
    of_mypy = int(read.group(1)), int(found.group(1)) if found else 0
    if (files.total(), errors.total()) != of_mypy:
        raise RuntimeError(f"{files.total()} files and {errors.total()} errors read here, and mypy says {of_mypy}")
    return {package: {"files": files[package], "errors": errors[package]} for package in sorted(files | errors)}


def moved(was: dict, now: dict) -> list[str]:
    nothing = {"files": 0, "errors": 0}
    pairs = ((package, was.get(package, nothing), now.get(package, nothing)) for package in sorted({*was, *now}))
    return [
        f"{package}: {before['errors']} -> {after['errors']} type errors, {before['files']} -> {after['files']} files read"
        + (
            ". mypy reads none of it any more: see [tool.mypy] exclude"
            if before["files"] and not after["files"]
            else ""
        )
        for package, before, after in pairs
        if before != after
    ]


def check(baseline: Path, said: str, here: dict[str, str]) -> int:
    recorded = json.loads(baseline.read_text())
    if recorded["environment"] != here:
        print(f"CANNOT RUN: the baseline belongs to {recorded['environment']}, and this is {here}, {sys.executable}.")
        print("Run it in that environment. A change of the project's environment is a change of its own.")
        return 2
    changes = moved(recorded["packages"], count(said))
    print("\n".join([*changes, "Fix the cause, or record it by --write-baseline."]) if changes else "as recorded")
    return 1 if changes else 0


def write(baseline: Path, said: str, here: dict[str, str]) -> None:
    baseline.write_text(json.dumps({"environment": here, "packages": count(said)}, indent=2) + "\n")


def self_test() -> int:
    """On mypy's output as text: each way to move is told, and output that does not add up is not counted."""
    import tempfile

    def said(
        alg: int = 2, files: tuple[str, ...] = ("alg/a.py", "config/a.py", "b.py"), total: int | None = None
    ) -> str:
        log = [f"LOG:  Found source:     BuildSource(path='mfgarchon/{f}', module='x')" for f in files]
        errors = [f"mfgarchon/alg/a.py:{k}:1: error: no  [misc]" for k in range(alg)] + ["mfgarchon/b.py:3: error: no"]
        summary = (
            f"Found {len(errors) if total is None else total} errors in 2 files (checked {len(files)} source files)"
        )
        return "\n".join([*log, *errors, "mfgarchon/alg/a.py:1:1: note: a note", summary])

    here = {"python": "3", "mypy": "1", "numpy": "1"}
    cases = {
        "nothing moved": (said(), here, 0),
        "one more error": (said(alg=3), here, 1),
        "one error less": (said(alg=1), here, 1),
        "a clean package left the scan": (said(files=("alg/a.py", "b.py")), here, 1),
        "another environment": (said(), {**here, "numpy": "2"}, 2),
    }
    wrong = []
    with tempfile.TemporaryDirectory() as scratch:
        baseline = Path(scratch, "baseline.json")
        write(baseline, said(), here)
        wrong += [name for name, (text, where, code) in cases.items() if check(baseline, text, where) != code]
    for name, text in {"a total that differs": said(total=9), "no summary": "mypy: error"}.items():
        try:
            count(text)
        except RuntimeError:
            continue
        wrong.append(name)
    print(f"check_mypy_scope self-test: {'FAILED: ' + ', '.join(wrong) if wrong else 'OK'}")
    return 1 if wrong else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="The type errors of each package, held against a baseline.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--check-baseline", type=Path)
    what.add_argument("--write-baseline", action="store_true")
    what.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    try:
        if args.write_baseline:
            write(BASELINE, mypy_says(), environment())
            return 0
        return check(args.check_baseline, mypy_says(), environment())
    except (RuntimeError, OSError, KeyError) as error:
        print(f"CANNOT RUN: {error!r}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
