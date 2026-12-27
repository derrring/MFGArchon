#!/usr/bin/env python3
"""Run every python block of the pages a user reads; a page that does not run to its end fails the gate.

    python scripts/check_doc_pages.py [page ...]     (default: every page of PAGES)

A page's blocks run in order, in one namespace, in a process and an empty directory of its own, as a reader who follows
the page from the top would run them. A fence that is not `python` is not run: a fragment that cannot run is `text`.
What a page defines and never calls, and an error a block catches or raises in a thread, are not seen.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGES = (
    "README.md",
    "CONTRIBUTING.md",
    "docs/user/**/*.md",
    "mfgarchon/**/README.md",
    "examples/**/README.md",
    "benchmarks/**/README.md",
)
FENCE = re.compile(r"^(?P<indent>[ >\t]*)```(?:python|py)[ \t]*\n(?P<body>.*?)^(?P=indent)```", re.M | re.S)
OPENED = re.compile(r"^[ >\t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(?:`{3,}|~{3,})[ \t]*(?:python|py)\b", re.M)
PAGE_SECONDS = 300


def blocks(text: str) -> list[tuple[int, str]]:
    """The first line's number and the source of each python block, without the indent its fence carries."""
    found = []
    for match in FENCE.finditer(text):
        indent = match["indent"]
        lines = [
            line.removeprefix(indent if line.startswith(indent) else indent.rstrip())  # a quote's empty line is ">"
            for line in match["body"].splitlines()
        ]
        found.append((text.count("\n", 0, match.start("body")) + 1, "\n".join(lines)))
    return found


def run_here(page: Path) -> int:
    """Run the page's blocks in this process, each compiled at its own line. Returns the exit status, 0 if all ran."""
    text = page.read_text(encoding="utf-8")
    found = blocks(text)
    if len(found) != len(OPENED.findall(text)):
        print(f"{len(OPENED.findall(text))} python fences are opened and {len(found)} can be read", file=sys.stderr)
        return 1
    namespace: dict[str, object] = {"__name__": "__main__"}
    for line, source in found:
        try:
            exec(compile("\n" * (line - 1) + source, str(page), "exec", dont_inherit=True), namespace)
        except BaseException as error:  # a SystemExit too: a page that exits has not run to its end
            traceback.print_exc()
            at = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(page)]
            print(f"stopped at line {at[-1] if at else getattr(error, 'lineno', line)} of the page", file=sys.stderr)
            return 1
    return 0


def run_page(page: Path) -> tuple[Path, float, str]:
    """Run one page in a child process. Returns the page, the seconds it took and the error's text, empty if none."""
    start = time.monotonic()
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "MPLBACKEND": "Agg",
        "PLOTLY_RENDERER": "json",
        "OMP_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory() as cwd:
        command = [sys.executable, "-P", str(Path(__file__).resolve()), "--here", str(page)]
        try:
            child = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=PAGE_SECONDS)
            error = f"exit status {child.returncode}\n{child.stderr[-1500:]}" if child.returncode else ""
        except subprocess.TimeoutExpired:
            error = f"not finished after {PAGE_SECONDS} s"
    return page, time.monotonic() - start, error


def main(arguments: list[str]) -> int:
    if arguments[:1] == ["--here"]:
        return run_here(Path(arguments[1]))
    named = [Path(a).resolve() for a in arguments] or sorted({p for pattern in PAGES for p in REPO.glob(pattern)})
    pages = [page for page in named if OPENED.search(page.read_text(encoding="utf-8"))]
    if not pages:
        print("no page with a python block was found")
        return 2
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for page, seconds, error in pool.map(run_page, pages):
            failed += bool(error)
            print(f"{'FAIL' if error else 'ok  '} {seconds:5.1f} s  {page.relative_to(REPO)}")
            if error:
                print(error)
    print(f"{len(pages) - failed} of {len(pages)} pages run from top to bottom")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
