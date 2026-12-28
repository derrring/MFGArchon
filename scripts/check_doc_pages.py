#!/usr/bin/env python3
"""Run every python block of the pages a user reads; a page that does not run to its end fails the gate.

    python scripts/check_doc_pages.py [page ...]     (default: every page of PAGES)
    python scripts/check_doc_pages.py --examples     (every script and notebook of EXAMPLES)

A page's blocks run in order, in one namespace, in a process and an empty directory of its own, as a reader who follows
the page from the top would run them. A fence that is not `python` is not run: a fragment that cannot run is `text`.
What a page defines and never calls, an error a block catches or raises in a thread or a process of its own, and the exit
status of a process it starts are not seen. The repository's root is on the import path, which it is not for a reader who installed the package.

A notebook is run as its code cells in order, and a script as `__main__`. An example says that its solves converged by an
assertion of its own: this script sees only that it ran to its end.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import types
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
EXAMPLES = ("examples/**/*.py", "examples/**/*.ipynb")
FENCE = re.compile(r"^(?P<indent>[ >\t]*)```(?:python|py)[ \t]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$", re.M | re.S)
OPENED = re.compile(r"^[^\n`~]*(?:`{3,}|~{3,})[^\n`]*\bi?py(?:thon)?[\d.]*\b", re.M | re.I)  # any spelling, any depth
PAGE_SECONDS = 900  # a bound on a hang: the longest example takes about a minute on a free machine
ALL_RAN = 42  # not 0: a page that ends its own process with 0 has not run to its end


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


def cells(text: str) -> list[tuple[int, str]]:
    """A notebook's code cells as `blocks` returns a page's, their lines counted over the code cells alone."""
    found, line = [], 1
    for cell in json.loads(text)["cells"]:
        if cell["cell_type"] == "code":
            found.append((line, "".join(cell["source"])))
            line += len(cell["source"])
    return found


def run_here(page: Path) -> int:
    """Run the page's blocks in this process, each compiled at its own line. Returns ALL_RAN if all ran."""
    text = page.read_text(encoding="utf-8")
    sys.modules["__main__"] = types.ModuleType("__main__")  # so that a page's class pickles, as in a script
    namespace = vars(sys.modules["__main__"])
    if page.suffix == ".py":
        found = [(1, text)]
        namespace["__file__"], sys.argv = str(page), [str(page)]
    elif page.suffix == ".ipynb":
        found = cells(text)
    else:
        found = blocks(text)
        opened = [text.count("\n", 0, match.start()) + 1 for match in OPENED.finditer(text)]
        if len(found) != len(opened):
            read = [line - 1 for line, _ in found]
            print(f"python fences are opened at lines {opened} and can be read at {read}", file=sys.stderr)
            return 1
    for line, source in found:
        try:
            exec(compile("\n" * (line - 1) + source, str(page), "exec", dont_inherit=True), namespace)
        except BaseException as error:  # a SystemExit too: a page that exits has not run to its end
            traceback.print_exc()
            at = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(page)]
            print(f"stopped at line {at[-1] if at else getattr(error, 'lineno', line)} of the page", file=sys.stderr)
            return 1
    return ALL_RAN


def run_page(page: Path) -> tuple[Path, float, str]:
    """Run one page in a child process. Returns the page, the seconds it took and the error's text, empty if none."""
    start = time.monotonic()
    env = {
        **{name: value for name, value in os.environ.items() if name != "PYTHONOPTIMIZE"},  # it would drop each assert
        "PYTHONPATH": str(REPO),
        "MPLBACKEND": "Agg",
        "PLOTLY_RENDERER": "json",
        "OMP_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory() as cwd:
        command = [sys.executable, "-P", str(Path(__file__).resolve()), "--here", str(page)]
        try:
            child = subprocess.run(
                command, cwd=cwd, env=env, capture_output=True, text=True, errors="replace", timeout=PAGE_SECONDS
            )
            error = "" if child.returncode == ALL_RAN else f"exit status {child.returncode}\n{child.stderr[-1500:]}"
        except subprocess.TimeoutExpired:
            error = f"not finished after {PAGE_SECONDS} s"
    return page, time.monotonic() - start, error


def main(arguments: list[str]) -> int:
    if arguments[:1] == ["--here"]:
        return run_here(Path(arguments[1]))
    patterns = EXAMPLES if arguments == ["--examples"] else PAGES
    named = [] if arguments == ["--examples"] else [Path(a).resolve() for a in arguments]
    named = named or sorted({p for pattern in patterns for p in REPO.glob(pattern) if "outputs" not in p.parts})
    pages = [page for page in named if page.suffix != ".md" or OPENED.search(page.read_text(encoding="utf-8"))]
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
