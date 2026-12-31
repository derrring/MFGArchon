#!/usr/bin/env python3
"""Count the places that compute a quantity which has one owner, and fail when a count changes.

`single_source_baseline.json` names each quantity, its owner, a search pattern and the number of places found. More of
them is a regression: call the owner. Fewer is progress, to be recorded with `--write-baseline`.

A pattern that no longer fits the code finds nothing, which reads like clean code. So each entry names a function,
`sentinel_symbol` in `sentinel_file`, whose body must contain a match. Choose one that stays when the other places are
removed; it need not be the owner. A place respelled elsewhere is not seen: the count falls, and the diff of the
baseline shows it.

Comments and strings are not searched. Exit codes: 0 unchanged, 1 a count changed, 2 the check could not measure.
"""

import argparse
import ast
import fnmatch
import io
import json
import re
import sys
import tokenize
from pathlib import Path

DEFAULT_BASELINE = Path(__file__).with_name("single_source_baseline.json")

# 2 is a verdict about the check, and never about the code.
EXIT_OK = 0
EXIT_COUNT_CHANGED = 1
EXIT_INSTRUMENT_BROKEN = 2


class InstrumentError(RuntimeError):
    """The check could not measure -- the pattern or the file selection is broken."""


def code_only_lines(path: Path) -> list[str]:
    """File contents with comments and string literals blanked, one entry per line.

    Line numbering is preserved so reported sites are navigable. A file that does not
    tokenize (syntax error, exotic encoding) raises `InstrumentError` rather than falling
    back to raw text: a silent fallback here would count docstring prose as code on
    exactly the files most likely to be malformed, and letting the raw `TokenError` escape
    would exit 1 -- which the gate reads as "the count changed", a verdict about the tree.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InstrumentError(f"cannot read {path}: {exc}") from exc
    lines = source.splitlines()
    blanked = list(lines)
    readline = io.StringIO(source).readline
    try:
        tokens = list(tokenize.generate_tokens(readline))
    except (tokenize.TokenError, SyntaxError, IndentationError) as exc:
        raise InstrumentError(f"cannot tokenize {path}: {exc}") from exc
    # The text of an f-string has a token type of its own. The expressions inside its braces are code and stay.
    blank_types = {tokenize.COMMENT, tokenize.STRING}
    fstring_middle = getattr(tokenize, "FSTRING_MIDDLE", None)
    if fstring_middle is not None:
        blank_types.add(fstring_middle)
    for tok in tokens:
        if tok.type not in blank_types:
            continue
        (srow, scol), (erow, ecol) = tok.start, tok.end
        for row in range(srow, erow + 1):
            idx = row - 1
            if idx >= len(blanked):
                continue
            line = blanked[idx]
            start = scol if row == srow else 0
            end = ecol if row == erow else len(line)
            blanked[idx] = line[:start] + " " * (end - start) + line[end:]
    return blanked


def _symbol_line_range(path: Path, symbol: str, entry_name: str) -> tuple[int, int]:
    """First and last line of the `def symbol` body in `path`.

    A missing symbol is an instrument failure, not a count of zero: the anchor the entry
    declares has been renamed or removed, and until someone says where it went the check
    cannot claim to have measured anything.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:
        raise InstrumentError(f"{entry_name}: cannot parse sentinel file {path}: {exc}") from exc
    # All definitions of the name: with two of them, the first one found may be the wrong one.
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == symbol]
    if len(found) == 1:
        node = found[0]
        return node.lineno, (node.end_lineno or node.lineno)
    if not found:
        raise InstrumentError(
            f"{entry_name}: sentinel_symbol {symbol}() is not defined in {path}. It was renamed or "
            f"removed; move the anchor deliberately rather than letting the entry measure nothing."
        )
    raise InstrumentError(
        f"{entry_name}: sentinel_symbol {symbol}() is defined {len(found)} times in {path} "
        f"(lines {', '.join(str(n.lineno) for n in sorted(found, key=lambda n: n.lineno))}). An "
        f"ambiguous anchor resolves arbitrarily and could sit in a dead duplicate while this check "
        f"still reported OK. Name a symbol that is unique in the file."
    )


def scan_files(root: Path, include: list[str], exclude: list[str]) -> list[Path]:
    """Files selected by the include globs and not knocked out by the exclude globs."""
    selected: dict[str, Path] = {}
    for pattern in include:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if any(fnmatch.fnmatch(rel, ex) for ex in exclude):
                continue
            selected[rel] = path
    return [selected[rel] for rel in sorted(selected)]


def measure(entry: dict, root: Path) -> tuple[int, list[str]]:
    """Site count and site list for one registry entry, after both sentinel checks."""
    name = entry.get("name", "<unnamed entry>")
    missing = [k for k in ("name", "pattern", "include", "sentinel_file", "sentinel_symbol", "count") if k not in entry]
    if missing:
        raise InstrumentError(f"{name}: registry entry is missing required field(s): {', '.join(missing)}")
    try:
        regex = re.compile(entry["pattern"])
    except re.error as exc:
        raise InstrumentError(f"{name}: pattern does not compile: {exc}") from exc

    files = scan_files(root, entry["include"], entry.get("exclude", []))
    if not files:
        raise InstrumentError(f"{name}: include globs {entry['include']} selected no files under {root}")

    rels = {p.relative_to(root).as_posix() for p in files}
    sentinel_file = entry["sentinel_file"]
    if sentinel_file not in rels:
        raise InstrumentError(
            f"{name}: sentinel file {sentinel_file} is not among the {len(rels)} scanned files. "
            f"The include/exclude globs no longer reach it."
        )

    sites = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(code_only_lines(path), start=1):
            if regex.search(line):
                sites.append(f"{rel}:{lineno}")

    symbol = entry["sentinel_symbol"]
    lo, hi = _symbol_line_range(root / sentinel_file, symbol, name)
    anchored = [s for s in sites if s.startswith(f"{sentinel_file}:") and lo <= int(s.split(":")[1]) <= hi]
    if not anchored:
        raise InstrumentError(
            f"{name}: pattern {entry['pattern']!r} matches nothing inside {symbol}() at "
            f"{sentinel_file}:{lo}-{hi}, the body this entry's measurement is anchored to. The "
            f"pattern no longer describes the tree -- the {len(sites)} site(s) it did find are "
            f"not a verdict about the code. Re-read the pattern against the tree's actual "
            f"spelling (ruff normalises `x ** 2` to `x**2`, so a spaced pattern is dead), or, if "
            f"{symbol}() legitimately no longer restates the quantity, move the anchor and say so."
        )
    return len(sites), sites


def load_registry(baseline_path: Path) -> dict:
    with baseline_path.open() as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", default=".", help="Repository root to scan")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE), help="Registry + baseline counts (JSON)")
    parser.add_argument("--list", action="store_true", help="Print every site, then exit 0")
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Rewrite the baseline counts in place. Deliberate act: the counts are a claim about the tree.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    baseline_path = Path(args.baseline)
    registry = load_registry(baseline_path)

    try:
        measured = {e["name"]: measure(e, root) for e in registry["entries"]}
    except InstrumentError as exc:
        print(f"INSTRUMENT BROKEN: {exc}")
        print("Not a verdict about the code. Fix the pattern or the globs, then re-run.")
        return EXIT_INSTRUMENT_BROKEN

    if args.list:
        for entry in registry["entries"]:
            count, sites = measured[entry["name"]]
            print(f"\n{entry['name']} -- {entry['quantity']}")
            print(f"  owner: {entry['owner']}")
            print(f"  {count} site(s):")
            for site in sites:
                print(f"    {site}")
        return EXIT_OK

    if args.write_baseline:
        for entry in registry["entries"]:
            entry["count"] = measured[entry["name"]][0]
        with baseline_path.open("w") as fh:
            json.dump(registry, fh, indent=2)
            fh.write("\n")
        print(f"Wrote {baseline_path}: " + ", ".join(f"{e['name']}={e['count']}" for e in registry["entries"]))
        return EXIT_OK

    changed = []
    for entry in registry["entries"]:
        count, sites = measured[entry["name"]]
        if count != entry["count"]:
            changed.append((entry, count, sites))

    if changed:
        print("FAIL: the number of sites restating a single-owner quantity changed.")
        for entry, count, sites in changed:
            direction = "GREW" if count > entry["count"] else "SHRANK"
            print(f"\n  {entry['name']}: {entry['count']} -> {count}  ({direction})")
            print(f"    quantity: {entry['quantity']}")
            print(f"    owner:    {entry['owner']}")
            for site in sites:
                print(f"      {site}")
        print(
            "\nGrowth is a regression: route the new site through the owner instead.\n"
            "Shrink is progress and must be recorded: python scripts/check_single_source.py --write-baseline"
        )
        return EXIT_COUNT_CHANGED

    counts = ", ".join(f"{e['name']}={e['count']}" for e in registry["entries"])
    print(f"OK: single-source site counts unchanged ({counts})")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
