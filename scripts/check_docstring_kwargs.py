#!/usr/bin/env python3
"""Every keyword argument in a docstring example is a parameter of the callee it names (#2346).

It parses the examples and runs none, since most of them are fragments that use names from their surroundings. It does not
see a positional argument that moved, a keyword whose meaning changed, a callee that it cannot resolve (a local name, a
method of an instance built in the example), a callee with `**kwargs`, the keywords behind `f(**mapping)`, and a block that
does not parse.

A callee is looked up in the namespace of the example's own module first. An attribute call is followed only if its
receiver is a module of this package.

It fails on a finding that the baseline does not have and on one that is gone, and if the scan saw fewer examples than the
baseline records.
"""

from __future__ import annotations

import argparse
import ast
import doctest
import importlib
import inspect
import io
import json
import pkgutil
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = REPO / "scripts" / "docstring_kwargs_baseline.json"


def _import_all(package) -> list:
    """Every importable submodule, with import noise suppressed; an unimportable one is skipped."""
    modules = []
    for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                modules.append(importlib.import_module(info.name))
        except BaseException:  # an unimportable module is not this check's subject
            continue
    return modules


def _fallback_names(modules) -> dict:
    """Bare-name map, used only when a name is absent from the example's own module."""
    names: dict = {}
    for mod in modules:
        for attr, obj in vars(mod).items():
            if (inspect.isclass(obj) or inspect.isfunction(obj)) and attr not in names:
                names[attr] = obj
    return names


def _check_call(node, target, test, name: str, findings: list[str], counters: dict) -> None:
    """One call's keywords against one resolved callee. Shared so the attribute path cannot drift."""
    if not (inspect.isclass(target) or inspect.isfunction(target)):
        return
    try:
        signature = inspect.signature(target)
    except (ValueError, TypeError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return  # **kwargs accepts anything; nothing to check
    for keyword in node.keywords:
        if keyword.arg is None:
            continue  # `f(**mapping)`: the names are not in the AST, so this check cannot see them
        counters["checked"] += 1
        if keyword.arg not in signature.parameters:
            findings.append(f"{test.name}: {name}({keyword.arg}=...)")


def scan(package_name: str = "mfgarchon") -> tuple[list[str], int, int]:
    """Returns (findings, keyword arguments checked, example blocks seen)."""
    warnings.simplefilter("ignore")
    package = importlib.import_module(package_name)
    modules = _import_all(package)
    fallback = _fallback_names(modules)
    findings: list[str] = []
    counters = {"checked": 0}
    blocks = unparsed = 0
    for mod in modules:
        try:
            tests = [t for t in doctest.DocTestFinder().find(mod) if t.examples]
        except Exception:  # a docstring the finder cannot parse is not the subject
            continue
        for test in tests:
            blocks += 1
            try:
                tree = ast.parse("".join(example.source for example in test.examples))
            except SyntaxError:
                unparsed += 1  # an illustrative fragment, not python -- counted, not silently dropped
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.keywords:
                    continue
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    # `np.gradient(..., axis=0)` is numpy's, and not this package's `gradient`.
                    receiver = ast.unparse(node.func.value)
                    owner = vars(mod).get(receiver) or test.globs.get(receiver)
                    owner_name = getattr(owner, "__name__", "")
                    if owner is None or not (owner_name == package_name or owner_name.startswith(package_name + ".")):
                        continue
                    name = node.func.attr
                    target = getattr(owner, name, None)
                    _check_call(node, target, test, name, findings, counters)
                    continue
                else:
                    continue
                target = vars(mod).get(name) or test.globs.get(name) or fallback.get(name)
                _check_call(node, target, test, name, findings, counters)
    # The same pair of example and keyword may stand twice in one docstring, and the baseline compares sets.
    return sorted(set(findings)), counters["checked"], blocks - unparsed


def self_test() -> int:
    """`scan()` on a package written for it: it finds both wrong keywords, and nothing else."""
    import tempfile
    import textwrap

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "docstring_kwargs_probe"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "neighbour.py").write_text(
            textwrap.dedent(
                '''
                """A module this package owns, so an attribute call on it is followed."""


                def target(alpha=1):
                    """Same name as carrier's, different signature."""
                '''
            )
        )
        (package / "carrier.py").write_text(
            textwrap.dedent(
                '''
                """Probe module."""

                from docstring_kwargs_probe import neighbour


                def target(alpha=1, beta=2):
                    """A callee with two parameters.

                    >>> target(alpha=1)
                    >>> target(gamma=1)
                    """


                def flexible(**kwargs):
                    """Anything goes here, so nothing is checkable.

                    >>> flexible(whatever=1)
                    """


                def attribute_path():
                    """The receiver is imported by the module: a name that the example imports is not looked up.

                    >>> neighbour.target(delta=1)
                    """
                '''
            )
        )
        sys.path.insert(0, str(root))
        try:
            findings, checked, blocks = scan("docstring_kwargs_probe")
        finally:
            sys.path.remove(str(root))
            for name in [n for n in sys.modules if n.startswith("docstring_kwargs_probe")]:
                del sys.modules[name]

    named = [f for f in findings if "gamma" in f]
    attribute = [f for f in findings if "delta" in f]
    wrong = [f for f in findings if "alpha" in f or "whatever" in f]
    if len(named) != 1 or len(attribute) != 1 or wrong or checked < 3 or blocks < 1:
        print(
            f"self-test FAILED: findings={findings}, checked={checked}, blocks={blocks}; want exactly one "
            f"finding for the bare-name call, one for the attribute call, none for a real parameter or **kwargs"
        )
        return 1
    print(
        f"self-test OK: scan() flagged {named[0].split(': ')[-1]} and {attribute[0].split(': ')[-1]}, "
        f"and left the real parameter and **kwargs alone"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--write-baseline", metavar="FILE", nargs="?", const=str(DEFAULT_BASELINE))
    parser.add_argument("--check-baseline", metavar="FILE", nargs="?", const=str(DEFAULT_BASELINE))
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    findings, checked, blocks = scan()
    print(
        f"docstring keyword arguments: {len(findings)} of {checked} checked name a parameter the callee "
        f"does not have, over {blocks} example blocks"
    )
    if args.list:
        for finding in findings:
            print(f"  {finding}")

    if args.write_baseline:
        Path(args.write_baseline).write_text(
            json.dumps(
                {
                    "_comment": __doc__.strip().splitlines()[0],
                    # A scan that sees less finds less, and would read as a pass.
                    "checked": checked,
                    "blocks": blocks,
                    "findings": findings,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"baseline written to {args.write_baseline}: {len(findings)} findings")
        return 0

    if args.check_baseline:
        path = Path(args.check_baseline)
        if not path.exists():
            print(f"CANNOT RUN: no baseline at {path}. Write one with --write-baseline.")
            return 2
        record = json.loads(path.read_text())
        recorded = set(record["findings"])
        current = set(findings)
        if "checked" not in record or "blocks" not in record:
            print(
                f"CANNOT RUN: {path} records no population (`checked`, `blocks`), so a scan that went blind "
                f"would read as a pass. Re-record it with --write-baseline."
            )
            return 2
        floor_checked, floor_blocks = record["checked"], record["blocks"]
        # More is no finding. The numbers move only with the docstrings, so 2 % is room enough.
        if checked < floor_checked * 0.98 or blocks < floor_blocks * 0.98:
            print(
                f"FAIL: the scan shrank -- {checked} keyword arguments over {blocks} blocks, against a recorded "
                f"{floor_checked} over {floor_blocks}. A smaller population is not a smaller problem: an "
                f"unimportable module is skipped at the `except BaseException` in `_import_all`, so a missing "
                f"optional dependency reads as a clean tree. Find what stopped importing before re-recording."
            )
            return 1
        new, gone = sorted(current - recorded), sorted(recorded - current)
        if new:
            print(f"FAIL: {len(new)} docstring example(s) newly pass a keyword the callee does not have:")
            for finding in new:
                print(f"  {finding}")
            print(
                f"\nFix the example, or -- if intended -- record it:\n"
                f"  python scripts/check_docstring_kwargs.py --write-baseline {path}"
            )
            return 1
        if gone:
            print(f"{len(gone)} finding(s) fixed; re-record the baseline so the gain is not encoded as always held:")
            for finding in gone:
                print(f"  {finding}")
            return 1
        print(f"docstring kwargs ratchet OK: {len(recorded)} known findings, none new")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
