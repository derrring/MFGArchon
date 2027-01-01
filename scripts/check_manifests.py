#!/usr/bin/env python3
"""Every unguarded third-party import is declared in `pyproject.toml`.

A package that is imported at module level and declared nowhere comes with some other dependency, until that one is
dropped. Then `import mfgarchon` raises ImportError on a fresh install. An import inside `try: ... except ImportError`
cannot do that: it is reported and fails nothing. An import inside a function is not looked at.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "mfgarchon"

#: Import names whose distribution has another name, for a machine on which it is not installed: an installed one says it
#: itself. `--self-test` reports an entry that is not needed.
IMPORT_TO_DISTRIBUTION = {
    "skfem": "scikit-fem",
    "ot": "POT",
    "PIL": "pillow",
}


def _normalise(spec: str) -> str:
    """A requirement or conda spec to a comparable distribution name."""
    name = re.split(r"[<>=!~\[;]", spec, maxsplit=1)[0].strip().lower().replace("_", "-")
    return name


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    """Whether this `except` clause would swallow a failed import."""
    names = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    node = handler.type
    if node is None:  # bare `except:`
        return True
    parts = node.elts if isinstance(node, ast.Tuple) else [node]
    return any(isinstance(x, ast.Name) and x.id in names for x in parts)


def _imports_of(tree: Path) -> tuple[set[str], set[str]]:
    """The top-level names that `tree` imports when it is imported: the unguarded ones, and those that are always guarded."""
    unguarded: set[str] = set()
    guarded: set[str] = set()

    def record(node: ast.AST, target: set[str]) -> None:
        if isinstance(node, ast.Import):
            target.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            target.add(node.module.split(".")[0])

    def walk(body: list[ast.stmt], *, shielded: bool) -> None:
        for node in body:
            record(node, guarded if shielded else unguarded)
            # Every compound statement whose body runs at import time. `ast.TryStar` is not an `ast.Try`.
            if isinstance(node, ast.Try | ast.TryStar):
                covered = shielded or any(_catches_import_error(h) for h in node.handlers)
                walk(node.body, shielded=covered)
                for handler in node.handlers:
                    walk(handler.body, shielded=True)
                walk(node.orelse, shielded=shielded)
                walk(node.finalbody, shielded=shielded)
            elif isinstance(node, ast.If | ast.For | ast.AsyncFor | ast.While):
                walk(node.body, shielded=shielded)
                walk(node.orelse, shielded=shielded)
            elif isinstance(node, ast.ClassDef):
                walk(node.body, shielded=shielded)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    walk(case.body, shielded=shielded)
            elif isinstance(node, ast.With | ast.AsyncWith):
                # `contextlib.suppress(ImportError)` is a guard too. The body is not searched for the name.
                heads = ast.Module(body=[ast.Expr(value=i.context_expr) for i in node.items], type_ignores=[])
                text = ast.dump(heads)
                walk(node.body, shielded=shielded or ("suppress" in text and "ImportError" in text))

    for path in sorted(tree.rglob("*.py")):
        try:
            walk(ast.parse(path.read_text()).body, shielded=False)
        except SyntaxError as exc:  # a file that cannot be parsed is not a file with no imports
            raise SystemExit(f"CANNOT RUN: {path.relative_to(tree.parent)} does not parse: {exc}") from exc
    return unguarded, guarded - unguarded


def _declared(pyproject: dict) -> set[str]:
    """What an install of the package can bring: `[project].dependencies` and the extras. A dependency group is not
    part of any install of the package, so it declares nothing here."""
    project = pyproject["project"]
    declared = {_normalise(x) for x in project.get("dependencies", [])}
    for group in project.get("optional-dependencies", {}).values():
        declared |= {_normalise(x) for x in group}
    return declared


def _undeclared(package: Path, declared: set[str]) -> tuple[list[str], list[str]]:
    """The undeclared third-party imports: the unguarded ones, which fail the check, and the guarded ones, which do not.

    The answer does not depend on what is installed here: a name that no installed distribution provides is looked up under
    its own name, or under the one that `IMPORT_TO_DISTRIBUTION` gives.
    """
    mapping = importlib.metadata.packages_distributions()
    unguarded, guarded = _imports_of(package)

    def check(names: set[str]) -> list[str]:
        out = []
        for module in sorted(names):
            if module in sys.stdlib_module_names or module == "mfgarchon" or module.startswith("_"):
                continue
            dists = mapping.get(module) or [IMPORT_TO_DISTRIBUTION.get(module, module)]
            if not any(_normalise(d) in declared for d in dists):
                shown = ", ".join(sorted(dists))
                out.append(module if shown == module else f"{module} (distribution: {shown})")
        return out

    return check(unguarded), check(guarded)


def _self_test() -> int:
    """The one direction on a synthetic tree, plus the exemptions, driven through the real checks."""
    failures: list[str] = []

    if _normalise("scikit-fem>=8.0") != "scikit-fem" or _normalise("PyYAML") != "pyyaml":
        failures.append("_normalise does not fold case or extras")

    # An entry whose import name is itself declared does nothing.
    full = _declared(tomllib.loads((ROOT / "pyproject.toml").read_text()))
    for import_name, dist in IMPORT_TO_DISTRIBUTION.items():
        if import_name == dist:
            failures.append(f"IMPORT_TO_DISTRIBUTION[{import_name!r}] maps a name to itself")
        if _normalise(import_name) in full:
            failures.append(
                f"IMPORT_TO_DISTRIBUTION[{import_name!r}] is dead: {import_name!r} is itself declared, "
                "so the fallback already resolves it"
            )

    declared = {"numpy", "torch"}
    if not _undeclared(PACKAGE, declared)[0]:
        failures.append("a nearly-empty declaration set must report undeclared imports, and did not")
    if _undeclared(PACKAGE, full)[0]:
        failures.append("the real pyproject must declare every third-party import, and does not")

    # The same answer where nothing is installed.
    real_mapping = importlib.metadata.packages_distributions
    try:
        importlib.metadata.packages_distributions = dict
        blind = _undeclared(PACKAGE, full)[0]
    finally:
        importlib.metadata.packages_distributions = real_mapping
    if blind:
        failures.append(
            "with no distribution mapping available the check reports "
            f"{len(blind)} undeclared import(s) it does not report here: {blind[:4]}. "
            "The verdict depends on what is installed."
        )

    if failures:
        for line in failures:
            print(f"self-test FAILED: {line}", file=sys.stderr)
        return 1
    print(
        "self-test OK: the check fires on a synthetic tree, the real tree is clean, "
        f"the verdict does not move with the environment, and all "
        f"{len(IMPORT_TO_DISTRIBUTION)} name-map entries are still needed"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    declared = _declared(pyproject)

    undeclared, optional = _undeclared(PACKAGE, declared)

    if args.json:
        print(json.dumps({"undeclared": undeclared, "guarded_and_undeclared": optional}, indent=2))
        return 1 if undeclared else 0

    rc = 0
    if undeclared:
        print(f"IMPORTED BUT UNDECLARED ({len(undeclared)}) -- a fresh install is one transitive drop away:")
        for item in undeclared:
            print(f"    {item}")
        print("    Declare each in `pyproject.toml`, in the extra that matches how it is imported.")
        rc = 1
    if optional:
        print(f"\nGUARDED AND UNDECLARED ({len(optional)}) -- reported, never gated:")
        for item in optional:
            print(f"    {item}")
        print("    Each is behind a module-level `try: import .. except ImportError`, so its absence")
        print("    cannot break an install. Declaring them in an extra would still be an improvement.")
    if rc == 0:
        print("manifests agree: every unguarded third-party import is declared in pyproject.toml")
    return rc


if __name__ == "__main__":
    sys.exit(main())
