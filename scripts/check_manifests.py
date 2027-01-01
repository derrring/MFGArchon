#!/usr/bin/env python3
"""`pyproject.toml`, the package and README agree on what an install guarantees (#2930).

    python scripts/check_manifests.py [--self-test]

- A third-party package that is imported when a module of mfgarchon is imported is declared in `pyproject.toml`. One that
  is not comes with some other dependency, until that one is dropped.
- No `try` catches the absence of a required package, or of a name of mfgarchon itself. A missing package is Python's own
  `ModuleNotFoundError`, and a name that does not exist would pass for an optional package that is not installed (#2088).
- README's line *Default install* names the required packages, each once.

It reads import statements. It does not see `import_module`, a `find_spec`, nor a `try` around a call of a function that
imports.
"""

from __future__ import annotations

import ast
import re
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO = Path(__file__).resolve().parents[1]

#: The packages whose distribution has another name than the import.
DISTRIBUTION = {"skfem": "scikit-fem", "ot": "pot"}

ABSENCE = {"ImportError", "ModuleNotFoundError"}


def names_of(requirements: list[str]) -> list[str]:
    return [re.split(r"[^\w.-]", text.strip(), maxsplit=1)[0].lower().replace("_", "-") for text in requirements]


def imports(
    node: ast.AST, caught: frozenset[str] = frozenset(), now: bool = True
) -> Iterator[tuple[int, str, set, bool]]:
    """Each import under `node`: its line, its package, the errors that are caught around it, and whether it runs when
    the module is imported."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            yield from ((child.lineno, alias.name.split(".")[0], caught, now) for alias in child.names)
        elif isinstance(child, ast.ImportFrom):
            yield child.lineno, "mfgarchon" if child.level else child.module.split(".")[0], caught, now
        elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            yield from imports(child, frozenset(), False)
        elif isinstance(child, ast.Try | ast.TryStar):
            types = [handler.type for handler in child.handlers]
            named = {n.id for t in types if t for n in ast.walk(t) if isinstance(n, ast.Name)}
            here = caught | named | ({"BaseException"} if None in types else set())
            yield from imports(ast.Module(child.body, []), here, now)
            yield from imports(ast.Module([*child.handlers, *child.orelse, *child.finalbody], []), caught, now)
        elif isinstance(child, ast.With | ast.AsyncWith):
            named = {n.id for item in child.items for n in ast.walk(item) if isinstance(n, ast.Name)}
            yield from imports(child, caught | (named & ABSENCE), now)
        else:
            yield from imports(child, caught, now)


def problems(root: Path) -> list[str]:
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    required = names_of(project["dependencies"])
    extras = names_of([text for group in project.get("optional-dependencies", {}).values() for text in group])
    found, files = [], sorted((root / "mfgarchon").rglob("*.py"))
    for path in files:
        for line, package, caught, now in imports(ast.parse(path.read_text())):
            name = DISTRIBUTION.get(package, package).lower().replace("_", "-")
            where = f"{path.relative_to(root)}:{line}"
            if name in [*required, "mfgarchon"]:
                if caught & ABSENCE:
                    found.append(f"{where}: {package} is always there. Import it without catching its absence.")
            elif now and not caught & {*ABSENCE, "Exception", "BaseException"}:
                if package not in sys.stdlib_module_names and name not in extras:
                    found.append(f"{where}: {package} is not declared in pyproject.toml, and every import needs it.")
    readme = re.findall(r"^\*\*Default install\*\* includes: (.*)\.$", (root / "README.md").read_text(), re.MULTILINE)
    if len(readme) != 1 or sorted(names_of(readme[0].split(","))) != sorted(required):
        found.append(f"README.md: *Default install* names {readme}, and pyproject.toml requires {sorted(required)}.")
    return found if files else ["no module was read"]


def self_test() -> int:
    guard = "try:\n    {}\nexcept {}:\n    pass\n"
    cases = {
        "a required package, an extra and the package itself": (
            "import numpy, sys\nimport torch\nfrom . import x\n",
            0,
        ),
        "an undeclared package": ("import somepackage\n", 1),
        "an undeclared one in a class": ("class C:\n    import somepackage\n", 1),
        "an undeclared one in a function": ("def f():\n    import somepackage\n", 0),
        "an undeclared one whose absence is caught": (guard.format("import somepackage", "ImportError"), 0),
        "a required one whose absence is caught": (guard.format("import numpy.linalg", "ImportError"), 1),
        "the same in a function": (
            "def f():\n    try:\n        import skfem\n    except (ImportError, OSError):\n        pass\n",
            1,
        ),
        "the same under suppress": ("import contextlib\nwith contextlib.suppress(ImportError):\n    import numpy\n", 1),
        "a name of the package": (guard.format("from .low import y", "ModuleNotFoundError"), 1),
        "another error around a required one": (guard.format("import numpy", "ValueError"), 0),
        "a function that a try defines": (guard.format("def f():\n        import numpy", "ImportError"), 0),
    }
    wrong = []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "mfgarchon").mkdir()
        toml = '[project]\ndependencies = ["numpy>=2.0", "scikit-fem"]\n[project.optional-dependencies]\nnn = ["torch>=2"]\n'
        (root / "pyproject.toml").write_text(toml)
        for readme, count in (("NumPy, scikit-fem", 0), ("NumPy", 1), ("NumPy, NumPy, scikit-fem", 1)):
            (root / "README.md").write_text(f"**Default install** includes: {readme}.\n")
            (root / "mfgarchon/m.py").write_text("")
            if len(problems(root)) != count:
                wrong.append(f"README with {readme}: {problems(root)}")
        (root / "README.md").write_text("**Default install** includes: NumPy, scikit-fem.\n")
        for what, (source, count) in cases.items():
            (root / "mfgarchon/m.py").write_text(source)
            if len(problems(root)) != count:
                wrong.append(f"{what}: {problems(root)}")
    print("\n".join(["check_manifests self-test: FAILED", *wrong]) if wrong else "check_manifests self-test: OK")
    return 1 if wrong else 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return self_test()
    found = problems(REPO)
    print("\n".join(found) if found else "manifests: pyproject.toml, the imports and README agree")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
