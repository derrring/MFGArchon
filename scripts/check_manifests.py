#!/usr/bin/env python3
"""`pyproject.toml`, the code and README agree on what an install guarantees (#2930).

    python scripts/check_manifests.py [--self-test]

- A third-party package that is imported when a module of mfgarchon is imported is declared in `pyproject.toml`. One that
  is not comes with some other dependency, until that one is dropped. One in the body of a `try` or a `with` is taken for
  optional, and one under `if TYPE_CHECKING:` is not imported.
- A required package is imported plainly, in the library, the tests, the examples and the benchmarks: no import of it
  stands in the body of a `try` or of a `with`, whatever is caught there, and no test is skipped for want of it. A missing
  one is Python's own `ModuleNotFoundError`. In the library the same holds for mfgarchon itself: a name that does not
  exist would pass for an optional package that is not installed (#2088).
- A requirement is required on every install: it has no environment marker.
- README's line *Default install* names the required packages, each once.

An import is an import statement, or a call of `import_module`, `__import__` or `importorskip` with the name written out.
It does not see a name held in a variable, a `find_spec`, nor a `try` around a call of a function that imports.
"""

from __future__ import annotations

import ast
import contextlib
import io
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
DISTRIBUTION = {"skfem": "scikit-fem"}

IMPORTING_CALLS = {"import_module", "__import__", "importorskip"}


def normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def names_of(requirements: list[str]) -> list[str]:
    return [normal(re.match(r"[\w.-]*", text.strip())[0]) for text in requirements]


def name_of(node: ast.AST) -> str | None:
    return getattr(node, "attr", getattr(node, "id", None))


def imports(node: ast.AST, guarded: bool = False, now: bool = True) -> Iterator[tuple[int, str, bool, bool]]:
    """Each import under `node`: its line, its package, whether it is in the body of a `try` or a `with` or may be
    skipped, and whether it runs when the module is imported."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            yield from ((child.lineno, alias.name.split(".")[0], guarded, now) for alias in child.names)
        elif isinstance(child, ast.ImportFrom):
            yield child.lineno, "mfgarchon" if child.level else child.module.split(".")[0], guarded, now
        elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            yield from imports(child, False, False)
        elif isinstance(child, ast.Try | ast.TryStar):
            yield from imports(ast.Module(child.body, []), True, now)
            yield from imports(ast.Module([*child.handlers, *child.orelse, *child.finalbody], []), guarded, now)
        elif isinstance(child, ast.With | ast.AsyncWith):
            yield from imports(child, True, now)
        elif isinstance(child, ast.If) and name_of(child.test) == "TYPE_CHECKING":
            yield from imports(ast.Module(child.body, []), guarded, False)
            yield from imports(ast.Module(child.orelse, []), guarded, now)
        else:
            if isinstance(child, ast.Call) and (called := name_of(child.func)) in IMPORTING_CALLS:
                given = [*child.args, *(keyword.value for keyword in child.keywords)][:1]
                if given and isinstance(given[0], ast.Constant) and isinstance(given[0].value, str):
                    package = given[0].value.split(".")[0]
                    yield child.lineno, package or "mfgarchon", guarded or called == "importorskip", now
            yield from imports(child, guarded, now)


def problems(root: Path) -> list[str]:
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    required = names_of(project["dependencies"])
    extras = names_of([text for group in project.get("optional-dependencies", {}).values() for text in group])
    found = [f"pyproject.toml: {text!r} is not on every install." for text in project["dependencies"] if ";" in text]
    library = sorted((root / "mfgarchon").rglob("*.py"))
    if not library:
        return ["no module was read"]
    others = [path for directory in ("tests", "examples", "benchmarks") for path in (root / directory).rglob("*.py")]
    for path in [*library, *sorted(others)]:
        for line, package, guarded, now in imports(ast.parse(path.read_text(), filename=str(path))):
            name = normal(DISTRIBUTION.get(package, package))
            where = f"{path.relative_to(root)}:{line}"
            if name in required or (package == "mfgarchon" and path in library):
                if guarded:
                    found.append(f"{where}: {package} is always there. Import it outside the `try`, `with` or skip.")
            elif now and not guarded and path in library:
                if package not in sys.stdlib_module_names and name not in extras:
                    found.append(f"{where}: {package} is not declared in pyproject.toml, and every import needs it.")
    readme = re.findall(
        r"^\*\*Default install\*\* includes: (.*)\.\s*$", (root / "README.md").read_text(), re.MULTILINE
    )
    if len(readme) != 1 or sorted(names_of(readme[0].split(","))) != sorted(required):
        found.append(f"README.md: *Default install* names {readme}, and pyproject.toml requires {sorted(required)}.")
    return found


def run(root: Path) -> int:
    found = problems(root)
    print("\n".join(found) if found else "manifests: pyproject.toml, the imports and README agree")
    return 1 if found else 0


def self_test() -> int:
    guard = "try:\n    {}\nexcept {}:\n    pass\n"
    under = "import contextlib\nwith contextlib.suppress({}):\n    {}\n"
    cases = {
        "a required package, an extra and the package itself": ("import numpy, sys\nimport torch\nfrom . import x\n", 0),
        "an undeclared package": ("import somepackage\n", 1),
        "an undeclared one from which a name is taken": ("from somepackage.low import x\n", 1),
        "an undeclared one in a class": ("class C:\n    import somepackage\n", 1),
        "an undeclared one in a function": ("def f():\n    import somepackage\n", 0),
        "an undeclared one for the type checker": ("if TYPE_CHECKING:\n    import somepackage\nelse:\n    import other\n", 1),
        "an undeclared one in a try": (guard.format("import somepackage", "ImportError"), 0),
        "an undeclared one under suppress": (under.format("Exception", "import somepackage"), 0),
        "a required one in a try": (guard.format("import numpy.linalg", "ImportError"), 1),
        "the second of two names": (guard.format("import sys, numpy", "Exception"), 1),
        "a name of a required one": (guard.format("from skfem.helpers import dot", "BaseException"), 1),
        "a required one in a try in a function": ("def f():\n    " + guard.format("    import skfem", "ValueError").replace("\n", "\n    ").rstrip() + "\n", 1),
        "a required one under a bare except": ("try:\n    import numpy\nexcept:\n    pass\n", 1),
        "a required one in another with": ("with warnings.catch_warnings():\n    import numpy\n", 1),
        "a required one under suppress": (under.format("ImportError", "import numpy"), 1),
        "a required one where an optional one is missing": ("try:\n    import torch\nexcept ImportError:\n    import numpy\n", 0),
        "a name of the package": (guard.format("from .low import y", "ModuleNotFoundError"), 1),
        "a call that imports by a keyword": (guard.format("import_module(name='numpy')", "ImportError"), 1),
        "a call that imports": (guard.format("__import__('numpy')", "ImportError"), 1),
        "a module of the package by a call": (guard.format("importlib.import_module('.low', __name__)", "ImportError"), 1),
        "a function that a try defines": (guard.format("def f():\n        import numpy", "ImportError"), 0),
    }  # fmt: skip
    wrong = []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        toml = '[project]\ndependencies = ["numpy>=2.0", "scikit-fem"{}]\n[project.optional-dependencies]\nnn = ["torch>=2"]\n'
        module, test, example = (root / name for name in ("mfgarchon/low/m.py", "tests/test_m.py", "examples/m.py"))

        def expect(count: int, what: str) -> None:
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = run(root)
            if code != (count > 0) or (count and len(printed.getvalue().splitlines()) != count):
                wrong.append(f"{what}: {printed.getvalue()}")

        (root / "pyproject.toml").write_text(toml.format(""))
        (root / "README.md").write_text("**Default install** includes: NumPy, scikit-fem.\n")
        expect(1, "no module")
        for path in (module, test, example):
            path.parent.mkdir(parents=True)
            path.write_text("")
        for readme, count in (("NumPy, scikit-fem", 0), ("NumPy", 1), ("NumPy, NumPy, scikit-fem", 1)):
            (root / "README.md").write_text(f"**Default install** includes: {readme}.\n")
            expect(count, f"README with {readme}")
        (root / "README.md").write_text("**Default install** includes: NumPy, scikit-fem. \n")
        for what, (source, count) in cases.items():
            module.write_text(source)
            expect(count, what)
        module.write_text("")
        test.write_text("import pytest\npytest.importorskip('numpy')\npytest.importorskip('torch')\n")
        expect(1, "a test skipped for want of a required package")
        test.write_text("")
        example.write_text(guard.format("import numpy", "ImportError"))
        expect(1, "an example that tries a required package")
        example.write_text("")
        (root / "README.md").write_text("")
        expect(1, "a README without the line")
        (root / "pyproject.toml").write_text(toml.format(", \"ruamel.yaml>=1; python_version < '3.13'\""))
        (root / "README.md").write_text("**Default install** includes: NumPy, scikit-fem, ruamel_yaml.\n")
        expect(1, "a requirement with a marker")
    print("\n".join(["check_manifests self-test: FAILED", *wrong]) if wrong else "check_manifests self-test: OK")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(self_test() if "--self-test" in sys.argv[1:] else run(REPO))
