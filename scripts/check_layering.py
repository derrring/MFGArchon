#!/usr/bin/env python3
"""A lower layer of mfgarchon does not import an upper one (`AGENTS.md`, *Layers*; #2938).

    python scripts/check_layering.py [--root TREE]   # check TREE/mfgarchon (default: this repository)
    python scripts/check_layering.py --self-test     # that it still finds each kind of upward import

It runs in the gate (`scripts/local_ci.sh`) and in the quick checks of `ci.yml`, and exits 1 if it reports anything.

**What it counts.** Every `import` statement of the package, at module level, in a function or under `TYPE_CHECKING`. Its
targets are the module on its path and, for `from P import x`, the module `P.x` where there is one. A target in an upper
layer is reported.

**A re-export needs no rule of its own.** A name that `P/__init__.py` hands on was imported there. If that import is not
upward, and the import of `P` is not, the name's owner is not in an upper layer either. This holds as long as no exception
binds a name of its module, so an exception covers imports inside a function alone.

**Its lists.** `LAYERS` places the modules. `EXCEPTIONS` has the upward imports that stay until the stage of #2938 that
removes them. `COMPUTED` has the modules that import by a computed name, which the check cannot follow: `import_module`,
`__import__` and a module's `__getattr__`, wherever one of these names stands. A line that matches nothing any more is
reported too, and a PR that removes an import removes its line.

**What it cannot follow:** the imports of a module listed in `COMPUTED`; other loaders, such as `runpy`,
`pkgutil.resolve_name` or `exec`; a submodule reached as an attribute, `import P` and then `P.x`, which another module
loaded; and a submodule that `from P import *` loads because `P.__all__` names it.
"""

from __future__ import annotations

import argparse
import ast
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

PACKAGE = "mfgarchon"

# Dotted prefix under `mfgarchon` -> layer; the longest prefix wins. "(root)" is the top-level package.
# `extensions` is placed whole only so that edges can be counted (#2938).
LAYERS: dict[str, int] = {
    "types": 0,
    "config": 0,
    "backends": 0,
    "utils.exceptions": 0,
    "utils.mfg_logging": 0,
    "utils.dependencies": 0,
    "utils.numpy_compat": 0,
    "utils.progress": 0,
    "utils.memory_management": 0,
    "utils.solver_result": 0,
    "utils.acceleration.jax_precision": 0,
    "utils.io": 0,
    "utils.notebooks": 0,
    "utils": 1,
    "utils.numerical": 1,
    "utils.acceleration": 1,
    "geometry": 2,
    "utils.geometry": 2,
    "utils.particle_utils": 2,
    "operators": 3,
    "utils.numerical.tensor_calculus": 3,
    "utils.numerical.implicit_diffusion": 3,
    "utils.sparse_operations": 3,
    "core": 4,
    "extensions": 4,
    "utils.pde_coefficients": 4,
    "utils.drift_helpers": 4,
    "utils.manufactured": 4,
    "utils.validation": 4,
    "alg": 5,
    "backends.strategies": 5,
    "utils.adjoint_validation": 5,
    "utils.solver_decorators": 5,
    "utils.numerical.flux_diagnostics": 5,
    "factory": 6,
    "visualization": 6,
    "utils.cli": 6,
    "utils.experiment_manager": 6,
    "(root)": 6,
}
NAMES = {0: "base", 1: "numerics", 2: "geometry", 3: "operators", 4: "model", 5: "solve", 6: "entry"}

# (importing module, imported module, the stage of #2938 that removes the import): inside a function, and nowhere else. A line
# covers every name that is imported from its module.
EXCEPTIONS: tuple[tuple[str, str, str], ...] = (  # problem.solve() orchestrates the solve
    ("mfgarchon.core.mfg_problem", "mfgarchon.alg.numerical.coupling", "stage 4"),
    ("mfgarchon.core.mfg_problem", "mfgarchon.utils.adjoint_validation", "stage 4"),
    ("mfgarchon.core.mfg_problem", "mfgarchon.factory", "stage 4"),
)

# (module, mechanism). A further use of a listed mechanism in the same module is not reported.
COMPUTED: tuple[tuple[str, str], ...] = (
    ("mfgarchon.geometry", "__import__"),
    ("mfgarchon.geometry.boundary", "__getattr__"),
    ("mfgarchon.geometry.boundary", "import_module"),
    ("mfgarchon.geometry.meshes", "__getattr__"),
    ("mfgarchon.utils.acceleration", "__getattr__"),
    ("mfgarchon.utils.acceleration", "import_module"),
    ("mfgarchon.utils.dependencies", "__import__"),
)


def layer_of(module: str) -> int | None:
    """The layer of the longest prefix in LAYERS, or None: the module is not of the package, or no prefix places it."""
    package, _, rest = module.partition(".")
    if package != PACKAGE:
        return None
    parts = rest.split(".") if rest else ["(root)"]
    prefixes = (".".join(parts[:k]) for k in range(len(parts), 0, -1))
    return next((LAYERS[p] for p in prefixes if p in LAYERS), None)


def modules_of(root: Path) -> dict[str, Path]:
    files = {}
    for path in sorted((root / PACKAGE).rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        files[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return files


def targets(node: ast.Import | ast.ImportFrom, module: str, path: Path, files: dict[str, Path]) -> Iterator[str]:
    """The modules that an import statement in `module` names."""
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
        return
    source = node.module or ""
    if node.level:
        package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
        source = ".".join([*package[: len(package) - node.level + 1], *([source] if source else [])])
    yield source
    yield from (name for alias in node.names if (name := f"{source}.{alias.name}") in files)


def computed(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Each place where a module could import by a computed name. The name is enough, also in a string: no alias is
    followed. `__getattr__` counts where the module binds it, and not in a class or a function."""
    inside = {
        id(node)
        for scope in ast.walk(tree)
        if isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        for statement in scope.body
        for node in ast.walk(statement)
    }
    for node in ast.walk(tree):
        for name in {getattr(node, field, None) for field in ("id", "attr", "name", "asname", "value")}:
            if name in ("import_module", "__import__") or (name == "__getattr__" and id(node) not in inside):
                yield name, getattr(node, "lineno", 0)


def check(root: Path) -> list[str]:
    files = modules_of(root)
    exceptions, mechanisms = {e[:2] for e in EXCEPTIONS}, set(COMPUTED)
    found: set[tuple[str, str]] = set()
    reports = []

    def visit(node: ast.AST, in_function: bool) -> None:
        in_function |= isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        if isinstance(node, ast.Import | ast.ImportFrom):
            for target in targets(node, module, path, files):
                mine, theirs = layer_of(module), layer_of(target)
                if mine is None or theirs is None or theirs <= mine:
                    continue
                if in_function and (module, target) in exceptions:
                    found.add((module, target))
                    continue
                reports.append(
                    f"{path.relative_to(root)}:{node.lineno}: {module} ({NAMES[mine]}) imports {target} ({NAMES[theirs]}). "
                    "Move the owner to this layer or below, or ask for the capability by a protocol of this layer."
                )
        for child in ast.iter_child_nodes(node):
            visit(child, in_function)

    for module, path in files.items():
        if layer_of(module) is None:
            reports.append(f"{path.relative_to(root)}: {module} has no layer. Add its prefix to LAYERS.")
        tree = ast.parse(path.read_bytes(), filename=str(path))
        visit(tree, False)
        for mechanism, line in computed(tree):
            found.add((module, mechanism))
            if (module, mechanism) not in mechanisms:
                reports.append(
                    f"{path.relative_to(root)}:{line}: {module} uses {mechanism}, whose imports this check cannot follow. "
                    "Import by name, or add the module to COMPUTED."
                )
    reports += [f"EXCEPTIONS: no import matches {e} any more. Delete the line." for e in sorted(exceptions - found)]
    reports += [f"COMPUTED: nothing matches {m} any more. Delete the line." for m in sorted(mechanisms - found)]
    for prefix in LAYERS:
        name = f"{PACKAGE}.{prefix}"
        if prefix != "(root)" and not any(m == name or m.startswith(name + ".") for m in files):
            reports.append(f"LAYERS: no module matches {prefix!r}. Delete the line.")
    return reports


def self_test() -> bool:
    """A package with every prefix and every listed line is clean, and it is not once a file is planted in it."""
    upper, lower = f"{PACKAGE}.alg.base_solver", f"{PACKAGE}.types"
    planted = {
        "a path": ("types/a.py", f"import {upper}\n"),
        "a name": ("types/a.py", f"from {upper} import f\n"),
        "a submodule of a lower package": ("types/a.py", f"from {PACKAGE}.utils import cli\n"),
        "a relative path": ("types/a.py", "from ..alg.base_solver import f\n"),
        "a relative path from a package": ("types/a/__init__.py", "from ...alg import base_solver\n"),
        "in a function": ("types/a.py", f"def f():\n    from {upper} import f\n"),
        "under TYPE_CHECKING": ("types/a.py", f"if TYPE_CHECKING:\n    from {upper} import f\n"),
        "a re-export": ("types/a/__init__.py", f"from {upper} import f\n"),
        "an exception outside a function": ("core/mfg_problem.py", f"from {EXCEPTIONS[0][1]} import f\n"),
        "a computed import": ("types/a.py", "import importlib\nimportlib.import_module('x')\n"),
        "a lazy module": ("types/a.py", "def __getattr__(name):\n    pass\n"),
        "a module without a layer": ("newcomer.py", ""),
    }
    clean = {
        "nothing": ("types/a.py", ""),
        "a lower module": ("alg/a.py", f"import numpy\nfrom {lower} import f\nfrom . import base_solver\n"),
        "its own package": ("types/a.py", "from . import b\nfrom .b import f\n"),
        "an exception": ("core/mfg_problem.py", f"async def g():\n    from {EXCEPTIONS[0][1]} import f\n"),
        "a __getattr__ of a class": ("types/a.py", "class A:\n    def __getattr__(self, name):\n        pass\n"),
    }
    ok = True
    for what, (file, text) in {**clean, **planted}.items():
        with tempfile.TemporaryDirectory() as scratch:
            package = Path(scratch, PACKAGE)
            listed: dict[str, str] = {}
            for module, target, _ in EXCEPTIONS:
                listed[module] = listed.get(module, "") + f"def f():\n    import {target}\n"
            for module, mechanism in COMPUTED:
                listed[module] = listed.get(module, "") + f"{mechanism}\n"
            for prefix in LAYERS:
                if prefix != "(root)":
                    listed.setdefault(f"{PACKAGE}.{prefix}", "")
            listed.setdefault(upper, "")
            listed.setdefault(f"{PACKAGE}.types.b", "")
            for module, body in listed.items():
                place = package.joinpath(*module.split(".")[1:])
                holds_others = any(m.startswith(module + ".") for m in listed)
                write(place / "__init__.py" if holds_others else place.with_suffix(".py"), body)
            write(package / "__init__.py", "")
            write(package / file, text)
            reports = check(Path(scratch))
        if bool(reports) != (what in planted):
            ok = False
            print(f"self-test: {what}: {'a report' if what in planted else 'none'} expected, got {reports}")
    print("check_layering self-test: " + ("OK" if ok else "FAILED"))
    return ok


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(text)


def main() -> int:
    parser = argparse.ArgumentParser(description="A lower layer of mfgarchon does not import an upper one.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return 0 if self_test() else 1
    if not (args.root / PACKAGE).is_dir():
        print(f"{args.root} has no {PACKAGE}/")
        return 2
    reports = check(args.root)
    print("\n".join(reports) if reports else "layering: no import from a lower layer to an upper one")
    return 1 if reports else 0


if __name__ == "__main__":
    sys.exit(main())
