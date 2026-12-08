"""The structural guard for what a cell's level outside its recorded band means (#3064's class line; tracked in #2573):
one owner, ``outside_band_message`` in ``test_hjb_fdm_bc_oracles_2512.py``, says what can have moved and what to do.

**Population**, by structure and not by the defect's words: every ``assert`` under ``tests/`` and ``scripts/`` whose
test reads a level band by name, ``LEVEL_BAND``, ``level_band`` or ``LEVEL_FACTOR``, as a bare name or an attribute.
Its message is one of three:
- a call to the owner: a reader. A defect pin's ``retire`` argument, keyword or sixth positional, is read as below;
- text that names a cause or a remedy (``moved``, ``cause``, ``closure``, ``treatment``, ``re-measure``): a second
  place deciding the fact, which fails, even when it agrees with the owner today;
- neither: a message that states no meaning and so decides nothing.

**The control:** the owner is defined once, and each family it serves still calls it from a band assertion, so a
scan that reaches none of them fails instead of passing empty. A planted second deciding place is found in each form
the population names.

**Known blind spots:** a band under another name; a band compared through a helper (``assert in_band(...)``) or failed
through ``pytest.fail`` or ``raise``; a message or a ``retire`` built in a variable before the ``assert``; a cause
worded without those words.
"""

from __future__ import annotations

import ast
import re
import shutil
from typing import TYPE_CHECKING

import pytest
from test_hjb_fdm_bc_oracles_2512 import outside_band_message

from tests.structural_guard import REPO, name_of

if TYPE_CHECKING:
    from pathlib import Path

OWNER = "outside_band_message"
OWNER_FILE = "tests/unit/test_alg/test_hjb_fdm_bc_oracles_2512.py"
BANDS = {"LEVEL_BAND", "level_band", "LEVEL_FACTOR"}
MEANING = re.compile(r"moved|cause|closure|treatment|re-?measur", re.IGNORECASE)
#: The families the owner serves, each by the file whose band assertion calls it. The FP-FVM/FP-SL and meshless files
#: are not readers: their band assertions are silent numbers. FP-FVM's one call to the owner is #3069's defect pin,
#: which its retirement deletes, and the deciding-site scan reads its message and retirement as it reads every band
#: assertion's. The meshless defect pins bound a ratio or a sign, not a level band, so they are outside this population.
READERS = {
    OWNER_FILE,
    "tests/unit/test_alg/test_fp_particle_bc_oracles_2512.py",
    "tests/unit/test_alg/test_hjb_fem_bc_oracles_2512.py",
    "tests/unit/test_alg/test_hjb_weno_bc_oracles_2512.py",
}


def scan(root: Path) -> tuple[list[str], dict[str, int], list[str]]:
    """Over ``tests/`` and ``scripts/`` under ``root``: the owner's definitions, the band assertions that call it by
    file, and the band assertions whose own text, or whose call's ``retire``, names a cause or a remedy."""
    definitions, readers, deciding = [], {}, []
    for top in ("tests", "scripts"):
        for path in sorted((root / top).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            for node in ast.walk(ast.parse(path.read_text(), filename=rel)):
                if isinstance(node, ast.FunctionDef) and node.name == OWNER:
                    definitions.append(f"{rel}:{node.lineno}")
                if not isinstance(node, ast.Assert) or node.msg is None:
                    continue
                if not any(name_of(n) in BANDS for n in ast.walk(node.test)):
                    continue
                if isinstance(node.msg, ast.Call) and name_of(node.msg.func) == OWNER:
                    readers[rel] = readers.get(rel, 0) + 1
                    retire = [k.value for k in node.msg.keywords if k.arg == "retire"] + node.msg.args[5:6]
                    text = " ".join(_strings(r) for r in retire)
                else:
                    text = _strings(node.msg)
                if MEANING.search(text):
                    deciding.append(f"{rel}:{node.lineno}: {text[:100]}")
    return definitions, readers, deciding


def test_a_level_outside_its_band_is_explained_only_by_the_owner():
    definitions, readers, deciding = scan(REPO)
    assert [d.split(":")[0] for d in definitions] == [OWNER_FILE], (
        f"{OWNER} must be defined once, in {OWNER_FILE}: {definitions}"
    )
    assert set(readers) >= READERS, (
        f"a family no longer calls {OWNER} from its band assertion: {READERS - set(readers)}"
    )
    assert not deciding, (
        f"a band assertion says what its level means in its own words, in its message or its retirement; call {OWNER} "
        f"and keep the cause out of `retire`: {deciding}"
    )


@pytest.fixture
def tree_copy(tmp_path: Path) -> Path:
    for rel in READERS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, tmp_path / rel)
    (tmp_path / "scripts").mkdir()
    return tmp_path


PLANTED = {
    "an f-string under LEVEL_BAND": 'assert want / LEVEL_BAND <= got, f"{got} is off: the wall closure moved"',
    "a literal under level_band": 'assert got <= want * level_band, "a change to the solver can cause this"',
    "a remedy under an attribute LEVEL_FACTOR": 'assert got <= want * self.LEVEL_FACTOR, ("re-measure the record")',
}


@pytest.mark.parametrize("form", list(PLANTED))
def test_a_planted_second_deciding_place_is_found(tree_copy: Path, form: str):
    planted = tree_copy / "tests" / "unit" / "test_planted.py"
    planted.write_text(f"def check(got, want, level_band, self):\n    {PLANTED[form]}\n")
    assert scan(tree_copy)[2] == [f"tests/unit/test_planted.py:2: {_text(PLANTED[form])}"]


def test_a_family_that_stops_calling_the_owner_is_found(tree_copy: Path):
    fem = tree_copy / "tests" / "unit" / "test_alg" / "test_hjb_fem_bc_oracles_2512.py"
    source = fem.read_text()
    call = re.search(rf"{OWNER}\(\n.*?\n\s*\)", source, re.DOTALL)
    assert call, "the FEM file's call to the owner moved; update this test's anchor"
    fem.write_text(source.replace(call.group(0), '"the cell\'s solve moved"'))
    _, readers, deciding = scan(tree_copy)
    assert "tests/unit/test_alg/test_hjb_fem_bc_oracles_2512.py" not in readers
    assert [d.split(":")[0] for d in deciding] == ["tests/unit/test_alg/test_hjb_fem_bc_oracles_2512.py"]


@pytest.mark.parametrize("form", ["keyword", "sixth positional"])
def test_a_cause_worded_in_a_retirement_is_found(tree_copy: Path, form: str):
    """A defect pin's retirement follows the owner's text, so a cause worded there decides the meaning as a message would."""
    retire = '"the wall closure moved; re-measure the record"'
    tail = f"retire={retire}" if form == "keyword" else retire
    planted = tree_copy / "tests" / "unit" / "test_planted.py"
    planted.write_text(
        "def check(got, want):\n"
        f"    assert want / LEVEL_FACTOR < got, {OWNER}('pin', 11, got, want, LEVEL_FACTOR, {tail})\n"
    )
    _, readers, deciding = scan(tree_copy)
    assert readers.get("tests/unit/test_planted.py") == 1
    assert deciding == ["tests/unit/test_planted.py:2: the wall closure moved; re-measure the record"]


def test_a_second_definition_of_the_owner_is_found(tree_copy: Path):
    (tree_copy / "scripts" / "rival.py").write_text(f"def {OWNER}(name, n, got, want, band):\n    return name\n")
    assert [d.split(":")[0] for d in scan(tree_copy)[0]] == [OWNER_FILE, "scripts/rival.py"]


def test_a_retirement_is_appended_verbatim_and_only_when_given():
    """A defect pin's retirement instruction follows the owner's text unchanged; without one the message is as before."""
    base = outside_band_message("cell", 21, 3.0e-3, 2.0e-3, 1.25)
    assert outside_band_message("cell", 21, 3.0e-3, 2.0e-3, 1.25, retire=None) == base
    retire = "If #9999's fix has landed, delete this test and replace its `-` part with the cell's target."
    assert outside_band_message("cell", 21, 3.0e-3, 2.0e-3, 1.25, retire=retire) == f"{base}. {retire}"


def _strings(node: ast.AST) -> str:
    return " ".join(n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def _text(line: str) -> str:
    return _strings(ast.parse(line).body[0].msg)[:100]
