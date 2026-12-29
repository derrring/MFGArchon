"""Each mutation of `scripts/test_discrimination.py` still finds the text it replaces, once, in the library."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_each_mutation_finds_its_text_once():
    sys.path.insert(0, str(REPO / "scripts"))
    from test_discrimination import MUTATIONS

    found = {m.name: (REPO / m.path).read_text().count(m.old) for m in MUTATIONS}
    assert found
    assert {name: count for name, count in found.items() if count != 1} == {}
