"""A marker that `pytest.ini` declares as running in no automatic tier is excluded by `scripts/ci_markers.txt`, the gate's
marker set (#1909)."""

from __future__ import annotations

import configparser
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MARKER_FILE = REPO / "scripts" / "ci_markers.txt"

NON_AUTOMATIC = re.compile(r"runs in no automatic tier", re.IGNORECASE)


def _declared_markers() -> dict[str, str]:
    cfg = configparser.ConfigParser()
    cfg.read(REPO / "pytest.ini")
    out: dict[str, str] = {}
    for line in cfg["pytest"]["markers"].strip().splitlines():
        if ":" in line:
            name, _, desc = line.partition(":")
            out[name.strip()] = desc.strip()
    return out


@pytest.mark.parametrize("marker", sorted(n for n, d in _declared_markers().items() if NON_AUTOMATIC.search(d)))
def test_a_marker_declared_non_automatic_is_excluded_by_the_gate(marker: str):
    markers = MARKER_FILE.read_text().strip()
    assert f"not {marker}" in markers, (
        f"pytest.ini declares `{marker}` as running in no automatic tier, but the gate's marker "
        f"set does not exclude it: {markers!r}"
    )
