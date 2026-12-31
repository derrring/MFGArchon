"""A session that ran no test leaves the warning census as it is (#2287)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _writer():
    """The hook under test, imported from the root conftest that defines it."""
    from tests.conftest import pytest_terminal_summary

    return pytest_terminal_summary


def _reporter(**stats):
    """A terminal reporter carrying only what the writer reads: `.stats`."""
    return SimpleNamespace(stats=stats)


@pytest.fixture
def census(tmp_path, monkeypatch):
    path = tmp_path / "census.json"
    monkeypatch.setenv("MFGARCHON_WARNING_CENSUS", str(path))
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    return path


def test_a_session_that_ran_tests_writes_the_census(census):
    _writer()(_reporter(passed=[1, 2, 3]), 0, None)

    assert census.exists(), "a session with outcomes must write a census"
    assert json.loads(census.read_text())["tests_run"] == 3


def test_a_collect_only_session_does_not_overwrite_a_real_census(census):
    """`pytest --collect-only`, with the path of the census still set by the gate."""
    _writer()(_reporter(passed=[1, 2, 3, 4]), 0, None)
    before = census.read_text()

    _writer()(_reporter(warnings=[]), 0, None)  # collect-only: no outcomes at all

    assert census.read_text() == before, "a zero-outcome session overwrote a real census"
