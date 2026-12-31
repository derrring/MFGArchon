"""The `mfg_caplog` fixture captures from a logger that does not propagate, whenever the logger was made (#2083)."""

from __future__ import annotations

import logging

import pytest

from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.mfg_logging.logger import MFGLogger

PROBE = "mfgarchon.tests.mfg_caplog_probe"


@pytest.fixture
def probe_forgotten():
    """The test makes the logger itself: pytest attaches its handlers to each logger that exists when the body begins."""
    assert PROBE not in logging.Logger.manager.loggerDict
    yield
    MFGLogger._loggers.pop(PROBE, None)
    logging.Logger.manager.loggerDict.pop(PROBE, None)


def _the_body_raises(capture, logger):
    with capture.at_level(logging.WARNING, logger=logger.name):
        logger.info("below")
        logger.warning("at %d", 1)
        raise RuntimeError("the body")


def test_it_captures_from_the_level_on_and_leaves_the_logger_as_it_was(mfg_caplog, probe_forgotten):
    probe = get_logger(PROBE)
    before = probe.level, list(probe.handlers), probe.propagate
    with pytest.raises(RuntimeError, match="the body"):
        _the_body_raises(mfg_caplog, probe)
    probe.error("after the block")
    assert mfg_caplog.messages == ["at 1"]
    assert (probe.level, probe.handlers, probe.propagate) == before
