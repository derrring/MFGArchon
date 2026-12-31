"""The records that a coupled solve leaves in the log file: one at its start, one per sweep, one at its end.

`logged_solve` opens the log of one solve, around the route's ``solve``, and ends it when the solve returns or raises.
What runs inside asks `current_solve_log` for it and writes the start and the sweeps. A route that writes no start
leaves no record.

A record goes to the log file only (`FILE_ONLY`): the progress display shows the sweeps on the console. Its fields are
also on the `logging.LogRecord`, as the mapping ``solve_record``.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from .logger import FILE_ONLY, get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

_logger = get_logger("mfgarchon.solve")


class SolveLog:
    """One solve's records. ``id`` tells them from those of another solve in the same file, and each holds the seconds
    since the solve began (``elapsed``)."""

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.sweeps = 0
        self._opened = time.perf_counter()
        self._started = False

    def start(self, **settings: Any) -> None:
        self._started = True
        self._write("start", settings)

    def sweep(self, **change: Any) -> None:
        self.sweeps += 1
        self._write("sweep", {"sweep": self.sweeps, **change})

    def end(self, *, converged: bool, reason: str) -> None:
        if self._started:
            self._write("end", {"converged": converged, "reason": reason, "sweeps": self.sweeps})

    def _write(self, event: str, fields: dict[str, Any]) -> None:
        fields = {**fields, "elapsed": time.perf_counter() - self._opened}
        record = {"event": event, "solve": self.id, **fields}
        text = ", ".join(f"{key}={_as_text(value)}" for key, value in fields.items())
        _logger.info("solve %s %s: %s", self.id, event, text, extra={"solve_record": record, FILE_ONLY: True})


def _as_text(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, float) else " ".join(str(value).split())


_CURRENT: ContextVar[SolveLog | None] = ContextVar("mfgarchon_solve_log", default=None)


def current_solve_log() -> SolveLog | None:
    """The log of the solve that is running here, or None outside one."""
    return _CURRENT.get()


@contextmanager
def logged_solve() -> Iterator[SolveLog]:
    """The log of the solve that runs inside. A solve that raises ends it, with the exception as its reason; one that
    returns is ended by the caller, who has the result."""
    log = SolveLog()
    token = _CURRENT.set(log)
    try:
        yield log
    except BaseException as stop:
        log.end(converged=False, reason=f"{type(stop).__name__}: {stop}")
        raise
    finally:
        _CURRENT.reset(token)
