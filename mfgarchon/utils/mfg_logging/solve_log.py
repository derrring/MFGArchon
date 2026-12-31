"""The records that a coupled solve leaves in the log file: one at its start, one per sweep, one at its end.

`SolveLog` is the log of one solve, open around the route's ``solve``. What runs inside asks `current_solve_log` for it
and writes the start and the sweeps. A route that writes no start leaves no record.

A record goes to the log file only (`FILE_ONLY`): the progress display shows the sweeps on the console. Its fields are
also on the `logging.LogRecord`, as the mapping ``solve_record``.
"""

from __future__ import annotations

import re
import time
import uuid
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from .logger import FILE_ONLY, get_logger

if TYPE_CHECKING:
    from types import TracebackType

_logger = get_logger("mfgarchon.solve")


class SolveLog:
    """One solve's records, for the solve that runs inside it as a context manager. ``id`` tells them from those of
    another solve in the same file, and each holds the seconds since the solve began (``elapsed``). A solve that raises
    ends its log, with the exception as the reason; the log of one that returns is ended by the caller, who has the
    result."""

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.sweeps = 0
        self._opened = time.perf_counter()
        self._started = False

    def __enter__(self) -> SolveLog:
        self._outer = _CURRENT.get()  # by value: a solver keeps its log, and a ContextVar's token cannot be copied
        _CURRENT.set(self)
        return self

    def __exit__(
        self, kind: type[BaseException] | None, stop: BaseException | None, _where: TracebackType | None
    ) -> None:
        _CURRENT.set(self._outer)
        if stop is not None:
            self.end(converged=False, reason=f"{type(stop).__name__}: {stop}")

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
    if isinstance(value, float):
        return f"{value:.6g}"
    return re.sub(r" at 0x[0-9a-fA-F]+", "", " ".join(str(value).split()))  # a callable's address


_CURRENT: ContextVar[SolveLog | None] = ContextVar("mfgarchon_solve_log", default=None)


def current_solve_log() -> SolveLog | None:
    """The log of the solve that is running here, or None outside one."""
    return _CURRENT.get()
