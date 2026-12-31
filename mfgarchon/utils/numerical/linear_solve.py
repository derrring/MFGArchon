"""A caller's linear solve, ``linear_solve(A, b, x0) -> x``: an x near x0 with A x = b.

A is a scipy.sparse CSR matrix, and b, x0 and x have shape (N,). The steps of HJB-FDM and of FP-FDM take one. What comes
back is checked here, and whether it is exact enough is each step's to judge.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.types.callable_protocols import CallableRefusedError

if TYPE_CHECKING:
    from numpy.typing import NDArray

LinearSolve = Callable[[Any, "NDArray", "NDArray"], "NDArray"]


def refuse_what_is_no_callable(value: Any, said: str, form: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"{said} is {value!r}; it takes a callable {form}.")


def name_of(function: Any) -> str:
    """What a message calls a caller's function."""
    return getattr(function, "__name__", type(function).__name__)


def real_array(value: Any, shape: tuple[int, ...], said: str) -> NDArray:
    """``value`` as doubles where it is a real array of ``shape``. Anything else is refused, ``said`` naming what gave
    it."""
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype.kind not in "iuf":
        what = type(value).__name__
        if isinstance(value, np.ndarray):
            what = f"an array of shape {value.shape}, dtype {value.dtype}"
        raise CallableRefusedError(f"{said} {what}, and a real NumPy array of shape {shape} is read there.")
    return value.astype(float, copy=False)


def checked_linear_solve(linear_solve: LinearSolve, owner: str) -> LinearSolve:
    """``linear_solve`` with its return checked."""
    said = f"{owner}: linear_solve {name_of(linear_solve)!r} returned"
    return lambda A, b, x0: real_array(linear_solve(A, b, x0), b.shape, said)
