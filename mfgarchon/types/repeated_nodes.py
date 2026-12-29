"""The nodes of a periodic grid that are one point, and the comparison of the two values that a user's input has there.

An axis of a ``TensorProductGrid`` that wraps holds its first node again one period on. An array written node by node, or a
function read at the nodes, can have two values there, and a solve uses one of them or both.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

#: The gap between two values at one point that counts as rounding: relative to the largest value on the grid, some eighty
#: roundings of single precision, and absolute, for values that are zero up to the rounding of their terms.
_ROUNDING = 1e-5
_ROUNDING_OF_ZERO = 1e-12


@dataclass(frozen=True, eq=False)
class RepeatedNodes:
    """The pairs of a grid's nodes that are one point. ``first`` and ``last`` index its ``count`` nodes in C order,
    ``x_first`` and ``x_last`` are their coordinates, one row per pair, and ``extent`` is the grid's longest side."""

    count: int
    first: NDArray[np.intp]
    last: NDArray[np.intp]
    x_first: NDArray[np.float64]
    x_last: NDArray[np.float64]
    extent: float

    def by_node(self, values: Any) -> NDArray | None:
        """``values`` with one row per node, or None where it does not hold numbers node by node, in the grid's shape or
        flat: a constant, values at other points, or an object such as a measure. One axis may come before the nodes, as
        in a vector drift that FP-FDM reads."""
        shape = np.shape(values)
        first = self.count in np.cumprod(shape)
        if not first and self.count not in np.cumprod(shape[1:]):
            return None
        array = np.asarray(values)
        if array.dtype.kind not in "biuf":
            return None
        return (array if first else np.moveaxis(array, 0, -1)).reshape(self.count, -1)

    def are_handed_in(self, x: tuple[Any, ...]) -> bool:
        """Whether the coordinate tuple ``x`` holds this grid's nodes."""
        for axis, entry in enumerate(x):
            at = self.by_node(entry)
            if at is None or at.shape[1] != 1:
                return False
            for index, node in ((self.first, self.x_first), (self.last, self.x_last)):
                if not (np.abs(at[index, 0] - node[:, axis]) <= 1e-9 * self.extent).all():
                    return False
        return True

    def apart(self, rows: NDArray, size: float = 1.0) -> NDArray[np.bool_]:
        """Which pairs have two values in ``rows`` (`by_node`), beyond `_ROUNDING` of the largest and `_ROUNDING_OF_ZERO`
        of ``size``, that of the terms that a value is made of."""
        with np.errstate(invalid="ignore"):  # two infinite values
            gaps = np.abs(rows[self.first] - rows[self.last]).max(axis=1)
        return np.asarray(gaps > max(_ROUNDING * float(np.abs(rows).max()), _ROUNDING_OF_ZERO * size))

    def points(self, pair: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The two coordinates of a pair."""
        return tuple(self.x_first[pair].tolist()), tuple(self.x_last[pair].tolist())

    def two_values(self, rows: NDArray, apart: NDArray[np.bool_]) -> str:
        """The pair furthest apart among ``apart``, in words."""
        gaps = np.abs(rows[self.first] - rows[self.last])
        pair, entry = np.unravel_index(int(np.where(apart[:, None], gaps, -1.0).argmax()), gaps.shape)
        x_first, x_last = self.points(int(pair))
        return f"{rows[self.first[pair], entry]:.6g} at x = {x_first} and {rows[self.last[pair], entry]:.6g} at x = {x_last}"


#: What a refusal and a warning advise.
WRITE_IT_PERIODIC = "They are the two ends of a periodic axis. Write it as a function of x modulo the period."

_COMPARED: ContextVar[RepeatedNodes | None] = ContextVar("_COMPARED", default=None)


def repeated_nodes_compared() -> RepeatedNodes | None:
    """The repeated nodes of the grid that the library now reads on: a solve's, or that on which a problem binds its costs;
    None elsewhere, or where the grid repeats none."""
    return _COMPARED.get()


@contextmanager
def comparing_the_ends(nodes: RepeatedNodes | None) -> Iterator[None]:
    """Within it, `repeated_nodes_compared` gives ``nodes``."""
    token = _COMPARED.set(nodes)
    try:
        yield
    finally:
        _COMPARED.reset(token)
