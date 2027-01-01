"""When a coupled solve stops.

`FixedPointIterator.solve` and `FictitiousPlayIterator.solve` read the relative change of a sweep
(`check_convergence_criteria`), or a function of the caller's, ``stop=``, which is handed each sweep as a
`CoupledSweep`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from .base_mfg import BaseCouplingIterator


@dataclass(frozen=True, eq=False)
class CoupledSweep:
    """One sweep of a coupled solve, as a ``stop`` reads it. The library builds it.

    A sweep solves the HJB equation at the density ``M``, and then the Fokker-Planck equation under the control that
    follows. A ``stop`` that returns True ends the solve at the pair ``(U, M)`` that the sweep started from. After one
    that returns False, the damping makes the next pair from that one and the sweep's.

    Attributes:
        solver: The coupling solver; it has ``problem``, ``hjb_solver`` and ``fp_solver``
        index: The sweep's index, 0 for the first of a solve
        U, M: The pair that the sweep started from, each of shape (Nt + 1, *grid), read-only
        U_map, M_map: The value function at ``M`` and the density of its optimal control, read-only
        change: The change that the sweep makes, by name: ``l2distu_rel``, ``l2distm_rel`` and the absolute
            ``l2distu_abs``, ``l2distm_abs``
        weight: The weight that the last sweep's ``M_map`` has in ``M``; None at the first sweep
    """

    solver: BaseCouplingIterator
    index: int
    U: NDArray
    M: NDArray
    U_map: NDArray
    M_map: NDArray
    change: Mapping[str, float]
    weight: float | None


def checked_stop(stop: Any, reader: str, **tolerances: Any) -> Callable[[CoupledSweep], bool] | None:
    """``stop``, or a refusal: of what cannot be called with a sweep, and of a tolerance beside it, which bounds the
    change that ``stop`` replaces. ``tolerances`` are the caller's, None where not given."""
    if stop is None:
        return None
    if isinstance(stop, type) or not callable(stop):
        raise TypeError(f"{reader}: stop= takes a function of a CoupledSweep that returns True or False, got {stop!r}")
    given = [name for name, value in tolerances.items() if value is not None]
    if given:
        raise ValueError(
            f"{reader}: {' and '.join(given)} beside stop=: a tolerance bounds the change of a sweep, which stop= "
            "replaces. Give one of them; a stop can read the change as sweep.change"
        )
    return stop


def says_stop(stop: Callable[[CoupledSweep], bool], sweep: CoupledSweep) -> tuple[bool, str]:
    """``(met, reason)``: what ``stop`` returns for ``sweep``, refused unless it is True or False."""
    name = getattr(stop, "__name__", type(stop).__name__)
    met = stop(sweep)
    if not isinstance(met, (bool, np.bool_)):
        raise TypeError(f"stop= {name} returned {met!r} at sweep {sweep.index}; return True to stop and False to go on")
    return bool(met), f"Converged: {name}" if met else ""
