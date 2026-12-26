"""How a coupling route damps its iterate: one policy per field, set by the user on every route (#2997, stage 1).

The policy is data and lives here, in the configuration layer, so that ``PicardConfig.damping`` can hold it; the
coupling package applies it to a solve (`mfgarchon.alg.numerical.coupling.damping_run.DampingRun`).

A sweep maps the iterate ``(U_old, M_old)`` to the map's output ``(U_new, M_new)``; the next iterate of each field is
``theta_k * new + (1 - theta_k) * old``. A `DampingPolicy` decides ``theta_k`` in one of two ways.

**By schedule**, one `FieldDamping` for U and one for M, fixed before the solve. ``theta_k`` for a field with base
``theta``, floor ``floor`` and sweep ``k`` (0-based):

- ``schedule``: ``"constant"`` gives ``theta``; ``"harmonic"`` ``theta / (k + 1)``; ``"sqrt"``
  ``theta / sqrt(k + 1)``; ``"polynomial"`` ``theta / (k + 1)**0.6``; ``"exponential"`` ``theta**(k + 1)``; a callable
  ``f`` gives ``theta * f(k)``. Each decaying one is clamped below at ``floor``; ``"constant"`` is not. ``"none"``
  takes the map's output whole (``theta_k = 1``): the field is not damped.
- ``first_sweep``: ``"damped"`` applies the above at ``k = 0``; ``"whole"`` takes the map's output whole at ``k = 0``.

**By Aitken relaxation** (`DampingPolicy.aitken`), one ``theta_k`` for U and M together, read off the last two sweeps.
With ``f_k`` sweep ``k``'s correction, the map's output minus its input, each field in units of its output's size:

    theta_k = -theta_{k-1} <f_{k-1}, f_k - f_{k-1}> / ||f_k - f_{k-1}||^2,    theta_0 = ``aitken_start``.

This is recursion (53) of arXiv 1312.5561, the relaxation of partitioned fluid-structure solvers.

- Where the iteration swings with one factor ``-lambda``, it finds the damping that stops the swing, ``1/(1 + lambda)``,
  at the second sweep.
- ``theta_k`` stays in [`AITKEN_FLOOR`, 1], so each iterate is an average of the map's outputs and the start: as
  non-negative as they are, with their mass.
- Where the formula gives 0 or less, the correction grew without changing sign, which no damping cures, and
  ``theta_k`` is 1.
- There is no proof that it converges for a nonlinear map. A solve that does not converge says ``converged=False``.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

SCHEDULES = ("none", "constant", "harmonic", "sqrt", "polynomial", "exponential")

#: The least ``theta_k`` of Aitken relaxation.
AITKEN_FLOOR: float = 1e-3


def scheduled_theta(schedule: str | Callable[[int], float], theta: float, k: int, floor: float) -> float:
    """``theta_k`` for a base ``theta`` at sweep ``k`` under ``schedule``, before the first-sweep rule."""
    if not isinstance(schedule, str):  # a callable k -> factor, the one other form FieldDamping admits
        return max(theta * float(schedule(k)), floor)
    if schedule == "none":
        return 1.0
    if schedule == "constant":
        return theta
    # theta times the schedule's factor, each written as the factor itself is, so the arithmetic is the rounding the
    # routes had: FixedPoint's base * schedule(k) and FictitiousPlay's alpha0 * schedule(k).
    if schedule == "harmonic":
        value = theta * (1.0 / (k + 1))
    elif schedule == "sqrt":
        value = theta * (1.0 / np.sqrt(k + 1))
    elif schedule == "polynomial":
        value = theta * (1.0 / (k + 1) ** 0.6)
    elif schedule == "exponential":
        value = theta ** (k + 1)
    else:
        raise ValueError(f"unknown damping schedule {schedule!r}: one of {SCHEDULES}, or a callable k -> factor")
    return max(float(value), floor)


@dataclass(frozen=True)
class FieldDamping:
    """One field's damping by schedule: its base ``theta`` in (0, 1], ``schedule``, ``floor`` and first sweep (the
    module docstring states the rule)."""

    theta: float = 0.5
    schedule: str | Callable[[int], float] = "constant"
    floor: float = 0.05
    first_sweep: Literal["damped", "whole"] = "damped"

    def __post_init__(self) -> None:
        if not 0.0 < self.theta <= 1.0:
            raise ValueError(f"FieldDamping: theta must be in (0, 1], got {self.theta!r}")
        if not (callable(self.schedule) or self.schedule in SCHEDULES):
            raise ValueError(f"FieldDamping: schedule must be one of {SCHEDULES} or a callable, got {self.schedule!r}")
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError(f"FieldDamping: floor must be in [0, 1], got {self.floor!r}")
        if self.first_sweep not in ("damped", "whole"):
            raise ValueError(f"FieldDamping: first_sweep must be 'damped' or 'whole', got {self.first_sweep!r}")


@dataclass(frozen=True)
class DampingPolicy:
    """U's and M's damping: by schedule, a `FieldDamping` each, or by Aitken relaxation from ``aitken_start``, one factor
    for both (the module docstring states both rules). Aitken relaxation reads neither `FieldDamping`, so a policy that
    sets one beside ``aitken_start`` is refused."""

    U: FieldDamping = field(default_factory=FieldDamping)
    M: FieldDamping = field(default_factory=FieldDamping)
    aitken_start: float | None = None

    def __post_init__(self) -> None:
        if self.aitken_start is None:
            return
        if isinstance(self.aitken_start, (bool, np.bool_)) or not isinstance(self.aitken_start, numbers.Real):
            raise ValueError(f"DampingPolicy: aitken_start must be a number in (0, 1], got {self.aitken_start!r}")
        if not 0.0 < self.aitken_start <= 1.0:
            raise ValueError(f"DampingPolicy: aitken_start must be in (0, 1], got {self.aitken_start!r}")
        if not (self.U == self.M == FieldDamping()):
            raise ValueError(
                "DampingPolicy: aitken_start gives U and M one factor per sweep and reads no FieldDamping, so it takes "
                f"no U or M beside it; got U={self.U!r}, M={self.M!r}"
            )

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> DampingPolicy:
        """The policy a mapping states, as a TOML table or ``model_dump`` gives it: ``U`` and ``M`` each a
        `FieldDamping`'s keywords, and ``aitken_start`` a number or None. A key outside these is refused by name."""
        unknown = sorted(set(mapping) - {"U", "M", "aitken_start"})
        if unknown:
            raise ValueError(f"DampingPolicy: a policy states U, M and aitken_start, not {unknown}")
        try:
            return cls(
                U=FieldDamping(**mapping.get("U", {})),
                M=FieldDamping(**mapping.get("M", {})),
                aitken_start=mapping.get("aitken_start"),
            )
        except TypeError as exc:
            raise ValueError(f"DampingPolicy: {exc}") from exc

    @classmethod
    def constant(cls, theta: float = 0.5, theta_M: float | None = None) -> DampingPolicy:
        """``theta`` on U, and ``theta_M`` (``theta`` when None) on M, every sweep. At 0.5 it is the default of the block,
        graph, regime-switching and multi-population iterators, and of Newton's warm-up."""
        return cls(U=FieldDamping(theta=theta), M=FieldDamping(theta=theta if theta_M is None else theta_M))

    @classmethod
    def aitken(cls, start: float = 0.5) -> DampingPolicy:
        """Aitken relaxation, ``start`` at the first sweep: the default of `FixedPointIterator`, which `MFGProblem.solve`
        runs."""
        return cls(aitken_start=start)

    @classmethod
    def fictitious_play(
        cls,
        alpha0: float = 1.0,
        schedule: str | Callable[[int], float] = "harmonic",
        *,
        floor: float = 0.0,
        damp_value_function: bool = False,
    ) -> DampingPolicy:
        """Fictitious play: M averaged with ``alpha_k = alpha0 * schedule(k)``, no lower than ``floor``, and U the
        best response taken whole, or averaged the same way when ``damp_value_function``."""
        belief = FieldDamping(theta=alpha0, schedule=schedule, floor=floor)
        return cls(U=belief if damp_value_function else FieldDamping(schedule="none"), M=belief)


def damping_argument(damping: Any, route: str, name: str = "damping=") -> DampingPolicy | None:
    """A damping as given: a `DampingPolicy`, or None for the route's own default; anything else refused, naming
    ``route`` and ``name``, where it was given (#2997). The validation owner of the damping, read by every route's
    constructor and by the owner of a solve's settings (#2922)."""
    if damping is not None and not isinstance(damping, DampingPolicy):
        raise TypeError(
            f"{route}: {name} takes a DampingPolicy (mfgarchon.config), such as DampingPolicy.constant(0.5), "
            f"got {type(damping).__name__} {damping!r} (#2997)"
        )
    return damping
