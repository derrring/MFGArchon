"""One solve's application of a `DampingPolicy` (#2997): its theta history, and what Aitken relaxation keeps of the last
sweep. The policy itself, and the arithmetic of its schedules, is `mfgarchon.config.damping`."""

from __future__ import annotations

from typing import Any

import numpy as np

from mfgarchon.config.damping import AITKEN_FLOOR, DampingPolicy, scheduled_theta


class DampingRun:
    """One solve's application of a `DampingPolicy`: its theta history, and Aitken's last factor and corrections."""

    def __init__(self, policy: DampingPolicy) -> None:
        self.policy = policy
        self.thetas: dict[str, list[float]] = {"U": [], "M": []}
        self._last: tuple[float, list[Any]] | None = None

    def theta(self, name: str, k: int) -> float:
        """``theta_k`` of field ``name`` ("U" or "M") at sweep ``k``, by its schedule."""
        spec = self.policy.U if name == "U" else self.policy.M
        if k == 0 and spec.first_sweep == "whole":
            return 1.0
        return scheduled_theta(spec.schedule, spec.theta, k, spec.floor)

    def update(self, k: int, U_old: Any, U_new: Any, M_old: Any, M_new: Any) -> tuple[Any, Any]:
        """The next iterate after sweep ``k``: each field blended by its ``theta_k``. A field whose ``theta_k`` is 1 takes
        a copy of the map's output: the next iterate is never an input array, which the write-back edits in place while
        the caller still measures the map's output (#2997 review 1)."""
        if self.policy.aitken_start is None:
            theta_U, theta_M = self.theta("U", k), self.theta("M", k)
        else:
            theta_U = theta_M = self._aitken_theta([U_new - U_old, M_new - M_old], [U_new, M_new])
        self.thetas["U"].append(theta_U)
        self.thetas["M"].append(theta_M)
        U = U_new.copy() if theta_U == 1.0 else theta_U * U_new + (1 - theta_U) * U_old
        M = M_new.copy() if theta_M == 1.0 else theta_M * M_new + (1 - theta_M) * M_old
        return U, M

    def _aitken_theta(self, corrections: list[Any], outputs: list[Any]) -> float:
        """This sweep's Aitken factor (`mfgarchon.config.damping` states the rule), from the last one and the two sweeps'
        corrections. A field whose output is 0 has no size to be measured in, and is left out."""
        if self._last is None:
            theta = self.policy.aitken_start
        else:
            last_theta, last_corrections = self._last
            along = size = 0.0
            for correction, last, output in zip(corrections, last_corrections, outputs, strict=True):
                scale = float(np.linalg.norm(output))
                if scale > 0.0:
                    change = (correction - last) / scale
                    along -= last_theta * float(np.vdot(last / scale, change))
                    size += float(np.vdot(change, change))
            theta = max(along / size, AITKEN_FLOOR) if 0.0 < along < size else 1.0
        self._last = (theta, corrections)
        return theta
