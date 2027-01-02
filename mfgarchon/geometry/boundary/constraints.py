"""
The constraints on the values of a field that a variational inequality takes: one bound (`ObstacleConstraint`) or two
(`BilateralConstraint`).

A variational inequality finds u in a convex set K with <F(u), v - u> >= 0 for every v in K. Here K bounds u at each node, so
the projection onto it is taken node by node.

"Obstacle" names three unrelated things in this package, and the names keep them apart:

- a ``*Constraint``, here, bounds the VALUES of a field, as in u >= psi. Nothing is removed from the domain. "Obstacle problem"
  is the usual name of this variational inequality;
- ``obstacle*`` and `DifferenceDomain` remove a REGION from the domain. Nothing there bounds a value;
- ``state_penalty`` is a cost for being somewhere: a potential.

References:
    - Glowinski et al. (1984): Numerical Methods for Nonlinear Variational Problems
    - Kinderlehrer & Stampacchia (2000): An Introduction to Variational Inequalities
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "ObstacleConstraint",
    "BilateralConstraint",
]


class ObstacleConstraint:
    """
    One bound on a field: u >= psi (``"lower"``) or u <= psi (``"upper"``). See the module's text for what "obstacle" means.

    Since a solve minimises the cost, optimal stopping at the cost Psi is the upper obstacle, u <= Psi.

    **Projecting a density onto a capacity removes the mass above it.** Nothing puts that mass elsewhere, so ``project``
    alone does not solve a problem with a capacity.

    Args:
        obstacle: psi, with the field's shape. It may be infinite where there is no bound
        constraint_type: ``"lower"`` or ``"upper"``
        region: Where the bound holds, True or False at each node. None for everywhere

    Example:
        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import ObstacleConstraint
        >>> capacity = ObstacleConstraint(np.full(3, 0.5), constraint_type="upper")
        >>> capacity.project(np.array([0.2, 0.5, 0.9]))
        array([0.2, 0.5, 0.5])
        >>> capacity.get_active_set(np.array([0.2, 0.5, 0.9]))
        array([False,  True,  True])
    """

    def __init__(
        self,
        obstacle: NDArray,
        constraint_type: Literal["lower", "upper"] = "lower",
        region: NDArray | None = None,
    ):
        if constraint_type not in ("lower", "upper"):
            raise ValueError(f"constraint_type must be 'lower' or 'upper', got '{constraint_type}'")
        if region is not None and region.shape != obstacle.shape:
            raise ValueError(f"region shape {region.shape} doesn't match obstacle shape {obstacle.shape}")
        self.obstacle = obstacle
        self.constraint_type = constraint_type
        self.region = region

    def _upwards(self, u: NDArray) -> tuple[NDArray, NDArray]:
        """``u`` and the bound, turned so that the feasible side is the larger one. The one place that says which side it is."""
        if u.shape != self.obstacle.shape:
            raise ValueError(f"Field shape {u.shape} doesn't match obstacle shape {self.obstacle.shape}")
        # An int8 and not a plain -1, which unsigned entries refuse
        sign = np.int8(1 if self.constraint_type == "lower" else -1)
        return sign * u, sign * self.obstacle

    def project(self, u: NDArray) -> NDArray:
        """The nearest field that satisfies the constraint: ``u``, and the bound where ``u`` is past it."""
        value, bound = self._upwards(u)
        # NaN in either stays NaN
        projected = np.where(value >= bound, u, np.where(np.isnan(value), u, self.obstacle))
        return projected if self.region is None else np.where(self.region, projected, u)

    def is_feasible(self, u: NDArray, tol: float = 1e-10) -> bool:
        """Whether ``u`` satisfies the constraint to within ``tol`` at every node."""
        value, bound = self._upwards(u)
        feasible = value >= bound - tol
        return bool(np.all(feasible if self.region is None else feasible | ~self.region))

    def get_active_set(self, u: NDArray, tol: float = 1e-10) -> NDArray:
        """Where the constraint binds: True where ``u`` is at the bound to within ``tol``, or past it.

        A node past the bound belongs to the set, because an active-set method reads iterates that are not feasible yet.
        """
        value, bound = self._upwards(u)
        active = value <= bound + tol
        return active if self.region is None else active & self.region

    def __repr__(self) -> str:
        return f"ObstacleConstraint(type={self.constraint_type!r}, {_shape_and_region(self.obstacle, self.region)})"


class BilateralConstraint:
    """
    Two bounds on a field: psi_lower <= u <= psi_upper. It is the two `ObstacleConstraint`s together.

    Args:
        lower_bound: psi_lower, with the field's shape
        upper_bound: psi_upper, nowhere below ``lower_bound``
        region: Where the bounds hold, True or False at each node. None for everywhere

    Example:
        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import BilateralConstraint
        >>> BilateralConstraint(-np.ones(3), np.ones(3)).project(np.array([0.5, -1.5, 2.0]))
        array([ 0.5, -1. ,  1. ])
    """

    def __init__(
        self,
        lower_bound: NDArray,
        upper_bound: NDArray,
        region: NDArray | None = None,
    ):
        if lower_bound.shape != upper_bound.shape:
            raise ValueError(
                f"lower_bound shape {lower_bound.shape} doesn't match upper_bound shape {upper_bound.shape}"
            )
        if np.any(lower_bound > upper_bound):
            raise ValueError("lower_bound must be ≤ upper_bound everywhere")
        if region is not None and region.shape != lower_bound.shape:
            raise ValueError(f"region shape {region.shape} doesn't match bounds shape {lower_bound.shape}")
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.region = region

    def _bounds(self) -> tuple[ObstacleConstraint, ObstacleConstraint]:
        return (
            ObstacleConstraint(self.lower_bound, "lower", self.region),
            ObstacleConstraint(self.upper_bound, "upper", self.region),
        )

    def project(self, u: NDArray) -> NDArray:
        """The nearest field between the two bounds."""
        lower, upper = self._bounds()
        return upper.project(lower.project(u))

    def is_feasible(self, u: NDArray, tol: float = 1e-10) -> bool:
        """Whether ``u`` is between the two bounds to within ``tol`` at every node."""
        return all(bound.is_feasible(u, tol) for bound in self._bounds())

    def get_active_set(self, u: NDArray, tol: float = 1e-10) -> NDArray:
        """Where one of the two binds, as in `ObstacleConstraint.get_active_set`."""
        lower, upper = self._bounds()
        return lower.get_active_set(u, tol) | upper.get_active_set(u, tol)

    def __repr__(self) -> str:
        return f"BilateralConstraint({_shape_and_region(self.lower_bound, self.region)})"


def _shape_and_region(bound: NDArray, region: NDArray | None) -> str:
    where = "everywhere" if region is None else f"at {np.count_nonzero(region)} nodes"
    return f"shape={bound.shape}, {where}"
