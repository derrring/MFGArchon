"""
Protocols of a drift and a diffusion given as callables. ``isinstance`` against one is true of any callable: neither
its parameters nor its return is checked.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class DriftCallable(Protocol):
    """
    A drift α(t, x, m), the velocity in dX = α dt + σ dW and in the Fokker-Planck equation
    ∂m/∂t + ∇·(α m) = ∂ᵢ∂ⱼ(Dᵢⱼ m).

    `mfgarchon.types.callable_protocols.DriftFieldCallable` states its arguments and the layout each FP solver reads.
    ``FPParticleSolver`` checks a drift against this protocol, and hands it the particles' positions.

    Examples:
        >>> def linear_drift(t, x, m):  # in 1-D
        ...     return -0.5 * x[0]
        >>> isinstance(linear_drift, DriftCallable)
        True
    """

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        m: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """α(t, x, m)."""
        ...


@runtime_checkable
class DiffusionCallable(Protocol):
    """
    A diffusion coefficient D(t, x, m) of ∂m/∂t + ∇·(α m) = ∂ᵢ∂ⱼ(Dᵢⱼ m): D = ½ σ², or ½ Σ Σᵀ for a volatility matrix.

    ``MFGProblem(diffusion=)`` alone reads a callable as D, and converts it. Every other door that takes a callable,
    ``volatility=`` and the solvers' among them, reads the volatility σ: see
    `mfgarchon.types.callable_protocols.DiffusionFieldCallable`.

    Returns:
        - Scalar: isotropic, one value for every point
        - (*spatial_shape,): isotropic, one value per point
        - (*spatial_shape, d): diagonal, one entry per axis
        - (*spatial_shape, d, d): the full tensor
    """

    def __call__(
        self,
        t: float,
        x: NDArray[np.floating],
        m: NDArray[np.floating],
    ) -> NDArray[np.floating] | float:
        """D(t, x, m)."""
        ...


DriftField = float | NDArray[np.floating] | DriftCallable | None  # None means no drift
DiffusionField = float | NDArray[np.floating] | DiffusionCallable | None  # None means no diffusion
