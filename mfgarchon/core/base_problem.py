"""
The attributes a solver may read of any MFG problem, whatever its geometry, as protocols.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def checked_time_steps(Nt: object, reader: str) -> int:
    """The number of time steps a problem takes, as an ``int``: an integer of at least 1, or refused by name.

    It is read where a problem is built and by ``solve(Nt=)``; ``reader`` names the door."""
    if isinstance(Nt, bool) or not isinstance(Nt, numbers.Integral):
        raise TypeError(f"{reader}: Nt is {Nt!r}; the number of time steps is an integer.")
    if Nt < 1:
        raise ValueError(f"{reader}: Nt is {Nt!r}; the number of time steps is at least 1.")
    return int(Nt)


@runtime_checkable
class MFGProblemProtocol(Protocol):
    """
    What every MFG problem holds, whatever its geometry: a grid, a mesh, a network, an implicit domain or a point
    cloud.

        dimension: int
            The geometry's spatial dimension, a network geometry's included (a GridNetwork's is 2)
        T: float
            Final time
        Nt: int
            Number of time steps, at least 1 (`checked_time_steps`)
        tSpace: NDArray
            Time points array [t₀, t₁, ..., t_Nt]
        volatility: float | NDArray | Callable
            SDE volatility Σ, as supplied (the PDE diffusion is A = ½ΣΣᵀ)

    `isinstance` checks that the attributes exist, not their types:

        >>> assert isinstance(problem, MFGProblemProtocol)  # any MFGProblem
    """

    dimension: int

    T: float
    Nt: int
    tSpace: NDArray

    volatility: float | NDArray | Callable


@runtime_checkable
class CartesianGridMFGProtocol(MFGProblemProtocol, Protocol):
    """
    What a problem on a Cartesian grid would hold beside `MFGProblemProtocol`. `MFGProblem` has no ``xSpace``,
    ``grid_shape`` or ``grid_spacing``, on any geometry, so it is not an instance; a grid's shape and spacing are read
    from ``problem.geometry``.

        dimension: int
            The grid's spatial dimension
        spatial_bounds: list[tuple[float, float]]
            [(x₀_min, x₀_max), (x₁_min, x₁_max), ...]
        xSpace: NDArray | list[NDArray]
            Coordinate arrays
    """

    dimension: int
    spatial_bounds: list[tuple[float, float]]
    xSpace: NDArray | list[NDArray]

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """
        Shape of the spatial grid (N₀, N₁, ...).
        """
        ...

    @property
    def grid_spacing(self) -> list[float]:
        """
        Grid spacing [Δx₀, Δx₁, ...] per dimension.
        """
        ...
