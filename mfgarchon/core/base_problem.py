#!/usr/bin/env python3
"""
Base problem infrastructure for dimension-agnostic MFG problems.

This module defines the core protocol that ALL MFG problems must implement,
regardless of dimension (1D, 2D, 3D, nD) or domain type (Cartesian grid,
network, manifold, implicit domain, etc.).

Mathematical Notation:
    - m(t,x): Density function
    - u(t,x): Value function
    - ∂u/∂x: Spatial gradient
    - H(t, x, p, m): Hamiltonian
    - g(x): Terminal cost
    - f(t, x, m): Running cost

Part of: Issue #245 - Incremental Evolution toward Unified nD Architecture
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def checked_time_steps(Nt: object, reader: str) -> int:
    """The number of time steps a problem takes, as an ``int``: an integer of at least 1, or refused by name.

    The one owner of that contract, read where a problem is built and by ``solve(Nt=)``; ``reader`` names the door."""
    if isinstance(Nt, bool) or not isinstance(Nt, numbers.Integral):
        raise TypeError(f"{reader}: Nt is {Nt!r}; the number of time steps is an integer.")
    if Nt < 1:
        raise ValueError(f"{reader}: Nt is {Nt!r}; the number of time steps is at least 1.")
    return int(Nt)


@runtime_checkable
class MFGProblemProtocol(Protocol):
    """
    Minimal protocol that ALL MFG problems must satisfy.

    This protocol is intentionally geometry-agnostic, working with:
    - Cartesian grids (TensorProductGrid, Mesh1D, Mesh2D, Mesh3D)
    - Networks (a network geometry)
    - Unstructured meshes (AMR geometries)
    - Implicit domains (level set, SDF)
    - Custom geometries

    Grid-specific properties (grid_shape, grid_spacing, etc.) are NOT
    required here. See CartesianGridMFGProtocol for grid-specific interface.

    Universal Properties:
        dimension: int
            The geometry's spatial dimension, a network geometry's included (a GridNetwork's is 2)
        T: float
            Final time
        Nt: int
            Number of time steps, at least 1 (`checked_time_steps`)
        tSpace: NDArray
            Time points array [t₀, t₁, ..., t_Nt]
        volatility: float | NDArray | Callable
            SDE volatility Σ, as supplied (the PDE diffusion is A = ½ΣΣᵀ, #2375 ruling 6)

    Examples:
        >>> # Geometry-agnostic solver
        >>> def solve_hjb(problem: MFGProblemProtocol) -> NDArray:
        ...     # Works for grids, networks, meshes, etc.
        ...     T = problem.T
        ...     tSpace = problem.tSpace
        ...     volatility = problem.volatility
        ...     # ... solver code ...
        ...     return u

        >>> # Runtime validation
        >>> from mfgarchon.geometry import TensorProductGrid
        >>> grid = TensorProductGrid(bounds=[(0, 1)], Nx_points=[101])
        >>> problem = MFGProblem(geometry=grid, T=1, Nt=50, volatility=0.1)
        >>> assert isinstance(problem, MFGProblemProtocol)  # Should pass!
    """

    # ====================
    # Spatial (minimal)
    # ====================

    dimension: int  # the geometry's, a network geometry's included

    # ====================
    # Temporal (universal)
    # ====================

    T: float  # Final time
    Nt: int  # Number of time steps
    tSpace: NDArray  # Time points [t₀, t₁, ..., t_Nt]

    # ====================
    # Physical (universal)
    # ====================

    volatility: float | NDArray | Callable  # SDE volatility; the PDE diffusion is derived from it


@runtime_checkable
class CartesianGridMFGProtocol(MFGProblemProtocol, Protocol):
    """
    Extended protocol for Cartesian grid-based MFG problems.

    Adds grid-specific properties required by finite difference, WENO,
    and other structured grid solvers.

    Only applies to problems with GeometryType.CARTESIAN_GRID:
    - TensorProductGrid (all dimensions)

    Does NOT apply to:
    - Networks (a network geometry)
    - Unstructured meshes (AMR geometries)
    - Implicit domains

    Additional Grid Properties:
        dimension: int
            The grid's spatial dimension
        spatial_bounds: list[tuple[float, float]]
            [(x₀_min, x₀_max), (x₁_min, x₁_max), ...]
        xSpace: NDArray | list[NDArray]
            Coordinate arrays

    Grid-Specific Computed Properties:
        grid_shape: tuple[int, ...]
            Shape of grid (N₀, N₁, ...)
        grid_spacing: list[float]
            Spacing [Δx₀, Δx₁, ...] per dimension

    Examples:
        >>> # Grid-specific solver (FDM)
        >>> def solve_hjb_fdm(problem: CartesianGridMFGProtocol) -> NDArray:
        ...     dx = problem.grid_spacing  # Can safely assume regular grid
        ...     shape = problem.grid_shape
        ...     # ... FDM implementation ...
        ...     return u

        >>> # Runtime check
        >>> if isinstance(problem, CartesianGridMFGProtocol):
        ...     return solve_hjb_fdm(problem)  # Use FDM
        ... else:
        ...     return solve_hjb_particle(problem)  # Use particles
    """

    # ====================
    # Spatial (grid-specific)
    # ====================

    dimension: int  # the grid's spatial dimension
    spatial_bounds: list[tuple[float, float]]  # [(x₀_min, x₀_max), ...]
    xSpace: NDArray | list[NDArray]  # Coordinate arrays

    # ====================
    # Grid Properties (computed)
    # ====================

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """
        Shape of spatial grid (N₀, N₁, ...).

        Returns tuple for dimension-agnostic grid operations.

        Example:
            >>> problem.grid_shape  # (50, 50) for 2D grid
        """
        ...

    @property
    def grid_spacing(self) -> list[float]:
        """
        Grid spacing [Δx₀, Δx₁, ...] for each dimension.

        Computed from bounds and discretization:
        Δx_i = (xmax_i - xmin_i) / N_i

        Example:
            >>> problem.grid_spacing  # [0.02, 0.02] for 2D grid
        """
        ...
