"""
Names for the arrays the library passes, each a plain ``NDArray``: the shape stated beside a name is a convention that
nothing checks.
"""

from __future__ import annotations

from numpy.typing import NDArray

type SolutionArray = NDArray
"""A value function u(t, x) or a density m(t, x), of shape (Nt+1, *Nx_points): (Nt+1, Nx_points[0]) in 1D and
(Nt+1, Nx_points[0], Nx_points[1]) in 2D.

Axis 0 is time and axis 1 is x: the spatial axes follow ``indexing="ij"``, with the point counts of
``TensorProductGrid.Nx_points`` (docs/user/CONVENTIONS.md § Arrays, grids and time).
"""

type SpatialGrid = NDArray
"""Coordinates on a grid, of the grid's shape: (Nx_points[0],) in 1D, (Nx_points[0], Nx_points[1]) in 2D, axis 0 being x.
``get_spatial_grid()`` returns the points flattened instead, of shape (N, d).
"""

type TimeGrid = NDArray
"""The time nodes, of shape (Nt+1,)."""


type SpatialArray = NDArray
"""SpatialGrid under another name."""

type TemporalArray = NDArray
"""TimeGrid under another name."""


type Array1D = NDArray
"""1D array, shape (N,)"""

type Array2D = NDArray
"""2D array, shape (M, N)"""

type Array3D = NDArray
"""3D array, shape (K, M, N)"""


type StateArray = NDArray
"""A state vector, of any shape."""

type ParticleArray = NDArray
"""Particle positions, of shape (num_particles, d)."""

type WeightArray = NDArray
"""Particle weights, of shape (num_particles,)."""

type DensityArray = NDArray
"""A density at one time, of the grid's shape: (Nx_points[0],) in 1D."""
