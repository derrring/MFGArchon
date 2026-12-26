"""
Cartesian grid geometries for MFG problems.

This module provides structured tensor product grids for finite difference methods,
supporting 1D, 2D, and arbitrary-dimensional regular grids.
"""

from .tensor_grid import TensorProductGrid

__all__ = [
    "TensorProductGrid",
]
