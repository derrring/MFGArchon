"""
The components HJBGFDMSolver is composed of.

- GridCollocationMapper: Bidirectional grid ↔ collocation interpolation
- TaylorLeastSquares, JointSOCP, PositiveQPFan: the library's stencils, which ``HJBGFDMSolver(stencil=)`` takes
- Cloud, StencilRows, AdvectionFans: what a caller's own stencil is built on, and what it returns
"""

from .boundary_handler import BoundaryHandler
from .grid_collocation_mapper import GridCollocationMapper
from .joint_socp import JointSOCP
from .neighborhood_builder import NeighborhoodBuilder
from .positive_qp_fan import PositiveQPFan
from .stencil_rows import AdvectionFans, Cloud, StencilRows
from .taylor_least_squares import TaylorLeastSquares

__all__ = [
    "BoundaryHandler",
    "Cloud",
    "AdvectionFans",
    "GridCollocationMapper",
    "JointSOCP",
    "NeighborhoodBuilder",
    "PositiveQPFan",
    "StencilRows",
    "TaylorLeastSquares",
]
