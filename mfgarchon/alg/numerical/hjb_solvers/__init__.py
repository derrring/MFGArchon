"""
Solvers of the Hamilton-Jacobi-Bellman equation, backward in time.

- BaseHJBSolver: what every one of them has in common
- HJBFDMSolver: finite differences on a grid, in any dimension, implicit in time; `constraint=` takes an obstacle
- HJBGFDMSolver: generalised finite differences on a cloud of points
- HJBStep, InnerNewton, InnerPolicyIteration, InnerFixedPoint: a time step of these two, and what solves it (`inner_solver=`)
- HJBSemiLagrangianSolver: semi-Lagrangian steps on a uniform grid
"""

from mfgarchon.utils.exceptions import ConvergenceError

from .base_hjb import BaseHJBSolver
from .hjb_fdm import HJBFDMSolver
from .hjb_gfdm import HJBGFDMSolver
from .hjb_semi_lagrangian import HJBSemiLagrangianSolver
from .inner_solvers import HJBStep, InnerFixedPoint, InnerNewton, InnerPolicyIteration

__all__ = [
    "BaseHJBSolver",
    "ConvergenceError",
    "HJBFDMSolver",
    "HJBGFDMSolver",
    "HJBSemiLagrangianSolver",
    "HJBStep",
    "InnerFixedPoint",
    "InnerNewton",
    "InnerPolicyIteration",
]
