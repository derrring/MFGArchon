"""
Solvers of the Hamilton-Jacobi-Bellman equation, backward in time.

- BaseHJBSolver: what every one of them has in common
- HJBFDMSolver: finite differences on a grid, in any dimension, implicit in time; `constraint=` takes an obstacle
- HJBStep, InnerNewton, InnerPolicyIteration, InnerFixedPoint: a time step of HJBFDMSolver, and what solves it (`inner_solver=`)
- HJBGFDMSolver: generalised finite differences on a cloud of points
- HJBHowardSolver: policy iteration on the stencils of an HJBGFDMSolver
- HJBSemiLagrangianSolver: semi-Lagrangian steps on a uniform grid
"""

from .base_hjb import BaseHJBSolver
from .hjb_fdm import ConvergenceError, HJBFDMSolver
from .hjb_gfdm import HJBGFDMSolver
from .hjb_howard import HJBHowardSolver
from .hjb_semi_lagrangian import HJBSemiLagrangianSolver
from .inner_solvers import HJBStep, InnerFixedPoint, InnerNewton, InnerPolicyIteration

__all__ = [
    "BaseHJBSolver",
    "ConvergenceError",
    "HJBFDMSolver",
    "HJBGFDMSolver",
    "HJBHowardSolver",
    "HJBSemiLagrangianSolver",
    "HJBStep",
    "InnerFixedPoint",
    "InnerNewton",
    "InnerPolicyIteration",
]
