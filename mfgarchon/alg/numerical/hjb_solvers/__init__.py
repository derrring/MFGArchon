"""
Solvers of the Hamilton-Jacobi-Bellman equation, backward in time.

- BaseHJBSolver: what every one of them has in common
- HJBFDMSolver: finite differences on a grid, in any dimension, implicit in time; `constraint=` takes an obstacle
- HJBGFDMSolver: generalised finite differences on a cloud of points
- HJBStep, InnerNewton, InnerPolicyIteration, InnerFixedPoint: a time step of these two, and what solves it (`inner_solver=`)
- HJBSemiLagrangianSolver: semi-Lagrangian steps on a uniform grid
- SemiLagrangianStep, NodeGradientFoot, ImplicitDiffusion: that step and its parts, for both halves of the pair (`step=`)
"""

from mfgarchon.utils.exceptions import ConvergenceError

from .base_hjb import BaseHJBSolver
from .hjb_fdm import HJBFDMSolver
from .hjb_gfdm import HJBGFDMSolver
from .hjb_semi_lagrangian import HJBSemiLagrangianSolver
from .hjb_sl_adi import ImplicitDiffusion
from .hjb_sl_characteristics import NodeGradientFoot, SemiLagrangianStep
from .inner_solvers import HJBStep, InnerFixedPoint, InnerNewton, InnerPolicyIteration

__all__ = [
    "BaseHJBSolver",
    "ConvergenceError",
    "HJBFDMSolver",
    "HJBGFDMSolver",
    "HJBSemiLagrangianSolver",
    "HJBStep",
    "ImplicitDiffusion",
    "InnerFixedPoint",
    "InnerNewton",
    "InnerPolicyIteration",
    "NodeGradientFoot",
    "SemiLagrangianStep",
]
