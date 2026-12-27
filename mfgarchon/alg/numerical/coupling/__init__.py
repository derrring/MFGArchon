"""
Solvers of the coupled HJB-FP system, each built from an HJB and an FP solver.

- FixedPointIterator: Picard sweeps with damping, the default
- FictitiousPlayIterator: Picard sweeps whose density is averaged at a decaying rate
- BlockIterator: Jacobi or Gauss-Seidel sweeps, with the option of the strict adjoint for the FP step
- NewtonMFGSolver: Newton's method on the coupled residual
"""

from .base_mfg import BaseCouplingIterator
from .block_iterators import (
    BlockGaussSeidelIterator,
    BlockIterator,
    BlockJacobiIterator,
    BlockMethod,
)
from .fictitious_play import FictitiousPlayIterator
from .fixed_point_iterator import FixedPointIterator
from .fixed_point_utils import (
    check_convergence_criteria,
    preserve_initial_condition,
    preserve_terminal_condition,
)
from .mfg_residual import MFGResidual
from .newton_mfg_solver import NewtonMFGSolver

# The base class under another name
BaseMFGSolver = BaseCouplingIterator

__all__ = [
    "BaseCouplingIterator",
    "BaseMFGSolver",
    "FixedPointIterator",
    "FictitiousPlayIterator",
    "BlockIterator",
    "BlockJacobiIterator",
    "BlockGaussSeidelIterator",
    "BlockMethod",
    "MFGResidual",
    "NewtonMFGSolver",
    "check_convergence_criteria",
    "preserve_initial_condition",
    "preserve_terminal_condition",
]

# The iterators by family, by name
FIXED_POINT_SOLVERS = [
    "FixedPointIterator",
    "FictitiousPlayIterator",
]

BLOCK_SOLVERS = [
    "BlockIterator",
    "BlockJacobiIterator",
    "BlockGaussSeidelIterator",
]

NEWTON_SOLVERS = [
    "NewtonMFGSolver",
]


JAX_SOLVERS: list[str] = []

ALL_MFG_SOLVERS = FIXED_POINT_SOLVERS + BLOCK_SOLVERS + NEWTON_SOLVERS + JAX_SOLVERS
