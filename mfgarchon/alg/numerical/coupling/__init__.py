"""
Solvers of the coupled HJB-FP system, each built from an HJB and an FP solver.

- FixedPointIterator: Picard sweeps with damping, the default
- FictitiousPlayIterator: Picard sweeps whose density is averaged at a decaying rate
- NewtonMFGSolver: Newton's method on the coupled residual

`CoupledSweep` is what the ``stop=`` of the first two is handed, and `SweepExploitability` tells it what an agent can still
gain.
"""

from .base_mfg import BaseCouplingIterator
from .fictitious_play import FictitiousPlayIterator
from .fixed_point_iterator import FixedPointIterator
from .fixed_point_utils import (
    check_convergence_criteria,
    preserve_initial_condition,
    preserve_terminal_condition,
)
from .mfg_residual import MFGResidual
from .newton_mfg_solver import NewtonMFGSolver
from .stops import CoupledSweep
from .sweep_exploitability import SweepExploitability

# The base class under another name
BaseMFGSolver = BaseCouplingIterator

__all__ = [
    "BaseCouplingIterator",
    "BaseMFGSolver",
    "CoupledSweep",
    "FixedPointIterator",
    "FictitiousPlayIterator",
    "MFGResidual",
    "NewtonMFGSolver",
    "SweepExploitability",
    "check_convergence_criteria",
    "preserve_initial_condition",
    "preserve_terminal_condition",
]

# The iterators by family, by name
FIXED_POINT_SOLVERS = [
    "FixedPointIterator",
    "FictitiousPlayIterator",
]

NEWTON_SOLVERS = [
    "NewtonMFGSolver",
]


JAX_SOLVERS: list[str] = []

ALL_MFG_SOLVERS = FIXED_POINT_SOLVERS + NEWTON_SOLVERS + JAX_SOLVERS
