"""
The types the library's signatures name: arrays, callables, the solver protocols, the schemes, and what a solve
reports.

    from mfgarchon.types import NumericalScheme

``arrays`` and ``solver_types`` hold further aliases, imported from there.
"""

from .arrays import SolutionArray, SpatialGrid, TimeGrid
from .callable_protocols import (
    CoefficientFieldType,
    DiffusionFieldCallable,
    DriftFieldCallable,
    FinalValueCallable,
    HamiltonianCallable,
    HamiltonianDerivativeCallable,
    InitialDensityCallable,
    PotentialCallable,
)
from .pde_coefficients import DiffusionCallable, DiffusionField, DriftCallable, DriftField
from .protocols import (
    FPSolverProtocol,
    HJBSolverProtocol,
    MFGProblem,
    MFGResult,
    MFGSolver,
    SolverConfig,
)
from .schemes import NumericalScheme
from .solver_types import HamiltonianJacobians, SolverReturnTuple
from .state import ConvergenceInfo

__all__ = [
    "ConvergenceInfo",
    "FPSolverProtocol",
    "HamiltonianJacobians",
    "HJBSolverProtocol",
    "MFGProblem",
    "MFGResult",
    "MFGSolver",
    "NumericalScheme",
    "SolutionArray",
    "SolverConfig",
    "SolverReturnTuple",
    "SpatialGrid",
    "TimeGrid",
    "DiffusionCallable",
    "DiffusionField",
    "DriftCallable",
    "DriftField",
    "CoefficientFieldType",
    "DiffusionFieldCallable",
    "DriftFieldCallable",
    "FinalValueCallable",
    "HamiltonianCallable",
    "HamiltonianDerivativeCallable",
    "InitialDensityCallable",
    "PotentialCallable",
]
