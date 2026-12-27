"""
Configuration of a coupled solve, as pydantic models.

``MFGSolverConfig`` states how the solve iterates: ``picard`` (budget, tolerances, damping), ``backend`` and
``logging``. It states no solver's settings: those are the solver's constructor keywords.

>>> from mfgarchon.config import MFGSolverConfig, PicardConfig
>>> config = MFGSolverConfig(picard=PicardConfig(max_iterations=100, tolerance=1e-8))
>>> result = problem.solve(config=config)

A solver's settings go to ``create_paired_solvers``:

>>> hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND, hjb_config={"newton_tolerance": 1e-9})
>>> result = problem.solve(hjb_solver=hjb, fp_solver=fp, config=config)

``mfgarchon.config`` reads and writes no file. A TOML file is read with ``tomllib`` and its table handed to
``MFGSolverConfig.model_validate``; ``model_dump_json(exclude_unset=True)`` writes a record of what was set. The
problem itself (Hamiltonian, initial
density, terminal cost, geometry) is an ``MFGProblem``, in Python.
"""

# =============================================================================
# CORE CONFIG CLASSES (Pydantic-based)
# =============================================================================

from .array_validation import (
    ArrayValidationConfig,
    CollocationConfig,
    ExperimentConfig,
    MFGArrays,
    MFGGridConfig,
)
from .core import (
    BackendConfig,
    BaseConfig,
    LoggingConfig,
    MFGSolverConfig,
    PicardConfig,
    SolverConfig,  # Backward compatibility alias for MFGSolverConfig
)
from .damping import DampingPolicy, FieldDamping
from .translator import backend_config_to_kwargs, check_logging_config

# =============================================================================
# PUBLIC API
# =============================================================================

__all__ = [
    # Core classes
    "BaseConfig",
    "SolverConfig",
    "PicardConfig",
    "DampingPolicy",
    "FieldDamping",
    "BackendConfig",
    "LoggingConfig",
    # What problem.solve() reads from backend and logging
    "backend_config_to_kwargs",
    "check_logging_config",
    # MFG solver config
    "MFGSolverConfig",
    # Array validation
    "ArrayValidationConfig",
    "CollocationConfig",
    "ExperimentConfig",
    "MFGArrays",
    "MFGGridConfig",
]
