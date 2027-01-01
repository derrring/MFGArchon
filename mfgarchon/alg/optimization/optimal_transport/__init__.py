"""
Optimal Transport methods for MFG problems.

This module contains optimal transport approaches for solving Mean Field Games:
- wasserstein_solver: Wasserstein distance-based formulations
- sinkhorn_solver: Entropic regularized optimal transport

Neither solver can be constructed in this release: each raises NotImplementedError.
"""

from mfgarchon.alg.base_solver import BaseOptimizationSolver

try:
    import ot  # noqa: F401  # Python Optimal Transport library

    POT_AVAILABLE = True
except ImportError:
    POT_AVAILABLE = False

if POT_AVAILABLE:
    from .sinkhorn_solver import (
        SinkhornMFGSolver,
        SinkhornSolverConfig,
        SinkhornSolverResult,
    )
    from .wasserstein_solver import (
        WassersteinMFGSolver,
        WassersteinSolverConfig,
        WassersteinSolverResult,
    )

    __all__ = [
        "BaseOptimizationSolver",
        # Sinkhorn Methods
        "SinkhornMFGSolver",
        "SinkhornSolverConfig",
        "SinkhornSolverResult",
        # Wasserstein Methods
        "WassersteinMFGSolver",
        "WassersteinSolverConfig",
        "WassersteinSolverResult",
    ]

    # Solver categories for factory selection
    WASSERSTEIN_SOLVERS = [
        "WassersteinMFGSolver",
    ]

    SINKHORN_SOLVERS = [
        "SinkhornMFGSolver",
    ]

    ALL_OT_SOLVERS = WASSERSTEIN_SOLVERS + SINKHORN_SOLVERS

else:
    import warnings

    warnings.warn(
        "Optimal transport solvers require POT (Python Optimal Transport). Install with: pip install pot",
        ImportWarning,
    )

    __all__ = [
        "BaseOptimizationSolver",
    ]

    WASSERSTEIN_SOLVERS = []
    SINKHORN_SOLVERS = []
    ALL_OT_SOLVERS = []

# Always export availability info
__all__.extend(["POT_AVAILABLE"])
