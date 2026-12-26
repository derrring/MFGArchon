"""
Fokker-Planck equation solvers using numerical methods.

This module provides classical numerical analysis approaches for solving
individual Fokker-Planck equations, including:
- Finite difference methods (FPFDMSolver)
- Particle-based methods (FPParticleSolver)
- Semi-Lagrangian methods (FPSLSolver, forward splatting: the adjoint of HJB SL)

Internal modules:
- fp_particle_density: Dimension-agnostic density estimation utilities
- fp_particle_bc: Dimension-agnostic boundary condition handling

FPNetworkSolver is `mfgarchon.alg.numerical.network_solvers`'s, re-exported here.
"""

# Re-exported from network_solvers
from mfgarchon.alg.numerical.network_solvers import FPNetworkSolver

from .base_fp import BaseFPSolver
from .fp_fdm import FPFDMSolver
from .fp_fvm import FPFVMSolver
from .fp_particle import FPParticleSolver, KDEMethod, KDENormalization
from .fp_semi_lagrangian_adjoint import (
    FPSLSolver,
)
from .particle_density_query import ParticleDensityQuery
from .particle_result import FPParticleResult

__all__ = [
    "BaseFPSolver",
    "FPFDMSolver",
    "FPFVMSolver",  # conservative finite-volume FP solver
    "FPNetworkSolver",  # from network_solvers
    "FPParticleSolver",
    "FPSLSolver",  # Forward SL (adjoint of HJB SL)
    "KDEMethod",  # KDE boundary correction methods
    "KDENormalization",
    "ParticleDensityQuery",  # Direct particle query
    "FPParticleResult",  # Result with query support
]
