"""
Numerical utilities for MFG computations.

This module provides numerical algorithms and helper functions commonly needed
in MFG research projects, including differential operators, kernel functions,
GFDM operators and particle interpolation.

Submodules:
- kernels: Kernel functions (Gaussian, Wendland, B-spline) for GFDM, KDE, SPH
- nonlinear_solvers: Newton, fixed-point, policy iteration solvers
- particle: Particle-based methods (Monte Carlo, MCMC, interpolation)
- tensor_calculus: Internal — regular grid operators (use mfgarchon.operators instead)
"""

# GFDM strategies are not re-exported here: import them from `mfgarchon.alg.numerical.gfdm_components.gfdm_strategies`.
#
# A package `__init__` re-exports names of its own layer or below, and `mfgarchon.utils` sits below `mfgarchon.alg`.
# Importing upward from here would also close an import cycle.

# Kernels - general numerical functions (not particle-specific)
from mfgarchon.utils.numerical.kernels import (
    CubicSplineKernel,
    GaussianKernel,
    MultiquadricKernel,
    PHSKernel,
    WendlandKernel,
    create_kernel,
)
from mfgarchon.utils.numerical.mass_fabrication_gate import (
    MAX_CLIP_MASS_FABRICATION,
    clip_nonnegative_or_raise,
    mass_fabricated_by_clip,
)
from mfgarchon.utils.numerical.monotonicity_stats import (
    MonotonicityStats,
    get_m_matrix_diagnostic_string,
    verify_m_matrix_property,
)
from mfgarchon.utils.numerical.nonlinear_solvers import (
    FixedPointSolver,
    NewtonSolver,
    PolicyIterationSolver,
    SolverInfo,
)

# Re-export particle utilities for convenience
from mfgarchon.utils.numerical.particle import (
    HamiltonianMonteCarlo,
    # Monte Carlo
    MCConfig,
    # MCMC
    MCMCConfig,
    MCMCResult,
    MCResult,
    MetropolisHastings,
    monte_carlo_integrate,
)

# Re-export particle interpolation
from mfgarchon.utils.numerical.particle.interpolation import (
    estimate_kde_bandwidth,
    interpolate_grid_to_particles,
    interpolate_particles_to_grid,
)

# Tensor calculus functions (gradient, laplacian, etc.) are not re-exported here. They are internal; the public API is
# mfgarchon.operators (LinearOperator classes).

__all__ = [
    # Monotonicity tracking
    "MonotonicityStats",
    "verify_m_matrix_property",
    "get_m_matrix_diagnostic_string",
    # Nonlinear solvers
    "FixedPointSolver",
    "NewtonSolver",
    "MAX_CLIP_MASS_FABRICATION",
    "PolicyIterationSolver",
    "clip_nonnegative_or_raise",
    "mass_fabricated_by_clip",
    "SolverInfo",
    # Particle interpolation (from particle submodule)
    "estimate_kde_bandwidth",
    "interpolate_grid_to_particles",
    "interpolate_particles_to_grid",
    # Kernels (from particle submodule)
    "GaussianKernel",
    "WendlandKernel",
    "CubicSplineKernel",
    "MultiquadricKernel",
    "PHSKernel",
    "create_kernel",
    # Monte Carlo (from particle submodule)
    "MCConfig",
    "MCResult",
    "monte_carlo_integrate",
    # MCMC (from particle submodule)
    "MCMCConfig",
    "MCMCResult",
    "MetropolisHastings",
    "HamiltonianMonteCarlo",
]
