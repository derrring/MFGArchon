#!/usr/bin/env python3
"""
Convergence monitoring utilities for all solver paradigms.

This package provides convergence monitoring utilities that work across
all MFG solver paradigms (numerical, neural, optimization, reinforcement).

Modules:
- **convergence_metrics.py**: General-purpose utilities
  - DistributionComparator: Wasserstein, KL divergence, moments
  - RollingConvergenceMonitor: Window-based statistical convergence
  - sweep_change, l2_change: the change one coupling sweep made, in the problem's measure (#2555)
  - worst_sweep_change, refuse_non_finite_change: the max over a multi-field sweep's fields, and the
    refusal of a non-finite change (#2578)

- **convergence_monitors.py**: MFG-specific monitors
  - DistributionConvergenceMonitor: Multi-criteria (Wasserstein, KL, moments)
  - SolverTypeDetector: Detect particle vs grid-based solvers
  - ConvergenceWrapper: Adaptive convergence based on solver type

Usage:
    # General-purpose convergence checking
    from mfgarchon.utils.convergence import RollingConvergenceMonitor, sweep_change

    change = sweep_change(U_new, U_old, M_new, M_old, problem.dt, l2=problem.spatial_measure().l2)
    monitor = RollingConvergenceMonitor(window_size=10)

    # MFG-specific monitoring
    from mfgarchon.utils.convergence import DistributionConvergenceMonitor

    monitor = DistributionConvergenceMonitor(wasserstein_tol=1e-4)
    diagnostics = monitor.update(u_current, u_previous, m_current, x_grid)
"""

from __future__ import annotations

# =============================================================================
# GENERAL-PURPOSE IMPORTS (convergence_metrics.py)
# =============================================================================
from .convergence_metrics import (
    # Core utilities
    DistributionComparator,
    MomentConvergenceMonitor,
    RollingConvergenceMonitor,
    # Factory
    create_moment_monitor,
    create_rolling_monitor,
    l2_change,
    refuse_non_finite_change,
    sweep_change,
    worst_sweep_change,
)

# =============================================================================
# MFG-SPECIFIC IMPORTS (convergence_monitors.py)
# =============================================================================
from .convergence_monitors import (
    ConvergenceWrapper,
    # Core monitors
    DistributionConvergenceMonitor,
    SolverTypeDetector,
    # Internal (exposed for testing)
    _ErrorHistoryTracker,
    adaptive_convergence,
    # Factory and decorators
    create_distribution_monitor,
    test_particle_detection,
    wrap_solver_with_adaptive_convergence,
)

# =============================================================================
# PUBLIC API
# =============================================================================

__all__ = [
    # General-purpose (convergence_metrics.py)
    "DistributionComparator",
    "MomentConvergenceMonitor",
    "RollingConvergenceMonitor",
    "l2_change",
    "refuse_non_finite_change",
    "sweep_change",
    "worst_sweep_change",
    "create_moment_monitor",
    "create_rolling_monitor",
    # MFG-specific (convergence_monitors.py)
    "DistributionConvergenceMonitor",
    "SolverTypeDetector",
    "ConvergenceWrapper",
    "_ErrorHistoryTracker",
    "create_distribution_monitor",
    "adaptive_convergence",
    "wrap_solver_with_adaptive_convergence",
    "test_particle_detection",
]
