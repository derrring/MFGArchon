#!/usr/bin/env python3
"""
Solver progress helpers: a mixin that gives a solver a progress tracker it can switch off, and two functions for
manual progress integration. The decorators that wrapped a solve and decided its progress budget and verbosity on
their own were removed (#2922).
"""

from __future__ import annotations

from .progress import IterationProgress


class SolverProgressMixin:
    """
    Mixin class that adds progress monitoring capabilities to any solver.

    Its attributes are written before the base's ``__init__`` runs, so it composes with a class that refuses writes once
    its own ``__init__`` has returned: an ``MFGProblem`` refuses them once built, ``enable_progress()`` and
    ``enable_timing()`` included (#3092).
    """

    def __init__(self, *args, **kwargs):
        self._progress_enabled = True
        self._timing_enabled = True
        super().__init__(*args, **kwargs)

    def enable_progress(self, enabled: bool = True):
        """Enable or disable progress monitoring."""
        self._progress_enabled = enabled

    def enable_timing(self, enabled: bool = True):
        """Enable or disable timing information."""
        self._timing_enabled = enabled

    def _should_show_progress(self, verbose: bool = True) -> bool:
        """Determine if progress should be shown."""
        return self._progress_enabled and verbose

    def _create_progress_tracker(self, max_iterations: int, description: str | None = None) -> IterationProgress | None:
        """Create a progress tracker if progress is enabled."""
        if not self._progress_enabled:
            return None

        desc = description or f"{self.__class__.__name__} Progress"
        return IterationProgress(
            max_iterations=max_iterations,
            description=desc,
            update_frequency=max(1, max_iterations // 20),
            disable=not self._progress_enabled,
        )


# Utility functions for manual progress integration


def update_solver_progress(
    progress_tracker: IterationProgress | None,
    iteration: int,
    error: float | None = None,
    **additional_info,
):
    """
    Safely update progress tracker with solver information.

    Args:
        progress_tracker: Progress tracker instance (may be None)
        iteration: Current iteration number
        error: Current error/residual
        **additional_info: Additional metrics to display
    """
    if progress_tracker is not None:
        info = additional_info.copy()
        if error is not None:
            info["error"] = f"{error:.2e}"
        progress_tracker.update(1, error=error, additional_info=info)


def format_solver_summary(
    solver_name: str,
    iterations: int,
    final_error: float | None = None,
    execution_time: float | None = None,
    converged: bool = True,
) -> str:
    """
    Format a nice summary of solver results.

    Args:
        solver_name: Name of the solver
        iterations: Number of iterations completed
        final_error: Final error/residual
        execution_time: Total execution time
        converged: Whether the solver converged

    Returns:
        Formatted summary string
    """
    status = "SUCCESS: Converged" if converged else "WARNING:  Max iterations reached"

    summary = f"\n{'=' * 60}\n"
    summary += f"{solver_name} Summary\n"
    summary += f"{'=' * 60}\n"
    summary += f"{status} in {iterations} iterations\n"

    if final_error is not None:
        summary += f"Final error: {final_error:.2e}\n"

    if execution_time is not None:
        if execution_time < 1:
            summary += f"Execution time: {execution_time * 1000:.1f}ms\n"
        elif execution_time < 60:
            summary += f"Execution time: {execution_time:.2f}s\n"
        else:
            minutes = int(execution_time // 60)
            seconds = execution_time % 60
            summary += f"Execution time: {minutes}m {seconds:.1f}s\n"

    summary += f"{'=' * 60}\n"

    return summary
