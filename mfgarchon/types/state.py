"""What a caller may keep about a solve: how it converged, and what it cost."""

from __future__ import annotations

from typing import NamedTuple


class ConvergenceInfo(NamedTuple):
    """Information about solver convergence."""

    converged: bool
    iterations: int
    final_residual: float
    residual_history: list[float]
    convergence_reason: str

    def plot_convergence(self) -> None:
        """Plot convergence history."""
        # The except covers the IMPORT only. Wrapping the body reported any ImportError raised
        # from inside matplotlib -- `plt.figure()` on a backend whose own dependency is missing
        # raises one -- as "Matplotlib not available", which is both wrong and unactionable: it
        # names the one package that IS installed. #2090.
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib not available for plotting")
            return

        plt.figure(figsize=(8, 6))
        plt.semilogy(self.residual_history)
        plt.xlabel("Iteration")
        plt.ylabel("Residual")
        plt.title("Convergence History")
        plt.grid(True)
        plt.show()


class SolverStatistics(NamedTuple):
    """Statistics collected during solving."""

    total_time: float
    average_iteration_time: float
    memory_usage_mb: float | None
    cpu_usage_percent: float | None

    def __str__(self) -> str:
        return f"SolverStatistics(total_time={self.total_time:.2f}s, avg_iter_time={self.average_iteration_time:.3f}s)"


# Additional type aliases for internal use
ResidualHistory = list[float]
