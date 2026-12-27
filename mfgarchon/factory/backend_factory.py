"""
Computational backends by name, or by a problem's size.

A backend made here is not handed to a solver by this module: a solver takes one through its own ``backend`` argument.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mfgarchon.backends.base_backend import BaseBackend
    from mfgarchon.core.mfg_problem import MFGProblem

from mfgarchon.backends import create_backend, get_available_backends, get_backend_info


class BackendFactory:
    """Backends by name, by a problem's size, and a timing of the ones installed."""

    @staticmethod
    def create_backend(backend_name: str = "auto", **kwargs: Any) -> BaseBackend:
        """
        Create a computational backend.

        Args:
            backend_name: Backend type ("numpy", "jax", or "auto")
            **kwargs: Backend-specific configuration

        Returns:
            Backend instance
        """
        return create_backend(backend_name, **kwargs)

    @staticmethod
    def create_optimal_backend(problem: MFGProblem, prefer_gpu: bool = True, precision: str = "float64") -> BaseBackend:
        """
        JAX where it is installed and either ``prefer_gpu`` or the problem has more than 100000 space-time nodes;
        NumPy otherwise. The threshold is not measured.

        Args:
            problem: MFG problem instance
            prefer_gpu: Ask JAX for a GPU device. With JAX installed and no GPU, that raises RuntimeError.
            precision: Numerical precision

        Returns:
            Backend instance
        """
        available = get_available_backends()

        grid_shape = problem.geometry.get_grid_shape()
        total_size = int(np.prod(grid_shape)) * problem.Nt
        is_large_problem = total_size > 100000

        if available.get("jax", False) and (is_large_problem or prefer_gpu):
            device = "gpu" if prefer_gpu else "auto"
            return create_backend("jax", device=device, precision=precision)
        else:
            return create_backend("numpy", precision=precision)

    @staticmethod
    def benchmark_backends(problem: MFGProblem, backends: list | None = None) -> dict[str, Any]:
        """
        Time the creation of three arrays, a difference and a trapezoid rule on each backend. It runs no solver, so
        the times say nothing of a solve's.

        Args:
            problem: Problem whose grid's first axis sizes the arrays
            backends: List of backends to test (default: all available)

        Returns:
            Benchmark results dictionary
        """
        import time

        if backends is None:
            available = get_available_backends()
            backends = [name for name, avail in available.items() if avail]

        results = {}

        for backend_name in backends:
            try:
                backend = create_backend(backend_name)

                start_time = time.perf_counter()

                grid_shape = problem.geometry.get_grid_shape()
                bounds = problem.geometry.get_bounds()
                U = backend.zeros((grid_shape[0],))
                M = backend.ones((grid_shape[0],))
                x_grid = backend.linspace(bounds[0][0], bounds[1][0], grid_shape[0])

                for _ in range(10):
                    U_grad = backend.diff(U)
                    backend.trapezoid(M, x=x_grid)
                    U = U + 0.01 * U_grad[:-1]

                end_time = time.perf_counter()

                results[backend_name] = {
                    "time": end_time - start_time,
                    "device_info": backend.get_device_info(),
                    "memory_info": backend.memory_usage(),
                    "status": "success",
                }

            except Exception as e:
                results[backend_name] = {
                    "time": float("inf"),
                    "error": str(e),
                    "status": "failed",
                }

        return results

    @staticmethod
    def get_backend_recommendations(problem: MFGProblem) -> dict[str, Any]:
        """
        Backends to consider for a problem: a list by its number of space-time nodes, less those not installed. The
        thresholds and the reasons are not measurements.

        Args:
            problem: MFG problem to analyze

        Returns:
            Recommendations dictionary
        """
        grid_shape = problem.geometry.get_grid_shape()
        total_size = int(np.prod(grid_shape)) * problem.Nt
        available = get_available_backends()

        recommendations: dict[str, Any] = {
            "problem_size": total_size,
            "size_category": ("small" if total_size < 10000 else "medium" if total_size < 100000 else "large"),
            "available_backends": available,
            "recommendations": [],
        }

        if total_size < 1000:
            recommendations["recommendations"].append(
                {
                    "backend": "numpy",
                    "reason": "Small problem size, NumPy sufficient",
                    "priority": 1,
                }
            )
        elif total_size < 100000:
            if available.get("jax", False):
                recommendations["recommendations"].append(
                    {
                        "backend": "jax",
                        "reason": "Medium problem size, JAX provides good speedup",
                        "priority": 1,
                        "config": {"device": "auto", "jit_compile": True},
                    }
                )
            recommendations["recommendations"].append(
                {
                    "backend": "numpy",
                    "reason": "Reliable fallback for medium problems",
                    "priority": 2,
                }
            )
        else:
            if available.get("jax", False):
                recommendations["recommendations"].append(
                    {
                        "backend": "jax",
                        "reason": "Large problem size, GPU acceleration essential",
                        "priority": 1,
                        "config": {
                            "device": "gpu",
                            "jit_compile": True,
                            "precision": "float32",
                        },
                    }
                )
            recommendations["recommendations"].append(
                {
                    "backend": "numpy",
                    "reason": "May be too slow for large problems",
                    "priority": 3,
                    "warning": "Consider reducing problem size or using JAX",
                }
            )

        return recommendations


def create_backend_for_problem(problem: MFGProblem, backend: str = "auto", **kwargs: Any) -> BaseBackend:
    """
    The backend named ``backend``, or under "auto" the one `BackendFactory.create_optimal_backend` picks.

    Args:
        problem: MFG problem instance
        backend: Backend type or "auto"
        **kwargs: Backend configuration

    Returns:
        Backend instance
    """
    if backend == "auto":
        return BackendFactory.create_optimal_backend(problem, **kwargs)
    else:
        return BackendFactory.create_backend(backend, **kwargs)


def print_backend_info() -> None:
    """Print information about available backends."""
    info = get_backend_info()

    print(" MFGarchon Backend Information")
    print("=" * 40)

    print("Available backends:")
    for name, available in info["available_backends"].items():
        status = "SUCCESS:" if available else "ERROR:"
        print(f"  {status} {name}")

    print(f"\nDefault backend: {info['default_backend']}")
    print(f"Registered backends: {', '.join(info['registered_backends'])}")

    if "jax_info" in info:
        jax_info = info["jax_info"]
        if "error" not in jax_info:
            print("\n JAX Information:")
            print(f"  Version: {jax_info['version']}")
            print(f"  Devices: {', '.join(jax_info['devices'])}")
            print(f"  Default device: {jax_info['default_device']}")
            print(f"  GPU available: {jax_info['has_gpu']}")
        else:
            print(f"\nWARNING:  JAX Error: {jax_info['error']}")
