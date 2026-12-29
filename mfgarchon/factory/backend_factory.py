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
    """Backends by name, or by a problem's size."""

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
