"""
Acceleration Utilities for MFGarchon

This module provides acceleration utilities for high-performance computing
across different computational backends (JAX, PyTorch, etc.).

The module is organized to separate framework-specific utilities while
providing common interfaces for acceleration operations.

Components:
- JAX utilities: jax_utils.py - JAX-specific acceleration functions
- PyTorch utilities: torch_utils.py - PyTorch KDE, tridiagonal solver, device management
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from mfgarchon.utils.mfg_logging import get_logger

logger = get_logger(__name__)
# Check JAX availability
try:
    import jax

    HAS_JAX = True
    HAS_GPU = any("gpu" in str(d).lower() for d in jax.devices())
    DEFAULT_DEVICE = jax.devices()[0]
except ImportError:
    HAS_JAX = False
    HAS_GPU = False
    DEFAULT_DEVICE = None

# Re-export JAX utilities (explicit imports)
from .jax_utils import (  # noqa: E402
    HAS_JAX,
    adaptive_time_step,
    apply_boundary_conditions,
    compute_convergence_error,
    compute_hamiltonian,
    compute_jacobian,
    compute_jacobian_jit,
    compute_optimal_control,
    create_optimization_schedule,
    ensure_jax_available,
    finite_difference_1d,
    finite_difference_2d,
    from_device,
    mass_conservation_constraint,
    memory_usage_tracker,
    profile_jax_function,
    to_device,
    vectorized_solve,
)
from .jax_utils import (  # noqa: E402
    tridiagonal_solve as jax_tridiagonal_solve,
)

# Only mark as available if JAX is actually installed
JAX_UTILS_AVAILABLE = HAS_JAX

# PyTorch utilities, re-exported lazily (PEP 562): `torch_utils` imports torch, and `import mfgarchon` reaches this
# file, so an eager re-export would import torch for every user of the package. The registrations in
# `backends/__init__.py` are lazy for the same reason; either one alone would import it.
#
# `TORCH_UTILS_AVAILABLE` is lazy too. It answers whether `import torch` succeeded, which `find_spec("torch")` does not:
# that finds a torch that is installed and broken. Its only authority is `torch_utils.HAS_TORCH`, and reading that
# imports torch.

_LAZY_TORCH = {
    "TORCH_UTILS_AVAILABLE": "torch_utils",
    "HAS_CUDA": "torch_utils",
    "HAS_MPS": "torch_utils",
    "HAS_TORCH": "torch_utils",
    "GaussianKDE": "torch_utils",
    "ensure_torch_available": "torch_utils",
    "get_default_device": "torch_utils",
    "to_numpy": "torch_utils",
    "to_tensor": "torch_utils",
    "torch_tridiagonal_solve": "torch_utils",
}

# The module-level `__getattr__` has a cost: a type checker takes any attribute of this module to exist, so mypy reports
# no `attr-defined` here, and a caller's misspelt name type-checks. Declaring the names under TYPE_CHECKING does not
# restore the check.
#
# The block below gives the ten names their types, for an IDE and for `reveal_type`. It never runs.
if TYPE_CHECKING:
    from .torch_utils import (
        HAS_CUDA,
        HAS_MPS,
        HAS_TORCH,
        GaussianKDE,
        ensure_torch_available,
        get_default_device,
        to_numpy,
        to_tensor,
    )
    from .torch_utils import (
        tridiagonal_solve as torch_tridiagonal_solve,
    )

    TORCH_UTILS_AVAILABLE: bool


def __getattr__(name: str):
    """Import `torch_utils` on first use of a name it owns, not at package import."""
    if name in _LAZY_TORCH:
        from importlib import import_module

        # torch_utils imports without torch, and reports torch in HAS_TORCH: a failure here is a defect in the library,
        # not an absent dependency, so it propagates.
        module = import_module(f".{_LAZY_TORCH[name]}", __name__)
        if name == "TORCH_UTILS_AVAILABLE":
            value = bool(module.HAS_TORCH)
            globals()[name] = value
            return value
        attr = "tridiagonal_solve" if name == "torch_tridiagonal_solve" else name
        value = getattr(module, attr)
        globals()[name] = value  # bind, so the next access does not re-enter here
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY_TORCH})  # a set: a name bound by __getattr__ is in both


def get_acceleration_info():
    """Get information about available acceleration utilities."""
    info = {
        "jax_utils_available": JAX_UTILS_AVAILABLE,
        "torch_utils_available": sys.modules[__name__].TORCH_UTILS_AVAILABLE,
    }

    if JAX_UTILS_AVAILABLE:
        from .jax_utils import HAS_GPU, HAS_JAX

        info.update(
            {
                "jax_available": HAS_JAX,
                "jax_gpu_available": HAS_GPU,
            }
        )

    # `sys.modules[__name__].NAME`, not the bare name and not `__getattr__(...)`: a bare name inside a function looks in
    # the module's `__dict__` only and raises NameError, and a direct call of the dunder skips `__dict__`, so it reads
    # through a value a caller set. An attribute lookup reads `__dict__` first.
    if sys.modules[__name__].TORCH_UTILS_AVAILABLE:
        from .torch_utils import HAS_CUDA, HAS_MPS, HAS_TORCH

        info.update(
            {
                "torch_available": HAS_TORCH,
                "torch_cuda_available": HAS_CUDA,
                "torch_mps_available": HAS_MPS,
            }
        )

    return info


__all__ = [
    # Module-level availability flags
    "JAX_UTILS_AVAILABLE",
    "TORCH_UTILS_AVAILABLE",
    "get_acceleration_info",
    # JAX utilities (available when JAX installed)
    "HAS_JAX",
    "adaptive_time_step",
    "apply_boundary_conditions",
    "compute_convergence_error",
    "compute_hamiltonian",
    "compute_jacobian",
    "compute_jacobian_jit",
    "compute_optimal_control",
    "create_optimization_schedule",
    "ensure_jax_available",
    "finite_difference_1d",
    "finite_difference_2d",
    "from_device",
    "mass_conservation_constraint",
    "memory_usage_tracker",
    "profile_jax_function",
    "to_device",
    "jax_tridiagonal_solve",
    "vectorized_solve",
    # PyTorch utilities (available when torch installed)
    "HAS_CUDA",
    "HAS_MPS",
    "HAS_TORCH",
    "GaussianKDE",
    "ensure_torch_available",
    "get_default_device",
    "to_numpy",
    "to_tensor",
    "torch_tridiagonal_solve",
]
