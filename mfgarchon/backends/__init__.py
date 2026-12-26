"""
MFGarchon Computation Backends

This module provides different computational backends for MFG solving:
- PyTorch: CUDA/MPS acceleration with neural network support
- JAX: XLA compilation with GPU/TPU support
- Numba: CPU JIT compilation for imperative algorithms
- NumPy: CPU baseline for compatibility

Auto-selection returns the NumPy backend; torch and jax must be asked for by name.
"""

from __future__ import annotations

from typing import Any

from mfgarchon.utils.mfg_logging import get_logger

logger = get_logger(__name__)
# Backend registry
_BACKENDS = {}
_DEFAULT_BACKEND = "numpy"


def register_backend(name: str, backend_class):
    """Register a computational backend."""
    _BACKENDS[name] = backend_class


def get_available_backends() -> dict[str, bool]:
    """Get list of available backends with their availability status."""
    backends = {"numpy": True}  # NumPy is always available

    # Check PyTorch availability
    try:
        import torch

        backends["torch"] = True
        backends["torch_cuda"] = torch.cuda.is_available()
        backends["torch_mps"] = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except ImportError:
        backends["torch"] = False
        backends["torch_cuda"] = False
        backends["torch_mps"] = False

    # Check JAX availability
    try:
        import jax

        backends["jax"] = True
        backends["jax_gpu"] = any("gpu" in str(d).lower() for d in jax.devices())
    except ImportError:
        backends["jax"] = False
        backends["jax_gpu"] = False

    return backends


# The example below runs in the suite, and the nightly unit job installs neither jax nor torch: keep it on a backend
# that is always available.
def create_backend(backend_name: str | None = None, **kwargs):
    """
    Create a computational backend instance.

    Auto-selection returns the NumPy backend.

    Args:
        backend_name: Backend to use ("torch", "jax", "numpy", or None for auto)
                     None/auto returns NumPy; torch and jax must be asked for by name.
        **kwargs: Backend-specific configuration

    Returns:
        Backend instance

    Example:
        >>> # Auto-select (returns NumPy; ask for torch/jax by name)
        >>> backend = create_backend()

        >>> # Explicit choice. "torch" and "jax" take the same form and raise ImportError with an
        >>> # install hint when that extra is absent.
        >>> backend = create_backend("numpy")
    """
    if backend_name is None or backend_name == "auto":
        # numpy, whatever is installed: torch is slower than numpy on this library's workload, and on MPS it narrows
        # float64 to float32, below the tolerances the library asserts to.
        backend_name = "numpy"

    if backend_name not in _BACKENDS:
        if backend_name == "torch":
            # torch_backend imports without torch; TorchBackend refuses at construction when torch is absent
            from .torch_backend import TorchBackend

            register_backend("torch", TorchBackend)
        elif backend_name == "jax":
            # jax_backend imports without JAX; JAXBackend refuses at construction when JAX is absent
            from .jax_backend import JAXBackend

            register_backend("jax", JAXBackend)
        elif backend_name == "numpy":
            from .numpy_backend import NumPyBackend

            register_backend("numpy", NumPyBackend)
        else:
            raise ValueError(f"Unknown backend: {backend_name}")

    return _BACKENDS[backend_name](**kwargs)


def get_backend_info() -> dict[str, Any]:
    """Get information about available backends."""
    available = get_available_backends()
    info = {
        "available_backends": available,
        "default_backend": _DEFAULT_BACKEND,
        "registered_backends": list(_BACKENDS.keys()),
    }

    # Add PyTorch-specific info if available
    if available.get("torch", False):
        try:
            import torch

            info["torch_info"] = {
                "version": torch.__version__,
                "cuda_available": available.get("torch_cuda", False),
                "mps_available": available.get("torch_mps", False),
            }

            if available.get("torch_cuda", False):
                info["torch_info"].update(
                    {
                        "cuda_version": torch.version.cuda,
                        "cuda_device_count": torch.cuda.device_count(),
                        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                    }
                )

        except (ImportError, AttributeError, RuntimeError) as e:
            # Backend info retrieval can fail for various reasons
            error_msg = f"PyTorch available but info retrieval failed: {type(e).__name__}"
            info["torch_info"] = {"error": error_msg}
            logger.debug("Failed to retrieve PyTorch backend info: %s", e)

    # Add JAX-specific info if available
    if available.get("jax", False):
        try:
            import jax

            info["jax_info"] = {
                "version": jax.__version__,
                "devices": [str(d) for d in jax.devices()],
                "default_device": str(jax.devices()[0]),
                "has_gpu": any("gpu" in str(d).lower() for d in jax.devices()),
            }
        except (ImportError, AttributeError, RuntimeError) as e:
            # Backend info retrieval can fail for various reasons
            error_msg = f"JAX available but info retrieval failed: {type(e).__name__}"
            info["jax_info"] = {"error": error_msg}
            logger.debug("Failed to retrieve JAX backend info: %s", e)

    return info


# Initialize default backends
from .numpy_backend import NumPyBackend  # noqa: E402

register_backend("numpy", NumPyBackend)

# torch and jax are not registered here: `create_backend` imports and registers whichever was asked for. Registering
# torch here would import it for everyone who touches this package, and `import mfgarchon` would be slower by about the
# time torch takes. numpy is eager: it is a hard dependency, and several callers assume it is registered once the
# package is imported.


# Ensure essential backends are always available for compatibility
def ensure_numpy_backend():
    """Ensure NumPy backend is always available for compatibility."""
    if "numpy" not in _BACKENDS:
        register_backend("numpy", NumPyBackend)


# Auto-initialize on import
ensure_numpy_backend()

# Export strategy selection utilities
__all__ = [
    "create_backend",
    "get_available_backends",
    "get_backend_info",
    "register_backend",
]
