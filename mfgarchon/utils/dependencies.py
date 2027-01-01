"""The optional packages: which are installed, what the library uses each for, and how to install one."""

import functools
import importlib.metadata

# The name a package is imported by: (what the library uses it for, the command that installs it). A package every install
# has is not here. The command names the package, since pip installs an extra that does not exist without an error (#2267).
OPTIONAL_PACKAGES = {
    "cvxpy": ("the monotone stencils of HJB-GFDM", "pip install cvxpy"),
    "gmsh": ("the generation of meshes", "pip install gmsh"),
    "jax": ("the JAX backend", "pip install jax"),
    "torch": ("the PyTorch backend", "pip install torch"),
    "cupy": ("SparseSolver(backend='cupy'); CUDA 12 takes cupy-cuda12x", "pip install cupy-cuda13x"),
    "networkit": ("a graph backend for large networks", "pip install networkit"),
    "networkx": ("a graph backend beside igraph", "pip install networkx"),
    "numba": ("compiled tensor operators", "pip install numba"),
    "ot": ("the optimal-transport solvers", "pip install pot"),
    "polars": ("data frames of results", "pip install polars"),
    "pyvista": ("the interactive plots of meshes", "pip install pyvista"),
}


def is_available(package: str) -> bool:
    """
    Check if a package is available without raising an error.

    Args:
        package: Package name to check

    Returns:
        True if package can be imported, False otherwise

    Example:
        >>> if is_available('torch'):
        ...     import torch
        ...     # Use PyTorch features
    """
    try:
        __import__(package)
        return True
    except ImportError:
        return False


def check_dependency(
    package: str,
    purpose: str | None = None,
    install_command: str | None = None,
    raise_on_missing: bool = True,
) -> bool:
    """
    Check if an optional dependency is available.

    Args:
        package: Package name to check (e.g., 'torch', 'jax')
        purpose: Optional purpose description for error message
        install_command: Optional custom install command (overrides default)
        raise_on_missing: If True, raise ImportError when missing. If False, return bool

    Returns:
        True if package is available, False if missing (when raise_on_missing=False)

    Raises:
        ImportError: If package is missing and raise_on_missing=True

    Example:
        >>> # Check with error on missing
        >>> check_dependency('torch', purpose='the PyTorch backend')
        True  # If torch is installed

        >>> # Check without raising (return bool)
        >>> has_torch = check_dependency('torch', raise_on_missing=False)
        >>> if has_torch:
        ...     import torch

        >>> # Custom install command
        >>> check_dependency('torch', install_command='conda install pytorch')
    """
    if is_available(package):
        return True

    if not raise_on_missing:
        return False

    used_for, command = OPTIONAL_PACKAGES.get(package, (None, f"pip install {package}"))
    what = purpose or used_for
    raise ImportError(
        f"{package} required{f' for {what}' if what else ''} but not installed.\n"
        f"Install with: {install_command or command}"
    )


def require_dependencies(*packages: str, purpose: str | None = None, feature: str | None = None):
    """
    Decorator to require dependencies for a function or class.

    Args:
        *packages: Package names required
        purpose: Optional purpose description for error messages
        feature: Deprecated alias for purpose (for backward compatibility)

    Returns:
        Decorator function

    Example:
        >>> @require_dependencies('torch', purpose='the PyTorch backend')
        ... def on_the_gpu(array):
        ...     import torch
        ...     # Implementation uses PyTorch

        >>> @require_dependencies('jax', 'jaxlib')
        ... class JAXBackend:
        ...     # Implementation uses JAX
    """
    # Handle backward compatibility: feature is an alias for purpose
    actual_purpose = purpose or feature

    def decorator(func_or_class):
        @functools.wraps(func_or_class)
        def wrapper(*args, **kwargs):
            # Check all required dependencies
            for pkg in packages:
                check_dependency(pkg, purpose=actual_purpose)
            return func_or_class(*args, **kwargs)

        return wrapper

    return decorator


def get_available_features() -> dict[str, bool]:
    """
    Get availability status of all optional features.

    Returns:
        Dictionary mapping feature names to availability status

    Example:
        >>> features = get_available_features()
        >>> if features['pytorch']:
        ...     # Use PyTorch features
        >>> if features['jax']:
        ...     # Use JAX features
    """
    return {
        "pytorch": is_available("torch"),
        "jax": is_available("jax"),
        "gymnasium": is_available("gymnasium"),
        "igraph": is_available("igraph"),
        "networkx": is_available("networkx"),
        "plotly": is_available("plotly"),
        "bokeh": is_available("bokeh"),
        "polars": is_available("polars"),
        "numba": is_available("numba"),
        "cupy": is_available("cupy"),
    }


def get_package_version(package: str) -> str | None:
    """
    Get installed package version.

    Args:
        package: Package name

    Returns:
        Version string if installed, None otherwise
    """
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def show_optional_features() -> None:
    """
    Print each optional package: its version, or the command that installs it, and what the library uses it for.

    Example:
        >>> import mfgarchon
        >>> mfgarchon.show_optional_features()  # doctest: +SKIP
        cvxpy     1.5.2                    the monotone stencils of HJB-GFDM
        gmsh      pip install gmsh         the generation of meshes
    """
    installed = importlib.metadata.packages_distributions()
    for package, (used_for, command) in OPTIONAL_PACKAGES.items():
        # The name that the command gives, and those of the distributions that hold the package. A distribution need not say
        # what it holds, and one that is damaged has no name.
        names = filter(None, (command.split()[-1], *installed.get(package, ())))
        version = next(filter(None, map(get_package_version, names)), None)
        print(f"{package:<9} {version or command:<24} {used_for}")


# Pre-check common dependencies for module-level flags
TORCH_AVAILABLE = is_available("torch")
JAX_AVAILABLE = is_available("jax")
GYMNASIUM_AVAILABLE = is_available("gymnasium")
IGRAPH_AVAILABLE = is_available("igraph")
NETWORKX_AVAILABLE = is_available("networkx")
PLOTLY_AVAILABLE = is_available("plotly")
BOKEH_AVAILABLE = is_available("bokeh")
POLARS_AVAILABLE = is_available("polars")
NUMBA_AVAILABLE = is_available("numba")
CUPY_AVAILABLE = is_available("cupy")
