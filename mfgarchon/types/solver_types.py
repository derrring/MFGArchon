"""
Type aliases of what solvers take, keep and return, the Hamiltonian's Jacobian terms, and a network solve's result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from numpy.typing import NDArray


type SolverReturnTuple = tuple[NDArray, NDArray, dict[str, Any]]
"""
(U, M, convergence_info), with U and M of shape (Nt+1, *grid shape)
"""

type JAXSolverReturn = tuple[Any, Any, bool, int, float]
"""(U_jax, M_jax, converged, iterations, residual)"""


type SolverState = tuple[NDArray, NDArray] | dict[str, Any]
"""
Simple solver state representation.

Either:
- (u, m): Simple tuple of current solution
- dict: Complex state with metadata
"""

type ComplexSolverState = tuple[NDArray, NDArray] | dict[str, NDArray | float | int] | object
"""
Internal solver state - can be simple arrays or complex objects.

Used by iterative solvers to maintain state between iterations.
"""

type IntermediateResult = NDArray | tuple[NDArray, ...] | dict[str, NDArray] | Any
"""
Intermediate computation results during solving.

Solvers may return various formats during computation.
"""


type ParameterDict = dict[str, float | int | str | bool]
"""Dictionary of solver parameters."""

type SolverOptions = dict[str, float | int | str | bool | None]
"""Dictionary of optional solver settings."""

type ConfigValue = float | int | str | bool | list[float | int | str] | dict[str, Any] | Callable | Any | None
"""Flexible configuration value type."""


type ErrorCallback = Callable[[Exception], None] | None
"""Optional error handling callback function."""

type ProgressCallback = Callable[[int, float], None] | None
"""
Progress callback: (iteration, residual) -> None

Called after each solver iteration.
"""

type ConvergenceCallback = Callable[[bool, int, float], None] | None
"""
Convergence callback: (converged, iterations, final_residual) -> None

Called when solver terminates.
"""


type MultiIndexTuple = tuple[int, ...]
"""Multi-index for GFDM operations, e.g., (2, 1) for ∂²/∂x²∂y."""

type DerivativeDict = dict[tuple[int, ...], float]
"""Dictionary mapping multi-indices to derivative values."""

type GradientDict = dict[str, float]
"""Dictionary for gradient components: {'dx': value, 'dy': value, ...}"""

type StencilResult = list[tuple[NDArray, bool]]
"""Stencil computation result: list of (stencil_array, success_flag)."""


type MetadataDict = dict[str, float | int | str | bool | NDArray | None]
"""Flexible metadata dictionary for solver state and results."""

type ConvergenceMetadata = dict[str, Any]
"""
Convergence information metadata.

Typical keys: 'converged', 'iterations', 'residual', 'reason'
"""


try:
    if TYPE_CHECKING:
        from jax import Array as JAXArray
    else:
        JAXArray = Any
except ImportError:
    JAXArray = Any

type JAXStateArray = JAXArray | NDArray
"""Array type that can be either JAX or NumPy."""


type HamiltonianFunction = Callable[[float, float, float, float], float]
"""Hamiltonian function H(t, x, p, m) -> float"""

type LagrangianFunction = Callable[[float, float, float, float], float]
"""Lagrangian function L(x, v, m, t) -> float"""

type DensityFunction = Callable[[float], float]
"""Density function ρ(x) -> float"""

type ValueFunction = Callable[[float], float]
"""Value function g(x) -> float"""


@dataclass
class HamiltonianJacobians:
    """
    The derivatives of a finite-difference Hamiltonian on a line, H at node i, with respect to U at nodes i - 1, i and
    i + 1: the entries of row i of its tridiagonal Jacobian. `HamiltonianBase.jacobian_fd` returns them for one node.
    """

    diagonal: NDArray  # ∂H_i/∂U_i
    lower: NDArray  # ∂H_i/∂U_{i-1}
    upper: NDArray  # ∂H_i/∂U_{i+1}


class LinearSolver(Protocol):
    """A solver of the linear system A x = b."""

    def solve(self, A: NDArray, b: NDArray) -> NDArray: ...


type FlexibleInput = HamiltonianFunction | str | dict[str, float | Callable] | object
"""Flexible input type that accepts multiple input formats"""


@dataclass
class NetworkSolveResult:
    """
    The value function and the density on a network's nodes, U[t, i] and M[t, i], each of shape (Nt+1, num_nodes). It
    unpacks as the pair:

        >>> u, m = NetworkSolveResult(U=u_array, M=m_array)
    """

    U: NDArray
    M: NDArray
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        """Refuse two arrays of different shapes."""
        if self.U.shape != self.M.shape:
            raise ValueError(f"U and M shapes must match: U{self.U.shape} vs M{self.M.shape}")

        if self.metadata is None:
            self.metadata = {}

    def __iter__(self):
        """U, then M."""
        yield self.U
        yield self.M

    def __len__(self):
        """2, as the pair (U, M)."""
        return 2

    def __getitem__(self, index):
        """As the pair (U, M)."""
        tuple_representation = (self.U, self.M)
        return tuple_representation[index]
