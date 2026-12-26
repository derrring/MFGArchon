"""
Protocols for adjoint-capable solvers.

Two approaches for adjoint consistency in MFG coupling:

1. **Scheme pairing**: Use matched HJB/FP schemes (gradient_upwind + divergence_upwind). Default and simplest
   approach.

2. **True adjoint via Jacobian transpose**: Build the linearized HJB operator (Jacobian) and transpose it to get the
   FP operator. Correct for arbitrary Hamiltonians, not just quadratic H = (c/2)|p|^2. Requires class-based
   Hamiltonian with dp() method.

The transpose of the velocity-based advection matrix is a third candidate, and it is not the FP operator for a
non-symmetric upwind stencil.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from scipy import sparse


@runtime_checkable
class AdjointCapableHJBSolver(Protocol):
    """
    Protocol for HJB solvers that build the velocity-based advection matrix.

    Its transpose is not the FP operator, so no coupling mode reads this protocol. Use scheme pairing (gradient_upwind
    with divergence_upwind) or `LinearizedOperatorCapable`.
    """

    def build_advection_matrix(
        self,
        U: NDArray[np.floating],
        time_index: int | None = None,
    ) -> sparse.csr_matrix:
        """
        Build the advection matrix for a given value function U. Its transpose is not the FP operator.
        """
        ...


@runtime_checkable
class AdjointCapableFPSolver(Protocol):
    """
    Protocol for FP solvers that take one step with an externally supplied advection operator.

    It is the FP half of what ``BlockIterator(adjoint_mode="jacobian_transpose")`` requires at construction: each step
    hands ``solve_fp_step_adjoint_mode`` the transpose of the HJB's linearised operator, not that of
    ``build_advection_matrix``.
    """

    def solve_fp_step_adjoint_mode(
        self,
        m_current: NDArray[np.floating],
        A_advection_T: sparse.csr_matrix,
        volatility: float | NDArray[np.floating] | None = None,
        time: float = 0.0,
        volatility_kind: str | None = None,
    ) -> NDArray[np.floating]:
        """
        Solve one FP timestep with an externally supplied, transposed advection operator.

        ``BlockIterator`` passes the transposed linearised HJB operator.
        """
        ...


@runtime_checkable
class LinearizedOperatorCapable(Protocol):
    """
    Protocol for HJB solvers that support true adjoint mode.

    Solvers implementing this protocol can build the linearized HJB operator
    (Jacobian) whose transpose gives the correct FP advection operator for
    arbitrary Hamiltonians.
    """

    def build_linearized_operator(
        self,
        U: NDArray[np.floating],
        M: NDArray[np.floating],
        time: float = 0.0,
    ) -> sparse.csr_matrix:
        """
        Build the linearized HJB advection operator.

        Returns A_adv[i,j] = (dH/dp)_i * (dp_i/dU_j).
        Transpose A_adv^T is the correct FP advection operator.
        """
        ...


def validate_scheme_pairing(hjb_solver: object, fp_solver: object) -> tuple[bool, str | None]:
    """
    Validate that HJB and FP solvers use mathematically compatible schemes.

    The FP divergence scheme must match the HJB gradient scheme.

    Args:
        hjb_solver: HJB solver instance
        fp_solver: FP solver instance

    Returns:
        Tuple of (is_valid, error_message)
        - is_valid: True if schemes are correctly paired
        - error_message: None if valid, otherwise describes the issue

    Example:
        >>> is_valid, error = validate_scheme_pairing(hjb_solver, fp_solver)
        >>> if not is_valid:
        ...     raise ValueError(error)

    Valid Pairings:
        - gradient_upwind + divergence_upwind (stability-first)
        - gradient_centered + divergence_centered (accuracy-first)
    """
    valid_pairs = {
        "gradient_upwind": "divergence_upwind",
        "gradient_centered": "divergence_centered",
    }

    hjb_scheme = getattr(hjb_solver, "advection_scheme", None)
    fp_scheme = getattr(fp_solver, "advection_scheme", None)

    if hjb_scheme is None:
        return False, f"HJB solver {type(hjb_solver).__name__} has no advection_scheme attribute"

    if fp_scheme is None:
        return False, f"FP solver {type(fp_solver).__name__} has no advection_scheme attribute"

    expected_fp_scheme = valid_pairs.get(hjb_scheme)
    if expected_fp_scheme is None:
        return False, f"Unknown HJB scheme: {hjb_scheme}. Expected one of {list(valid_pairs.keys())}"

    if fp_scheme != expected_fp_scheme:
        return False, (
            f"Scheme mismatch: HJB uses '{hjb_scheme}' but FP uses '{fp_scheme}'. "
            f"Expected FP to use '{expected_fp_scheme}' for correct adjoint structure."
        )

    return True, None
