"""
Adjoint consistency utilities for numerical PDE solvers.

The transpose of the HJB's velocity-based gradient matrix is not the FP operator. Discrete adjoint consistency comes
from **scheme pairing**:
- HJB: gradient_upwind → FP: divergence_upwind
- HJB: gradient_centered → FP: divergence_centered

The divergence schemes implement the correct Jacobian transpose structure
from Achdou's structure-preserving discretization.

This module provides:
1. **Scheme validation**: Verify correct HJB-FP scheme pairing
2. **Operators**: Matrix building utilities for custom solvers
3. **Verification**: Tools to check discrete relationships

Usage:
------
    from mfgarchon.alg.numerical.adjoint import (
        # Scheme pairing validation
        validate_scheme_pairing,

        # Verification
        verify_discrete_adjoint,
        verify_duality,

        # Diagnostics
        diagnose_adjoint_error,
        AdjointDiagnosticReport,
    )

    # Validate the scheme pairing
    is_valid, error = validate_scheme_pairing(hjb_solver, fp_solver)
    if not is_valid:
        raise ValueError(error)
"""

# Diagnostics (error localization and recommendations)
from .diagnostics import (
    AdjointDiagnosticReport,
    BoundaryErrorInfo,
    ErrorSeverity,
    ErrorSource,
    diagnose_adjoint_error,
)

# Operators (adjoint-consistent operator construction)
from .operators import (
    OperatorConfig,
    # Primitive implementations (for direct use)
    build_advection_matrix_1d,
    # Geometry-aware factories (preferred API)
    build_advection_matrix_from_geometry,
    build_diffusion_matrix,
    build_diffusion_matrix_1d,
    build_diffusion_matrix_2d,
    build_diffusion_matrix_from_geometry,
    # Verification utilities
    check_operator_adjoint,
    make_operator_adjoint,
    verify_operator_splitting_adjoint,
)

# Protocols (for solver integration)
from .protocols import (
    # One step with a supplied advection operator, and the velocity-based matrix
    AdjointCapableFPSolver,
    AdjointCapableHJBSolver,
    # True adjoint via Jacobian
    LinearizedOperatorCapable,
    # Scheme pairing validation
    validate_scheme_pairing,
)

# Verification (adjoint checking)
from .verification import (
    AdjointVerificationResult,
    DualityVerificationResult,
    compute_adjoint_error_profile,
    verify_discrete_adjoint,
    verify_duality,
)

__all__ = [
    # Operators - Geometry-aware (preferred)
    "build_diffusion_matrix_from_geometry",
    "build_advection_matrix_from_geometry",
    # Operators - Primitive implementations
    "build_diffusion_matrix",
    "build_diffusion_matrix_1d",
    "build_diffusion_matrix_2d",
    "build_advection_matrix_1d",
    "check_operator_adjoint",
    "make_operator_adjoint",
    "verify_operator_splitting_adjoint",
    "OperatorConfig",
    # Verification
    "verify_discrete_adjoint",
    "verify_duality",
    "compute_adjoint_error_profile",
    "AdjointVerificationResult",
    "DualityVerificationResult",
    # Diagnostics
    "diagnose_adjoint_error",
    "AdjointDiagnosticReport",
    "BoundaryErrorInfo",
    "ErrorSource",
    "ErrorSeverity",
    # Protocols: one step with a supplied advection operator, and the velocity-based matrix
    "AdjointCapableHJBSolver",
    "AdjointCapableFPSolver",
    # Protocols: scheme pairing
    "validate_scheme_pairing",
    # True adjoint via Jacobian
    "LinearizedOperatorCapable",
]
