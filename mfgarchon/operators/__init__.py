"""
Operator Framework for MFGarchon.

This module provides mathematical operators for PDE solving:

Organization:
    differential/     - Differential operators (gradient, laplacian, divergence, advection)
    integro_diff/     - Integro-differential (non-local PDE) operators: Levy jumps, graphon
    interaction/      - Spatial agent-agent game coupling: convolution F[m]=K*m,
                        kernel zoo, energy functionals with analytic Lions derivatives
    interpolation/    - Interpolation and projection operators
    level_set/        - Level set evolution, reinitialization and curvature
    stencils/         - Low-level finite difference stencils
    reconstruction/   - High-order reconstruction strategies (WENO, ENO)

Non-local taxonomy (two distinct subpackages):
    integro_diff/  - non-local *PDE structure* (jump-diffusion, graphon networks)
    interaction/   - non-local *game coupling* F[m](x) = integral K(x-y) m(y) dy
                     (Issue #1023; towel-on-the-beach ring/bimodal equilibria)

Conceptual Hierarchy:
    Stencils (fixed coefficients) -> Reconstruction (adaptive) -> Differential Operators

LinearOperator Classes:
    All differential operators implement scipy.sparse.linalg.LinearOperator interface:
    - Matrix-vector product: L @ u_flat, the linear part: L(u) adds L.boundary_term, from nonzero boundary values
    - Callable interface: L(u) (preserves field shape)
    - Operator algebra: L1 + L2, alpha * L, L1 @ L2, of the linear parts
    - Iterative solvers: gmres(L, b), cg(L, b)

Usage:
    >>> from mfgarchon.operators import LaplacianOperator, PartialDerivOperator
    >>> L = LaplacianOperator(spacings=[0.1, 0.1], field_shape=(50, 50), bc=bc)
    >>> Lu = L(u)
    >>>
    >>> # Partial derivative
    >>> d_dx = PartialDerivOperator(direction=0, spacings=[0.1, 0.1], field_shape=(50, 50))
    >>> du_dx = d_dx(u)

Created: 2026-01-24 (Operator module separation from geometry)
"""

# Differential operators
from mfgarchon.operators.differential import (
    AdvectionOperator,
    DivergenceOperator,
    InterfaceJumpOperator,
    LaplacianOperator,
    PartialDerivOperator,
    advection_operator,
    divergence_operator,
    gradient_operator,
    laplacian_operator,
)

# Interpolation operators
from mfgarchon.operators.interpolation import (
    GeometryProjector,
    InterpolationOperator,
    ProjectionRegistry,
)

# Reconstruction strategies
from mfgarchon.operators.reconstruction import (
    compute_weno5_derivative_1d,
    compute_weno5_godunov_upwind_1d,
)

# Low-level stencils
from mfgarchon.operators.stencils import (
    gradient_backward,
    gradient_central,
    gradient_forward,
    gradient_upwind,
    laplacian_stencil_1d,
    laplacian_stencil_nd,
    upwind_momentum,
    upwind_momentum_derivatives,
)

__all__ = [
    # Differential operators
    "LaplacianOperator",
    "PartialDerivOperator",
    "DivergenceOperator",
    "AdvectionOperator",
    "InterfaceJumpOperator",
    "laplacian_operator",
    "gradient_operator",
    "divergence_operator",
    "advection_operator",
    # Interpolation
    "InterpolationOperator",
    "GeometryProjector",
    "ProjectionRegistry",
    # Reconstruction
    "compute_weno5_derivative_1d",
    "compute_weno5_godunov_upwind_1d",
    # Stencils (low-level)
    "gradient_central",
    "gradient_forward",
    "gradient_backward",
    "gradient_upwind",
    "upwind_momentum",
    "upwind_momentum_derivatives",
    "laplacian_stencil_1d",
    "laplacian_stencil_nd",
]
