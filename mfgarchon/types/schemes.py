"""The numerical schemes that ``problem.solve(scheme=)`` takes, and the two that ``problem.solve()`` takes by itself."""

from __future__ import annotations

from enum import Enum


class NumericalScheme(Enum):
    """
    A pair of discretizations, one for the HJB equation and one for the FP equation, that ``problem.solve(scheme=)``
    solves with.

    ``problem.solve()`` takes `GRID_DEFAULT` or `MESH_DEFAULT`. Every other member is experimental
    (`is_experimental`). What each member accepts, and its known limits, are in docs/user/numerical_methods.md.

    Example:
        >>> from mfgarchon import MFGProblem, NumericalScheme
        >>> problem = MFGProblem(...)
        >>> result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)
    """

    # Upwind finite differences for both equations
    FDM_UPWIND = "fdm_upwind"
    # FDM_UPWIND's HJB half, with centred differences for the FP equation
    FDM_CENTERED = "fdm_centered"
    # Semi-Lagrangian: the value is interpolated at the foot of a characteristic, and the mass deposited at its end.
    # SL_CUBIC interpolates the value by cubics; both deposit the mass linearly
    SL_LINEAR = "sl_linear"
    SL_CUBIC = "sl_cubic"
    # Lagrange finite elements of order 1 and 2 on a mesh. FEM_P2 needs nodes at the edge midpoints, which Mesh2D does
    # not build
    FEM_P1 = "fem_p1"
    FEM_P2 = "fem_p2"
    # Generalized finite differences on scattered points. Refused: the FP half is withdrawn (#2583)
    GFDM = "gfdm"
    # Galerkin on a moving least-squares basis over scattered points. Refused: a scheme cannot pass the points (#2569)
    MESHLESS_GALERKIN = "meshless_galerkin"
    # FDM_UPWIND's HJB half, with finite volumes for the FP equation: an upwind flux, or a minmod-limited MUSCL one
    FVM_UPWIND = "fvm_upwind"
    FVM_MUSCL = "fvm_muscl"

    def __str__(self) -> str:
        """The member's value."""
        return self.value

    def is_discrete_dual(self) -> bool:
        """True for every member but GFDM. It reads no operator: the halves of FDM_CENTERED (#1866) and of the FEM
        members (#3083), among others, are not each other's transpose.
        """
        return self is not NumericalScheme.GFDM

    def requires_renormalization(self) -> bool:
        """The negation of `is_discrete_dual`. The library renormalizes no density."""
        return not self.is_discrete_dual()

    @property
    def is_experimental(self) -> bool:
        """
        Whether this is not a scheme that ``problem.solve()`` takes by itself.

        Example:
            >>> NumericalScheme.SL_LINEAR.is_experimental
            True
            >>> NumericalScheme.FDM_UPWIND.is_experimental
            False
        """
        return self not in (GRID_DEFAULT, MESH_DEFAULT)


#: What ``problem.solve()`` takes on an unstructured mesh
MESH_DEFAULT = NumericalScheme.FEM_P1
#: What ``problem.solve()`` takes on every other geometry
GRID_DEFAULT = NumericalScheme.FDM_UPWIND
