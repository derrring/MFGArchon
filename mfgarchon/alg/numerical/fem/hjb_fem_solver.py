"""
Finite Element Method (FEM) solver for the HJB equation on unstructured meshes.

Thin scikit-fem backend over the backend-agnostic ``WeakFormHJBSolver``: this
class supplies the mesh + Lagrange discretization (``FEMDiscretization``) and the
scikit-fem boundary-condition strategy; the implicit-Euler time stepping, the
(semismooth) Newton iteration and the Picard linearization live in the base class.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.weak_form_hjb_solver import WeakFormHJBSolver
from mfgarchon.geometry.boundary import BCType
from mfgarchon.utils.mfg_logging import get_logger

from .discretization import FEMDiscretization, LumpedMassPointMeasure
from .mesh_adapter import meshdata_to_skfem

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure

logger = get_logger(__name__)


class HJBFEMSolver(WeakFormHJBSolver):
    """FEM (mesh + Lagrange) HJB solver. ``order=2`` is experimental (docs/user/numerical_methods.md).

    Uses Lagrange elements of degree ``order``, 1 or 2. Each time step is solved by semismooth Newton. ``use_newton=False``
    takes ``H`` at the previous coupling iterate's gradient instead: one linear solve a step, and no solution of its own
    outside a coupled solve. Both are inherited from ``WeakFormHJBSolver``.

    Example:
        >>> from mfgarchon.alg.numerical.fem import HJBFEMSolver
        >>> solver = HJBFEMSolver(problem)
        >>> U = solver.solve_hjb_system(M_density, U_terminal)
    """

    _scheme_family = SchemeFamily.FEM

    #: What `fem/bc_adapter.py:apply_bc_to_fem_system` actually branches on: DIRICHLET condenses,
    #: NEUMANN/NO_FLUX/REFLECTING are the natural BC, ROBIN augments the operator. The EXTRAPOLATION_* pair is refused
    #: there, and declaring the set refuses it at construction.
    _SUPPORTED_BC_TYPES: frozenset = frozenset(
        {BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX, BCType.REFLECTING, BCType.ROBIN}
    )

    def __init__(self, problem: MFGProblem, order: int = 1, use_newton: bool = True) -> None:
        # A geometry with no `mesh_data` attribute (a TensorProductGrid) and one whose mesh is not generated yet (None)
        mesh_data = getattr(problem.geometry, "mesh_data", None)
        if mesh_data is None:
            raise ValueError(
                "HJBFEMSolver requires an unstructured mesh geometry with mesh_data (Mesh2D / Mesh3D); "
                f"got {type(problem.geometry).__name__}. A structured grid has no mesh — build a "
                "Mesh2D / Mesh3D, or use an FDM / FVM / GFDM solver for a TensorProductGrid."
            )
        self._skfem_mesh = meshdata_to_skfem(mesh_data)
        self._mesh_data = mesh_data
        self.order = order  # read by _coupling_point_measure, which super().__init__ calls
        from .assembly import create_basis

        self._basis = create_basis(self._skfem_mesh, order=order)
        # Consistent-mass gradient recovery: set before super().__init__ so that _build_gradient_operators (called
        # lazily on first solve) sees them defined.
        self._use_consistent_mass: bool = False
        self._M_lu: Any | None = None  # scipy factorized(M) callable, where the lumped mass is not positive
        super().__init__(problem, FEMDiscretization(self._basis), use_newton=use_newton)
        # `_SUPPORTED_BC_TYPES` refuses nothing unless this gate is called.
        self._validate_bc_support(self.get_boundary_conditions())
        self.hjb_method_name = "FEM"
        logger.info(
            f"HJBFEMSolver initialized: {self._n_dof} DOFs, {self._skfem_mesh.t.shape[1]} elements, order={order}"
        )

    def _validate_bc_support(self, bc: Any) -> None:
        """The base checks, and what the FEM adapter would misread in silence (`refuse_what_fem_cannot_impose`)."""
        super()._validate_bc_support(bc)
        from .bc_adapter import refuse_what_fem_cannot_impose

        refuse_what_fem_cannot_impose(self._basis, bc, type(self).__name__)

    @property
    def basis(self):
        """scikit-fem Basis object."""
        return self._basis

    def _coupling_point_measure(self) -> LumpedMassPointMeasure:
        """P1's dofs, the mesh's vertices in its order, with the mesh's own measure at them as their weights
        (``MeshData.nodal_measure``): the integral of each vertex's basis function, on the domain whose measure is
        the sum of the element volumes. It equals the row sums of P1's consistent mass matrix where no cell's fold
        reaches one of FEM's quadrature points (#3172). ``Model.coupling_cost`` and ``Model.terminal_coupling`` bind
        on it.

        A mesh declares no periodic axis (``periodic_axes``), so the domain this measure integrates over has none,
        which the direct quadrature of an interaction cost, Euclidean differences of the points, would not see. Order
        2 is refused (#1642).
        """
        if self.order != 1:
            reason = {
                "triangle": "On triangles P2's consistent-mass row sums are zero at the vertices, since integral of "
                "lambda (2 lambda - 1) over a triangle is 0, so they are no positive quadrature. ",
                "tetrahedron": "On tetrahedra P2's consistent-mass row sums are negative at the vertices, so they are "
                "no positive quadrature. ",
            }.get(self._mesh_data.element_type, "")
            raise NotImplementedError(
                f"HJBFEMSolver(order={self.order}) binds Model(coupling_cost=...) and Model(terminal_coupling=...) "
                f"on P1 only (#1642 stage 1b-2). {reason}Solve with order=1."
            )
        # An order-2 mesh lists its edge midpoints after its vertices, and P1 has no dof there.
        weights = self._mesh_data.nodal_measure()[: self._disc.n_dof]
        domain_measure = float(np.sum(self._mesh_data.compute_element_volumes()))
        return LumpedMassPointMeasure(self._disc.dof_coordinates, weights, domain_measure)

    @cached_property
    def _stop_measure(self) -> SpatialMeasure:
        """P1's dofs are the mesh's vertices, so the stop reads the problem's own measure. A mesh that lists edge
        midpoints too has more nodes than P1 has dofs; the base's point average serves there, and at order 2."""
        measure = self.problem.spatial_measure()
        return measure if measure.weights.shape == (self._n_dof,) else super()._stop_measure

    # --- Consistent-mass gradient recovery ---------------------------------------
    def _build_gradient_operators(self) -> None:
        """Override: a consistent-mass L2 projection where the lumped mass is not positive.

        The base class divides by the row sums of the mass matrix. At a P2 vertex the shape function
        ``lambda(2 lambda - 1)`` integrates to 0 over a triangle and to a negative value over a tetrahedron, so its
        row sum is no divisor. There ``M g_d = R_d u`` is solved at each gradient evaluation, with one sparse LU
        factorisation of the consistent mass matrix M. Where every row sum is positive, as for P1, the base class's
        diagonal path is used.
        """
        if self._G_grad is not None:
            return
        M_lumped = np.asarray(self._M.sum(axis=1)).ravel()
        m_min, m_max = float(M_lumped.min()), float(M_lumped.max())
        if m_min < 1e-12 * m_max:
            # Factorise once; a gradient evaluation then solves M g_d = R_d u.
            self._M_lu = factorized(self._M.tocsc())
            # _G_grad must be non-None to signal "operators built" (base-class guard).
            # Entries are None (sentinels); _apply_gradient_operator uses _M_lu + _R_grad.
            self._G_grad = [None] * len(self._R_grad)
            self._use_consistent_mass = True
            self._M_lumped_inv = None
            logger.info(
                "P2+ FEM: consistent-mass L2 projection for nodal gradient recovery "
                f"(min lumped mass {m_min:.3e}, max {m_max:.3e}; Issue #1252)"
            )
        else:
            super()._build_gradient_operators()

    def _apply_gradient_operator(self, d: int, u: NDArray) -> NDArray:
        """Solve M g_d = R_d u with the precomputed LU where `_build_gradient_operators` chose the consistent mass;
        elsewhere the base class's lumped-diagonal path.
        """
        if self._use_consistent_mass:
            return self._M_lu(self._R_grad[d] @ u)
        return super()._apply_gradient_operator(d, u)

    def _hamiltonian_jacobian_term(self, dH_dp_d: NDArray, d: int) -> sparse.csr_matrix:
        """Inexact Newton Jacobian for the consistent-mass path.

        The exact Jacobian term is ``M @ diag(dH/dp_d) @ M^{-1} @ R_d``. Forming ``M^{-1} @ R_d`` as a dense matrix
        is O(N^2).

        Approximation used here: ``diag(dH/dp_d) @ R_d`` (drops the ``M @ ... @ M^{-1}`` wrapping). The residual
        ``F(U) = ... + M H(M^{-1} R_d U)`` uses the full consistent-mass gradient, so a converged step solves the
        same equation; the convergence is not quadratic, and the iteration can diverge for a cheap control.

        On the lumped path: the base-class exact term ``M @ diag(dH/dp_d) @ G_d`` is used.
        """
        if self._use_consistent_mass:
            return sparse.diags(dH_dp_d) @ self._R_grad[d]
        return super()._hamiltonian_jacobian_term(dH_dp_d, d)

    # --- scikit-fem boundary-condition strategy -------------------------------
    def _is_pure_neumann(self) -> bool:
        from .bc_adapter import is_pure_neumann

        return is_pure_neumann(self._skfem_mesh, self._bc)

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        from .bc_adapter import get_dirichlet_dofs_and_values

        return get_dirichlet_dofs_and_values(self._basis, self._bc, t=t)

    def _apply_bc_to_system(
        self, matrix: sparse.csr_matrix, rhs: NDArray, homogeneous: bool = False, t: float | None = None
    ) -> tuple[sparse.csr_matrix, NDArray]:
        from .bc_adapter import apply_bc_to_fem_system

        return apply_bc_to_fem_system(matrix, rhs, self._basis, self._bc, homogeneous=homogeneous, t=t)

    def _robin_operator_terms(self, D: float):
        """Robin boundary operator augmentation: the D-scaled boundary mass ``D*(alpha/beta)*int_dOmega phi_i phi_j``,
        lumped on P1 as the time mass is (folded into ``M_t/dt + D*K``, M_t the time mass), and load
        ``D*(1/beta)*int_dOmega g phi_i`` (added to each RHS), assembled over the Robin facets via
        ``skfem.FacetBasis``. ``(None, None)`` when no Robin segment is present.

        ``natural_bc="gradient"``: the HJB weak form integrates only ``-D*Delta u`` by parts (H is a mass term, not a
        divergence), so the boundary term it leaves is ``-D*du/dn`` and its natural condition constrains the
        GRADIENT. That is what makes ``NEUMANN(g)`` assemblable here as ``ROBIN(alpha=0, beta=1, g)`` -- and it is
        why ``FPFEMSolver`` cannot do the same."""
        from .bc_adapter import assemble_robin_terms

        return assemble_robin_terms(self._basis, self._bc, D, natural_bc="gradient", lump=self._disc.lumps_mass)
