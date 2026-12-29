"""
Finite Element Method (FEM) solver for the Fokker-Planck equation on unstructured
meshes.

Thin scikit-fem backend over the backend-agnostic ``WeakFormFPSolver``: this class
supplies the mesh + Lagrange discretization (``FEMDiscretization``), the scikit-fem
boundary-condition strategy, and the advection matrix built from the exact
quadrature-point gradient of the value function. Forward implicit-Euler stepping
and mass-conserving structure live in the base class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.weak_form_fp_solver import WeakFormFPSolver
from mfgarchon.geometry.boundary import BCType
from mfgarchon.types.callable_protocols import coordinate_tuple
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.pde_coefficients import assert_quadratic_drift

from .discretization import FEMDiscretization
from .mesh_adapter import meshdata_to_skfem

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy import sparse

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.boundary import BoundaryConditions

logger = get_logger(__name__)


class FPFEMSolver(WeakFormFPSolver):
    """FEM (mesh + Lagrange) Fokker-Planck solver. ``order=2`` is experimental (docs/user/numerical_methods.md).

    Mass conservation holds because the assembled operator has zero column sums: the
    diffusion stiffness already does (``sum_i K[i,j] = integral(grad(sum_i phi_i) . grad phi_j)
    = 0`` since ``sum_i phi_i = 1``), and the advection block is assembled as ``-C^T`` (see
    :meth:`_build_advection`) so its column sums vanish too. Forward time stepping is inherited
    from ``WeakFormFPSolver``, with its correction of a P1 step that goes negative or lets mass in at an exit.

    Example:
        >>> from mfgarchon.alg.numerical.fem import FPFEMSolver
        >>> solver = FPFEMSolver(problem)
        >>> M = solver.solve_fp_system(m_initial, U_solution)
    """

    _scheme_family = SchemeFamily.FEM
    _negative_density_note = (
        "A negative source, load, boundary value or initial density can do it on any element, and so can a Robin wall with "
        "alpha/beta < 0 at a large time step. Without them, solve_fp_system on a P1 simplex mesh keeps the density at or "
        "above 0. A step on P2 or Q1, or of adjoint_mode='jacobian_transpose', can go negative at a high cell Peclet "
        "number |v|h/(2D), and on rough data or a coarse mesh at a lower one."
    )

    #: What `fem/bc_adapter.py:apply_bc_to_fem_system` actually branches on: DIRICHLET condenses,
    #: NEUMANN/NO_FLUX/REFLECTING are the natural BC, ROBIN augments the operator, FLUX is a load
    #: (`assemble_flux_load`). The EXTRAPOLATION_* pair is refused there, and declaring the set refuses it at
    #: construction.
    _SUPPORTED_BC_TYPES: frozenset = frozenset(
        {BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX, BCType.REFLECTING, BCType.ROBIN, BCType.FLUX}
    )

    def __init__(
        self, problem: MFGProblem, order: int = 1, boundary_conditions: BoundaryConditions | None = None
    ) -> None:
        """``boundary_conditions``, if given, is the FP's own BC: a DIRICHLET(g) is a prescribed density m = g, a ROBIN
        the FP's total-flux Robin, a FLUX the prescribed flux J.n = q, and a NEUMANN is refused. Without it the
        solver reads the problem's shared BC, where a DIRICHLET is an absorbing exit."""
        # A geometry with no `mesh_data` attribute (a TensorProductGrid) and one whose mesh is not generated yet (None)
        mesh_data = getattr(problem.geometry, "mesh_data", None)
        if mesh_data is None:
            raise ValueError(
                "FPFEMSolver requires an unstructured mesh geometry with mesh_data (Mesh2D / Mesh3D); "
                f"got {type(problem.geometry).__name__}. A structured grid has no mesh — build a "
                "Mesh2D / Mesh3D, or use an FDM / FVM / GFDM solver for a TensorProductGrid."
            )
        self._skfem_mesh = meshdata_to_skfem(mesh_data)
        from .assembly import create_basis

        self._basis = create_basis(self._skfem_mesh, order=order)
        super().__init__(problem, FEMDiscretization(self._basis), boundary_conditions=boundary_conditions)
        # `_SUPPORTED_BC_TYPES` refuses nothing unless this gate is called.
        self._validate_bc_support(self.get_boundary_conditions())
        self.order = order
        logger.info(f"FPFEMSolver initialized: {self._n_dof} DOFs, {self._skfem_mesh.t.shape[1]} elements")

    def _validate_bc_support(self, bc: Any) -> None:
        """The base checks, and what the FEM adapter would misread in silence (`refuse_what_fem_cannot_impose`)."""
        super()._validate_bc_support(bc)
        from .bc_adapter import refuse_what_fem_cannot_impose

        refuse_what_fem_cannot_impose(self._basis, bc, type(self).__name__)

    @property
    def basis(self):
        return self._basis

    # --- scikit-fem boundary-condition strategy -------------------------------
    def _is_pure_neumann(self) -> bool:
        from .bc_adapter import is_pure_neumann

        return is_pure_neumann(self._skfem_mesh, self._bc)

    def _imposes_dirichlet(self) -> bool:
        from .bc_adapter import has_dirichlet_dofs

        return has_dirichlet_dofs(self._basis, self._bc)

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        from .bc_adapter import get_dirichlet_dofs_and_values

        return get_dirichlet_dofs_and_values(self._basis, self._bc, t=t)

    def _exit_of(self, dofs: NDArray) -> NDArray:
        # The element table and not the mass matrix, whose entry between an end and the middle of a P2 triangle's edge is 0.
        members = self._basis.element_dofs
        elements = np.broadcast_to(np.arange(members.shape[1]), members.shape)
        on = csr_matrix((np.ones(members.size), (members.ravel(), elements.ravel())))[dofs]
        return connected_components(on @ on.T, directed=False)[1]

    def prescribed_density(self, level: int) -> tuple[NDArray, NDArray] | None:
        """The dofs the step condenses at level ``level`` and their values at t_level: `_dirichlet_dofs_and_values`, the
        read the step writes them from (`WeakFormFPSolver.solve_fp_system`, its condensing branch). None when the BC
        is pure Neumann, where the step condenses nothing, or condenses no dof."""
        if self._is_pure_neumann():
            return None
        dofs, values = self._dirichlet_dofs_and_values(level * self.problem.dt)
        if dofs.size == 0:
            return None
        return dofs, values

    def _flux_load(self, t: float | None) -> NDArray | None:
        """The prescribed flux's load at ``t`` (`assemble_flux_load`), or None when no facet is FLUX."""
        from .bc_adapter import assemble_flux_load

        return assemble_flux_load(self._basis, self._bc, t)

    #: This solver's natural boundary condition is the total flux ``J.n = 0``, not ``dm/dn = 0``, because
    #: ``_build_advection`` never integrates ``div(v m)`` by parts onto the facets. So it cannot express ``dm/dn = g``.
    #: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared NEUMANN(g != 0) and an explicit NEUMANN.
    honors_inhomogeneous_neumann = False

    def _robin_operator_terms(self, D: float):
        """Robin boundary operator augmentation: the FP's total-flux Robin ``J.n = (D/beta)(alpha*m - g)``.

        The term is the symmetric boundary mass ``D*(alpha/beta)*int_dOmega phi_i phi_j``, lumped on P1 as the time
        mass is, plus the boundary load ``D*(1/beta)*int_dOmega g phi_i``. This weak form integrates the whole flux
        ``J = v m - D grad m`` by parts and leaves ``J.n`` on the boundary, so the term imposes
        ``alpha*m - (beta/D)*J.n = g``, not ``alpha*m + beta*dm/dn = g``. The boundary mass is the HJB Robin term's,
        so ``A_FP = A_HJB^T`` is preserved for the diffusion+Robin block. Assembled via ``skfem.FacetBasis``;
        ``(None, None)`` when no Robin segment is present.

        ``natural_bc="flux"``: a ``NEUMANN(g)`` would mean ``dm/dn = g``, which this weak form cannot impose, so it
        is refused rather than assembled: adding ``D*int g phi`` would impose ``J.n = -D*g``. That is what
        ``ROBIN(alpha=0, beta=1, g)`` imposes.

        Only an explicit ROBIN reaches this: a shared one is the HJB's, refused at the FP."""
        from .bc_adapter import assemble_robin_terms

        return assemble_robin_terms(self._basis, self._bc, D, natural_bc="flux", lump=self._disc.lumps_mass)

    # --- advection from drift via exact quadrature-point gradient of U --------
    def _build_advection(self, U_n: NDArray, D: float = 0.0, *, t: float, m_n: NDArray) -> sparse.csr_matrix:
        r"""Assemble the mass-conserving FP advection block for drift $v = \alpha^* = H.\text{optimal\_control}(\nabla U_n)$.

        The raw convective form $C_{ij} = \int \phi_i\,(v\cdot\nabla\phi_j)\,dx$ (gradient on the TRIAL function)
        does NOT conserve mass: its column sums are $\sum_i C_{ij} = \int (v\cdot\nabla\phi_j)\,dx \ne 0$.
        Integrating $\text{div}(v\,m)$ by parts moves the gradient onto the test function, giving the operator
        $-C^{\top}$, whose column sums vanish ($\sum_i (-C^\top)_{ij} = -\int (v\cdot\nabla\phi_j)\sum_i\phi_i = 0$
        since $\sum_i \phi_i = 1$). It is not the transpose of the paired HJB's drift block (#3083).

        ``D`` (the current diffusion coefficient) is part of the base contract but unused by
        FEM, which adds no diffusion-scaled stabilization term."""
        import skfem
        from skfem import BilinearForm

        dim = self._skfem_mesh.p.shape[0]
        # The drift is the problem's own optimal control, alpha* = H.optimal_control(t, x, p, m), at the quadrature
        # points' gradient.
        H = getattr(self.problem, "hamiltonian_class", None)
        if H is None:
            raise ValueError(
                "FPFEMSolver._build_advection needs the problem's Hamiltonian to source the FP drift "
                "alpha* = H.optimal_control(...), but problem.hamiltonian_class is None. Set a "
                "SeparableHamiltonian (e.g. QuadraticControlCost) on the problem's components (Issue #1528)."
            )
        # A non-separable Hamiltonian's optimal control depends on the density, so it is refused, here and not in
        # assert_quadratic_drift, which passes it.
        from mfgarchon.core.hamiltonian import HEvalState, SeparableHamiltonian, checked_control

        if not isinstance(H, SeparableHamiltonian):
            raise NotImplementedError(
                f"FP FEM advection routes the drift through H.optimal_control(t, x, p, m), which is "
                f"single-valued in p only for a SeparableHamiltonian; got {type(H).__name__} (non-separable), "
                f"whose optimal control is density/state-dependent. Provide a SeparableHamiltonian, or supply the "
                f"precomputed optimal-control velocity alpha* through the velocity channel instead "
                f"(Issue #1528 / RFC #1574 Phase 1)."
            )
        # A SeparableHamiltonian whose control cost is not quadratic is refused.
        assert_quadratic_drift(self.problem, context="FP FEM advection")
        du = self._basis.interpolate(U_n)
        # At the quadrature points: x in the (dim, nelems, nqp) layout of du.grad (= p), and the step's density in that
        # layout without its first axis. A subclass's own optimal_control may read t and m, so the step's own are handed
        # (docs/user/CONVENTIONS.md, "What the Fokker–Planck solver receives").
        x_qp = self._basis.global_coordinates().value
        m_qp = self._basis.interpolate(m_n).value
        alpha = checked_control(
            H.evaluate_optimal_control(
                HEvalState(x=coordinate_tuple(np.moveaxis(x_qp, 0, -1), dim), m=m_qp, p=du.grad, t=t)
            ),
            du.grad,
            reader="FPFEMSolver",
            source=H,
            m=m_qp,
        )

        @BilinearForm
        def advection_form(u, v, w):
            result = 0.0
            for d in range(dim):
                result += alpha[d] * u.grad[d]
            return result * v.value

        c_matrix = skfem.asm(advection_form, self._basis)
        return (-c_matrix.T).tocsr()
