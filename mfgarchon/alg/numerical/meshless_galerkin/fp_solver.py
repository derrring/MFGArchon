"""
Meshless Galerkin (MLS) Fokker-Planck solver.

Thin subclass over ``WeakFormFPSolver`` on a scattered collocation cloud. Forward
time stepping and mass-conserving structure are inherited; this class supplies the
discretization, Neumann BC, and the advection matrix.

``delta`` is an absolute support radius, in the domain's units, not a multiple of the cloud's spacing. Refining the
cloud under a fixed ``delta`` widens each shape function's support in nodes, so it is not a convergence ladder;
refine with ``delta`` proportional to the spacing (#3057's oracle cells use ``delta = 4h``). The default 0.1 is 4h
on a 41-node cloud of [0, 1]. On a 21-node one it is 2h, and a Dirichlet wall point then has too few weighted nodes
for its MLS solve (#1485).

Advection is single-sourced from the Hamiltonian's optimal-control primitive
(Issue #1528): the velocity alpha* = H.optimal_control(t, x, p, m) is recovered at
the nodes via the mass-lumped gradient projection and assembled with the protocol's
advection. This is the same primitive the paired HJB Newton advection reads, so
A_FP = A_HJB^T is preserved. It supersedes the former weak-form-family convention
(option b, the hand-coded scalar v = -coupling * grad(U)), which cannot represent
alpha* for a regularized control cost. (Routing them end-to-end is #1528
Phase 1; `_build_advection` still gates those cases behind `assert_quadratic_drift`.)

Boundary conditions: Neumann / no-flux (mass-conserving reflecting wall) and
absorbing ``m = 0`` on Dirichlet faces via symmetric Nitsche (#1138). The Nitsche
block is IDENTICAL to the HJB solver's (it is symmetric, hence its own transpose),
so the Type-A duality ``A_FP = A_HJB^T`` is preserved on the diffusion + Nitsche
block; mass leaves through ``Gamma_D`` (do not renormalize under absorbing). Only
the homogeneous case ``m = 0`` is supported. NOTE the advection operator carries no
boundary term, so ``Gamma_D`` is diffusively absorbing but advectively reflecting
(rigorous for ``b.n = 0`` on ``Gamma_D``); see ``nitsche.py``.

Issue #1131 Phase 2; Nitsche absorbing #1138.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.meshless_galerkin.discretization import discretization_from_cloud
from mfgarchon.alg.numerical.meshless_galerkin.nitsche import refuse_what_nitsche_cannot_place
from mfgarchon.alg.numerical.meshless_galerkin.pairing import checked_streamline_diffusion_scale
from mfgarchon.alg.numerical.weak_form_fp_solver import WeakFormFPSolver
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.types.callable_protocols import coordinate_tuple
from mfgarchon.utils.pde_coefficients import assert_quadratic_drift

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.boundary import BoundaryConditions


class MeshlessGalerkinFPSolver(WeakFormFPSolver):
    """Fokker-Planck on a scattered point cloud via Galerkin MLS (Type-A discrete duality). Experimental: its limits
    are stated in docs/user/CONVENTIONS.md, "The meshless Galerkin pair is experimental"."""

    _scheme_family = SchemeFamily.MESHLESS_GALERKIN
    _negative_density_note = (
        "These are MLS coefficients, not the density at a point (#2672). What has cleared one: "
        "streamline_diffusion_scale = 1.0 on a line at D = 0.01, v = 1, dt = 1e-2; in 2-D at the same values it has not."
    )

    # No-flux, homogeneous Neumann and reflecting are the natural condition; DIRICHLET is an absorbing
    # wall (m = 0) imposed by Nitsche. A Dirichlet value on the shared BC is the HJB's exit cost and is
    # not this solver's to impose (#2512, convention row 5); one in its own BC is refused
    # (`_validate_bc_support`). Undeclared, the gate returned early: neumann_bc(value=1) solved
    # identically to no-flux (#2512 S4).
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN, BCType.REFLECTING, BCType.DIRICHLET})
    honors_inhomogeneous_neumann: bool = False

    def __init__(
        self,
        problem: MFGProblem,
        collocation_points: NDArray,
        delta: float = 0.1,
        degree: int = 2,
        n_gauss: int = 4,
        backend: str = "numpy",
        domain: Callable[..., Any] | None = None,
        nitsche_penalty: float = 20.0,
        streamline_diffusion_scale: float = 0.0,
        boundary_conditions: BoundaryConditions | None = None,
    ) -> None:
        """``boundary_conditions``, if given, is the FP's own BC (#2532). It adds no wall this solver lacks:
        NO_FLUX, REFLECTING and an absorbing DIRICHLET(0) solve as the shared route does, and a DIRICHLET
        with a value, a NEUMANN and a ROBIN are refused."""
        disc = discretization_from_cloud(collocation_points, delta, degree, n_gauss, backend, domain=domain)
        super().__init__(problem, disc, boundary_conditions=boundary_conditions)
        refuse_what_nitsche_cannot_place(self._bc, self._disc.dim, problem.geometry)
        self._G_grad: list[sparse.csr_matrix] | None = None
        self._n_gauss = n_gauss
        self._nitsche_penalty = nitsche_penalty
        self._nitsche_cache: tuple | None = None
        self._nitsche_cache_D: float | None = None
        # SUPG streamline-diffusion strength on the advection (Issue #1145, Bug B); 0 = off
        # (default), 1 = canonical SUPG. A coupled solve refuses a pair whose two values differ
        # (`pairing.pair_mismatch`, #3080).
        self._sd_scale = checked_streamline_diffusion_scale(streamline_diffusion_scale, "MeshlessGalerkinFPSolver")

    def _validate_bc_support(self, bc: object) -> None:
        """The base check, and a DIRICHLET whose value is not provably zero refused.

        Only this solver's own BC can carry one, since the shared view drops a Dirichlet value. There it
        would be a prescribed density m = g, which Nitsche's data load could impose, but no oracle checks a
        meshless density, so the explicit route stops at the walls the shared one gives (#2581, A-4).
        """
        super()._validate_bc_support(bc)
        from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

        if values := describe_inhomogeneous_bc_data(bc, bc_types={BCType.DIRICHLET}):
            raise NotImplementedError(
                f"MeshlessGalerkinFPSolver: a DIRICHLET boundary condition with a value that is not zero "
                f"({', '.join(map(str, values))}) would be a prescribed density m = g, which this solver does "
                "not impose: no oracle checks a meshless density yet (#2581, A-4). Its Dirichlet wall is the "
                "absorbing exit, m = 0: pass the value as 0, or use FPFEMSolver or FPFDMSolver for m = g."
            )

    def _gradient_operators(self) -> list[sparse.csr_matrix]:
        # G_d = diag(1/M_lumped) @ R_d : mass-lumped L2 projection of d/dx_d.
        if self._G_grad is None:
            M_lumped = np.array(self._M.sum(axis=1)).ravel()
            # Issue #1486/#1252: fail loud on a near-zero lumped mass instead of the old silent clamp
            # (M_lumped < 1e-15 -> 1e-15). The clamp made 1/M_lumped ~1e15 and multiplied the recovered
            # gradient into garbage, silently. This is the single-source policy the base gradient
            # recovery adopted in #1252 (weak_form_hjb_solver._build_gradient_operators); the meshless
            # FP kept a private copy of the removed clamp. A vanishing MLS row sum means a node whose
            # support barely overlaps the cloud (a degenerate / under-covered cloud).
            m_min, m_max = float(M_lumped.min()), float(M_lumped.max())
            if m_min < 1e-12 * m_max:
                raise np.linalg.LinAlgError(
                    f"Meshless gradient recovery requires strictly positive lumped masses, but the "
                    f"minimum MLS row sum is {m_min:.3e} (max {m_max:.3e}). A near-zero row sum means a "
                    f"node whose support barely overlaps the cloud — densify the cloud or increase the "
                    f"support radius (delta). Silently clamping to 1e-15 would return garbage gradients "
                    f"(#1486/#1252)."
                )
            inv = 1.0 / M_lumped
            self._G_grad = [(sparse.diags(inv) @ R_d).tocsr() for R_d in self._disc.gradient_projection()]
        return self._G_grad

    def _is_pure_neumann(self) -> bool:
        from mfgarchon.alg.numerical.meshless_galerkin.nitsche import places_no_dirichlet_face

        return places_no_dirichlet_face(self._bc, self._disc.dim)

    def _imposes_dirichlet(self) -> bool:
        # Not pure Neumann here means a Dirichlet face is placed (`places_no_dirichlet_face`).
        return not self._is_pure_neumann()

    def _weak_bc_terms(self, D: float):
        """Symmetric Nitsche terms for the FP diffusion block, from the BC this solver holds.

        A shared BC is read through ``fp_view_of_shared_bc`` (the weak-form base), where a
        Dirichlet is an exit with value 0 (#2512, convention row 5), and an explicit one with a
        value is refused (`_validate_bc_support`). So the data load is zero and this returns
        ``(N_nitsche, None)``: absorbing ``m = 0``. The block is the HJB's, so ``A_FP = A_HJB^T``. ``(None, None)`` if
        no Dirichlet face is placed. Cached on ``D``."""
        if self._nitsche_cache is not None and self._nitsche_cache_D == D:
            return self._nitsche_cache
        from mfgarchon.alg.numerical.meshless_galerkin.nitsche import assemble_nitsche_terms

        terms = assemble_nitsche_terms(self._disc, self._bc, D, self._nitsche_penalty, self._n_gauss)
        self._nitsche_cache = terms
        self._nitsche_cache_D = D
        return terms

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        raise NotImplementedError(
            "MeshlessGalerkinFPSolver imposes absorbing (m=0) BC weakly via Nitsche (_weak_bc_terms), "
            "not nodal condensation -- its MLS basis is non-interpolatory. Reaching this hook means an "
            "unsupported BC type (e.g. Robin, or inhomogeneous m=g!=0)."
        )

    def _apply_bc_to_system(
        self, matrix: sparse.csr_matrix, rhs: NDArray, t: float | None = None
    ) -> tuple[sparse.csr_matrix, NDArray]:
        raise NotImplementedError(
            "MeshlessGalerkinFPSolver imposes absorbing (m=0) BC weakly via Nitsche (_weak_bc_terms), "
            "not nodal condensation. Reaching this hook means an unsupported BC type."
        )

    def _build_advection(self, U_n: NDArray, D: float, *, t: float, m_n: NDArray) -> sparse.csr_matrix:
        # Issue #1528 (G-017 single-source, supersedes the #1487/#1420 scalar read): the FP advective
        # drift has ONE owner -- the problem's Hamiltonian optimal-control primitive
        # alpha* = H.optimal_control(t, x, p, m) -- not a hand-coded -fp_drift_coefficient(problem)*grad(U).
        # For a quadratic-MINIMIZE SeparableHamiltonian the owner returns -p/control_cost, which is
        # byte-identical to the old -c*grad(U) for dyadic control_cost (incl. the paper's control_cost=1.0,
        # where alpha* = -grad(U) exactly) and within 1 ULP for non-dyadic control_cost; for
        # regularized costs it is the correct soft-thresholded alpha* that the scalar -c*grad(U)
        # could not represent. This is the SAME primitive the paired HJB Newton advection reads, so
        # A_FP = A_HJB^T is preserved.
        H = getattr(self.problem, "hamiltonian_class", None)
        if H is None:
            raise ValueError(
                "MeshlessGalerkinFPSolver._build_advection needs the problem's Hamiltonian to source the "
                "FP drift alpha* = H.optimal_control(...), but problem.hamiltonian_class is None. Set a "
                "SeparableHamiltonian (e.g. QuadraticControlCost) on the problem's components (Issue #1528: "
                "the FP advective drift is single-sourced from the Hamiltonian optimal-control owner)."
            )
        # Issue #1528 review-nit: this advection routes through H.optimal_control(t, x, p, m), which is
        # single-valued in p ONLY for a SeparableHamiltonian. A non-separable Hamiltonian (e.g.
        # CongestionHamiltonian) has a density/state-dependent optimal control, so calling optimal_control
        # here raised a cryptic TypeError; fail loud with a clear message instead. The gate lives at this
        # velocity-channel call site, NOT in the shared assert_quadratic_drift guard, which must
        # keep no-op'ing for non-separable H. Ordered before the #1542 assert so a non-quadratic Separable still
        # hits the #1542 guard below.
        from mfgarchon.core.hamiltonian import SeparableHamiltonian, checked_control

        if not isinstance(H, SeparableHamiltonian):
            raise NotImplementedError(
                f"FP meshless-Galerkin advection routes the drift through H.optimal_control(t, x, p, m), which "
                f"is single-valued in p only for a SeparableHamiltonian; got {type(H).__name__} (non-separable), "
                f"whose optimal control is density/state-dependent. Provide a SeparableHamiltonian, or supply the "
                f"precomputed optimal-control velocity alpha* through the velocity channel instead "
                f"(Issue #1528 / RFC #1574 Phase 1)."
            )
        # Issue #1528 PR-1 (behavior-neutral): preserve the #1542 fail-loud the removed
        # `fp_drift_coefficient` read carried -- a non-quadratic SeparableHamiltonian has no
        # scalar `-c*grad(U)` form, so raise rather than silently advect H.optimal_control's
        # wrong-sign / wrong-form drift (that capability is Phase 1, not this byte-safe PR).
        assert_quadratic_drift(self.problem, context="FP meshless-Galerkin advection")
        G = self._gradient_operators()
        grad_U = np.column_stack([G_d @ U_n for G_d in G])  # (N, dim) = p at the collocation nodes
        # x, m and t at the collocation nodes: the step's density, one value per node as grad_U is, and the step's
        # time. A subclass's own optimal_control may read them (#2903; docs/user/CONVENTIONS.md, "What the
        # Fokker–Planck solver receives"). Feed the IDENTICAL grad_U the solver already recovered -- that is what
        # preserves byte-identity for the library's own control.
        velocity = checked_control(
            H.optimal_control(
                x=coordinate_tuple(self._disc.dof_coordinates, self._disc.dof_coordinates.shape[1]),
                m=m_n,
                p=grad_U,
                t=t,
            ),
            grad_U,
            reader="MeshlessGalerkinFPSolver",
            source=H,
            m=m_n,
        ).T  # (dim, N): alpha* = -grad(U)/lambda
        # FP weak form (Neumann, integrate by parts): the advection contributes
        # -C_b^T to the implicit operator (M/dt + D K - C_b^T), where
        # C_b[i,j] = integral(phi_i (b . grad phi_j)). The TRANSPOSE is the
        # adjoint-consistency identity A_FP = A_HJB^T and makes the test-function
        # gradient sum to zero (sum_i grad phi_i = 0), so column sums vanish and
        # integral(m) is conserved without renormalization. The MINUS comes from
        # the divergence integration by parts. Issue #1131.
        block = -self._disc.advection(velocity).T
        if self._sd_scale > 0.0:
            # Add the symmetric streamline-diffusion block (Issue #1145, Bug B). It is the
            # IDENTICAL matrix the paired HJB Newton Jacobian adds (same velocity, same D,
            # same scale), so A_FP = A_HJB^T is preserved; S @ 1 = 0 keeps the FP
            # mass-conserving. D is the current solve's (volatility-aware) diffusion.
            block = block + self._disc.streamline_diffusion(velocity, D, c_scale=self._sd_scale)
        return block.tocsr()
