"""
Meshless Galerkin (MLS) HJB solver.

Thin subclass over the backend-agnostic ``WeakFormHJBSolver``: builds a
``MeshlessGalerkinDiscretization`` from a scattered collocation cloud + support
radius ``delta`` (mirroring the ``HJBGFDMSolver(problem, collocation_points,
delta, ...)`` constructor), with interior tensor-Gauss quadrature. Time stepping,
Picard, and Newton are inherited.

``delta`` is an absolute support radius, in the domain's units, not a multiple of the cloud's spacing. Refining the
cloud under a fixed ``delta`` widens each shape function's support in nodes, so it is not a convergence ladder;
refine with ``delta`` proportional to the spacing (#3057's oracle cells use ``delta = 4h``). The default 0.1 is 4h
on a 41-node cloud of [0, 1]. On a 21-node one it is 2h, and a Dirichlet wall point then has too few weighted nodes
for its MLS solve (#1485).

Boundary conditions: Neumann / no-flux (the weak form's natural BC, reflecting-wall
MFG) and Dirichlet ``u = g`` imposed weakly by symmetric Nitsche (#1138) -- the MLS
basis is non-interpolatory, so nodal condensation is invalid; the Nitsche terms are
added to the diffusion block via ``_weak_bc_terms`` (see ``nitsche.py``). Robin and
other BC types are not implemented.

Issue #1131 Phase 2; Nitsche Dirichlet #1138.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.meshless_galerkin.discretization import discretization_from_cloud
from mfgarchon.alg.numerical.meshless_galerkin.nitsche import _dirichlet_faces, refuse_what_nitsche_cannot_place
from mfgarchon.alg.numerical.weak_form_hjb_solver import WeakFormHJBSolver
from mfgarchon.geometry.boundary.types import BCType, _declares_time
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy.typing import NDArray
    from scipy import sparse

    from mfgarchon.core.mfg_problem import MFGProblem


class MeshlessGalerkinHJBSolver(WeakFormHJBSolver):
    """HJB on a scattered point cloud via Galerkin MLS (Type-A discrete duality)."""

    _scheme_family = SchemeFamily.MESHLESS_GALERKIN

    # The natural BC carries du/dn = 0 (no-flux, homogeneous Neumann, and reflection, which induces it on
    # the value) and Nitsche carries a Dirichlet value; PERIODIC and ROBIN raised only at solve time.
    # Undeclared, the gate returned early and a Neumann value was dropped: neumann_bc(value=0.7) solved
    # identically to 0.0 (#2512 S4).
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN, BCType.REFLECTING, BCType.DIRICHLET})
    honors_inhomogeneous_neumann: bool = False
    _inhomogeneous_neumann_gap: str = (
        "The meshless Galerkin HJB assembles no boundary load, so its natural condition is du/dn = 0. "
        "Use g = 0 (no_flux_bc()), or the FEM solver, which assembles the Neumann load."
    )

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
        use_newton: bool = False,
        streamline_diffusion_scale: float = 0.0,
    ) -> None:
        disc = discretization_from_cloud(collocation_points, delta, degree, n_gauss, backend, domain=domain)
        super().__init__(problem, disc)
        refuse_what_nitsche_cannot_place(self._bc, self._disc.dim)
        self.hjb_method_name = "MeshlessGalerkin"
        self._n_gauss = n_gauss
        self._nitsche_penalty = nitsche_penalty
        self._nitsche_cache: tuple | None = None
        self._nitsche_cache_key: tuple[float, float | None] | None = None
        # Bug-B recipe (Issue #1145), opt-in. Default Picard / no stabilization keeps
        # behaviour byte-identical; a coupled solve that converges needs BOTH enabled:
        # the Picard path treats the quadratic Hamiltonian explicitly and self-amplifies
        # (use Newton), and the central-Galerkin FP advection blows up undamped (use SD).
        # Inner-Newton iteration limits/tolerance come from solve_hjb_system's args (and,
        # ultimately, NewtonConfig) -- not duplicated here.
        # streamline_diffusion_scale is the SUPG strength c: 0 = off (default), 1 = canonical
        # SUPG, >1 over-diffuses (smears the density), <1 under-stabilises.
        self._use_newton_default = use_newton
        self._sd_scale = float(streamline_diffusion_scale)
        # streamline_diffusion_scale and use_newton are duality-coupled: the SD block S is
        # added to the HJB only via the Newton Jacobian, so stabilising with Picard would
        # leave the HJB without S while the paired FP carries it -> A_FP = A_HJB^T breaks
        # (and Picard's explicit Hamiltonian self-amplifies anyway). Fail fast.
        if self._sd_scale > 0.0 and not self._use_newton_default:
            raise ValueError(
                "MeshlessGalerkinHJBSolver: streamline_diffusion_scale > 0 requires use_newton=True. "
                "Streamline diffusion enters only the Newton Jacobian; with Picard the HJB block "
                "omits S and the Type-A duality A_FP = A_HJB^T is lost."
            )

    def _stabilization_terms(self, u: NDArray, D: float):
        """Streamline-diffusion block ``S`` for the HJB Newton path (added to residual and
        Jacobian of ``-u_t + H - (sigma^2/2) Delta u = 0``). Velocity is the FP drift
        ``b = -coupling * grad(u)`` so ``S`` is the SAME symmetric matrix added to the FP
        advection (``A_FP = A_HJB^T`` preserved). ``None`` when stabilization is off."""
        if self._sd_scale <= 0.0:
            return None
        self._build_gradient_operators()
        # Issue #1487/#1420 (G-017): single-source the drift scale = 1/control_cost, the Hamiltonian's.
        # The paired FP forms its drift from the same Hamiltonian's optimal_control, -grad(U)/control_cost for the
        # quadratic separable kind this reads, so A_FP = A_HJB^T (the adjoint-consistency thesis) AND both match the
        # HJB optimal control.
        coupling = fp_drift_coefficient(self.problem, context="MeshlessGalerkinHJBSolver streamline diffusion")
        velocity = (-coupling * np.column_stack([G_d @ u for G_d in self._G_grad])).T
        return self._disc.streamline_diffusion(velocity, D, c_scale=self._sd_scale)

    def _is_pure_neumann(self) -> bool:
        from mfgarchon.alg.numerical.meshless_galerkin.nitsche import places_no_dirichlet_face

        return places_no_dirichlet_face(self._bc, self._disc.dim)

    def _weak_bc_terms(self, D: float, t: float | None = None) -> tuple[sparse.csr_matrix | None, NDArray | None]:
        """Symmetric Nitsche Dirichlet terms ``u = g`` for the HJB diffusion block, ``g`` read at ``t``.

        Returns ``(N_nitsche, rhs_data)`` to add to ``M/dt + D*K`` and the RHS, or
        ``(None, None)`` if no Dirichlet face is placed (then the natural
        Neumann/no-flux path is used). Cached on ``D``, which is constant across a solve, and on ``t`` only
        when a Dirichlet value declares it, since only then does the data load move with the level
        (#2512 row B2). The values are those of the conditions Nitsche imposes, ``default_bc``'s included
        (#2717, review 1)."""
        reads_t = any(_declares_time(s.value, s) for s, _ in _dirichlet_faces(self._bc, self._disc.dim))
        key = (D, t if reads_t else None)
        if self._nitsche_cache is not None and self._nitsche_cache_key == key:
            return self._nitsche_cache
        from mfgarchon.alg.numerical.meshless_galerkin.nitsche import assemble_nitsche_terms

        terms = assemble_nitsche_terms(self._disc, self._bc, D, self._nitsche_penalty, self._n_gauss, t)
        self._nitsche_cache = terms
        self._nitsche_cache_key = key
        return terms

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        raise NotImplementedError(
            "MeshlessGalerkinHJBSolver imposes Dirichlet BC weakly via Nitsche (_weak_bc_terms), not "
            "nodal condensation -- its MLS basis is non-interpolatory. This condensation hook is "
            "unreachable for Dirichlet/Neumann; reaching it means an unsupported BC type (e.g. Robin)."
        )

    def _apply_bc_to_system(
        self, matrix: sparse.csr_matrix, rhs: NDArray, homogeneous: bool = False, t: float | None = None
    ) -> tuple[sparse.csr_matrix, NDArray]:
        raise NotImplementedError(
            "MeshlessGalerkinHJBSolver imposes Dirichlet BC weakly via Nitsche (_weak_bc_terms), not "
            "nodal condensation. Reaching this hook means an unsupported BC type (e.g. Robin)."
        )
