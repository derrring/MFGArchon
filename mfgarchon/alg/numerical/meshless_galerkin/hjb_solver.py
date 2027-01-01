"""
Meshless Galerkin (MLS) HJB solver.

Thin subclass over the backend-agnostic ``WeakFormHJBSolver``: builds a
``MeshlessGalerkinDiscretization`` from a scattered collocation cloud + support
radius ``delta`` (mirroring the ``HJBGFDMSolver(problem, collocation_points,
delta, ...)`` constructor), with interior tensor-Gauss quadrature. Time stepping,
Picard, and Newton are inherited.

``delta`` is an absolute support radius, in the domain's units, not a multiple of the cloud's spacing. Refining the
cloud under a fixed ``delta`` widens each shape function's support in nodes, so it is not a convergence ladder; refine
with ``delta`` proportional to the spacing ``h``. ``delta = 4h`` is enough at a Dirichlet wall on a line; at
``delta = 2h`` a wall point has too few weighted nodes for its MLS solve. The default 0.1 fits a spacing of 0.025; set
it for another cloud.

Boundary conditions: Neumann / no-flux (the weak form's natural BC, reflecting-wall MFG) and Dirichlet ``u = g``
imposed weakly by symmetric Nitsche -- the MLS basis is non-interpolatory, so nodal condensation is invalid; the
Nitsche terms are added to the diffusion block via ``_weak_bc_terms`` (see ``nitsche.py``). Robin and other BC types
are not implemented.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.alg.base_solver import SchemeFamily
from mfgarchon.alg.numerical.meshless_galerkin.discretization import discretization_from_cloud
from mfgarchon.alg.numerical.meshless_galerkin.nitsche import _dirichlet_faces, refuse_what_nitsche_cannot_place
from mfgarchon.alg.numerical.meshless_galerkin.pairing import (
    checked_streamline_diffusion_scale,
    refuse_a_scale_the_inner_solver_drops,
    why_the_scale_changes_the_equation,
)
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
    """HJB on a scattered point cloud via Galerkin MLS. Experimental: its limits are stated in
    docs/user/CONVENTIONS.md, "The meshless Galerkin pair is experimental"."""

    _scheme_family = SchemeFamily.MESHLESS_GALERKIN

    # The natural BC carries du/dn = 0 (no-flux, homogeneous Neumann, and reflection, which induces it on the value) and
    # Nitsche carries a Dirichlet value.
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
        super().__init__(problem, disc, use_newton=use_newton)
        refuse_what_nitsche_cannot_place(self._bc, self._disc.dim, problem.geometry)
        self.hjb_method_name = "MeshlessGalerkin"
        self._n_gauss = n_gauss
        self._nitsche_penalty = nitsche_penalty
        self._nitsche_cache: tuple | None = None
        self._nitsche_cache_key: tuple[float, float | None] | None = None
        # Both are off by default, and a coupled solve can need both: the Picard path treats the quadratic Hamiltonian
        # explicitly and self-amplifies (use Newton), and the FP's central-Galerkin advection can blow up without
        # streamline diffusion. The inner Newton's budget and tolerance come from solve_hjb_system's arguments.
        # streamline_diffusion_scale is the SUPG strength c: 0 = off, 1 = canonical SUPG, > 1 smears the density, < 1
        # stabilises less.
        self._sd_scale = checked_streamline_diffusion_scale(streamline_diffusion_scale, "MeshlessGalerkinHJBSolver")
        # The SD block S is added to the HJB only on its Newton path, so a positive scale under Picard is refused.
        refuse_a_scale_the_inner_solver_drops(self._sd_scale, use_newton)

    def _why_it_solves_another_equation(self, volatility: Any) -> str | None:
        return super()._why_it_solves_another_equation(volatility) or why_the_scale_changes_the_equation(self._sd_scale)

    def _stabilization_terms(self, u: NDArray, D: float):
        """Streamline-diffusion block ``S`` for the HJB Newton path (added to residual and Jacobian of
        ``-u_t + H - (sigma^2/2) Delta u = 0``). Velocity is the FP drift ``b = -coupling * grad(u)`` so ``S`` is the
        symmetric matrix the FP adds to its advection. ``None`` when stabilization is off."""
        if self._sd_scale <= 0.0:
            return None
        self._build_gradient_operators()
        # The drift's scale is the Hamiltonian's 1/control_cost. The paired FP takes its drift from the same
        # Hamiltonian's optimal_control, which is -grad(U)/control_cost for the quadratic separable kind this reads.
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
        Neumann/no-flux path is used). Cached on ``D``, which is constant across a solve, and on ``t`` only when a
        Dirichlet value declares it, since only then does the data load move with the level. The values are those of
        the conditions Nitsche imposes, ``default_bc``'s included."""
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
