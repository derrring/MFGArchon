"""
Backend-agnostic weak-form Fokker-Planck solver.

Solves the FP equation forward in time on the assembled weak-form operators of a
``WeakFormDiscretization`` (stiffness ``K``, mass ``M``), so one solver serves
finite elements and meshless Galerkin. A concrete subclass supplies the
discretization, the boundary-condition strategy, and how the advection matrix is
built from the drift (the one piece that is genuinely backend-specific: FEM uses
the exact quadrature-point gradient of ``U``; meshless uses the protocol's
``advection`` with a recovered nodal gradient).

Time discretization: implicit Euler (forward), its time derivative on the discretization's ``time_mass``: row-sum
lumped for P1 FEM, the consistent ``M`` otherwise. Mass conservation follows from the Galerkin weak form (the test
space contains constants); the lumped mass keeps ``M``'s row sums, so it holds either way.

At a high cell Peclet number the Galerkin step can go negative, and can let mass in through an exit, a Dirichlet wall of
value 0. Where the mass is lumped, a step that does either is replaced by the flux-corrected one of ``flux_correction``,
which keeps the mass balance. The source of that step corrects every step. Here a step with the right signs is kept as it
is: the passes of the correction give it back only in the limit, so a finite number of them can add an error to a step
that needs none. The data of a step can go below 0 too, by a sink or a negative load, and the exact step then can. So the
two signs of the data are corrected apart (``_corrected_step``), and what the data take stays, below 0 or in at an exit.
That, and what a step on the consistent mass does, is reported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse.linalg import spsolve

from mfgarchon.alg.numerical.flux_correction import limited, upwinded
from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
from mfgarchon.alg.numerical.weak_form_discretization import time_mass
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.mass_fabrication_gate import (
    MAX_CLIP_MASS_FABRICATION,
    clip_nonnegative_or_raise,
    negative_density_report,
    refuse_what_a_flux_takes_negative,
)
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override, scalar_volatility

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray
    from scipy import sparse

    from mfgarchon.alg.numerical.weak_form_discretization import WeakFormDiscretization
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.boundary import BoundaryConditions

logger = get_logger(__name__)


class WeakFormFPSolver(BaseFPSolver):
    """FP solver on assembled weak-form operators; BC + advection are subclass hooks."""

    # This family takes the value function U and recovers α = -coupling·∇U on its own quadrature/MLS basis, which avoids
    # differentiating U on a coarse FP grid.
    _drift_convention = DriftConvention.VALUE_FUNCTION
    reports_negative_density = True

    #: What the warning says about a negative on this solver: where one comes from, and what keeps or has cleared one.
    _negative_density_note = ""

    def __init__(
        self,
        problem: MFGProblem,
        discretization: WeakFormDiscretization,
        boundary_conditions: BoundaryConditions | None = None,
    ) -> None:
        super().__init__(problem)
        # An explicit BC is the FP's own and is used as given, a NEUMANN refused; without one the solver reads the
        # problem's shared BC, translated (`BaseFPSolver._lookup_boundary_conditions`).
        self._boundary_conditions = boundary_conditions
        self._disc = discretization
        self._n_dof = discretization.n_dof
        # A discretization may keep the caller's array, so the points it was built on are copied here.
        self._dof_points = np.array(discretization.dof_coordinates, dtype=float)
        self._dof_points.flags.writeable = False
        self._K = discretization.stiffness()
        self._M = discretization.mass()
        # The time derivative's mass, lumped for P1 FEM; the source, H and the mass a solve measures keep M.
        self._M_time = time_mass(discretization, self._M)
        self._mass_weights = np.asarray(self._M.sum(axis=1)).ravel()
        # The BC through its one owner: plain getattr(geometry, "boundary_conditions") misses a grid that exposes its BC
        # through the accessor method (e.g. TensorProductGrid). The shared BC is read through BaseFPSolver: a
        # DIRICHLET(g) is an exit, absorbing here, a NEUMANN(0) is zero flux, and a nonzero NEUMANN or any ROBIN is
        # refused. An explicit DIRICHLET(g) is the density g.
        self._bc = self.get_boundary_conditions()
        # A FLUX needs the load `_flux_load` builds, which only FP-FEM's override does. This base declares no
        # ``_SUPPORTED_BC_TYPES``, so its gate passes a FLUX; a class that inherits the base's load refuses it here,
        # rather than solve it as a no-flux wall.
        if self._declares_flux() and type(self)._flux_load is WeakFormFPSolver._flux_load:
            raise NotImplementedError(
                f"{type(self).__name__} builds no prescribed-flux load, so a FLUX boundary would be solved as a no-flux "
                "wall (#2581). FPFEMSolver honours FLUX."
            )
        # A step can keep a negative value, or mass that entered at an exit, and this says how large each is: "warn"
        # reports each solve, and a coupler sets "record" while it runs, then reports the density it returns.
        self.on_negative_density = "warn"
        self.last_negative_density: dict[str, Any] | None = None
        #: What entered at the exits in the last solve, per time level, against the level's positive mass.
        self._entered = np.zeros(1)

    @property
    def n_dof(self) -> int:
        return self._n_dof

    @property
    def dof_points(self) -> NDArray:
        """The points this solver's DOFs sat at when it was built, in their order: an (N, d) read-only copy taken then.
        A coupling loop compares them with the points of the problem it solves (`assert_paired_solver_geometry`)."""
        return self._dof_points

    # --- Boundary-condition strategy (subclass-supplied) ----------------------
    def _is_pure_neumann(self) -> bool:
        raise NotImplementedError

    def _imposes_dirichlet(self) -> bool:
        """Does the BC impose a Dirichlet wall anywhere (by condensation, or by Nitsche terms)?"""
        raise NotImplementedError

    def _dirichlet_dofs_and_values(self, t: float | None = None) -> tuple[NDArray, NDArray]:
        """The Dirichlet dofs and their values, read at ``t``, the time of the level solved for."""
        raise NotImplementedError

    def _exit_of(self, dofs: NDArray) -> NDArray:
        """Which exit each of ``dofs``, condensed at 0, is on, counted from 0. Two that share an element are on one."""
        raise NotImplementedError

    def _weak_bc_terms(self, D: float):
        """Optional weak (Nitsche) boundary terms for non-interpolatory bases.

        Returns ``(A_extra, rhs_extra)`` to ADD to the full-size operator and RHS,
        solved on ALL dofs, or ``(None, None)`` for no weak BC (default no-op; FEM
        uses condensation). Meshless Galerkin overrides this with the symmetric
        Nitsche block for absorbing (``m = 0``) boundaries -- the SAME block as the
        HJB solver's, and so its transpose.
        ``rhs_extra`` is ``None`` for the homogeneous absorbing case."""
        return None, None

    def _robin_operator_terms(self, D: float):
        """Optional Robin boundary operator augmentation, the FP's total-flux Robin ``J.n = (D/beta)(alpha*m - g)``.

        Returns ``(A_robin, rhs_robin)`` to ADD to the spatial operator ``M_t/dt + D*K`` (M_t the time mass) and each
        timestep RHS, or ``(None, None)`` for no Robin BC. The term is the boundary mass
        ``D*(alpha/beta)*int_dOmega phi_i phi_j``, lumped where the discretization lumps its mass (P1 FEM), and the
        load ``D*(g/beta)*int_dOmega phi_i``. The weak form integrates the whole flux by parts and leaves ``J.n`` on
        the boundary, so this imposes ``alpha*m - (beta/D)*J.n = g``, which is not ``alpha*m + beta*dm/dn = g`` where
        the drift crosses the wall. The boundary mass is symmetric and is the HJB's Robin block, so the
        diffusion+Robin block is the transpose of the HJB's. Only an explicit ROBIN reaches it; a shared one is
        refused. Default no-op; only the FEM solver overrides this."""
        return None, None

    # --- Advection from drift (subclass-supplied) -----------------------------
    def _flux_load(self, t: float | None) -> NDArray | None:
        """The load of a prescribed flux (FLUX) at the level ``t``, or None. Only FP-FEM's override builds one; a class
        that inherits this one refuses a FLUX at construction."""
        return None

    def _declares_flux(self) -> bool:
        """Whether the BC holds a FLUX segment or ``default_bc``, read from the types alone, with no value read and so
        no time."""
        from mfgarchon.geometry.boundary.types import BCType

        bc = self._bc
        if bc is None:
            return False
        return any(segment.bc_type == BCType.FLUX for segment in getattr(bc, "segments", None) or []) or (
            getattr(bc, "default_bc", None) == BCType.FLUX
        )

    def _build_advection(self, U_n: NDArray, D: float, *, t: float, m_n: NDArray) -> sparse.csr_matrix:
        r"""Advection matrix, in divergence form, for the drift $\alpha^*$ that advances step n to n + 1.

        ``U_n``, ``t`` and ``m_n`` (on the DOFs) are the step's value function, time and density, which
        `optimal_control` is handed as docs/user/CONVENTIONS.md, "What the Fokker–Planck solver receives", states.
        They are required: a default would hand the next caller's control a time or density that is not the step's.

        ``D`` is the diffusion coefficient of the CURRENT solve (``_diffusion_coefficient``,
        volatility-aware), passed so a subclass that adds a diffusion-scaled stabilization
        term (e.g. meshless streamline diffusion) uses the same ``D`` as the stiffness block."""
        raise NotImplementedError

    def _diffusion_coefficient(self, volatility) -> float:
        # D = sigma^2 / 2. This solver assembles one scalar D, so an array or callable volatility is refused.
        volatility = volatility if volatility is not None else self.problem.volatility
        return diffusion_from_volatility(scalar_volatility(volatility, consumer=type(self).__name__))

    def solve_fp_system(
        self,
        M_initial: NDArray | None = None,
        potential_field: NDArray | None = None,
        volatility: float | NDArray | None = None,
        *,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
        show_progress: bool | None = None,
    ) -> NDArray:
        """Solve the FP equation forward in time on the weak-form operators.

        ``potential_field`` is the value function ``U(t,x)``; this solver recovers the advective velocity
        ``α = -coupling·∇U`` on its own quadrature/MLS basis.

        ``show_progress`` is the base interface's display switch; this solver shows no progress. It does not take the
        base's ``progress_callback``, which it would never call. A keyword this signature does not name raises.
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_fp_system",
            "its door",
            {"M_initial": M_initial},
        )
        self.last_negative_density = None
        if M_initial is None:
            raise ValueError("M_initial is required")

        Nt = self.problem.Nt
        dt = self.problem.dt
        N = self._n_dof

        volatility, _ = resolve_volatility_override(
            volatility, volatility_kind, problem=self.problem, consumer=f"{type(self).__name__}.solve_fp_system"
        )
        D = self._diffusion_coefficient(volatility)

        M = np.zeros((Nt + 1, N))
        # The initial density must live on every DOF: P2 has DOFs at the edge midpoints too, so a density on the
        # vertices alone is refused. A density of the right length in another order cannot be detected here: evaluate
        # M_initial on the solver's dof_coordinates, self._disc.dof_coordinates.
        if len(M_initial) != N:
            raise ValueError(
                f"Initial density has {len(M_initial)} entries but the discretization has {N} DOFs. The "
                f"weak-form FP solver needs M_initial on all {N} DOFs (basis.doflocs / "
                f"self._disc.dof_coordinates), not a subset — this is the P2-vs-P1 DOF-count mismatch "
                f"(P2 adds edge/face DOFs beyond the vertices). Silently padding/truncating would zero-fill "
                f"the missing DOFs and mis-place the density (Issue #1489). Evaluate M_initial on the "
                f"solver's dof_coordinates."
            )
        M[0] = M_initial

        A_base = self._M_time / dt + D * self._K
        A_extra, rhs_extra = self._weak_bc_terms(D)
        weak_bc = A_extra is not None
        if weak_bc:
            A_base = A_base + A_extra
        # Robin operator augmentation, the HJB's symmetric boundary mass. No-op for non-Robin problems.
        A_robin, rhs_robin = self._robin_operator_terms(D)
        if A_robin is not None:
            A_base = A_base + A_robin
        pure_neumann = self._is_pure_neumann()

        self._entered = np.zeros(Nt + 1)
        for n in range(Nt):
            rhs = (self._M_time / dt) @ M[n]
            if source_term is not None:
                # S of `d_t m + div(alpha m) - D Lap(m) = S`, evaluated implicitly at t_{n+1} to match FPFDMSolver, on
                # the solver's own (N, d) dof coordinates.
                s_vals = np.asarray(
                    evaluate_solver_source(
                        source_term,
                        t=(n + 1) * dt,
                        x=self._disc.dof_coordinates,
                        dimension=self._disc.dof_coordinates.shape[1],
                    ),
                    dtype=float,
                ).ravel()
                if s_vals.shape != (N,):
                    raise ValueError(
                        f"source_term returned shape {s_vals.shape}; this solver needs ({N},), one "
                        f"value per dof, evaluated on self._disc.dof_coordinates (shape "
                        f"{self._disc.dof_coordinates.shape}). A grid-shaped return is the "
                        f"FPFVMSolver convention, not this one (#2019)."
                    )
                rhs = rhs + self._M @ s_vals
            if rhs_robin is not None:
                rhs = rhs + rhs_robin

            if potential_field is not None:
                U_n = potential_field[n] if potential_field.ndim > 1 else potential_field
                A_system = A_base + self._build_advection(U_n, D, t=n * dt, m_n=M[n])
            else:
                A_system = A_base

            # A prescribed flux enters by linearity, m = m0 + m_q: m0 is the step as it was, and m_q the flux's load
            # alone on the same matrix, with the Dirichlet values homogeneous; none when every q is zero.
            flux_load = self._flux_load((n + 1) * dt)
            if flux_load is not None and not np.any(flux_load):
                flux_load = None
            if weak_bc and rhs_extra is not None:
                rhs = rhs + rhs_extra
            t = (n + 1) * dt
            dirichlet = None if weak_bc or pure_neumann else self._dirichlet_dofs_and_values(t)
            m_own, m_flux = self._linear_step(A_system, rhs, flux_load, dirichlet)
            galerkin = m_own if m_flux is None else m_own + m_flux
            entering = self._entering_at_exits(A_system, self._brought(rhs, flux_load), galerkin, dirichlet)
            corrected = None
            # A Robin wall with alpha/beta < 0 can make a column sum negative at a large dt, and then no part of a flux
            # keeps the node's value above 0.
            if (
                self._disc.lumps_mass
                and self._breaks_a_sign(galerkin, entering, rhs)
                and A_system.sum(axis=0).min() > 0
            ):
                corrected = self._corrected_step(A_system, rhs, flux_load, t, dirichlet, galerkin)
            if corrected is not None:
                M[n + 1] = corrected
                continue
            M[n + 1] = self._with_the_flux(
                m_own,
                m_flux,
                t,
                "The Galerkin step is not monotone, so the flux's part of it can be negative away from the wall, an "
                "inflow's included.",
            )
            load = rhs if flux_load is None else rhs + flux_load
            entering = self._entering_at_exits(A_system, load, M[n + 1], dirichlet)
            if entering.max(initial=0.0) > 0:
                # One dof's row is no mass: the order-2 function of a tetrahedron's vertex integrates to 0 over a face.
                # The functions of a whole exit sum to 1 on it.
                exit_of = self._exit_of(dirichlet[0][dirichlet[1] == 0])
                entered = np.maximum(np.bincount(exit_of, weights=entering), 0.0).sum()
                present = self._mass_weights @ np.maximum(M[n + 1], 0.0)
                self._entered[n + 1] = entered / (present / dt) if present > 0 else np.inf

        self._report_negative_density(M)
        return M

    @staticmethod
    def _brought(rhs: NDArray, flux_load: NDArray | None) -> NDArray:
        """What the data bring to each node, less nothing that they take."""
        own = np.maximum(rhs, 0.0)
        return own if flux_load is None else own + np.maximum(flux_load, 0.0)

    @staticmethod
    def _entering_at_exits(
        A: sparse.csr_matrix, load: NDArray, m: NDArray, dirichlet: tuple[NDArray, NDArray] | None
    ) -> NDArray:
        """``A @ m - load`` at the dofs of the exits, those that ``dirichlet`` holds at 0: the residual of the rows that
        the value replaces. For a step ``m`` of ``A`` under its whole load, the sum over an exit is the mass per unit
        time that enters through it, negative where it leaves."""
        if dirichlet is None:
            return np.zeros(0)
        dofs, values = dirichlet
        return (A @ m - load)[dofs[values == 0]]

    @staticmethod
    def _breaks_a_sign(m: NDArray, entering: NDArray, rhs: NDArray) -> bool:
        """Whether a step goes below 0, or takes mass in at an exit past the round-off of its right-hand side."""
        return bool(m.min() < 0 or np.any(entering > np.finfo(float).eps * rhs.max()))

    def _corrected_step(
        self,
        A: sparse.csr_matrix,
        rhs: NDArray,
        flux_load: NDArray | None,
        t: float,
        dirichlet: tuple[NDArray, NDArray] | None,
        galerkin: NDArray,
    ) -> NDArray | None:
        """``galerkin``, the step of ``A``, with each sign of its data corrected on its own; None where neither needs it.

        The step is linear: it is the step of the positive part of the data, less that of the negative part. Each has
        data at or above 0, from which the exact step goes nowhere below 0 and lets nothing in at an exit. So what the
        data take below 0 stays, and what the scheme adds to it goes. A prescribed flux belongs to the positive part in
        whole, since an outflow may take what that part holds and no more."""
        dofs, values = (np.zeros(0, dtype=int), np.zeros(0)) if dirichlet is None else dirichlet
        free = np.ones(self._n_dof, dtype=bool)
        free[dofs] = False
        # The quadrature of a boundary load leaves round-off of either sign at the nodes beside its wall.
        round_off = np.finfo(float).eps * rhs.size * max(rhs.max(), 0.0)
        signs = (1.0, -1.0) if rhs[free].min(initial=0.0) < -round_off or values.min(initial=0.0) < 0 else (1.0,)
        low_order = upwinded(A)
        step, needed = np.zeros(self._n_dof), False
        for sign in signs:
            load, held = np.maximum(sign * rhs, 0.0), (dofs, np.maximum(sign * values, 0.0))
            flux = flux_load if sign > 0 else None
            part = galerkin
            if len(signs) > 1:
                own, of_flux = self._linear_step(A, load, flux, held)
                part = own if of_flux is None else own + of_flux
            if self._breaks_a_sign(part, self._entering_at_exits(A, self._brought(load, flux), part, held), load):
                needed = True
                low = self._with_the_flux(
                    *self._linear_step(low_order, load, flux, held),
                    t,
                    "The outflow takes more than the density near the wall holds.",
                )
                # The inverse of `low_order` has no negative entry, and the flux is refused where it takes more.
                low = clip_nonnegative_or_raise(
                    low,
                    context=f"{type(self).__name__}: the low-order step to t={t:g}",
                    remedy="No data can cause this: it is a defect of the solver, to be reported.",
                    weights=self._mass_weights,
                )
                part = limited(low, part, A.tocsr(), low_order, free)
            step += sign * part
        return step if needed else None

    def _with_the_flux(self, m_own: NDArray, m_flux: NDArray | None, t: float, remedy: str) -> NDArray:
        """``m_own + m_flux``, refused where the flux alone drives it negative. Otherwise a step whose own negatives are
        past the threshold is kept, with the flux's share, as any step, and reported."""
        if m_flux is None:
            return m_own
        return refuse_what_a_flux_takes_negative(
            m_own,
            m_flux,
            context=type(self).__name__,
            time=t,
            unit="DOF",
            locate=lambda i: f"DOF {i}",
            weights=self._mass_weights,
            remedy=remedy,
            remedy_past_gate=(
                "A q on this step with which the flux takes no DOF negative past the threshold leaves the step as "
                "FP-FEM's own, whose negative values are kept and reported as any step's."
            ),
        )

    def _linear_step(
        self,
        A: sparse.csr_matrix,
        rhs: NDArray,
        flux_load: NDArray | None,
        dirichlet: tuple[NDArray, NDArray] | None,
    ) -> tuple[NDArray, NDArray | None]:
        """The solution of ``A m = rhs``, and that of ``A m = flux_load``, None without a flux. The dofs of ``dirichlet``
        are condensed: they hold its values in the first and 0 in the second."""
        if dirichlet is None or not dirichlet[0].size:
            return spsolve(A, rhs), None if flux_load is None else spsolve(A, flux_load)
        dofs, values = dirichlet
        interior = np.setdiff1d(np.arange(self._n_dof), dofs)
        condensed, lift = A[np.ix_(interior, interior)], A[np.ix_(interior, dofs)] @ values
        m = np.zeros(self._n_dof)
        m[interior] = spsolve(condensed, rhs[interior] - lift)
        m[dofs] = values
        if flux_load is None:
            return m, None
        m_flux = np.zeros(self._n_dof)
        m_flux[interior] = spsolve(condensed, flux_load[interior])
        return m, m_flux

    def negative_density_of(self, M: NDArray) -> dict[str, Any]:
        """The negative part of ``M``, one row per time level, on this solver's mass; and ``entered``, the net mass that
        its exits let in, each on its own, in the steps of the last solve that were not corrected. ``M`` alone does not
        show that."""
        report = negative_density_report(
            np.asarray(M, dtype=float).reshape(-1, self._n_dof), weights=self._mass_weights
        )
        return report | {"entered": self._entered.tolist(), "entered_largest": float(self._entered.max())}

    def warn_negative_density(self, report: dict[str, Any]) -> None:
        """One logged warning for each fault in ``report`` that is past the gate's threshold of a level's positive mass."""
        if report["entered_largest"] > MAX_CLIP_MASS_FABRICATION:
            logger.warning(
                "%s: more mass enters than leaves through an exit, a Dirichlet wall of value 0, in %d of %d time steps, "
                "at most %.3e of the density's mass in one step (sum over steps %.3e). The equation lets none in while "
                "the density is at or above 0.",
                type(self).__name__,
                np.count_nonzero(report["entered"]),
                len(report["entered"]) - 1,
                report["entered_largest"],
                sum(report["entered"]),
            )
        if report["largest"] > MAX_CLIP_MASS_FABRICATION:
            logger.warning(
                "%s: %d of %d time levels hold a negative value, down to %.3e at level %d, at most %.3e of a level's "
                "positive mass (sum over levels %.3e). The values are kept: nothing is added to the mass. %s",
                type(self).__name__,
                report["levels_negative"],
                report["levels"],
                report["lowest"],
                report["lowest_level"],
                report["largest"],
                report["cumulative"],
                self._negative_density_note,
            )

    def _report_negative_density(self, M: NDArray) -> None:
        self.last_negative_density = self.negative_density_of(M)
        if self.on_negative_density == "warn":
            self.warn_negative_density(self.last_negative_density)

    def solve_fp_step_adjoint_mode(
        self,
        M_current: NDArray,
        A_advection_T: sparse.csr_matrix,
        volatility: float | NDArray | None = None,
        time: float = 0.0,
        volatility_kind: str | None = None,
    ) -> NDArray:
        """Single FP timestep with an externally provided (transposed) advection matrix.

        Used by BlockIterator's adjoint_mode="jacobian_transpose": the FP operator is supplied directly, as the
        transpose of the HJB's linearised operator. ``volatility`` is read by its declared ``volatility_kind``; this
        solver assembles one scalar D, so an array is refused.
        """
        volatility, _ = resolve_volatility_override(
            volatility,
            volatility_kind,
            problem=self.problem,
            consumer=f"{type(self).__name__}.solve_fp_step_adjoint_mode",
        )
        dt = self.problem.dt
        D = self._diffusion_coefficient(volatility)
        # The forward step imposes a Dirichlet wall by Nitsche terms (meshless Galerkin) or by condensing the DOFs the
        # owner gives a DIRICHLET segment (FEM, `bc_adapter.has_dirichlet_dofs`). This step does neither, so it refuses
        # the wall, as FP-FDM's does. The test reads no boundary value; `time` is passed to nothing.
        if self._declares_flux():
            raise NotImplementedError(
                f"{type(self).__name__}.solve_fp_step_adjoint_mode builds no prescribed-flux load, so a FLUX facet would "
                "be solved as a no-flux wall (#2581). With BlockIterator, adjoint_mode='off' solves the FP side through "
                "solve_fp_system, which does."
            )
        if self._imposes_dirichlet():
            raise NotImplementedError(
                f"{type(self).__name__}.solve_fp_step_adjoint_mode imposes no Dirichlet wall, so an absorbing exit "
                "or a prescribed density would not hold its value (#2608, as #2531 for FP-FDM). With BlockIterator, "
                "adjoint_mode='off' solves the FP side through solve_fp_system, which does."
            )

        A_system = self._M_time / dt + A_advection_T + D * self._K
        rhs = (self._M_time / dt) @ M_current.ravel()
        # Robin operator augmentation: the same symmetric boundary mass + load as the forward FP path, so the adjoint
        # timestep carries the Robin BC consistently. No-op otherwise.
        A_robin, rhs_robin = self._robin_operator_terms(D)
        if A_robin is not None:
            A_system = A_system + A_robin
        if rhs_robin is not None:
            rhs = rhs + rhs_robin
        M_next = spsolve(A_system, rhs)
        self._entered = np.zeros(1)
        self._report_negative_density(M_next)
        return M_next.reshape(M_current.shape)
