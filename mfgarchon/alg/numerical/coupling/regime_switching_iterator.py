"""
Regime-switching MFG iterator with Markov chain coupling.

Solves K coupled HJB-FP systems with inter-regime transition terms:

  HJB_k: -dv^k/dt + H^k(x, m^k, Dv^k) + sum_{j!=k} Q[k,j](v^k - v^j) = 0
  FP_k:  dm^k/dt - L^k[m^k] = sum_{j!=k} Q[j,k] m^j - Q[k,j] m^k

Unlike MultiPopulationIterator (independent populations coupled through
density in Hamiltonian), this handles OPERATOR-LEVEL coupling: each HJB
reads other regimes' value functions, each FP has mass transfer terms.

Issue #925: Part of Phase 2 (Generalized PDE & Institutional MFG Plan).

The FP right-hand side is split before it reaches the solver: the off-diagonal inflow
goes through `source_term`, while the diagonal outflow `-q_k m^k` is carried by an
integrating factor, because a lagged sink defeats the scheme's positivity (Issue #1681).
See `_make_fp_source`.

Design constraints (from Dev Plan Rev 4):
- Default Gauss-Seidel update (Constraint #3): uses updated v^j for j < k
- Cross-terms injected via source_term parameter (#921)
- FP source_term uses existing BaseFPSolver parameter (no FP changes needed)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from mfgarchon.alg.numerical.coupling.base_mfg import (
    BaseCouplingIterator,
    assert_paired_solver_geometry,
    assert_paired_solver_sigma,
    call_handed,
    hjb_terminal_binding,
    refuse_a_capped_exit_in_a_coupled_solve,
    resolve_source_kwarg,
    solver_signature,
)
from mfgarchon.alg.numerical.coupling.fixed_point_utils import (
    BUDGET_SPENT,
    FPOutputRule,
    check_convergence_criteria,
    diverged_value_function,
    resolve_fp_drift_kwargs,
    updated_iterate_stop,
    verdict_reads_inner_failures,
)
from mfgarchon.alg.numerical.coupling.source_composition import compose_fp_source, compose_hjb_source
from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.config.core import validate_budget, validate_tolerance
from mfgarchon.config.damping import DampingPolicy, damping_argument
from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.utils.convergence import sweep_change, worst_sweep_change

from .coupled_result import DensityRecord, MassInvariant, SweepRecord, coupled_result, refuse_components_off_one_grid
from .damping_run import DampingRun
from .iteration_state import IterationState

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.core.regime_switching import RegimeSwitchingConfig
    from mfgarchon.utils.solver_result import SolverResult


# Largest q_k*T for which the diagonal integrating factor of Issue #1681 is accurate in
# float64. exp(50) is ~5e21: the source spans 21 orders across the horizon, which still
# leaves the early timesteps most of the mantissa. float64 does not overflow until ~709,
# so this is a precision bound, not a range one, and it is deliberately well inside it.
_MAX_OUTFLOW_HORIZON = 50.0

# What composed the source a regime's solver is handed, for resolve_source_kwarg's refusal (#2666): it always
# has one, so "remove the term from the problem" -- the advice for a problem's own source -- does not apply.
_REGIME_SOURCE_ORIGIN = (
    "RegimeSwitchingIterator hands every regime's solve a source: its {term}, plus any source the regime's "
    "problem declares"
)


def _fp_boundary_conditions(fp_solver: Any) -> Any:
    """The BC object the FP solve will actually impose.

    NOT ``problem.geometry.boundary_conditions``. A BC handed to the FP solver
    (``boundary_conditions=``) outranks the problem's shared one
    (`MFGProblem.get_boundary_conditions`, #2530), and the FP translates either. The
    solvers are constructor arguments here, so that resolution has already run by the time
    this iterator is built, and the solver's own attribute is the single authoritative
    answer.

    #1802's first version of the guard read geometry instead, and the routes that outranked
    geometry then walked past it: the predicate flagged the object the solver used and
    returned clean for the object the guard looked at.

    A solver that exposes no ``boundary_conditions`` attribute -- the weak-form family keeps its BC in
    ``_bc``, set from ``get_boundary_conditions()`` -- is asked through that method, which ends in the
    FP's reading of the shared BC (``BaseFPSolver._fp_view_of_shared``, #2512 row B3). The geometry's
    BC read raw is not what such a solver imposes: a shared Dirichlet exit is absorbing at the FP, its
    value dropped, so a guard reading the raw value refused a homogeneous FP exit (#2529).
    """
    resolved = getattr(fp_solver, "boundary_conditions", None)
    if resolved is not None:
        return resolved
    return fp_solver.get_boundary_conditions()


class RegimeSwitchingIterator(BaseCouplingIterator):
    """Picard iteration for Markov-switching MFG systems.

    Solves K coupled HJB equations (backward) and K coupled FP equations
    (forward) with inter-regime transition terms injected via source_term.

    Differs from MultiPopulationIterator in coupling structure:
    - Multi-population: K independent HJBs, coupled through m in Hamiltonian
    - Regime switching: K HJBs with explicit cross-terms Q[k,j](v^k - v^j)
                        K FPs with mass transfer Q[j,k]*m^j - Q[k,j]*m^k

    Parameters
    ----------
    problems : list[MFGProblem]
        One MFGProblem per regime. Each defines its own Hamiltonian, sigma, etc.
    regime_config : RegimeSwitchingConfig
        Transition rate matrix Q and regime metadata.
    hjb_solvers : list[BaseHJBSolver]
        One HJB solver per regime.
    fp_solvers : list[BaseFPSolver]
        One FP solver per regime.
    max_iterations : int
        Maximum Picard iterations (default 50).
    tolerance : float
        Bound on the largest relative L2 change of a sweep, over regimes and over the value function and
        the density, each regime's in its own problem's measure; the change is the sweep's output before
        damping against its input (default 1e-5; docs/user/CONVENTIONS.md § 9, #2555).
    damping : DampingPolicy | None
        Each regime's damping of U and M, a `DampingPolicy` (#2997), applied per regime: under Aitken
        relaxation every regime has its own factor. None is ``DampingPolicy.constant(0.5)``: both fields damped from
        the first sweep.
    update_scheme : Literal["jacobi", "gauss_seidel"]
        Update order for regimes (default "gauss_seidel").
        Gauss-Seidel uses already-updated v^j for j < k (faster convergence).
        Jacobi uses all old values (parallelizable but slower).
    absolute_tolerance : float | None
        If given, the largest absolute L2 change must also fall below it (default None).

    Example
    -------
    >>> from mfgarchon.core.regime_switching import RegimeSwitchingConfig
    >>> Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
    >>> config = RegimeSwitchingConfig(transition_matrix=Q)
    >>> iterator = RegimeSwitchingIterator(
    ...     problems=[problem_high, problem_low],
    ...     regime_config=config,
    ...     hjb_solvers=[hjb_high, hjb_low],
    ...     fp_solvers=[fp_high, fp_low],
    ... )
    >>> result = iterator.solve()
    """

    #: The mass this route's model conserves, the regimes exchange mass through Q: what its result's `mass_conservation_error` and its FP-output
    #: rule's magnitude both read (`MassInvariant`; #3002 class line 1, review 3's B1)
    MASS_INVARIANT: ClassVar[MassInvariant] = MassInvariant.TOTAL

    def __init__(
        self,
        problems: list[MFGProblem],
        regime_config: RegimeSwitchingConfig,
        hjb_solvers: list[BaseHJBSolver],
        fp_solvers: list[BaseFPSolver],
        max_iterations: int = 50,
        tolerance: float = 1e-5,
        damping: DampingPolicy | None = None,
        update_scheme: Literal["jacobi", "gauss_seidel"] = "gauss_seidel",
        absolute_tolerance: float | None = None,
    ):
        # Use first problem as representative for base class
        super().__init__(problems[0])
        for other in problems[1:]:  # the base reads problems[0] alone (#3018)
            refuse_what_this_route_does_not_read(other, type(self))
        self._problems = problems
        self._regime = regime_config
        self._hjb = hjb_solvers
        self._fp = fp_solvers
        # Issue #1315: cache each per-regime FP solver's solve_fp_system signature so the FP
        # step can route the value function through the drift-convention dispatcher
        # (resolve_fp_drift_kwargs), exactly as the single-solver iterators do via
        # _init_solver_signatures. One set per regime k because regimes may use different FP
        # solver types.
        self._fp_sig_params_k = [solver_signature(fp, "FP") for fp in fp_solvers]  # refuses one it cannot read (#2209)
        # Issue #2666: the HJB twin, so each regime's source -- the cross-regime term plus the problem's
        # own -- goes through resolve_source_kwarg like every other coupling loop's.
        self._hjb_sig_params_k = [solver_signature(h, "HJB") for h in hjb_solvers]
        # Issue #1489 (S1): per-regime FP drift-input convention, parallel to _fp_sig_params_k, so
        # resolve_fp_drift_kwargs routes each regime by convention rather than param presence.
        self._fp_drift_convention_k = [getattr(fp, "_drift_convention", None) for fp in fp_solvers]
        self._max_iter = validate_budget(max_iterations, type(self).__name__)  # #3002 class line 2
        self._tol = validate_tolerance(tolerance, type(self).__name__)  # #2922
        self._abs_tol = validate_tolerance(absolute_tolerance, type(self).__name__, "absolute_tolerance", optional=True)
        given = damping_argument(damping, "RegimeSwitchingIterator")
        self.damping = DampingPolicy.constant(0.5) if given is None else given
        self._update_scheme = update_scheme

        # Validate dimensions
        K = regime_config.n_regimes
        if len(problems) != K:
            msg = f"Need {K} problems for {K} regimes, got {len(problems)}"
            raise ValueError(msg)
        if len(hjb_solvers) != K:
            msg = f"Need {K} HJB solvers for {K} regimes, got {len(hjb_solvers)}"
            raise ValueError(msg)
        if len(fp_solvers) != K:
            msg = f"Need {K} FP solvers for {K} regimes, got {len(fp_solvers)}"
            raise ValueError(msg)
        # RFC #1574 C14 / Issue #1603: each regime HJB-FP pair is an adjoint pair; guard every pair
        # AFTER the count validation above, so a wrong-length list raises the clean count error first.
        for _k in range(K):
            assert_paired_solver_sigma(hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]")
            assert_paired_solver_geometry(
                hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]", problem=problems[_k]
            )
            refuse_a_pair_a_coupled_solve_does_not_accept(
                hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]"
            )

        regime_config.validate()
        # Only meaningful once validate() has established the generator structure the
        # integrating factor relies on (non-negative off-diagonals, zero row sums).
        self._assert_outflow_horizon_representable(K, regime_config.transition_matrix)
        self._assert_fp_boundary_data_is_homogeneous(K, regime_config.transition_matrix)
        self._last_result: SolverResult | None = None

    def _assert_fp_boundary_data_is_homogeneous(self, K: int, Q: NDArray) -> None:
        """Refuse FP boundary data the integrating factor would silently rescale.

        ``m^k = exp(-q_k t) n^k`` reproduces the intended equation only for operations
        positively homogeneous of degree 1. The operator, the non-negativity clip and the
        mass-fabrication ratio all are. **Imposing inhomogeneous boundary data is not**:
        it is affine, so the solver pins ``n^k`` to ``g`` and the recovered density carries
        ``g * exp(-q_k t)`` instead of ``g``. Measured on a two-regime fixture with
        ``dirichlet_bc(value=0.2)``, ``m(T, x_min)`` came back 0.180967 and 0.163746 against
        the intended 0.2 -- ratios matching ``exp(-q_k T)`` to six digits at two different
        rates.

        Refusing is the honest disposition rather than the capability: carrying the factor
        into the boundary data means making it time-dependent inside the FP solve, which is
        a larger change than the positivity fix this guard belongs to (Issue #1805).

        Zero data of ANY type is fine -- ``g = 0`` makes the condition homogeneous, so
        no-flux, homogeneous Neumann and homogeneous Dirichlet all pass. ``bc_types=None``
        because the transform breaks on inhomogeneous data of *every* type, unlike #1686's
        gate, which honours all types but Neumann.

        Two things this guard got wrong on its first cut, both reachable by ordinary
        constructor arguments and both returning the rescaled density:

        - it read ``problem.geometry.boundary_conditions`` while the solve uses what the FP
          solver resolved, which a BC handed to the solver outranks. See
          ``_fp_boundary_conditions``.
        - it iterated ``segments`` and never read ``default_bc``/``default_value``. A
          fall-through wall carries data too; #1686 had already closed that exact hole in
          ``base_solver.py`` 300 lines away, which is why the predicate is now shared
          rather than restated here.
        """
        from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

        for k in range(K):
            if self._outflow_rate(k, K, Q) == 0.0:
                continue  # no factor is applied to this regime, so nothing is rescaled
            bc = _fp_boundary_conditions(self._fp[k])
            offences = describe_inhomogeneous_bc_data(bc, bc_types=None)
            if offences:
                msg = (
                    f"RegimeSwitchingIterator[regime {k}]: the boundary conditions this FP solver "
                    f"will impose carry data that is not verifiably zero: {offences}. Since Issue "
                    "#1681 the diagonal outflow is carried by the factor exp(-q_k t), which is "
                    "exact only for boundary conditions homogeneous in the density; with data "
                    "g != 0 the solve would return g*exp(-q_k t) at the boundary instead of g, "
                    "silently. Use homogeneous data -- no-flux, or zero Dirichlet/Neumann, on "
                    "both the segments and the fall-through default. Inhomogeneous data on a "
                    "regime with q_k > 0 is Issue #1805."
                )
                raise ValueError(msg)

    def _assert_outflow_horizon_representable(self, K: int, Q: NDArray) -> None:
        """Refuse a horizon on which the diagonal integrating factor loses the density.

        ``_make_fp_source`` scales the inflow by ``exp(q_k t)`` and ``solve`` divides it
        back out. In real arithmetic that is exact for any ``q_k T``; in float64 the source
        spans ``exp(q_k T)`` across the horizon, so past a few tens of e-folds the early
        timesteps are computed against a source many orders below the late ones and the
        recovered density loses its leading digits. Stopping is the honest response --
        silently returning it is the defect class this fix exists to remove.
        """
        for k in range(K):
            q_k = self._outflow_rate(k, K, Q)
            # Nt*dt, NOT T. The factor is evaluated on the grid _undo_integrating_factor
            # builds -- `np.arange(Nt + 1) * dt` -- and `dt` is computed once in
            # MFGProblem.__init__ while `T` stays publicly assignable (#1797), so the two
            # disagree exactly when someone sets T afterwards. Measuring T would have this
            # guard checking a horizon the transform never spans.
            p = self._problems[k]
            span = q_k * p.Nt * p.dt
            if span > _MAX_OUTFLOW_HORIZON:
                msg = (
                    f"RegimeSwitchingIterator[regime {k}]: total outflow rate q_k={q_k:.4g} over "
                    f"the solved horizon Nt*dt={p.Nt * p.dt:.4g} (problem.T reads {p.T:.4g}) gives "
                    f"q_k*Nt*dt={span:.4g}, above the limit "
                    f"{_MAX_OUTFLOW_HORIZON:.0f} at which the diagonal integrating factor "
                    "(Issue #1681) stays accurate in float64. Shorten T, lower the transition "
                    "rates, or solve the horizon in segments and restart the iterator from the "
                    "intermediate densities."
                )
                raise ValueError(msg)

    def _make_hjb_source(
        self,
        k: int,
        K: int,
        Q: NDArray,
        Us_full: list[NDArray],
        Us_new: list[NDArray | None],
        problem_source: Callable | None = None,
    ) -> Callable:
        """Build HJB source term for regime k with cross-coupling.

        Captures current state via explicit arguments (not closures over
        loop variables) to satisfy ruff B023.

        ``problem_source`` is regime k's own composed source (``compose_hjb_source``), added to the
        cross term. Both enter the solver through the one ``source_term`` channel, so they share its
        sign: the solver subtracts the source, and the problem's source keeps the sign
        CONVENTIONS.md section 2 gives it (Issue #2666, which found it dropped here).

        Note: Us_new is a mutable list reference. For Gauss-Seidel, this is
        intentional — when solving regime k, Us_new[j] for j < k contains
        the already-updated value function, providing the sequential update.
        """
        update_scheme = self._update_scheme
        dt_k = self._problems[k].dt
        Nt_k = self._problems[k].Nt

        def source(t: float, x: NDArray, *, hjb_step: int) -> NDArray:
            s = np.zeros(x.shape[0])
            n = min(round(t / dt_k), Nt_k) if dt_k > 0 else 0
            for j in range(K):
                if j != k:
                    # Gauss-Seidel: use updated v^j if already solved
                    if update_scheme == "gauss_seidel" and Us_new[j] is not None:
                        u_j = Us_new[j]
                    else:
                        u_j = Us_full[j]
                    # Each level as its values at the source's points, in the geometry's order (#2997).
                    u_k_n = IterationState.level_at_points(Us_full[k][n] if n < Us_full[k].shape[0] else Us_full[k][-1])
                    u_j_n = IterationState.level_at_points(u_j[n] if n < u_j.shape[0] else u_j[-1])
                    # The DPP chain term sum_j Q[k,j](v^k - v^j) sits on the HJB LHS
                    # (-v^k_t + H^k - (sigma^2/2)Lap + cross = 0). The HJB solver subtracts
                    # the source (Phi_U -= source_term, base_hjb), so source = -cross. Passing
                    # +cross flipped the inter-regime coupling sign (2026-06-10 audit, #1251);
                    # the FP source below already carries the correct +inflow/-outflow sign.
                    s -= Q[k, j] * (u_k_n - u_j_n)
            if problem_source is not None:
                s = s + problem_source(t, x, hjb_step=hjb_step)
            return s

        return source

    def _make_fp_source(
        self,
        k: int,
        K: int,
        Q: NDArray,
        Ms: list[NDArray],
        problem_source: Callable | None = None,
    ) -> Callable:
        """Build the FP inflow source for regime k, pre-scaled by the integrating factor.

        The mass-transfer right-hand side splits into an off-diagonal inflow and a
        diagonal outflow::

            d_t m^k - L^k[m^k] = sum_{j!=k} Q[j,k] m^j  -  q_k m^k,   q_k = sum_{j!=k} Q[k,j]

        Only the first part is genuinely external. The second is linear in the unknown,
        and passing it as a lagged source is what drove ``divergence_upwind`` negative
        (Issue #1681): a positivity-preserving ``L^k`` guarantees non-negativity against a
        **non-negative** source, and ``-q_k m^k`` evaluated at the previous Picard iterate
        is neither non-negative nor proportional to the density actually present, so it
        subtracts mass the current iterate no longer has.

        Substituting ``m^k = exp(-q_k t) n^k`` removes the diagonal exactly::

            d_t n^k - L^k[n^k] = exp(+q_k t) * sum_{j!=k} Q[j,k] m^j

        ``RegimeSwitchingConfig.validate`` enforces ``Q[j,k] >= 0`` off-diagonal, so this
        source is non-negative and ``n^k >= 0`` follows from the scheme; ``solve`` then
        recovers ``m^k = exp(-q_k t) n^k >= 0``. The remaining lag is on the inflow only,
        where it costs accuracy rather than positivity.

        ``problem_source`` is regime k's own composed FP source ``S^k`` (``compose_fp_source``,
        Issue #2666). It is external like the inflow, so it takes the same factor:
        ``d_t n^k - L^k[n^k] = exp(+q_k t) * (sum_{j!=k} Q[j,k] m^j + S^k)``. Unlike the inflow it
        carries no sign guarantee, so a negative ``S^k`` is outside the positivity argument above.
        """
        dt_k = self._problems[k].dt
        Nt_k = self._problems[k].Nt
        q_k = self._outflow_rate(k, K, Q)

        def source(t: float, x: NDArray) -> NDArray:
            n = min(round(t / dt_k), Nt_k) if dt_k > 0 else 0
            s = np.zeros(x.shape[0])
            for j in range(K):
                if j != k:
                    m_j = IterationState.level_at_points(Ms[j][n] if n < Ms[j].shape[0] else Ms[j][-1])
                    s += Q[j, k] * m_j  # inflow from j
            if problem_source is not None:
                s = s + problem_source(t, x)
            return np.exp(q_k * t) * s

        return source

    @staticmethod
    def _outflow_rate(k: int, K: int, Q: NDArray) -> float:
        """Total transition rate out of regime k, ``q_k = sum_{j!=k} Q[k,j]``."""
        return float(sum(Q[k, j] for j in range(K) if j != k))

    def _undo_integrating_factor(self, k: int, q_k: float, N_k: NDArray) -> NDArray:
        """Recover ``m^k = exp(-q_k t) n^k`` on regime k's time grid."""
        t_grid = np.arange(self._problems[k].Nt + 1) * self._problems[k].dt
        factor = np.exp(-q_k * t_grid)
        return N_k * factor.reshape((-1,) + (1,) * (N_k.ndim - 1))

    @verdict_reads_inner_failures(lambda self: list(self._hjb), fp_solvers_of=lambda self: list(self._fp))
    def solve(self) -> SolverResult:
        """Run Picard iteration over K coupled regime systems.

        Returns
        -------
        SolverResult
            U and M of shape (K, Nt+1, *shape), regime k's at ``U[k]`` and ``M[k]``, and ``components`` K (#2997). Its
            ``mass_conservation_error`` is the total mass's drift, since Q moves mass between regimes; each regime's own
            is in ``metadata["per_component"]``. On a diverged HJB, each regime the sweep solved holds that HJB output
            as its U, the diverged regime's with its NaN kept (#1718); the later regimes' U, and every M, are the
            iterate after the last finite sweep.
        """
        refuse_a_capped_exit_in_a_coupled_solve(self._fp, "RegimeSwitchingIterator.solve")
        K = self._regime.n_regimes
        Q = self._regime.transition_matrix
        # Re-check HERE, not only in __init__: the transform reads Q and the FP solvers'
        # boundary conditions at solve time, and both are mutable objects held by reference.
        # Construction-time-only versions of these guards were reachable two ways, each
        # returning g*exp(-q_k t) at the boundary instead of g:
        #   - assigning fp.boundary_conditions after the iterator was built;
        #   - building at Q = 0 (which validate() accepts, and which makes q_k = 0 so the
        #     boundary check skips every regime) and then filling the array in place --
        #     the ordinary shape of a rate sweep that reuses one iterator. That also walked
        #     past the horizon guard: built at q_k*T = 0, solved at 200 against a limit of 50.
        # The repo already treats a construction-time BC snapshot as a defect class:
        # fp_semi_lagrangian_adjoint.py declines to cache the geometry's BC for this reason,
        # and #2475 records the same bypass for _validate_bc_support.
        # validate() first: both asserts below document the generator structure it establishes
        # (non-negative off-diagonals, zero row sums) as their precondition, and Q is the same
        # mutable array they re-read.
        self._regime.validate()
        self._assert_outflow_horizon_representable(K, Q)
        self._assert_fp_boundary_data_is_homogeneous(K, Q)

        # Each regime's iterate from its one owner (#2997): its layout, the grid's shape or the pair's DOF count on a
        # mesh, and its cold start, u(T) at m(0) in every row of U and m(0) with the FP's prescribed values in M, the
        # iterate every reader of the first sweep reads -- its HJB, its sources, the inflow into the other regimes, the
        # drift router and the early return (#2991, #2905). Its u(T) is read through the regime's HJB solver's
        # binding, so a terminal coupling solves off a grid (#1642).
        states = [
            IterationState(
                self._problems[k],
                self._hjb[k],
                self._fp[k],
                reader=f"RegimeSwitchingIterator[regime {k}]",
                terminal_binding=hjb_terminal_binding(self._hjb[k]),
                unstructured_mesh=True,
            )
            for k in range(K)
        ]
        refuse_components_off_one_grid(
            self._problems,
            [state.solution_shape for state in states],
            reader="RegimeSwitchingIterator",
            component="regime",
        )
        Us_full, Ms = [], []
        for state in states:
            U_k, M_k = state.start()
            Us_full.append(U_k)
            Ms.append(M_k)
        # One damping run per regime: Aitken relaxation reads that regime's own corrections (#2997 rulings 5 and 9).
        runs = [DampingRun(self.damping) for state in states]

        record = SweepRecord(K)
        density = DensityRecord()
        # The reason a spent budget reports, on every route (#3002, ruling 2)
        reason = BUDGET_SPENT
        measures = [p.spatial_measure() for p in self._problems]
        # The FP-output rule every coupled route reads, on the mass the route conserves (#2997; #3002 class line 1, the
        # user's ruling of 2026-11-27 and review 3's B1). Stage 2b moves it into the coupled driver.
        fp_output_rule = FPOutputRule([measure.l1 for measure in measures], self.MASS_INVARIANT)
        dts = [p.dt for p in self._problems]

        for iteration in range(self._max_iter):
            # The owner's refusals answer at every sweep, so a BC changed during the solve is refused at the next one
            # (#3005; #3002 stage 2a, ruling A). Stage 2b moves this call into the coupled driver.
            for state in states:
                state.read_owner()
            Us_new: list[Any] = [None] * K
            Ms_new: list[Any] = [None] * K
            terminals: list[Any] = [None] * K

            # --- HJB step: solve K backward equations with cross-terms ---
            for k in range(K):
                M_k = Ms[k]
                # Issue #2666: regime k's own source, composed from the iterates this solve starts from.
                hjb_source = self._make_hjb_source(
                    k,
                    K,
                    Q,
                    Us_full,
                    Us_new,
                    compose_hjb_source(self._problems[k], M_k, Us_full[k], reader="RegimeSwitchingIterator"),
                )
                hjb_sig_params_k = self._hjb_sig_params_k[k]
                hjb_kwargs = resolve_source_kwarg(
                    hjb_sig_params_k,
                    hjb_source,
                    type(self._hjb[k]).__name__,
                    "solve_hjb_system",
                    "HJB",
                    origin=_REGIME_SOURCE_ORIGIN.format(term="cross-regime term sum_j Q[k,j](u_k - u_j)"),
                )

                # u(T) at the density this regime's HJB solve uses (#1642 stage 2): the solve and the write-back after
                # the update both read it.
                terminal_k = terminals[k] = states[k].terminal_at(M_k[-1])
                # The density, u(T) and the previous iterate, each copied (`call_handed`, #3002 class line 7)
                U_k = call_handed(self._hjb[k].solve_hjb_system, M_k, terminal_k, Us_full[k], **hjb_kwargs)
                Us_new[k] = U_k

                # Issue #1718: every regime's HJB is solved before any FP runs, and `_make_fp_source`
                # below reads the whole `Us_new` list, so one regime's NaN would reach every other
                # regime's mass-transfer source before the FP solver failed and blamed its own CFL.
                diverged = diverged_value_function(
                    U_k, terminal_k, site=f"RegimeSwitchingIterator[regime {k}]", density=M_k, iteration=iteration
                )
                if diverged is not None:
                    Us_new[k] = diverged
                    # Regimes after k were never solved this sweep and `Us_new` initialises to
                    # `None`. Returning that would break this result's own documented contract --
                    # `values: list[NDArray]`, each of the regime's iterate shape -- and any consumer looping
                    # over `values` to find the NaN would hit `None` first. Carry the previous
                    # iterate for the unsolved regimes: a real value function of the right shape,
                    # and the honest reading of "this regime did not advance".
                    values = [Us_new[j] if j <= k else Us_full[j] for j in range(K)]
                    record.diverged()
                    return self._result(values, list(Ms), record, False, "diverged_nan", density.measured)

            # --- FP step: solve K forward equations with mass transfer ---
            for k in range(K):
                # Issue #2666: regime k's own FP source, composed from the density this solve replaces and the U it
                # consumes.
                fp_source = self._make_fp_source(k, K, Q, Ms, compose_fp_source(self._problems[k], Ms[k], Us_new[k]))

                m0_k = states[k].m0
                # Issue #1315 (Refs #1043): route the value function through the
                # drift-convention dispatcher instead of passing U as drift_field. After the
                # v0.18.6 rename drift_field is the velocity alpha*, not the U-potential; for a
                # smooth separable H the FP solver must receive U via potential_field and derive
                # the velocity internally. Passing drift_field=U is silent-wrong-equilibrium.
                # Mirrors FixedPointIterator.solve() / fictitious_play (#1299), per-regime: each
                # regime has its own problem (Hamiltonian/geometry) and FP solver signature.
                fp_sig_params_k = self._fp_sig_params_k[k]
                fp_kwargs: dict[str, Any] = resolve_source_kwarg(
                    fp_sig_params_k,
                    fp_source,
                    type(self._fp[k]).__name__,
                    "solve_fp_system",
                    "FP",
                    origin=_REGIME_SOURCE_ORIGIN.format(term="inflow sum_j Q[j,k] m_j"),
                )
                drift_kwargs = resolve_fp_drift_kwargs(
                    self._problems[k],
                    fp_sig_params_k,
                    None,
                    Us_new[k],
                    Ms[k],
                    drift_convention=self._fp_drift_convention_k[k],
                    fp_solver=self._fp[k],
                )
                fp_kwargs.update(drift_kwargs)
                N_k = call_handed(self._fp[k].solve_fp_system, m0_k, **fp_kwargs)
                # The solve returned n^k; the diagonal outflow lives in the integrating
                # factor, not in the source (see _make_fp_source, Issue #1681).
                Ms_new[k] = self._undo_integrating_factor(k, self._outflow_rate(k, K, Q), N_k)

            # The FP-output rule, before the change is measured, which refuses a non-finite one (#2578). A stop publishes
            # the sweep's HJB and FP outputs (ruling E).
            stop = fp_output_rule.stop(Ms_new, Ms, site="RegimeSwitchingIterator", iteration=iteration)
            if stop is not None:
                record.diverged()
                density.fp_outputs_published += 1
                return self._result(Us_new, Ms_new, record, False, stop, density.measured)

            # --- Convergence: the sweep's output against its input, BEFORE damping ---
            # Gate on BOTH the value function AND the density change (the canonical (u, m) criterion),
            # and on the map's output: after damping the change is `theta` times this one, so the
            # damping factor bought the verdict (#1684 item 7). Each regime's change is its relative L2
            # change in its own problem's measure, and the criterion takes the max over regimes (#2555).
            # Every sweep is judged, the first included, as on every route: the owner holds one verdict measurement
            # (the approver's ruling of 2026-11-25, #2997).
            per_regime = [
                sweep_change(Us_new[k], Us_full[k], Ms_new[k], Ms[k], dts[k], l2=measures[k].l2) for k in range(K)
            ]
            worst = worst_sweep_change(per_regime, "regime")
            met, criteria_reason = check_convergence_criteria(
                worst["l2distu_rel"],
                worst["l2distm_rel"],
                worst["l2distu_abs"],
                worst["l2distm_abs"],
                self._tol,
                self._abs_tol,
            )

            # A met criterion ends the solve at the pair it judged; the update of that pair is judged by no sweep.
            if not met:
                # --- Damping, per regime and field (the policy, #2997), then the write-back: level 0 to m(0), and U's
                # terminal row to the u(T) this sweep's HJB solve was given ---
                for k in range(K):
                    U_k, M_k = runs[k].update(iteration, Us_full[k], Us_new[k], Ms[k], Ms_new[k])
                    Us_new[k], Ms_new[k] = states[k].write_back(U_k, M_k, terminals[k])
                density.updates += 1
                # The post-update rule every coupled route reads (#3002 class line 1); a stop publishes the iterate it judged
                stop = updated_iterate_stop(
                    Us_new,
                    Ms_new,
                    producer="by the sweep's update",
                    site="RegimeSwitchingIterator",
                    iteration=iteration,
                )
                if stop is not None:
                    record.diverged()
                    return self._result(Us_new, Ms_new, record, False, stop, density.measured)
                Us_full, Ms = Us_new, Ms_new
            record.measured(per_regime)

            if met:
                return self._result(Us_full, Ms, record, True, criteria_reason, density.measured)

        return self._result(Us_full, Ms, record, False, reason, density.measured)

    def _result(
        self,
        values: list[NDArray],
        densities: list[NDArray],
        record: SweepRecord,
        converged: bool,
        reason: str,
        fp_output_available: bool,
    ) -> SolverResult:
        names = self._regime.regime_names
        self._last_result = coupled_result(
            U=values,
            M=densities,
            record=record,
            converged=converged,
            reason=reason,
            solver_name="RegimeSwitchingIterator",
            damping=self.damping,
            problems=self._problems,
            fp_solvers=self._fp,
            fp_output_available=fp_output_available,
            component_names=[str(k) for k in range(len(values))] if names is None else list(names),
            invariant=self.MASS_INVARIANT,
        )
        return self._last_result

    def get_results(self) -> tuple:
        """The last solve's U and M, every regime's, of shape (K, Nt+1, *shape) (required by BaseCouplingIterator)."""
        if self._last_result is not None:
            return self._last_result.U, self._last_result.M
        raise RuntimeError("No solution computed yet. Call solve() first.")

    def validate_solution(self) -> dict[str, Any]:
        """Placeholder for solution validation."""
        return {}
