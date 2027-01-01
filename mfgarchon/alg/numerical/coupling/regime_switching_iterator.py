"""
Picard iteration for K regimes that a continuous-time Markov chain with generator Q switches between.

    -dv^k/dt + H^k(x, Dv^k, m^k) + sum_{j!=k} Q[k,j] (v^k - v^j) = diffusion of v^k
     dm^k/dt - L^k[m^k] = sum_{j!=k} Q[j,k] m^j - q_k m^k,    q_k = sum_{j!=k} Q[k,j]

The HJB's cross term and the FP's inflow reach the solvers as sources. The outflow -q_k m^k is carried by an
integrating factor and not by a source, because a sink taken at the previous iterate defeats the scheme's positivity:
see `_make_fp_source`.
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
from mfgarchon.alg.numerical.coupling.graph_coupling import read_where_the_iterates_lie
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


# Largest q_k T taken. The integrating factor of the outflow, exp(q_k t), overflows float64 at about q_k t = 709; the
# limit stays far below that.
_MAX_OUTFLOW_HORIZON = 50.0

# What composed the source a regime's solver is handed, for resolve_source_kwarg's refusal: it always has one, so
# "remove the term from the problem", the advice for a problem's own source, does not apply.
_REGIME_SOURCE_ORIGIN = (
    "RegimeSwitchingIterator hands every regime's solve a source: its {term}, plus any source the regime's "
    "problem declares"
)


def _fp_boundary_conditions(fp_solver: Any) -> Any:
    """The BC object the FP solve will impose, which is not always ``problem.geometry.boundary_conditions``.

    A BC handed to the FP solver (``boundary_conditions=``) outranks the problem's shared one
    (`MFGProblem.get_boundary_conditions`), and the FP translates either, so the solver's own attribute is the
    answer.

    A solver that exposes no ``boundary_conditions`` attribute, as the weak-form family, which keeps its BC in
    ``_bc``, is asked through ``get_boundary_conditions()``, which ends in the FP's reading of the shared BC
    (``BaseFPSolver._fp_view_of_shared``). That reading is not the shared value: a shared Dirichlet exit is
    absorbing at the FP, its value dropped.
    """
    resolved = getattr(fp_solver, "boundary_conditions", None)
    if resolved is not None:
        return resolved
    return fp_solver.get_boundary_conditions()


class RegimeSwitchingIterator(BaseCouplingIterator):
    """Picard sweeps over K regimes, each with its own problem, HJB solver and FP solver, coupled by the generator Q.

    Experimental: docs/user/numerical_methods.md has its known limits.

    In `MultiPopulationIterator` the populations are coupled through the densities that their Hamiltonians read.
    Here each HJB has the terms Q[k,j] (v^k - v^j), and each FP moves mass between the regimes.

    Parameters
    ----------
    problems : list[MFGProblem]
        One per regime, all on one grid and one time grid. The solve refuses time grids and grid shapes that differ. It
        does not compare where the grids lie, and couples grid point i of one problem to grid point i of the others.
    regime_config : RegimeSwitchingConfig
        The generator Q and the regimes' names. A regime with q_k > 0 needs an FP solver whose boundary data is
        zero, and q_k T at most 50; anything else is refused.
    hjb_solvers : list[BaseHJBSolver]
        One per regime.
    fp_solvers : list[BaseFPSolver]
        One per regime.
    max_iterations : int
        The largest number of sweeps.
    tolerance : float
        Bound on the largest relative L2 change of a sweep, over regimes and over the value function and the
        density, each regime's in its own problem's measure. The change is the sweep's output before damping
        against its input (docs/user/CONVENTIONS.md § 9).
    damping : DampingPolicy | None
        Each regime's damping of U and M, applied per regime: under Aitken relaxation every regime has its own
        factor. None is ``DampingPolicy.constant(0.5)``: both fields damped from the first sweep.
    update_scheme : Literal["jacobi", "gauss_seidel"]
        Which v^j the HJB of regime k reads for j < k: "gauss_seidel" the one this sweep has just found, "jacobi"
        the previous sweep's.
    absolute_tolerance : float | None
        If given, the largest absolute L2 change must also fall below it.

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

    #: The mass this route's model conserves, the regimes exchange mass through Q: what its result's
    #: `mass_conservation_error` and its FP-output rule's magnitude both read (`MassInvariant`)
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
        # The base reads problems[0] alone
        super().__init__(problems[0])
        for other in problems[1:]:
            refuse_what_this_route_does_not_read(other, type(self))
        self._problems = problems
        self._regime = regime_config
        self._hjb = hjb_solvers
        self._fp = fp_solvers
        # Each regime's FP solver's signature, by which `resolve_fp_drift_kwargs` hands it the value function. One per
        # regime, since the regimes may use different solvers. A signature that cannot be read is refused
        self._fp_sig_params_k = [solver_signature(fp, "FP") for fp in fp_solvers]
        # Each regime's HJB solver's signature, by which `resolve_source_kwarg` hands it the regime's source
        self._hjb_sig_params_k = [solver_signature(h, "HJB") for h in hjb_solvers]
        # Each regime's FP solver's declared reading of its drift input, a velocity or a potential
        self._fp_drift_convention_k = [getattr(fp, "_drift_convention", None) for fp in fp_solvers]
        self._max_iter = validate_budget(max_iterations, type(self).__name__)
        self._tol = validate_tolerance(tolerance, type(self).__name__)
        self._abs_tol = validate_tolerance(absolute_tolerance, type(self).__name__, "absolute_tolerance", optional=True)
        given = damping_argument(damping, "RegimeSwitchingIterator")
        self.damping = DampingPolicy.constant(0.5) if given is None else given
        self._update_scheme = update_scheme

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
        # Each regime's pair is checked: one volatility, one geometry, and a pair a coupled solve accepts. After the
        # counts, so that a list of the wrong length is refused for its length.
        for _k in range(K):
            assert_paired_solver_sigma(
                hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]", problem=problems[_k]
            )
            assert_paired_solver_geometry(
                hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]", problem=problems[_k]
            )
            refuse_a_pair_a_coupled_solve_does_not_accept(
                hjb_solvers[_k], fp_solvers[_k], f"RegimeSwitchingIterator[regime {_k}]"
            )

        regime_config.validate()
        # After validate(), which establishes what the integrating factor relies on: no negative rate off the diagonal,
        # and rows that sum to 0.
        self._assert_outflow_horizon_representable(K, regime_config.transition_matrix)
        self._assert_fp_boundary_data_is_homogeneous(K, regime_config.transition_matrix)
        self._last_result: SolverResult | None = None

    def _assert_fp_boundary_data_is_homogeneous(self, K: int, Q: NDArray) -> None:
        """Refuse FP boundary data that the integrating factor would rescale.

        ``m^k = exp(-q_k t) n^k`` reproduces the intended equation only for operations that are positively
        homogeneous of degree 1. The operator, the non-negativity clip and the mass-fabrication ratio are.
        **Imposing boundary data g != 0 is not**: the solver sets ``n^k`` to ``g``, and the density recovered is
        ``g * exp(-q_k t)`` instead of ``g``. Carrying the factor into the boundary data is #1805.

        Zero data of any type is accepted: no-flux, homogeneous Neumann and homogeneous Dirichlet.
        ``bc_types=None`` because data of every type breaks the transform. The BC judged is the one the FP solver
        imposes (`_fp_boundary_conditions`), its fall-through default included.
        """
        from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

        for k in range(K):
            if self._outflow_rate(k, K, Q) == 0.0:
                continue  # No factor is applied to this regime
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
        """Refuse a horizon with q_k T above `_MAX_OUTFLOW_HORIZON`.

        ``_make_fp_source`` scales the inflow by ``exp(q_k t)``, and ``solve`` divides it back out. In real
        arithmetic that is exact for any ``q_k T``; in float64 the factor overflows at about ``q_k t = 709``.
        """
        for k in range(K):
            q_k = self._outflow_rate(k, K, Q)
            # Nt dt, the last time at which `_undo_integrating_factor` evaluates the factor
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
        """The HJB source of regime k: the cross term, and the regime's own source.

        ``problem_source`` is the regime's own composed source (``compose_hjb_source``). Both enter the solver on
        the right-hand side, where CONVENTIONS.md § 2 has a problem's source. The cross term is on the left of the
        equation, so it enters with a minus sign.

        ``Us_new`` is read when the source is evaluated and not copied. Its entry j holds this sweep's value
        function for j < k, which Gauss-Seidel reads, and None for the regimes not yet solved.
        """
        update_scheme = self._update_scheme
        dt_k = self._problems[k].dt
        Nt_k = self._problems[k].Nt

        def switching(t: float, points: NDArray) -> NDArray:
            s = np.zeros(points.shape[0])
            n = min(round(t / dt_k), Nt_k) if dt_k > 0 else 0
            for j in range(K):
                if j != k:
                    if update_scheme == "gauss_seidel" and Us_new[j] is not None:
                        u_j = Us_new[j]
                    else:
                        u_j = Us_full[j]
                    # Each level as its values at the source's points, in the geometry's order.
                    u_k_n = IterationState.level_at_points(Us_full[k][n] if n < Us_full[k].shape[0] else Us_full[k][-1])
                    u_j_n = IterationState.level_at_points(u_j[n] if n < u_j.shape[0] else u_j[-1])
                    # The cross term sum_j Q[k,j] (v^k - v^j) is on the left of -v^k_t + H^k - D Lap v^k + cross = 0,
                    # and the solver subtracts its source from that side, so source = -cross.
                    s -= Q[k, j] * (u_k_n - u_j_n)
            return s

        def source(t: float, x: NDArray, *, hjb_step: int, from_nodes: Any = None) -> NDArray:
            s = read_where_the_iterates_lie(lambda points: switching(t, points), x, from_nodes)
            if problem_source is not None:
                s = s + problem_source(t, x, hjb_step=hjb_step, from_nodes=from_nodes)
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
        """The FP source of regime k, the inflow and the regime's own source, scaled by the integrating factor.

        The mass transfer splits into an inflow and an outflow::

            d_t m^k - L^k[m^k] = sum_{j!=k} Q[j,k] m^j  -  q_k m^k,   q_k = sum_{j!=k} Q[k,j]

        The outflow is linear in the unknown and is not passed as a source: a positivity-preserving ``L^k`` keeps
        the density non-negative against a **non-negative** source, and ``-q_k m^k`` at the previous iterate is
        negative and not proportional to the density present, so it can subtract mass that the current iterate no
        longer has.

        Substituting ``m^k = exp(-q_k t) n^k`` removes it exactly::

            d_t n^k - L^k[n^k] = exp(+q_k t) * sum_{j!=k} Q[j,k] m^j

        ``RegimeSwitchingConfig.validate`` requires ``Q[j,k] >= 0`` off the diagonal, so this source is
        non-negative and ``n^k >= 0`` follows from the scheme; ``solve`` then recovers
        ``m^k = exp(-q_k t) n^k >= 0``. The inflow is still taken at the previous iterate, which costs accuracy
        within a sweep and not positivity.

        ``problem_source`` is the regime's own composed FP source ``S^k`` (``compose_fp_source``). It takes the
        same factor, and adds ``exp(+q_k t) S^k`` to that right-hand side. It carries no sign, so a negative
        ``S^k`` is outside the positivity argument above.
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
                    s += Q[j, k] * m_j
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
        """Run the sweeps.

        Returns
        -------
        SolverResult
            U and M of shape (K, Nt+1, *shape), regime k's at ``U[k]`` and ``M[k]``, and ``components`` K. Its
            ``mass_conservation_error`` is the total mass's drift, since Q moves mass between regimes; each
            regime's own is in ``metadata["per_component"]``. On a diverged HJB, each regime the sweep solved holds
            that HJB output as its U, the diverged regime's with its NaN kept; the later regimes' U, and every M,
            are the iterate after the last finite sweep.
        """
        refuse_a_capped_exit_in_a_coupled_solve(self._fp, "RegimeSwitchingIterator.solve")
        K = self._regime.n_regimes
        Q = self._regime.transition_matrix
        # Checked here and not only when the iterator is built: Q and each FP solver's boundary conditions are read at
        # the solve, and both can be changed in between, by a write into the array or an assignment to
        # ``fp.boundary_conditions``. validate() first, since the other two rely on what it establishes.
        self._regime.validate()
        self._assert_outflow_horizon_representable(K, Q)
        self._assert_fp_boundary_data_is_homogeneous(K, Q)

        # Each regime's iterate from its one owner: its layout, the grid's shape or the pair's DOF count on a mesh, and
        # its cold start, u(T) at m(0) in every row of U and m(0) with the FP's prescribed values in M. Every reader of
        # the first sweep reads it: the HJB, the sources, the inflow into the other regimes, the drift router and the
        # early return. Its u(T) is read through the regime's HJB solver's binding, so a terminal coupling solves off a
        # grid.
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
        # One damping run per regime: Aitken relaxation reads that regime's own corrections.
        runs = [DampingRun(self.damping) for state in states]

        record = SweepRecord(K)
        density = DensityRecord()
        # The reason a spent budget reports, on every route
        reason = BUDGET_SPENT
        measures = [p.spatial_measure() for p in self._problems]
        # The FP-output rule every coupled route reads, on the mass this route conserves
        fp_output_rule = FPOutputRule([measure.l1_norm for measure in measures], self.MASS_INVARIANT)
        dts = [p.dt for p in self._problems]

        for iteration in range(self._max_iter):
            # The owner's refusals answer at every sweep, so a BC changed during the solve is refused at the next one.
            for state in states:
                state.read_owner()
            Us_new: list[Any] = [None] * K
            Ms_new: list[Any] = [None] * K
            terminals: list[Any] = [None] * K

            # The K backward equations, with the cross terms
            for k in range(K):
                M_k = Ms[k]
                # The regime's own source, composed from the iterates this solve starts from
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

                # u(T) at the density this regime's HJB solve uses: the solve and the write-back after the update both
                # read it.
                terminal_k = terminals[k] = states[k].terminal_at(M_k[-1])
                # The density, u(T) and the previous iterate, each copied (`call_handed`)
                U_k = call_handed(self._hjb[k].solve_hjb_system, M_k, terminal_k, Us_full[k], **hjb_kwargs)
                Us_new[k] = U_k

                # Checked before the next regime is solved, so that the stop names the HJB solve that diverged, and no
                # other solve reads its output.
                diverged = diverged_value_function(
                    U_k, terminal_k, site=f"RegimeSwitchingIterator[regime {k}]", density=M_k, iteration=iteration
                )
                if diverged is not None:
                    Us_new[k] = diverged
                    # The regimes after k were not solved in this sweep, and hold the previous iterate: a value function
                    # of the regime's shape, so a consumer that loops over the values to find the NaN reaches it.
                    values = [Us_new[j] if j <= k else Us_full[j] for j in range(K)]
                    record.diverged()
                    return self._result(values, list(Ms), record, False, "diverged_nan", density.measured)

            # The K forward equations, with the mass transfer
            for k in range(K):
                # The regime's own FP source, composed from the density this solve replaces and the U it consumes
                fp_source = self._make_fp_source(k, K, Q, Ms, compose_fp_source(self._problems[k], Ms[k], Us_new[k]))

                m0_k = states[k].m0
                # `resolve_fp_drift_kwargs` hands the value function over as the potential or the velocity that this
                # regime's FP solver declares it reads. U handed over as ``drift_field`` would be read as a velocity,
                # and solve another equation with no error.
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
                # The solve returned n^k, with the outflow in the integrating factor (`_make_fp_source`)
                Ms_new[k] = self._undo_integrating_factor(k, self._outflow_rate(k, K, Q), N_k)

            # The FP-output rule, before the change is measured, which refuses a non-finite one. A stop publishes the
            # sweep's HJB and FP outputs.
            stop = fp_output_rule.stop(Ms_new, Ms, site="RegimeSwitchingIterator", iteration=iteration)
            if stop is not None:
                record.diverged()
                density.fp_outputs_published += 1
                return self._result(Us_new, Ms_new, record, False, stop, density.measured)

            # The sweep's output against its input, before damping: after damping the change is theta times this one, so
            # the damping factor would buy the verdict. Both fields are judged, each regime's by its relative L2 change
            # in its own problem's measure, and the criterion takes the largest.
            per_regime = [
                sweep_change(Us_new[k], Us_full[k], Ms_new[k], Ms[k], dts[k], l2=measures[k].l2_norm) for k in range(K)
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
                # Damping, per regime and field, then the write-back: level 0 to m(0), and U's terminal row to the u(T)
                # this sweep's HJB solve was given
                for k in range(K):
                    U_k, M_k = runs[k].update(iteration, Us_full[k], Us_new[k], Ms[k], Ms_new[k])
                    Us_new[k], Ms_new[k] = states[k].write_back(U_k, M_k, terminals[k])
                density.updates += 1
                # The post-update rule every coupled route reads; a stop publishes the iterate it judged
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
        """The last solve's U and M, every regime's, of shape (K, Nt+1, *shape)."""
        if self._last_result is not None:
            return self._last_result.U, self._last_result.M
        raise RuntimeError("No solution computed yet. Call solve() first.")

    def validate_solution(self) -> dict[str, Any]:
        """Checks nothing, and returns an empty dict."""
        return {}
