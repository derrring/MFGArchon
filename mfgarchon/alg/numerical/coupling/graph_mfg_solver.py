"""
Picard iteration for a graph whose nodes each have their own HJB-FP system.

The coupling enters through the source terms of each node's two solvers, on the right-hand side, as in
`mfgarchon.alg.numerical.coupling.graph_coupling`:

    -dv^k/dt + H^k(x, Dv^k, m^k) = diffusion of v^k + S_hjb^k(all nodes)
     dm^k/dt - L^k[m^k]          = S_fp^k(all nodes)

A game with finitely many states and no space at a node is `NetworkHJBSolver`'s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.alg.numerical.coupling.base_mfg import (
    BaseCouplingIterator,
    assert_paired_solver_geometry,
    assert_paired_solver_sigma,
    call_handed,
    hjb_terminal_binding,
    refuse_a_capped_exit_in_a_coupled_solve,
    solver_signature,
)
from mfgarchon.alg.numerical.coupling.fixed_point_utils import (
    BUDGET_SPENT,
    FPOutputRule,
    check_convergence_criteria,
    resolve_fp_drift_kwargs,
    updated_iterate_stop,
    verdict_reads_inner_failures,
)
from mfgarchon.alg.numerical.coupling.graph_coupling import _get_time_slice
from mfgarchon.alg.numerical.coupling.source_composition import (
    _problem_hjb_source_terms,
    coupling_binding_for,
    hjb_source_fields,
    hjb_source_is_active,
)
from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.config.core import validate_budget, validate_tolerance
from mfgarchon.config.damping import DampingPolicy, damping_argument
from mfgarchon.core.mfg_problem import _call_problem_source
from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.types.callable_protocols import evaluate_solver_source
from mfgarchon.utils.convergence import sweep_change, worst_sweep_change

from .coupled_result import DensityRecord, MassInvariant, SweepRecord, coupled_result, refuse_components_off_one_grid
from .damping_run import DampingRun
from .fixed_point_utils import diverged_value_function
from .iteration_state import IterationState

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.coupling.graph_coupling import GraphCouplingOperator
    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult


class GraphMFGSolver(BaseCouplingIterator):
    """Picard sweeps over the nodes of a graph, each with its own problem, HJB solver and FP solver.

    Experimental.

    A sweep solves every node's HJB equation at the densities and value functions of the sweep's start, then every
    node's FP equation at the value functions just found and the densities of the sweep's start. A
    `GraphCouplingOperator` gives the sources. `RegimeSwitchingIterator` solves the system whose coupling is a
    Markov chain's generator, and carries the outflow by an integrating factor; here an outflow is a source at the
    sweep's starting density.

    Parameters
    ----------
    problems : list[MFGProblem]
        One per node, all on one grid and one time grid. The solve refuses time grids and grid shapes that differ. It
        does not compare where the grids lie, and couples grid point i of one problem to grid point i of the others.
    coupling : GraphCouplingOperator
        `AdjacencyCoupling`, `LaplacianCoupling` or your own.
    hjb_solvers : list[BaseHJBSolver]
        One per node.
    fp_solvers : list[BaseFPSolver]
        One per node.
    max_iterations : int
        The largest number of sweeps.
    tolerance : float
        Bound on the largest relative L2 change of a sweep, over nodes and over the value function and the density,
        each node's in its own problem's measure. The change is the sweep's output before damping against its input
        (docs/user/CONVENTIONS.md § 9).
    damping : DampingPolicy | None
        Each node's damping of U and M, applied per node: under Aitken relaxation every node has its own factor.
        None is ``DampingPolicy.constant(0.5)``.
    absolute_tolerance : float | None
        If given, the largest absolute L2 change must also fall below it.

    Example
    -------
    >>> from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
    >>> A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    >>> coupling = AdjacencyCoupling(A, alpha=0.1, beta=0.05)
    >>> solver = GraphMFGSolver(
    ...     problems=[p1, p2, p3],
    ...     coupling=coupling,
    ...     hjb_solvers=[hjb1, hjb2, hjb3],
    ...     fp_solvers=[fp1, fp2, fp3],
    ... )
    >>> result = solver.solve()
    """

    #: The mass this route's model conserves, the nodes exchange mass through the coupling: what its result's
    #: `mass_conservation_error` and its FP-output rule's magnitude both read (`MassInvariant`)
    MASS_INVARIANT: ClassVar[MassInvariant] = MassInvariant.TOTAL

    def __init__(
        self,
        problems: list[MFGProblem],
        coupling: GraphCouplingOperator,
        hjb_solvers: list[BaseHJBSolver],
        fp_solvers: list[BaseFPSolver],
        max_iterations: int = 50,
        tolerance: float = 1e-5,
        damping: DampingPolicy | None = None,
        absolute_tolerance: float | None = None,
    ):
        # The base reads problems[0] alone
        super().__init__(problems[0])
        for other in problems[1:]:
            refuse_what_this_route_does_not_read(other, type(self))
        self._problems = problems
        self._coupling = coupling
        self._hjb = hjb_solvers
        self._fp = fp_solvers
        # Each node's FP solver's signature, by which `resolve_fp_drift_kwargs` hands it the value function. One per
        # node, since the nodes may use different solvers. A signature that cannot be read is refused
        self._fp_sig_params_k = [solver_signature(fp, "FP") for fp in fp_solvers]
        # Each node's FP solver's declared reading of its drift input, a velocity or a potential
        self._fp_drift_convention_k = [getattr(fp, "_drift_convention", None) for fp in fp_solvers]
        self._max_iter = validate_budget(max_iterations, type(self).__name__)
        self._tol = validate_tolerance(tolerance, type(self).__name__)
        self._abs_tol = validate_tolerance(absolute_tolerance, type(self).__name__, "absolute_tolerance", optional=True)
        given = damping_argument(damping, "GraphMFGSolver")
        self.damping = DampingPolicy.constant(0.5) if given is None else given

        N = coupling.n_nodes
        if len(problems) != N:
            raise ValueError(f"Need {N} problems for {N} nodes, got {len(problems)}")
        if len(hjb_solvers) != N:
            raise ValueError(f"Need {N} HJB solvers for {N} nodes, got {len(hjb_solvers)}")
        if len(fp_solvers) != N:
            raise ValueError(f"Need {N} FP solvers for {N} nodes, got {len(fp_solvers)}")
        # Each node's pair is checked: one volatility, one geometry, and a pair a coupled solve accepts
        for _k in range(N):
            assert_paired_solver_sigma(hjb_solvers[_k], fp_solvers[_k], f"GraphMFGSolver[node {_k}]")
            assert_paired_solver_geometry(
                hjb_solvers[_k], fp_solvers[_k], f"GraphMFGSolver[node {_k}]", problem=problems[_k]
            )
            refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solvers[_k], fp_solvers[_k], f"GraphMFGSolver[node {_k}]")

        # dt enters _get_time_slice when the coupling callable is invoked by each HJB/FP solver at its current time
        # step; the nodes share one time grid, which the solve refuses otherwise (refuse_components_off_one_grid).
        self._dt = problems[0].T / problems[0].Nt

        self._N = N
        self._last_result: SolverResult | None = None

    @verdict_reads_inner_failures(lambda self: list(self._hjb), fp_solvers_of=lambda self: list(self._fp))
    def solve(self) -> SolverResult:
        """Run the sweeps.

        Returns
        -------
        SolverResult
            U and M of shape (N, Nt+1, *shape), node k's at ``U[k]`` and ``M[k]``, and ``components`` N. Its
            ``mass_conservation_error`` is the total mass's drift, since a coupling can move mass between nodes.
            The total itself moves by design where the adjacency's weighted in- and out-degrees differ at some
            node, or a custom ``coupling_fp`` adds mass (`MassInvariant.TOTAL`); each node's own drift is in
            ``metadata["per_component"]``. On a diverged HJB, each node the sweep solved holds that HJB output as
            its U, the diverged node's with its NaN kept; the later nodes' U, and every M, are the iterate after
            the last finite sweep.
        """
        refuse_a_capped_exit_in_a_coupled_solve(self._fp, "GraphMFGSolver.solve")
        N = self._N

        # Each node's iterate from its one owner: its layout, the grid's shape or the pair's DOF count on a mesh, and
        # its cold start, u(T) at m(0) in every row of U and m(0) with the FP's prescribed values in M. Its u(T) is read
        # through the node's HJB solver's binding, so a terminal coupling solves off a grid.
        states = [
            IterationState(
                self._problems[k],
                self._hjb[k],
                self._fp[k],
                reader=f"GraphMFGSolver[node {k}]",
                terminal_binding=hjb_terminal_binding(self._hjb[k]),
                unstructured_mesh=True,
            )
            for k in range(N)
        ]
        refuse_components_off_one_grid(
            self._problems, [state.solution_shape for state in states], reader="GraphMFGSolver", component="node"
        )
        Us_full, Ms = [], []
        for state in states:
            U_k, M_k = state.start()
            Us_full.append(U_k)
            Ms.append(M_k)
        # One damping run per node: Aitken relaxation reads that node's own corrections.
        runs = [DampingRun(self.damping) for state in states]

        record = SweepRecord(N)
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
            Us_new: list[NDArray] = [np.empty(0)] * N
            Ms_new: list[NDArray] = [np.empty(0)] * N
            terminals: list[NDArray] = [np.empty(0)] * N

            # The N backward equations, with the coupling
            for k in range(N):
                raw_coupling = self._coupling.compute_hjb_source(k, Us_full, Ms, self._dt)
                hjb_source = self._compose_hjb_source(k, Us_full, Ms, raw_coupling)
                # u(T) at the density this node's HJB solve uses: the solve and the write-back after the update both
                # read it.
                terminals[k] = states[k].terminal_at(Ms[k][-1])

                # The density, u(T) and the previous iterate, each copied (`call_handed`)
                U_k = call_handed(
                    self._hjb[k].solve_hjb_system, Ms[k], terminals[k], Us_full[k], source_term=hjb_source
                )
                Us_new[k] = U_k

                # Checked before the next node is solved, so that the stop names the HJB solve that diverged, and no
                # other solve reads its output.
                diverged = diverged_value_function(
                    U_k,
                    terminals[k],
                    site=f"GraphMFGSolver[node {k}]",
                    # `compute_hjb_source` is handed every node's density, whichever of them a coupling reads.
                    density=np.concatenate([np.ravel(m) for m in Ms]),
                    iteration=iteration,
                )
                if diverged is not None:
                    Us_new[k] = diverged
                    # The nodes after k were not solved in this sweep, and hold the previous iterate: a value function
                    # of the node's shape, so a consumer that loops over the values to find the NaN reaches it.
                    values = [Us_new[j] if j <= k else Us_full[j] for j in range(N)]
                    record.diverged()
                    return self._result(values, Ms, record, False, "diverged_nan", density.measured)

            # The N forward equations, with the coupling
            for k in range(N):
                raw_coupling = self._coupling.compute_fp_source(k, Us_new, Ms, self._dt)
                fp_source = self._compose_fp_source(k, Us_new, Ms, raw_coupling)

                m0_k = states[k].m0
                # `resolve_fp_drift_kwargs` hands the value function over as the potential or the velocity that this
                # node's FP solver declares it reads. U handed over as ``drift_field`` would be read as a velocity, and
                # solve another equation with no error.
                fp_kwargs: dict[str, Any] = {"source_term": fp_source}
                fp_sig_params_k = self._fp_sig_params_k[k]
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
                Ms_new[k] = call_handed(self._fp[k].solve_fp_system, m0_k, **fp_kwargs)

            # The FP-output rule, before the change is measured, which refuses a non-finite one. A stop publishes the
            # sweep's HJB and FP outputs.
            stop = fp_output_rule.stop(Ms_new, Ms, site="GraphMFGSolver", iteration=iteration)
            if stop is not None:
                record.diverged()
                density.fp_outputs_published += 1
                return self._result(Us_new, Ms_new, record, False, stop, density.measured)

            # The sweep's output against its input, before damping: after damping the change is theta times this one, so
            # the damping factor would buy the verdict. Both fields are judged, each node's by its relative L2 change in
            # its own problem's measure, and the criterion takes the largest.
            per_node = [
                sweep_change(Us_new[k], Us_full[k], Ms_new[k], Ms[k], dts[k], l2=measures[k].l2_norm) for k in range(N)
            ]
            worst = worst_sweep_change(per_node, "node")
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
                # Damping, per node and field, then the write-back: level 0 to m(0), and U's terminal row to the u(T)
                # this sweep's HJB solve was given
                for k in range(N):
                    U_k, M_k = runs[k].update(iteration, Us_full[k], Us_new[k], Ms[k], Ms_new[k])
                    Us_new[k], Ms_new[k] = states[k].write_back(U_k, M_k, terminals[k])
                density.updates += 1
                # The post-update rule every coupled route reads; a stop publishes the iterate it judged
                stop = updated_iterate_stop(
                    Us_new, Ms_new, producer="by the sweep's update", site="GraphMFGSolver", iteration=iteration
                )
                if stop is not None:
                    record.diverged()
                    return self._result(Us_new, Ms_new, record, False, stop, density.measured)
                Us_full, Ms = Us_new, Ms_new
            record.measured(per_node)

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
        self._last_result = coupled_result(
            U=values,
            M=densities,
            record=record,
            converged=converged,
            reason=reason,
            solver_name="GraphMFGSolver",
            damping=self.damping,
            problems=self._problems,
            fp_solvers=self._fp,
            fp_output_available=fp_output_available,
            component_names=[str(k) for k in range(self._N)],
            invariant=self.MASS_INVARIANT,
        )
        return self._last_result

    def _compose_hjb_source(
        self,
        k: int,
        Us_full: list[NDArray],
        Ms: list[NDArray],
        coupling_source: Callable[..., NDArray],
    ) -> Callable[..., NDArray]:
        """The graph coupling's source plus the node problem's own HJB source, the parts `hjb_source_fields` names
        (`source_term_hjb`, a `coupling_cost`, `nonlocal_operator`).

        An obstacle v >= Psi is not a source, which cannot carry the value function. A node's own
        ``HJBFDMSolver(constraint=)`` takes one: it projects the solution of each time step, and does not solve the
        variational inequality (#2046).
        """
        p = self._problems[k]
        if not hjb_source_is_active(p):
            return coupling_source
        # A node problem's coupling cost through the problem's own binding, on its grid; off a grid it is refused here,
        # before the first evaluation.
        binding = coupling_binding_for(p, reader="GraphMFGSolver") if "coupling_cost" in hjb_source_fields(p) else None

        dt = self._dt

        def composed(t: float, x_eval: NDArray, *, hjb_step: int, from_nodes: Any = None) -> NDArray:
            read = {"hjb_step": hjb_step, "from_nodes": from_nodes}
            s = evaluate_solver_source(coupling_source, t=t, x=x_eval, dimension=p.dimension, **read)
            # The node problem's own parts, from the function every coupled route composes them with, added to the
            # coupling's source in that function's order (source, F's part, nonlocal).
            for part in _problem_hjb_source_terms(p, Ms[k], Us_full[k], t, x_eval, dt, binding, **read).values():
                s = s + part
            return s

        return composed

    def _compose_fp_source(
        self,
        k: int,
        Us_new: list[NDArray],
        Ms: list[NDArray],
        coupling_source: Callable[[float, NDArray], NDArray],
    ) -> Callable[[float, NDArray], NDArray]:
        """The graph coupling's source plus the node problem's own FP source."""
        p = self._problems[k]
        has_problem_source = p.source_term_fp is not None
        if not has_problem_source:
            return coupling_source

        dt = self._dt

        def composed(t: float, x_eval: NDArray) -> NDArray:
            s = evaluate_solver_source(coupling_source, t=t, x=x_eval, dimension=p.dimension)
            v_t = _get_time_slice(Us_new[k], t, dt)
            m_t = _get_time_slice(Ms[k], t, dt)
            s = s + _call_problem_source(p, "source_term_fp", t=t, x=x_eval, m=m_t, v=v_t)
            return s

        return composed

    def get_results(self) -> tuple:
        """The last solve's U and M, every node's, of shape (N, Nt+1, *shape)."""
        if self._last_result is not None:
            return self._last_result.U, self._last_result.M
        raise RuntimeError("No solution computed yet. Call solve() first.")

    def validate_solution(self) -> dict[str, Any]:
        """Checks nothing, and returns an empty dict."""
        return {}
