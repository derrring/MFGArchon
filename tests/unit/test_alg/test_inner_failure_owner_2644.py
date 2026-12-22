"""An inner nonlinear iteration that exhausts its budget hands its failure to one owner (#2644).

The HJB wrapper, `base_hjb.report_inner_solve_failure`, hands the failure to the one owner,
`mfgarchon.utils.exceptions.report_inner_failure`, which raises a `ConvergenceError` by default; under
`on_inner_failure="record"` it keeps the iterate, records the step for `inner_solve_failures()`, and warns. A coupled
solve records for its sweeps and reads the record at its verdict (#1878). Before, the members said nothing, or wrote a
log line no caller could see, and the record had one producer and one reader, so a `BlockIterator` over failed inner
steps reported `converged=True`.

Each test is an oracle: a verdict, an identity, or a residual recomputed outside the solver.
"""

from __future__ import annotations

import traceback
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.block_iterators import BlockIterator
from mfgarchon.alg.numerical.coupling.fixed_point_iterator import FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import ConvergenceError, HJBFDMSolver, HJBGFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import InnerSolveFailure
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc
from mfgarchon.utils import exceptions


def _problem(n=41, nt=40, dimension=1):
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * dimension, Nx_points=[n] * dimension, boundary_conditions=no_flux_bc(dimension=dimension)
    )
    model = Model(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
        volatility=0.4,
    )
    cond = Conditions(
        m_initial=lambda x: np.exp(-40 * (x[0] - 0.3) ** 2),
        u_terminal=lambda x: 2.0 * (x[0] - 0.7) ** 2,
        T=0.5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(model=model, domain=grid, conditions=cond, Nt=nt)


@pytest.mark.parametrize("coupler", ["fixed point", "block gauss-seidel"])
@pytest.mark.parametrize("budget", [1, 30])
def test_a_coupled_solve_is_not_converged_over_a_failed_inner_step(coupler, budget):
    """At a one-step Newton budget every step of the last sweep fails; at the default budget none does. Measured at
    ee0879d0, the fixed point reported converged=False over the failed steps and BlockIterator converged=True: only the
    fixed point read the record. The solver's own policy is restored after the solve."""
    p = _problem()
    hjb = HJBFDMSolver(p, max_newton_iterations=budget)
    build = {
        "fixed point": lambda: FixedPointIterator(p, hjb, FPFDMSolver(p)),
        "block gauss-seidel": lambda: BlockIterator(
            p, hjb, FPFDMSolver(p), method="gauss_seidel", damping=DampingPolicy.constant(0.5)
        ),
    }[coupler]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = build().solve(max_iterations=60, tolerance=1e-4, verbose=False)
    failed = hjb.inner_solve_failures()
    assert result.converged == (not failed), (result.converged, len(failed))
    assert bool(failed) == (budget == 1), len(failed)
    assert result.metadata["inner_hjb_failures"] == list(failed)  # on every result, converged or not (#2644)
    assert hjb.on_inner_failure == "raise"


def test_newtons_result_lists_its_inner_failures_as_every_coupler_does():
    """Newton returns ``(U, M, info)``, and ``info`` carries ``inner_hjb_failures`` in the shape every coupler's
    metadata does, whatever the verdict: here a one-step budget, whose failed steps it lists (#2644 review 2, F4)."""
    from mfgarchon.alg.numerical.coupling.newton_mfg_solver import NewtonMFGSolver

    p = _problem(n=9, nt=4)
    hjb = HJBFDMSolver(p, max_newton_iterations=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        newton_result = NewtonMFGSolver(p, hjb, FPFDMSolver(p), picard_warmup=1).solve(
            max_iterations=2, tolerance=1e-4, verbose=False
        )
        _, _, info = newton_result.U, newton_result.M, newton_result.metadata
    assert isinstance(info["inner_hjb_failures"], list), info
    assert info["inner_hjb_failures"], info["convergence_reason"]


@pytest.mark.parametrize(("stop", "max_iterations"), [("a named stop", 20), ("an exhausted budget", 6)])
def test_newtons_reason_says_how_it_stopped(stop, max_iterations, monkeypatch):
    """Newton's reason follows its stop (#2644 review 3, M-2). On a named stop, here line_search_failed, NewtonSolver
    returns the iterate its last verdict judged; when its budget runs out, it evaluates F at its last iterate without a
    verdict, so that verdict read the iterate before. The stop is read from NewtonSolver's own warning.

    The named stop is made at the line search, which returns its failure value, 0.0, at its third call: the first whose
    iterate a verdict has judged to meet the criteria and refused for the failed inner solves, at ||F|| near 1e-7.
    NewtonSolver's own handling of a 0.0 step then stops the solve. Left to itself this fixture fails a line search only
    at the round-off floor, at ||F|| near 1e-16 with a best Armijo ratio of 1.000000000191: at the 8th search on one
    stack, at the 6th on another, and within 20 iterations not at all on Linux (#2858). Its budget of 6 runs out after 3
    searches, every one accepted."""
    from mfgarchon.alg.numerical.coupling.newton_mfg_solver import NewtonMFGSolver
    from mfgarchon.utils.numerical.nonlinear_solvers import NewtonSolver

    searched = []
    if stop == "a named stop":
        real = NewtonSolver._backtracking_line_search

        def fails_at_its_third_call(self, F, x, delta_x, F_x, *args, **kwargs):
            searched.append(float(np.linalg.norm(F_x)))
            return 0.0 if len(searched) == 3 else real(self, F, x, delta_x, F_x, *args, **kwargs)

        monkeypatch.setattr(NewtonSolver, "_backtracking_line_search", fails_at_its_third_call)
    p = _problem(n=5, nt=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        newton_result = NewtonMFGSolver(
            p, HJBFDMSolver(p, max_newton_iterations=1), FPFDMSolver(p), picard_warmup=3
        ).solve(max_iterations=max_iterations, tolerance=1e-3, verbose=False)
        _, _, info = newton_result.U, newton_result.M, newton_result.metadata
    stops = {
        str(w.message).split(".")[0].removeprefix("Newton stopped: ")
        for w in caught
        if str(w.message).startswith("Newton stopped")
    }
    reason = info["convergence_reason"]
    if stop == "a named stop":
        assert stops == {"line_search_failed"}, stops
        assert len(searched) == 3, searched  # it stopped at the call that failed
        assert searched[2] > 1e-10, searched  # far above round-off
        assert reason.startswith(
            "Newton stopped: line_search_failed; its last verdict, on the iterate returned: inner_hjb_not_converged"
        ), reason
    else:
        assert not stops, stops
        # The solve's budget, spent in the Newton phase, reads as on every route (#3002, ruling 2)
        assert reason.startswith(
            "Maximum iterations reached; its last verdict, on the iterate before the one returned: "
            "inner_hjb_not_converged"
        ), reason


def _terminal_problem(terminal):
    """The 1-D problem of `_problem` with the given terminal: steep (30(x-0.7)^2) fails 1 step at a 3-step budget
    (2 under the absolute stop #1885 replaced)."""
    model = Model(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
        volatility=0.4,
    )
    cond = Conditions(
        m_initial=lambda x: np.exp(-40 * (x[0] - 0.3) ** 2),
        u_terminal=lambda x: terminal(x[0]),
        T=0.5,
    )
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(model=model, domain=grid, conditions=cond, Nt=40)


@pytest.mark.parametrize("coupler", ["graph", "regime switching", "multi-population"])
def test_one_hjb_solver_in_two_slots_is_refused(coupler):
    """The repo built `GraphMFGSolver([p, p], ..., [h, h], ...)`: one HJB solver object for two nodes. A solver's record
    is its latest solve, so with a steep terminal at node 0 (a failed step at a 3-step budget) and a flat one at node
    1, reading the solver's record certified the result, converged=True at 658d143f (#2644 review 1, M1). One object in
    several slots is refused by name before the solve, on every coupler, and its policy is left as it was (#2644).
    With one solver per slot the same solve is taken, and its result lists what each slot's solver reports."""
    from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
    from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
    from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
    from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
    from mfgarchon.core.multi_population import MultiPopulationProblem
    from mfgarchon.core.regime_switching import RegimeSwitchingConfig

    steep, flat = _terminal_problem(lambda x: 30.0 * (x - 0.7) ** 2), _terminal_problem(lambda x: 0.0 * x)

    def build(hjbs):
        fps = [FPFDMSolver(steep), FPFDMSolver(flat)]
        return {
            "graph": lambda: GraphMFGSolver(
                [steep, flat], AdjacencyCoupling(0.05 * (np.ones((2, 2)) - np.eye(2))), hjbs, fps
            ),
            "regime switching": lambda: RegimeSwitchingIterator(
                [steep, flat],
                RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]])),
                hjbs,
                fps,
            ),
            "multi-population": lambda: MultiPopulationIterator(
                MultiPopulationProblem(populations=[steep, flat], population_names=["steep", "flat"]), hjbs, fps
            ),
        }[coupler]()

    own = [HJBFDMSolver(steep, max_newton_iterations=3), HJBFDMSolver(flat, max_newton_iterations=3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = build(own).solve()
    reported = [failure for hjb in own for failure in hjb.inner_solve_failures()]
    assert not result.converged
    assert result.metadata["inner_hjb_failures"] == reported
    hjb = HJBFDMSolver(steep, max_newton_iterations=3)
    with pytest.raises(ValueError, match="HJBFDMSolver"):
        build([hjb, hjb]).solve()
    assert hjb.inner_solve_failures() is None  # refused before the solve, so it never solved
    assert hjb.on_inner_failure == "raise"


def test_a_solver_in_one_slot_is_read_by_its_report():
    """A solver's ``inner_solve_failures()`` is its report, and the coupler reads it, as at 658d143f: the repo's own
    double reports a failure on every solve, and a BlockIterator over it is not reported converged (#2644 review 2,
    F2)."""
    from tests.unit.test_alg.test_picard_reports_failed_inner_solves_1878 import _ReportsOnSomeSolves, _smoke_problem

    problem = _smoke_problem()
    hjb = _ReportsOnSomeSolves(problem, lambda call: True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = BlockIterator(
            problem, hjb, FPFDMSolver(problem), method="gauss_seidel", damping=DampingPolicy.constant(0.5)
        ).solve(max_iterations=150, tolerance=1e-3, verbose=False)
    assert not result.converged
    assert "inner_hjb_not_converged" in result.metadata["convergence_reason"], result.metadata["convergence_reason"]


def test_a_failure_with_no_record_begun_is_refused_under_record():
    """A member that forgot to begin its record raised standalone, but inside a coupler it warned and dropped the
    failure, so the coupler read an empty record and certified (#2644 review 1, S9)."""
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import report_inner_solve_failure

    failure = InnerSolveFailure(t_idx=0, residual=1.0, tolerance=1e-6, steps=1, reason="budget exhausted", measure="m")
    for policy in ("record", "fallback"):
        with pytest.raises(RuntimeError, match="began none"):
            report_inner_solve_failure(failure, policy=policy, record=None, solver="AMember")


def test_the_1d_newton_refuses_an_exhausted_budget_by_default():
    """At a one-step budget HJB-FDM's 1-D Newton exhausts its first step, t_idx 39. By default that is a
    ConvergenceError, not a returned iterate; no test held the 1-D raise before (#2644 review 1, M2)."""
    x = np.linspace(0.0, 1.0, 41)
    with pytest.raises(ConvergenceError, match="did not converge at t_idx=39"):
        HJBFDMSolver(_problem(), max_newton_iterations=1).solve_hjb_system(
            np.ones((41, 41)), 2.0 * (x - 0.7) ** 2, np.zeros((41, 41))
        )
    # The module-level entry raises at its own defaults too, where it raised a RuntimeError at fc43d3d4 (#2644 review
    # 2, F1); and it reads its budget through the one check.
    from mfgarchon.alg.numerical.hjb_solvers import base_hjb

    bc = no_flux_bc(dimension=1)  # the problem's; without one no face is governed (#3125)
    with pytest.raises(ConvergenceError, match="did not converge at t_idx=39"):
        base_hjb.solve_hjb_system_backward(
            np.ones((41, 41)), 2.0 * (x - 0.7) ** 2, np.zeros((41, 41)), _problem(), max_newton_iterations=1, bc=bc
        )
    with pytest.raises(TypeError, match="an integer is required"):
        base_hjb.solve_hjb_system_backward(
            np.ones((41, 41)), 2.0 * (x - 0.7) ** 2, np.zeros((41, 41)), _problem(), max_newton_iterations=20.0, bc=bc
        )
    # The step entry raises at its defaults too (#2644 review 3, B-2), and both entries refuse at entry, by name, a
    # policy they cannot follow: "record" with no list to record into, or an unknown one (M-5).
    u = 2.0 * (x - 0.7) ** 2
    with pytest.raises(ConvergenceError, match="did not converge at t_idx=39"):
        base_hjb.solve_hjb_timestep_newton(u, u, np.ones(41), _problem(), t_idx_n=39, max_newton_iterations=1, bc=bc)
    for kwargs, match in (({"on_failure": "record"}, "needs a failures list"), ({"on_failure": "warn"}, "it takes")):
        with pytest.raises(ValueError, match=match):
            base_hjb.solve_hjb_timestep_newton(u, u, np.ones(41), _problem(), t_idx_n=39, bc=bc, **kwargs)
        with pytest.raises(ValueError, match=match):
            base_hjb.solve_hjb_system_backward(np.ones((41, 41)), u, np.zeros((41, 41)), _problem(), bc=bc, **kwargs)


def test_an_owner_raise_inside_the_nd_newton_reaches_the_caller_as_itself(monkeypatch):
    """HJB-FDM's nD Newton catches RuntimeError around the generic solver to fall back or re-raise, and a
    ConvergenceError is a RuntimeError: an owner's raise from inside it was caught and replaced (#2644)."""
    p = _problem(n=9, nt=4, dimension=2)
    solver = HJBFDMSolver(p, solver_type="newton")
    planted = ConvergenceError("an inner solve", 1, 1.0, "raised by an inner solve's owner")

    def raising(*args, **kwargs):
        raise planted

    monkeypatch.setattr(solver, "_evaluate_hamiltonian_nd", raising)
    with pytest.raises(ConvergenceError) as raised:
        solver.solve_hjb_system(np.ones((5, 9, 9)), np.zeros((9, 9)), np.zeros((5, 9, 9)))
    assert raised.value is planted


def test_network_policy_iteration_refuses_an_exhausted_budget_and_records_it_when_asked():
    """It returned its last iterate in silence. A one-iteration budget exhausts every step of this fixture, the default
    none (measured at ee0879d0: 20 of 20, and 0 of 20). The failure goes through `BaseHJBSolver._inner_solve_failed` and
    is raised in the one owner's frame, `report_inner_failure`."""
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkPolicyIterationHJBSolver
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork
    from tests.conftest import network_model_form

    net = GridNetwork(width=5, height=1)
    net.create_network()
    H = NetworkHamiltonian(node_potential_func=lambda t, node: 2.0 * node - 0.4 * node * node)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = network_model_form(net, T=0.5, Nt=20, volatility=0.0, hamiltonian=H)
    m, g = np.ones((21, 5)) / 5, np.array([0.0, 0.0, 0.0, 0.0, 10.0])
    with pytest.raises(ConvergenceError, match="policy iteration budget exhausted") as raised:
        NetworkPolicyIterationHJBSolver(problem, max_policy_iterations=1).solve_hjb_system(M_density=m, U_terminal=g)
    frames = [(frame.name, frame.filename) for frame in traceback.extract_tb(raised.value.__traceback__)]
    assert frames[-1] == ("report_inner_failure", exceptions.__file__), frames
    assert "_inner_solve_failed" in [name for name, _ in frames], frames
    recording = NetworkPolicyIterationHJBSolver(problem, max_policy_iterations=1, on_inner_failure="record")
    with pytest.warns(RuntimeWarning, match="policy iteration budget exhausted"):
        recording.solve_hjb_system(M_density=m, U_terminal=g)
    assert sorted(f.t_idx for f in recording.inner_solve_failures()) == list(range(20))
    default = NetworkPolicyIterationHJBSolver(problem)
    default.solve_hjb_system(M_density=m, U_terminal=g)
    assert default.inner_solve_failures() == ()


def test_the_weak_form_newton_refuses_an_exhausted_budget_and_records_it_when_asked():
    """It logged on a logger that does not propagate and returned the iterate. #2642's P1 problem, at one Newton
    iteration a step: refused by default; under "record", every recorded step is a failure the record names."""
    from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver
    from mfgarchon.geometry.boundary import dirichlet_bc
    from mfgarchon.geometry.meshes.mesh_1d import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=16)
    mesh.generate_mesh()
    mesh.boundary_conditions = dirichlet_bc(value=0.7, dimension=1)
    model = Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.4)
    cond = Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0, T=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fem = HJBFEMSolver(MFGProblem(model=model, domain=mesh, conditions=cond, Nt=8), order=1)
    size = fem._disc.dof_coordinates.shape[0]
    args = {
        "M_density": np.ones((9, size)),
        "U_terminal": np.zeros(size),
        "use_newton": True,
        "max_newton_iterations": 1,
    }
    with pytest.raises(ConvergenceError, match="Newton iteration budget exhausted"):
        fem.solve_hjb_system(**args)
    fem.on_inner_failure = "record"
    with pytest.warns(RuntimeWarning, match="Newton iteration budget exhausted"):
        fem.solve_hjb_system(**args)
    assert fem.inner_solve_failures(), "a one-iteration budget recorded no step"
    # a budget below 1 took no step and handed back the terminal value as every step's answer (#2644 review 1, S1)
    with pytest.raises(ValueError, match="budget of at least 1"):
        fem.solve_hjb_system(**{**args, "max_newton_iterations": 0})


def test_hjb_gfdm_records_the_residual_of_the_step_it_returns():
    """The recorded residual is the returned step's, with its boundary rows, recomputed here outside the step: at the
    recorded level, from the returned values (#2599's fixture, the constant terminal, one Newton iteration a step), as
    the problem's measure's L2 norm (#1885)."""
    L, T, NX, NT = 2.0, 1.0, 21, 10
    x = np.linspace(0.0, L, NX)
    bc = BoundaryConditions(
        dimension=1,
        segments=[
            BCSegment(name="a", bc_type=BCType.DIRICHLET, value=0.7, boundary="x_min"),
            BCSegment(name="b", bc_type=BCType.DIRICHLET, value=0.4, boundary="x_max"),
        ],
    )
    grid = TensorProductGrid(bounds=[(0.0, L)], Nx_points=[NX], boundary_conditions=bc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.5
            ),
            domain=grid,
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
            Nt=NT,
        )
    solver = HJBGFDMSolver(
        problem,
        collocation_points=x.reshape(-1, 1),
        delta=3.0 * L / (NX - 1),
        monotonicity_scheme="none",
        max_newton_iterations=1,
        on_inner_failure="record",
    )
    U_T, M = np.full(NX, 0.1), np.ones((NT + 1, NX)) / L
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        U = np.asarray(solver.solve_hjb_system(M_density=M, U_terminal=U_T, U_coupling_prev=np.tile(U_T, (NT + 1, 1))))
    failures = solver.inner_solve_failures()
    assert len(failures) == NT, len(failures)
    H = solver.problem.hamiltonian_class
    for failure in failures:
        n = failure.t_idx
        grad, lap = solver._compute_derivatives_vectorized(U[n])
        pde = solver._compute_hjb_residual_hamiltonian(U[n], U[n + 1], M[n], grad, lap, H, n * T / NT)
        _, residual = solver._apply_boundary_conditions_to_sparse_system(None, pde, n, U[n])
        # The collocation points are the grid's nodes, so the norm is the problem's measure's L2 (#1885)
        np.testing.assert_allclose(failure.residual, problem.spatial_measure().l2(residual), rtol=1e-12)
