"""An inner nonlinear iteration that exhausts its budget hands its failure to one owner (#2644).

The HJB wrapper, `base_hjb.report_inner_solve_failure`, hands the failure to the one owner,
`mfgarchon.utils.exceptions.report_inner_failure`, which raises a `ConvergenceError` by default; under
`on_inner_failure="record"` it keeps the iterate, records the step for `inner_solve_failures()`, and warns. A coupled
solve records for its sweeps and reads the record at its verdict (#1878), which `test_outer_iteration.py` tests.

Each test is an oracle: a verdict, an identity, or a residual recomputed outside the solver.
"""

from __future__ import annotations

import traceback
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.hjb_solvers import ConvergenceError, HJBFDMSolver, HJBGFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import InnerSolveFailure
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


def test_the_nd_path_records_its_non_converged_steps_too():
    """A 2-D value-iteration solve with a one-iteration budget records every time step under "record"; a converging one
    records none. Under the default "raise" the starved solve is refused (#2644)."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[9, 7], boundary_conditions=no_flux_bc(dimension=2))
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: -m,
        coupling_dm=lambda m: -1.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(
            model=Model(hamiltonian=hamiltonian, volatility=0.3),
            domain=grid,
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.1),
            Nt=4,
        )
        recorded = {}
        starved = {"max_newton_iterations": 1, "newton_tolerance": 1e-300}
        with pytest.raises(ConvergenceError, match="did not converge at t_idx=3"):
            HJBFDMSolver(problem, solver_type="fixed_point", **starved).solve_hjb_system(
                np.ones((5, 9, 7)), np.zeros((9, 7)), np.zeros((5, 9, 7))
            )
        for label, options in (("starved", {**starved, "on_inner_failure": "record"}), ("default", {})):
            solver = HJBFDMSolver(problem, solver_type="fixed_point", **options)
            solver.solve_hjb_system(np.ones((5, 9, 7)), np.zeros((9, 7)), np.zeros((5, 9, 7)))
            recorded[label] = solver.inner_solve_failures()
    assert sorted(failure.t_idx for failure in recorded["starved"]) == [0, 1, 2, 3], recorded["starved"]
    assert recorded["default"] == (), recorded["default"]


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
        pde = solver._compute_hjb_residual_hamiltonian(U[n], U[n + 1], M[n + 1], grad, lap, H, n * T / NT)
        _, residual = solver._apply_boundary_conditions_to_sparse_system(None, pde, n, U[n])
        # The collocation points are the grid's nodes, so the norm is the problem's measure's L2 (#1885)
        np.testing.assert_allclose(failure.residual, problem.spatial_measure().l2_norm(residual), rtol=1e-12)
