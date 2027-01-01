"""When a coupled solve stops: the caller's function of a sweep, and the stop by exploitability."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import Exploitability, FictitiousPlayIterator, FixedPointIterator
from mfgarchon.alg.numerical.fem import FPFEMSolver, HJBFEMSolver
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver, HJBSemiLagrangianSolver
from mfgarchon.config import DampingPolicy
from mfgarchon.core.coupling_costs import InteractionCost
from mfgarchon.core.hamiltonian import L1ControlCost, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import ObstacleConstraint, dirichlet_bc, no_flux_bc
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.operators.interaction.kernels import GaussianKernel

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")  # It is 2, and meant.

PRICE = 0.5  # of moving at unit speed for unit time; the optimal speed is 0 where |du/dx| is below it and 1 above


class OfMyOwn(SeparableHamiltonian):
    """It may read its control cost as it likes."""


def _problem(
    n=41, hamiltonian=SeparableHamiltonian, control=None, log=0.0, walls=None, initial=None, **given
) -> MFGProblem:
    """A crowd on [0, 1] that dislikes density, m + log * log(m), near it at the end, and pays PRICE for its speed, of at
    most 1."""
    model = Model(
        hamiltonian=hamiltonian(
            control or L1ControlCost(PRICE),
            coupling=(lambda m: m + log * np.log(m)) if log else (lambda m: m),
            coupling_dm=(lambda m: 1 + log / m) if log else (lambda m: 1.0),
        ),
        volatility=given.pop("volatility", 0.3),
        terminal_coupling=InteractionCost(GaussianKernel(0.3)),
    )
    conditions = Conditions(
        m_initial=initial or (lambda x: 2 + 1.6 * np.cos(np.pi * x[0])),
        u_terminal=lambda x: 0.5 * np.cos(2 * np.pi * x[0]),
        T=0.3,
    )
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=walls or no_flux_bc(dimension=1))
    return MFGProblem(model=model, domain=grid, conditions=conditions, Nt=(n - 1) // 2, **given)


def _fictitious_play(problem: MFGProblem, hjb=HJBFDMSolver, fp=FPFDMSolver, of_the_hjb=(), of_the_fp=()):
    return FictitiousPlayIterator(problem, hjb(problem, **dict(of_the_hjb)), fp(problem, **dict(of_the_fp)))


def _rent(t, x, m):
    """What a place costs beside the coupling. What does not read m drops out of the exploitability."""
    return 10 * t * np.sin(3 * x[0]) * m


@pytest.mark.parametrize(
    "given",
    [{}, {"log": 0.1, "walls": dirichlet_bc(0.0, dimension=1), "initial": lambda x: np.sin(np.pi * x[0])}],
    ids=["walls", "exits, where the cost is infinite and nobody is"],
)
@pytest.mark.filterwarnings("ignore:divide by zero")
def test_the_exploitability_is_what_the_best_responses_cost_over_the_least_cost(given):
    """The cost of every earlier best response in the present game, from its control: PRICE times its speed, the coupling,
    the source and the terminal cost. Under the kink of this cost the change of a sweep does not fall, and the solve
    ends."""
    problem = _problem(source_term_hjb=_rent, **given)
    weights, dt, h = problem.spatial_measure().weights.ravel(), problem.dt, 1 / 40
    nodes, times = np.linspace(0, 1, 41), dt * np.arange(problem.Nt)[:, None]
    exploitability = Exploitability(1e-2)
    shares, played, costs = [], [], []  # played: the density of each best response, and the cost of its control

    def stop(sweep) -> bool:
        if sweep.index:
            shares[:] = [(1 - sweep.weight) * share for share in shares] + [sweep.weight]
            dislike = sweep.M[1:] + (given["log"] * np.log(sweep.M[1:]) if given else 0)
            there = dislike + _rent(times, (nodes,), sweep.M[1:])
            in_this_game = [
                control
                + dt * np.sum((weights * m[1:])[m[1:] != 0] * there[m[1:] != 0])
                + np.sum(weights * m[-1] * sweep.U_map[-1])
                for m, control in played
            ]
            gain = np.dot(shares, in_this_game) - np.sum(weights * problem.get_m_initial() * sweep.U_map[0])
            costs.append(gain / np.sum(weights * problem.get_m_initial()))
        slope = np.diff(sweep.U_map[:-1], axis=1) / h
        to_the_left = np.pad(slope > PRICE, ((0, 0), (1, 0)))
        to_the_right = np.pad(slope < -PRICE, ((0, 0), (0, 1)))
        speed = to_the_left.astype(float) + to_the_right
        played.append((sweep.M_map, dt * PRICE * np.sum(weights * sweep.M_map[1:] * speed)))
        return exploitability(sweep)

    result = _fictitious_play(problem).solve(stop=stop, verbose=False)
    assert result.converged
    assert result.error_history_M[-1] > 1e-2
    np.testing.assert_allclose(exploitability.values, costs, rtol=0, atol=1e-4)
    assert exploitability.values[-1] <= 1e-2 < exploitability.values[-2]


def test_a_callers_stop_ends_the_solve_at_the_pair_its_sweep_started_from():
    problem, seen = _problem(n=11), []

    def third(sweep) -> bool:
        seen.append((sweep.U, sweep.M))
        return sweep.index == 2

    result = _fictitious_play(problem).solve(stop=third, verbose=False)
    assert result.converged
    assert len(seen) == 3
    np.testing.assert_array_equal(result.U, seen[-1][0])
    np.testing.assert_array_equal(result.M, seen[-1][1])


def _that_lags_the_hamiltonian():
    line = Mesh1D(bounds=(0.0, 1.0), num_elements=4)
    line.generate_mesh()
    line.boundary_conditions = no_flux_bc(dimension=1)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3),
        domain=line,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.1),
        Nt=2,
    )
    solvers = HJBFEMSolver(problem, use_newton=False), FPFEMSolver(problem)
    return FixedPointIterator(problem, *solvers, damping=DampingPolicy.fictitious_play())


def _small(of_the_pair=None, **of_the_problem):
    return lambda: _fictitious_play(_problem(n=11, **of_the_problem), **(of_the_pair or {}))


def _with_a_solver_of_another_problem():
    return FictitiousPlayIterator(_problem(n=11), HJBFDMSolver(_problem(n=11)), FPFDMSolver(_problem(n=11)))


NODES = np.linspace(0, 1, 11)[:, None]
A_DISC_LESS = DifferenceDomain(Hyperrectangle(np.array([[0.0, 1.0]])), Hypersphere(center=[0.5], radius=0.1))
# What is refused, by the name of the input
REFUSED = {
    "tolerance": _small(),
    "weight": lambda: FixedPointIterator(*(lambda p: (p, HJBFDMSolver(p), FPFDMSolver(p)))(_problem(n=11))),
    "source_term_fp": _small(source_term_fp=lambda t, x, m: 0.1 * m),
    "source_term_hjb": _small(source_term_hjb=lambda t, x, v: 0.1 * v),
    "volatility": _small(volatility=lambda t, x, m: 0.3 + 0.1 * m),
    "OfMyOwn": _small(hamiltonian=OfMyOwn),
    "another problem": _with_a_solver_of_another_problem,
    "boundary_conditions": _small({"of_the_fp": {"boundary_conditions": dirichlet_bc(value=3.0, dimension=1)}}),
    "use_newton": _that_lags_the_hamiltonian,
    "constraint": _small({"of_the_hjb": {"constraint": ObstacleConstraint(np.full(11, 9.0), constraint_type="upper")}}),
    "diffusion_method": _small({"hjb": HJBSemiLagrangianSolver, "of_the_hjb": {"diffusion_method": "none"}}),
    "gradient_clip_threshold": _small({"hjb": HJBSemiLagrangianSolver, "of_the_hjb": {"gradient_clip_threshold": 0.5}}),
    "llf_augmentation": _small(
        {
            "hjb": HJBGFDMSolver,
            "of_the_hjb": {"collocation_points": NODES, "delta": 0.3, "llf_augmentation": True, "llf_l_H": 3.0},
        }
    ),
    "implicit_domain": _small(
        {"fp": FPParticleSolver, "of_the_fp": {"implicit_domain": A_DISC_LESS}},
        control=QuadraticControlCost(1.0),
        initial=lambda x: 1.0 * (abs(x[0] - 0.5) > 0.15),
    ),
}


@pytest.mark.parametrize("named", REFUSED)
def test_the_exploitability_refuses_what_it_does_not_read(named):
    iterator, beside = REFUSED[named](), {"tolerance": 1e-3} if named == "tolerance" else {}
    with pytest.raises(ValueError, match=named):
        iterator.solve(stop=Exploitability(1e-3), verbose=False, **beside)
