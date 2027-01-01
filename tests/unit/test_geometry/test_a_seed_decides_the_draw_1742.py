"""A seed decides a random draw, whatever state the program's own random numbers are in, and leaves that as it was."""

import random

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.model import Conditions, Model
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.maze_cellular_automata import CellularAutomataConfig, CellularAutomataGenerator
from mfgarchon.geometry.graph.maze_generator import MazeAlgorithm, MazeGeometry, generate_maze
from mfgarchon.geometry.graph.maze_hybrid import AlgorithmSpec, HybridMazeConfig, HybridMazeGenerator, HybridStrategy
from mfgarchon.geometry.graph.maze_recursive_division import RecursiveDivisionConfig, RecursiveDivisionGenerator
from mfgarchon.geometry.graph.maze_voronoi import VoronoiMazeConfig, VoronoiMazeGenerator
from mfgarchon.geometry.graph.network_geometry import RandomNetwork, ScaleFreeNetwork
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere
from mfgarchon.utils.functional_calculus import create_particle_measure


def generated(algorithm, seed):
    return generate_maze(8, 8, algorithm.value, seed=seed)


def generated_again(algorithm, seed):
    return MazeGeometry(8, 8, algorithm, seed=0).generate(seed=seed).to_numpy_array()


def hybrid(_, seed):
    halves = [AlgorithmSpec("perfect"), AlgorithmSpec("perfect")]
    config = HybridMazeConfig(rows=20, cols=20, strategy=HybridStrategy.SPATIAL_SPLIT, algorithms=halves, seed=seed)
    return HybridMazeGenerator(config).generate()


def of_rooms(_, seed):
    return RecursiveDivisionGenerator(RecursiveDivisionConfig(rows=20, cols=20, seed=seed)).generate()


def of_caves(_, seed):
    return CellularAutomataGenerator(CellularAutomataConfig(rows=20, cols=20, seed=seed)).generate()


def of_cells(_, seed):
    return VoronoiMazeGenerator(VoronoiMazeConfig(rows=20, cols=20, num_points=8, seed=seed)).generate()


def points(domain, seed):
    return domain.sample_uniform(40, seed=seed)


def edges(network, seed):
    return network.create_network(seed=seed).adjacency_matrix.toarray()


def measure(_, seed):
    return create_particle_measure((0.0, 1.0), 40, method="random", seed=seed)[0]


def density(drift, seed):
    """The particle solver's."""
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=0.3),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=2,
    )
    solver = FPParticleSolver(problem, num_particles=100, seed=seed)
    return solver.solve_fp_system(np.ones(21), drift_field=drift, show_progress=False)


_BOX, _BALL = Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]])), Hypersphere([0.5, 0.5], 0.2)
_DRIFTS = (None, lambda t, x: 0.1 * np.ones_like(x[0]))


@pytest.mark.parametrize(
    ("made", "of"),
    [(made, a) for made in (generated, generated_again) for a in MazeAlgorithm]
    + [(made, None) for made in (hybrid, of_rooms, of_caves, of_cells, measure)]
    + [(points, domain) for domain in (_BOX, _BALL, DifferenceDomain(_BOX, _BALL))]
    + [(edges, network) for network in (RandomNetwork(20), ScaleFreeNetwork(20))]
    + [(density, drift) for drift in _DRIFTS],
)
def test_a_seed_gives_one_draw(made, of):
    def drawn(state, seed):
        """What is made of a seed, and what the program draws next after ``state``."""
        random.seed(state)
        np.random.seed(state)
        return made(of, seed), (random.random(), np.random.random())

    (one, _), (again, after), (another, _) = drawn(1, 3), drawn(2, 3), drawn(1, 4)
    np.testing.assert_array_equal(again, one)
    assert not np.array_equal(another, one)
    random.seed(2)
    np.random.seed(2)
    assert after == (random.random(), np.random.random())


@pytest.mark.parametrize("drift", _DRIFTS)
def test_the_particle_solver_without_a_seed_follows_the_programs(drift):
    """The first sample of a drift given as a function was drawn from the system's entropy (#2620)."""
    drawn = []
    for _ in range(2):
        np.random.seed(5)
        drawn.append(density(drift, None))
    np.testing.assert_array_equal(*drawn)
