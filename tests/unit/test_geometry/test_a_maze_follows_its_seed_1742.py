"""A maze's seed decides the maze, whatever state the program's own random numbers are in, and leaves that as it was."""

import random

import pytest

import numpy as np

from mfgarchon.geometry.graph.maze_cellular_automata import CellularAutomataConfig, CellularAutomataGenerator
from mfgarchon.geometry.graph.maze_generator import MazeAlgorithm, MazeGeometry, generate_maze
from mfgarchon.geometry.graph.maze_hybrid import AlgorithmSpec, HybridMazeConfig, HybridMazeGenerator, HybridStrategy
from mfgarchon.geometry.graph.maze_recursive_division import RecursiveDivisionConfig, RecursiveDivisionGenerator
from mfgarchon.geometry.graph.maze_voronoi import VoronoiMazeConfig, VoronoiMazeGenerator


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


@pytest.mark.parametrize(
    ("made", "algorithm"),
    [(made, a) for made in (generated, generated_again) for a in MazeAlgorithm]
    + [(made, None) for made in (hybrid, of_rooms, of_caves, of_cells)],
)
def test_a_seed_gives_one_maze(made, algorithm):
    def maze(state, seed):
        """The maze of a seed, and what the program draws next after ``state``."""
        random.seed(state)
        np.random.seed(state)
        return made(algorithm, seed), (random.random(), np.random.random())

    (one, _), (again, drawn), (another, _) = maze(1, 3), maze(2, 3), maze(1, 4)
    np.testing.assert_array_equal(again, one)
    assert not np.array_equal(another, one)
    random.seed(2)
    np.random.seed(2)
    assert drawn == (random.random(), np.random.random())
