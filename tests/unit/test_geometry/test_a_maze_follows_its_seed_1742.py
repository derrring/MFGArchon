"""A maze's seed decides the maze, whatever state the program's own random numbers are in."""

import random

import pytest

import numpy as np

from mfgarchon.geometry.graph.maze_generator import MazeAlgorithm, MazeGeometry, generate_maze
from mfgarchon.geometry.graph.maze_hybrid import AlgorithmSpec, HybridMazeConfig, HybridMazeGenerator, HybridStrategy


def generated(algorithm):
    return generate_maze(8, 8, algorithm.value, seed=3)


def generated_again(algorithm):
    return MazeGeometry(8, 8, algorithm).generate(seed=3).to_numpy_array()


def hybrid(_):
    halves = [AlgorithmSpec("perfect"), AlgorithmSpec("perfect")]
    config = HybridMazeConfig(rows=20, cols=20, strategy=HybridStrategy.SPATIAL_SPLIT, algorithms=halves, seed=3)
    return HybridMazeGenerator(config).generate()


@pytest.mark.parametrize(
    ("made", "algorithm"),
    [(made, a) for made in (generated, generated_again) for a in MazeAlgorithm] + [(hybrid, None)],
)
def test_a_seed_gives_one_maze(made, algorithm):
    mazes = []
    for state in (1, 2):
        random.seed(state)
        mazes.append(made(algorithm))
    np.testing.assert_array_equal(*mazes)
