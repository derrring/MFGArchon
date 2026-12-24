"""#2911: on a periodic axis the level set has no wall at the seam, in both layouts of the axis's nodes."""

from itertools import product

import pytest

import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.operators.level_set import LevelSetEvolver, reinitialize
from mfgarchon.operators.level_set.eikonal import FastMarchingMethod, FastSweepingMethod
from mfgarchon.utils.exceptions import ConvergenceError


class _LastNodeOneCellShort(TensorProductGrid):
    """A uniform grid whose last node in x stops one cell short of the period."""

    spacing = property(lambda self: self._uniform, lambda self, value: None)

    def get_grid_spacing(self):
        return self._uniform


def _grids(cells, period, y=None):
    """The same torus in x, `cells` nodes round it, with the last node repeating the first and without it."""
    walls = [] if y is None else [(y[0], y[-1])]
    counts = [] if y is None else [len(y)]
    rest = {
        "bounds": [(0.0, period), *walls],
        "periodic_dims": (0,),
        "boundary_conditions": None if y is None else no_flux_bc(dimension=2),
    }
    repeated = TensorProductGrid(Nx_points=[cells + 1, *counts], **rest)
    x = np.arange(cells) * (period / cells)
    axes = [x] if y is None else [x, y]
    short = _LastNodeOneCellShort(Nx_points=[cells, *counts], spacing_type="custom", custom_coordinates=axes, **rest)
    short._uniform = [axis[1] - axis[0] for axis in axes]
    return repeated, short


def test_a_shift_round_the_period_shifts_the_result():
    """Each field is given on the distinct nodes and shifted by s of them; the result must be the shifted result. The
    last node, where it repeats the first, holds another value on input: the first node's is read, and written to both.
    """
    y = np.linspace(0.0, 1.0, 7)
    for cells in (2, 3, 12):
        angle = 2 * np.pi * np.arange(cells)[:, None] / cells
        phi, speed = np.cos(angle + 0.4) + 0.3 * np.cos(3 * y) - 0.1, 0.5 + np.sin(angle + 1.0) * y
        for grid in _grids(cells, 1.0, y):
            nodes = grid.Nx_points[0]
            steps = {
                method: lambda p, v, m=method, g=grid: reinitialize(p, g, method=m) for method in ("fmm", "fsm", "pde")
            }
            for scheme, integrator in product(("upwind", "weno5"), ("euler", "tvd_rk3")):
                evolver = LevelSetEvolver(grid, scheme=scheme, time_integrator=integrator)
                steps[scheme, integrator] = lambda p, v, e=evolver: e.evolve_step(p, v, 0.05)
            for name, step in steps.items():
                results = []
                for shift in (0, 1):
                    fields = [np.roll(field, shift, axis=0)[np.arange(nodes) % cells] for field in (phi, speed)]
                    if nodes > cells:
                        fields = [np.concatenate([field[:-1], field[-1:] + 0.2]) for field in fields]
                    result = step(*fields)
                    np.testing.assert_array_equal(result[cells:], result[: nodes - cells], err_msg=str(name))
                    results.append(np.roll(result[:cells], -shift, axis=0))
                np.testing.assert_allclose(results[1], results[0], atol=1e-13, err_msg=str(name))


def test_the_distance_runs_across_the_seam():
    """One node inside, at x = 3h: the distance to its two interfaces, the shorter way round. On a torus of 11 x 11 nodes
    and side 0.011, "fsm" needs a third cycle, whose changes are all below 0.01: with that `tolerance` it stops too early."""
    cells = 40
    away = np.abs(np.arange(cells) - 3)
    expected = (np.minimum(away, cells - away) - 0.5) / cells
    for grid in _grids(cells, 1.0):
        around = np.arange(grid.Nx_points[0]) % cells
        for method in ("fmm", "fsm"):
            distance = reinitialize(np.where(around == 3, -1.0, 1.0), grid, method=method)
            np.testing.assert_allclose(distance, expected[around], atol=1e-12, err_msg=method)

        # A front from the node at the seam, by a speed F: each step costs h/F at the node it reaches
        speed = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(cells) / cells)
        cost = np.concatenate([[0.0], 1 / (cells * speed[1:])])
        times = 0.5 + np.minimum(np.cumsum(cost), np.concatenate([[0.0], np.cumsum(cost[:0:-1])[::-1]]))
        start = np.full(around.size, 0.5, dtype=np.float32)
        for solver in (FastMarchingMethod(grid), FastSweepingMethod(grid)):
            arrival = solver.solve(speed[around], np.arange(around.size) == 0, start)
            np.testing.assert_allclose(arrival, times[around], atol=1e-12)

    # What a caller leaves at a node that repeats the first does not count, nor keep the sweeps from converging
    ring = FastSweepingMethod(_grids(3, 3.0)[0], max_iterations=1)
    np.testing.assert_array_equal(ring.solve(1.0, np.array([True, True, True, False]), np.zeros(4)), np.zeros(4))
    np.testing.assert_array_equal(ring.compute_signed_distance(np.array([-1.0, 1, 1, 1])), [-0.5, 0.5, 0.5, -0.5])
    cylinder = _grids(2, 1.0, np.linspace(0.0, 1.0, 3))[0]
    source, speed = np.zeros((3, 3), dtype=bool), np.ones((3, 3))
    source[1, 0], speed[-1] = True, -1.0
    for solver in (FastMarchingMethod(cylinder), FastSweepingMethod(cylinder)):
        np.testing.assert_allclose(solver.solve(speed, source, np.zeros((3, 3)))[:, 0], [0.5, 0.0, 0.5], atol=1e-15)

    torus = TensorProductGrid(bounds=[(0.0, 0.011)] * 2, Nx_points=[12, 12], periodic_dims=(0, 1))
    phi = np.ones((12, 12))
    phi[7, 3] = -1.0
    marched, swept = (reinitialize(phi, torus, method=method) for method in ("fmm", "fsm"))
    np.testing.assert_allclose(swept, marched, atol=1e-14)
    assert np.abs(reinitialize(phi, torus, method="fsm", tolerance=0.01) - marched).max() > 1e-6
    np.testing.assert_array_equal(reinitialize(phi, torus, method="fsm", tolerance=0.0), swept)
    for cycles in (0, 2):
        with pytest.raises(ConvergenceError, match="max_iterations allows"):
            reinitialize(phi, torus, method="fsm", max_iterations=cycles)
