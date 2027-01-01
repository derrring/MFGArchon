"""The particle solver returns the mass the caller handed in (#2181).

A set of particles has a shape and no mass, and an estimate integrates to about 1 whatever was sampled. So the solve
carries the caller's mass: one factor, calibrated on its first estimate, on every level, or the exact mass on each level
under ``KDENormalization.ALL``, which differ where the estimate does not integrate to 1. The masses are read on the grid's
measure.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver, KDENormalization
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.base import CartesianGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _on(domain) -> MFGProblem:
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.4),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )


def _masses(**given) -> np.ndarray:
    """Each level's mass, for a bump of mass 0.3."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    m0 = np.exp(-50.0 * (grid.coordinates[0] - 0.5) ** 2)
    drift = {"drift_field": given.pop("drift")} if "drift" in given else {}
    M = FPParticleSolver(_on(grid), num_particles=2000, seed=7, **given).solve_fp_system(
        0.3 * m0 / grid.integrate(m0), show_progress=False, **drift
    )
    return np.asarray(grid.integrate(M), dtype=float)


@pytest.mark.parametrize("path", ["grid drift", "callable drift"])
def test_every_level_carries_the_callers_mass(path):
    """On the callable path level 0 is the caller's array, so the factor comes from level 1."""
    callable_drift = {"drift": lambda t, x, m: np.zeros_like(np.atleast_1d(x[0]))}
    masses = _masses(**(callable_drift if path == "callable drift" else {}))
    np.testing.assert_allclose(masses, 0.3, rtol=1e-12)


def test_all_pins_every_level_and_none_leaves_the_estimates_drift():
    """Recalibrating ``NONE`` at each level would hide the drift it exists to show, of an estimate that loses the kernel's
    part beyond the walls."""
    masses = {how: _masses(kde_method="standard", kde_normalization=how) for how in KDENormalization}
    np.testing.assert_allclose(masses[KDENormalization.ALL], 0.3, rtol=1e-9)
    assert np.max(np.abs(masses[KDENormalization.NONE] / 0.3 - 1.0)) > 1e-4


def _users_grid(inner: TensorProductGrid) -> CartesianGrid:
    """A `CartesianGrid` a user wrote: ``inner``'s nodes, and no `integrate` or `measure_weights`."""
    names = {n for n in dir(TensorProductGrid) if not n.startswith("_")} | {"coordinates"}
    names -= {"integrate", "measure_weights"}
    declared = {name: property(lambda grid, name=name: getattr(inner, name)) for name in names}
    return type("UsersGrid", (CartesianGrid,), declared)()


@pytest.mark.parametrize(("periodic", "kde_method"), [(False, "cic"), (True, "reflection")])
def test_a_users_grid_gives_the_density_of_the_same_nodes(periodic: bool, kde_method: str):
    """The solve reads the grid's nodes and one set of node weights, whatever class the grid is (#3127)."""
    axes = {"periodic_dims": (0,)} if periodic else {"boundary_conditions": no_flux_bc(dimension=1)}
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], **axes)
    x = grid.coordinates[0]
    U = np.tile(np.sin(2 * np.pi * x) if periodic else x, (5, 1))
    m0 = 3.0 * np.exp(-5.0 * np.sin(np.pi * (x - 0.05)) ** 2)
    expected, got = (
        FPParticleSolver(_on(domain), num_particles=2000, seed=0, kde_method=kde_method).solve_fp_system(
            m0, potential_field=U, show_progress=False
        )
        for domain in (grid, _users_grid(grid))
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_an_array_on_nodes_is_refused_without_a_grid():
    """A box has no nodes to place an array on (#3127)."""
    box = Hyperrectangle(np.array([[0.0, 1.0]]))
    solver = FPParticleSolver(_on(box), num_particles=10, boundary_conditions=no_flux_bc(dimension=1))
    on_time_and_nodes = np.ones((5, 100))
    for name, given in {
        "M_initial": {"M_initial": np.ones(100)},
        "drift_field": {"drift_field": on_time_and_nodes},
        "potential_field": {"potential_field": on_time_and_nodes},
        "volatility": {"volatility": np.ones(100), "volatility_kind": "field"},
    }.items():
        with pytest.raises(TypeError, match=f"{name} given"):
            solver.solve_fp_system(initial_particles=np.full((10, 1), 0.5), **given)
