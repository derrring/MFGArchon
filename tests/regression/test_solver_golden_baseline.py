"""The coupled FDM solve responds to the control cost."""

from __future__ import annotations

import warnings

import numpy as np

from mfgarchon.config import DampingPolicy, MFGSolverConfig, PicardConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _make_lq_problem(control_cost: float = 1.0) -> MFGProblem:
    """Deterministic small 1D LQ MFG (the paper-path FDM convention, lambda configurable).

    The initial density is normalised HERE, on the grid's own measure. It used to arrive raw and be
    rescaled by the constructor; #1887 removed that rescale -- normalising is the caller's job and
    this fixture is a caller. Doing it explicitly keeps the golden locking a probability density, so
    the fixture's numbers stay interpretable and the diff against the previous baseline is the
    scheme change alone. Left raw, `m_initial` would carry mass 0.3236 and every stored value would
    shrink by ~3x, burying the wall-localised difference this gate exists to see.
    """
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    raw = np.exp(-30 * (np.asarray(grid.coordinates[0]) - 0.5) ** 2)
    scale = float(grid.integrate(raw))
    components = MFGComponents(
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=control_cost),
            coupling=lambda m: 0.1 * m,
            coupling_dm=lambda m: 0.1,
        ),
        m_initial=lambda x: np.exp(-30 * (x[0] - 0.5) ** 2) / scale,
        u_terminal=lambda x: 0.0,
    )
    return MFGProblem(geometry=grid, T=0.2, Nt=10, volatility=0.3, components=components)


def _solve(problem: MFGProblem):
    """Three sweeps at a constant damping of 0.5: the baseline is of the two solvers, not of the default damping."""
    config = MFGSolverConfig(picard=PicardConfig(damping=DampingPolicy.constant(0.5)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return problem.solve(max_iterations=3, tolerance=1e-12, verbose=False, config=config)


def test_baseline_is_sensitive_to_control_cost():
    """The coupled FDM solve responds to the control cost: lambda=1 and lambda=2 give different U."""
    u1 = np.asarray(_solve(_make_lq_problem(1.0)).U)
    u2 = np.asarray(_solve(_make_lq_problem(2.0)).U)
    assert np.max(np.abs(u1 - u2)) > 1e-6, "the coupled FDM solve does not respond to control_cost"
