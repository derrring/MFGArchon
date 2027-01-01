"""A coupled solve under `stop=`, the caller's function of a sweep."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator, FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _problem() -> MFGProblem:
    hamiltonian = SeparableHamiltonian(QuadraticControlCost(1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[12], boundary_conditions=no_flux_bc(dimension=1))
    conditions = Conditions(
        m_initial=lambda x: 1 + 0.8 * np.cos(np.pi * x[0]), u_terminal=lambda x: 0.5 * np.cos(2 * np.pi * x[0]), T=0.3
    )
    return MFGProblem(model=Model(hamiltonian=hamiltonian, volatility=0.3), domain=grid, conditions=conditions, Nt=6)


def _iterator(kind):
    problem = _problem()
    return kind(problem, HJBFDMSolver(problem), FPFDMSolver(problem)).solve


DOORS = {
    "problem.solve": lambda: _problem().solve,
    "problem.solve at another Nt": lambda: lambda **given: _problem().solve(Nt=8, **given),
    "FixedPointIterator": lambda: _iterator(FixedPointIterator),
    "FictitiousPlayIterator": lambda: _iterator(FictitiousPlayIterator),
}


@pytest.mark.parametrize("door", DOORS)
def test_a_callers_stop_ends_the_solve_at_the_pair_its_sweep_started_from(door):
    seen = []

    def third(sweep) -> bool:
        seen.append((sweep.U, sweep.M))
        return sweep.index == 2

    result = DOORS[door]()(stop=third, verbose=False)
    assert result.converged
    assert len(seen) == 3
    np.testing.assert_array_equal(result.U, seen[-1][0])
    np.testing.assert_array_equal(result.M, seen[-1][1])


@pytest.mark.parametrize("door", DOORS)
def test_a_tolerance_beside_a_stop_is_refused(door):
    with pytest.raises(ValueError, match="tolerance"):
        DOORS[door]()(stop=lambda sweep: True, tolerance=1e-3, verbose=False)
